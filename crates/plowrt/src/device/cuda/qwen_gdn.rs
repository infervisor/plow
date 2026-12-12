use super::aot::{Exemplar, Image, Kernel, Launch, Manifest};
use super::{CudaBackend, CudaStream, KernelFn};
use crate::{
    device::{Backend, DeviceMem, Module},
    Result, RuntimeError,
};
use std::{path::Path, sync::Arc};

const MAX_TOKENS: usize = 8192;
const MAP_BYTES: u64 = 16896;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Geometry {
    Hv32,
    Hv48,
}

impl Geometry {
    pub(crate) fn from_heads(heads: u32) -> Result<Self> {
        match heads {
            32 => Ok(Self::Hv32),
            48 => Ok(Self::Hv48),
            _ => Err(rejected(format!(
                "unsupported number of value heads {heads}"
            ))),
        }
    }

    pub(crate) fn heads(self) -> u64 {
        match self {
            Self::Hv32 => 32,
            Self::Hv48 => 48,
        }
    }

    pub(crate) fn core_row(self) -> u64 {
        self.heads() * 128 * 2
    }

    pub(crate) fn state_bytes(self) -> u64 {
        self.heads() * 128 * 128 * 4
    }

    pub(crate) fn extents(self, rows: u64, sequences: u64) -> [u64; 8] {
        [
            rows * 4096,
            rows * 4096,
            rows * self.core_row(),
            rows * self.core_row(),
            rows * self.heads() * 4,
            rows * self.heads() * 4,
            sequences * self.state_bytes(),
            sequences * self.state_bytes(),
        ]
    }
}
/// Packed sequences one launch takes (cu_seqlens entries - 1).
pub(crate) const MAX_SEQS: usize = 64;
/// The packet object (`scripts/build_sm90a_qwen_gdn.py`) and the host stub this file implements.
pub(crate) const OBJECT: &str = "plow_gdn_prefill.aot";
const ENTRY: &str = "gdn_prefill";
/// The native packet cubin (runtime/nvidia/gdn_prefill_sm120.cu) every non-Hopper CUDA target
/// loads: one 88-byte `GdnPrefillArgs` parameter, grid (8, 48, nseq) x 128 threads.
pub(crate) const OBJECT_NATIVE: &str = "gdn_prefill_sm120.cubin";
const NATIVE_ENTRY: &str = "gdn_prefill_sm120";
const HOST_STUB: &str = "gdn_sm90_prefill";
const HOST_STUB_VERSION: u32 = 1;

const UPSTREAM: [(&str, &str); 2] = [
    (
        "delta_rule_sm90_sha256",
        "c72398f8f6e57ed2d708d364dd0299ce414e75a27d044ac83c6278c0954290a4",
    ),
    ("flashinfer", "0.6.16.post3"),
];
/// cuda.h enums the export's tensor maps use.
/// Bytes per parameter the export's host code defines (the builder's `DEFINED`): an exemplar
/// masking any of them is refused, so the check cannot be weakened by the manifest.
const DEFINED: [usize; 22] = [
    12, 12, 64, 4, 64, 4, 64, 4, 64, 4, 12, 12, 8, 12, 4, 4, 4, 4, 4, 4, 4, 4,
];
/// Flag-word bits the export's own tensor-map encoder sets and `cuTensorMapEncodeTiled` (driver
/// 595) leaves clear: byte 8 bit 1, byte 10 bit 5. Every map carries them so its first 64 bytes
/// equal the export's (the descriptor the .so route ran). Below one 64-row box the export takes
/// byte 10 bit 5 from uninitialized stack.
const EXPORT_FLAG_BITS: [(usize, u8); 2] = [(8, 0x02), (10, 0x20)];
const BFLOAT16: u32 = 9;
const SWIZZLE_32B: u32 = 1;
const SWIZZLE_128B: u32 = 3;
const L2_PROMOTION_128B: u32 = 2;

/// Device addresses of one launch, in the export's argument order.
#[derive(Clone, Copy)]
struct Operands {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    alpha: u64,
    beta: u64,
    state: u64,
    initial: u64,
    maps: u64,
    offsets: u64,
}

/// The export's host code for `FullyFusedDeltaRuleSm90` (cute_dsl_plow_gdn_sm90_wrapper):
/// Q/K `[tokens][16][128]` and V/O `[tokens][HV][128]` bf16 tensor maps, one CTA per sequence and value head.
fn build(
    g: Geometry,
    be: &CudaBackend,
    l: &mut Launch,
    tokens: u64,
    nseq: u64,
    p: &Operands,
) -> Result<()> {
    build_with(
        g,
        &|base, heads, row, box0, swizzle| {
            let mut m = be.encode_tmap_tiled(
                BFLOAT16,
                base,
                &[128, tokens, heads],
                &[row, 256],
                &[box0, 64, 1],
                &[1, 1, 1],
                0,
                swizzle,
                L2_PROMOTION_128B,
                0,
            )?;
            for (b, bits) in EXPORT_FLAG_BITS {
                m[b] |= bits;
            }
            Ok(m)
        },
        l,
        tokens,
        nseq,
        p,
    )
}

type MapFn<'a> = &'a dyn Fn(u64, u64, u64, u32, u32) -> Result<[u8; 128]>;

/// `build` with the tensor-map encoder `(base, heads, row bytes, box dim 0, swizzle)` supplied.
fn build_with(
    g: Geometry,
    map: MapFn,
    l: &mut Launch,
    tokens: u64,
    nseq: u64,
    p: &Operands,
) -> Result<()> {
    let hv = g.heads();
    let gate = (tokens * hv) as u32;
    let state = (nseq * hv * 128 * 128) as u32;
    // `{ptr, i32 extent}` tensors and the i64 shape slots the export fills as i32: the tails
    // (`DEFINED`) are padding the kernel never loads (the builder's SASS proof).
    let ptr_len = |l: &mut Launch, i: usize, ptr: u64, n: u32| {
        l.u64(i, 0, ptr);
        l.u32(i, 8, n);
        l.pad(i, 12, 4);
    };
    let shape = |l: &mut Launch, i: usize| {
        l.u32(i, 0, tokens as u32);
        l.pad(i, 4, 4);
    };
    ptr_len(l, 0, p.alpha, gate);
    ptr_len(l, 1, p.beta, gate);
    l.tmap(2, &map(p.q, 16, 4096, 64, SWIZZLE_128B)?);
    shape(l, 3);
    l.tmap(4, &map(p.k, 16, 4096, 64, SWIZZLE_128B)?);
    shape(l, 5);
    l.tmap(6, &map(p.v, hv, g.core_row(), 64, SWIZZLE_128B)?);
    shape(l, 7);
    l.tmap(8, &map(p.o, hv, g.core_row(), 16, SWIZZLE_32B)?);
    shape(l, 9);
    ptr_len(l, 10, p.state, state);
    ptr_len(l, 11, p.initial, state);
    l.u64(12, 0, p.maps);
    ptr_len(l, 13, p.offsets, (nseq + 1) as u32);
    // 128^-0.5 rounded to f32, the export's `scale` literal.
    l.u32(14, 0, 0x3db5_04f3);
    for (i, v) in [
        (15, 16),
        (16, 16),
        (17, hv as u32),
        (18, hv as u32),
        (19, nseq as u32),
        (20, 1),
        (21, 0),
    ] {
        l.u32(i, 0, v);
    }
    l.grid = [(nseq * hv) as u32, 1, 1];
    l.block = [512, 1, 1];
    l.smem = 185728;
    Ok(())
}

fn rejected(why: String) -> RuntimeError {
    RuntimeError::Rejected(format!("GDN prefill object: {why}"))
}

/// Loads the kernel and proves the host stub: manifest identity, then every exemplar rebuilt.
fn load_kernel(g: Geometry, be: &CudaBackend, path: &Path) -> Result<Kernel> {
    let bytes = std::fs::read(path).map_err(|e| {
        rejected(format!(
            "{}: {e} (packets from before the cubin route carry libplow_gdn_prefill.so; re-emit)",
            path.display()
        ))
    })?;
    let image = Image::parse(bytes)?;
    check_manifest(&image.manifest, g)?;
    let entry = image.entry(ENTRY)?;
    let kernel = Kernel::load(be, &image, entry)?;
    for x in &entry.exemplars {
        check_exemplar(&kernel.layout, x, |l, tokens, nseq, p| {
            build(g, be, l, tokens, nseq, p)
        })?;
    }
    Ok(kernel)
}

fn check_manifest(m: &Manifest, g: Geometry) -> Result<()> {
    let abi = format!(
        "plow_gdn_prefill:v1:hk=16:hv={}:d=128:dtype=bf16:state=f32_vk",
        g.heads()
    );
    let dsl = match g {
        Geometry::Hv32 => "4.6.0",
        Geometry::Hv48 => "4.6.2",
    };
    let expected = [UPSTREAM[0], UPSTREAM[1], ("nvidia_cutlass_dsl", dsl)];
    let upstream: Vec<(&str, &str)> = m
        .upstream
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    if m.host_stub != HOST_STUB
        || m.host_stub_version != HOST_STUB_VERSION
        || m.abi != abi
        || upstream != expected
    {
        return Err(rejected(format!(
            "built for host stub {} v{} abi {} upstream {upstream:?}; this plowrt implements \
             {HOST_STUB} v{HOST_STUB_VERSION} abi {abi} upstream {expected:?}",
            m.host_stub, m.host_stub_version, m.abi
        )));
    }
    Ok(())
}

/// The stub must rebuild exemplar `x` (built through `build`) byte for byte, no defined byte masked.
fn check_exemplar(
    layout: &[(usize, usize)],
    x: &Exemplar,
    build: impl FnOnce(&mut Launch, u64, u64, &Operands) -> Result<()>,
) -> Result<()> {
    let (tokens, nseq, p) = exemplar_operands(x)?;
    if x.params.len() != DEFINED.len()
        || x.params
            .iter()
            .zip(DEFINED)
            .any(|(h, d)| h.get(..2 * d).is_none_or(|h| h.contains("..")))
    {
        return Err(rejected(format!(
            "exemplar tokens={tokens} nseq={nseq} masks a defined parameter byte"
        )));
    }
    let mut l = Launch::new(layout);
    build(&mut l, tokens, nseq, &p)?;
    l.matches(x)
        .map_err(|e| rejected(format!("exemplar tokens={tokens} nseq={nseq}: {e}")))
}

fn exemplar_operands(x: &Exemplar) -> Result<(u64, u64, Operands)> {
    let &[tokens, nseq, q, k, v, o, alpha, beta, state, initial, maps, offsets] = x.args.as_slice()
    else {
        return Err(rejected(format!("exemplar args {:?}", x.args)));
    };
    let a = |v: i64| v as u64;
    Ok((
        a(tokens),
        a(nseq),
        Operands {
            q: a(q),
            k: a(k),
            v: a(v),
            o: a(o),
            alpha: a(alpha),
            beta: a(beta),
            state: a(state),
            initial: a(initial),
            maps: a(maps),
            offsets: a(offsets),
        },
    ))
}

enum Imp {
    /// sm_90: the CuTe export, its launch rebuilt by the host stub against the manifest.
    Aot {
        kernel: Kernel,
        launch: Launch,
        maps: DeviceMem,
    },
    Native {
        module: Module,
        f: KernelFn,
    },
}

/// `GdnPrefillArgs` (runtime/nvidia/gdn_prefill_sm120.h): nine pointers, tokens, nseq, scale.
fn native_args(tokens: u64, nseq: u64, p: &Operands) -> [u8; 88] {
    let mut a = [0u8; 88];
    for (i, ptr) in [
        p.q, p.k, p.v, p.o, p.alpha, p.beta, p.state, p.initial, p.offsets,
    ]
    .into_iter()
    .enumerate()
    {
        a[i * 8..i * 8 + 8].copy_from_slice(&ptr.to_le_bytes());
    }
    a[72..76].copy_from_slice(&(tokens as u32).to_le_bytes());
    a[76..80].copy_from_slice(&(nseq as u32).to_le_bytes());
    a[80..84].copy_from_slice(&0x3db5_04f3_u32.to_le_bytes());
    a
}

pub(crate) struct NativeGdn {
    pub(crate) geometry: Geometry,
    imp: Imp,
    /// `{0, tokens}` cu_seqlens per single-sequence token count.
    offsets: DeviceMem,
    /// cu_seqlens of the current packed launch (device, MAX_SEQS + 1 i64) and its host image,
    /// which the async upload reads until the caller's stream synchronize.
    cu: DeviceMem,
    cu_host: Vec<i64>,
    stream: Option<usize>,
    backend: Arc<CudaBackend>,
}

impl NativeGdn {
    /// The CuTe export on sm_90 (TMA/WGMMA), the native cubin on every other CUDA target.
    pub(crate) fn load(
        backend: Arc<CudaBackend>,
        assets: &Path,
        geometry: Geometry,
    ) -> Result<Self> {
        backend.bind()?;
        let imp = if backend.compute_capability() == (9, 0) {
            let kernel = load_kernel(geometry, &backend, &assets.join(OBJECT))?;
            let launch = Launch::new(&kernel.layout);
            let maps = backend.alloc(backend.device_ordinal, MAP_BYTES)?;
            if maps.base % 128 != 0 {
                return Err(RuntimeError::Device(
                    "native GDN maps require 128-byte alignment".into(),
                ));
            }
            Imp::Aot {
                kernel,
                launch,
                maps,
            }
        } else {
            if geometry != Geometry::Hv48 {
                return Err(rejected(
                    "the native non-Hopper cubin requires 48 value heads".into(),
                ));
            }
            let path = assets.join(OBJECT_NATIVE);
            let image =
                std::fs::read(&path).map_err(|e| rejected(format!("{}: {e}", path.display())))?;
            let module = Backend::module_load(&*backend, &image)?;
            let f = backend.get_function(&module, NATIVE_ENTRY)?;
            Imp::Native { module, f }
        };
        let cu = backend.alloc(backend.device_ordinal, ((MAX_SEQS + 1) * 8) as u64)?;
        let offsets = backend.alloc(backend.device_ordinal, (MAX_TOKENS * 16) as u64)?;
        let mut pairs = Vec::with_capacity(MAX_TOKENS * 16);
        for tokens in 1..=MAX_TOKENS {
            pairs.extend_from_slice(&0_i64.to_le_bytes());
            pairs.extend_from_slice(&(tokens as i64).to_le_bytes());
        }
        backend.memcpy_htod(offsets.base, &pairs)?;
        Ok(Self {
            geometry,
            imp,
            offsets,
            cu,
            cu_host: Vec::with_capacity(MAX_SEQS + 1),
            stream: None,
            backend,
        })
    }

    fn enqueue(
        &mut self,
        tensors: &[&DeviceMem; 8],
        tokens: usize,
        nseq: usize,
        offsets: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        if stream.keep.ctx != self.backend.ctx || self.stream.is_some_and(|s| s != stream.raw) {
            return Err(RuntimeError::Device(
                "native GDN requires one stream in its selected context".into(),
            ));
        }
        self.backend.bind()?;
        self.stream = Some(stream.raw);
        let mut p = Operands {
            q: tensors[0].base,
            k: tensors[1].base,
            v: tensors[2].base,
            o: tensors[3].base,
            alpha: tensors[4].base,
            beta: tensors[5].base,
            state: tensors[6].base,
            initial: tensors[7].base,
            maps: 0,
            offsets,
        };
        match &mut self.imp {
            Imp::Aot {
                kernel,
                launch,
                maps,
            } => {
                p.maps = maps.base;
                build(
                    self.geometry,
                    &self.backend,
                    launch,
                    tokens as u64,
                    nseq as u64,
                    &p,
                )?;
                kernel.launch(&self.backend, launch, stream)
            }
            Imp::Native { f, .. } => {
                let mut args = native_args(tokens as u64, nseq as u64, &p);
                let mut params = [args.as_mut_ptr() as *mut std::ffi::c_void];
                self.backend.launch_kernel_grid(
                    *f,
                    [8, 48, nseq as u32],
                    128,
                    0,
                    &mut params,
                    Some(stream),
                )
            }
        }
    }

    /// Enqueues BF16 Q/K/V/output, F32 alpha/beta, and F32 V-first states, then copies the
    /// output state back to the initial state on this stream.
    ///
    /// # Safety
    /// Views must remain live in this context with the stated layouts until stream
    /// completion. No other stream may race writable tensors. Keep this stream
    /// alive until the adapter is dropped.
    pub(crate) unsafe fn launch(
        &mut self,
        tensors: [&DeviceMem; 8],
        tokens: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        validate_n(self.geometry, &tensors, tokens, 1)?;
        let offsets = self.offsets.base + ((tokens - 1) * 16) as u64;
        self.enqueue(&tensors, tokens, 1, offsets, stream)?;
        self.backend.memcpy_dtod_async(
            tensors[7].base,
            tensors[6].base,
            self.geometry.state_bytes(),
            stream,
        )
    }
}

/// `tensors[6]` / `[7]` hold `nseq` contiguous state slots.
fn validate_n(
    geometry: Geometry,
    tensors: &[&DeviceMem; 8],
    tokens: usize,
    nseq: usize,
) -> Result<()> {
    if !(1..=MAX_TOKENS).contains(&tokens) {
        return Err(RuntimeError::Device(
            "native GDN tokens must be in 1..=8192".into(),
        ));
    }
    if !(1..=MAX_SEQS).contains(&nseq) || nseq > tokens {
        return Err(RuntimeError::Device(
            "native GDN packed sequences must be in 1..=64 and non-empty".into(),
        ));
    }
    let sizes = geometry.extents(tokens as u64, nseq as u64);
    let mut ends = [0; 8];
    for (i, tensor) in tensors.iter().enumerate() {
        let alignment = if i == 4 || i == 5 { 4 } else { 16 };
        if tensor.base == 0 || tensor.base % alignment != 0 || tensor.len < sizes[i] {
            return Err(RuntimeError::Device(format!(
                "native GDN tensor {i}: invalid extent/alignment"
            )));
        }
        ends[i] = tensor
            .base
            .checked_add(sizes[i])
            .ok_or_else(|| RuntimeError::Device("native GDN address overflow".into()))?;
    }
    for i in [3, 6, 7] {
        for j in 0..8 {
            if i != j && tensors[i].base < ends[j] && tensors[j].base < ends[i] {
                return Err(RuntimeError::Device(
                    "native GDN writable tensor aliases another operand".into(),
                ));
            }
        }
    }
    Ok(())
}

impl NativeGdn {
    /// `lens.len()` packed sequences, rows contiguous in `lens` order; `tensors[6]` / `[7]` are
    /// `lens.len()` contiguous final / initial state slots (the caller gathers and scatters the
    /// per-slot states; nothing is copied back here).
    ///
    /// # Safety
    /// As [`Self::launch`]; the caller synchronizes the stream before the next packed launch
    /// (the cu_seqlens upload reads a host buffer owned by the adapter).
    pub(crate) unsafe fn launch_varlen(
        &mut self,
        tensors: [&DeviceMem; 8],
        lens: &[u32],
        stream: &CudaStream,
    ) -> Result<()> {
        if lens.iter().any(|&l| l == 0) {
            return Err(RuntimeError::Device(
                "native GDN packed sequence of 0 rows".into(),
            ));
        }
        let tokens: usize = lens.iter().map(|&l| l as usize).sum();
        validate_n(self.geometry, &tensors, tokens, lens.len())?;
        if stream.keep.ctx != self.backend.ctx || self.stream.is_some_and(|s| s != stream.raw) {
            return Err(RuntimeError::Device(
                "native GDN requires one stream in its selected context".into(),
            ));
        }
        self.backend.bind()?;
        self.cu_host.clear();
        self.cu_host.push(0);
        let mut end = 0i64;
        for &l in lens {
            end += i64::from(l);
            self.cu_host.push(end);
        }
        // SAFETY: cu_host lives on self until the caller's stream synchronize.
        unsafe {
            self.backend.memcpy_htod_async(
                self.cu.base,
                bytemuck::cast_slice(&self.cu_host),
                stream,
            )?;
        }
        let cu = self.cu.base;
        self.enqueue(&tensors, tokens, lens.len(), cu, stream)
    }
}

impl Drop for NativeGdn {
    fn drop(&mut self) {
        // Destruction is cold; retire queued work before the module unloads.
        if self.backend.bind().is_ok() {
            let _ = self.backend.synchronize();
            if let Imp::Native { module, .. } = &self.imp {
                let _ = self.backend.module_unload(module);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(tensors: &[&DeviceMem; 8], tokens: usize) -> Result<()> {
        validate_n(Geometry::Hv48, tensors, tokens, 1)
    }

    fn tensors() -> [DeviceMem; 8] {
        std::array::from_fn(|i| DeviceMem::view((i as u64 + 1) << 30, 128 << 20))
    }

    /// The manifest of the shipped object (`plow_gdn_prefill.aot` sha256 ca6b31b6c96015d2…, RC2
    /// Qwen3.8 packets) through the loader's own checks: identity, then every exemplar rebuilt by
    /// the stub and validated by `aot::Launch::matches` (tensor maps taken from the capture; the
    /// driver encoding is checked at load on a GPU).
    #[test]
    fn stub_rebuilds_shipped_exemplars() {
        for (geometry, manifest) in [
            (
                Geometry::Hv48,
                include_str!("testdata/plow_gdn_prefill.manifest.json"),
            ),
            (
                Geometry::Hv32,
                include_str!("testdata/plow_gdn_prefill_hv32.manifest.json"),
            ),
        ] {
            check_captured_exemplars(geometry, manifest);
        }
    }

    fn check_captured_exemplars(geometry: Geometry, manifest: &str) {
        let m: Manifest = serde_json::from_str(manifest).unwrap();
        check_manifest(&m, geometry).unwrap();
        let other = if geometry == Geometry::Hv32 {
            Geometry::Hv48
        } else {
            Geometry::Hv32
        };
        assert!(check_manifest(&m, other).is_err());
        let e = m.entries.iter().find(|e| e.name == ENTRY).unwrap();
        let layout: Vec<(usize, usize)> = e
            .params
            .iter()
            .map(|&[o, s]| (o as usize, s as usize))
            .collect();
        assert_eq!(e.exemplars.len(), 3);
        for x in &e.exemplars {
            let captured = |i: usize| -> [u8; 128] {
                std::array::from_fn(|b| {
                    u8::from_str_radix(&x.params[i][2 * b..2 * b + 2], 16).unwrap_or(0)
                })
            };
            check_exemplar(&layout, x, |l, tokens, nseq, p| {
                let map = |base: u64, _: u64, _: u64, _: u32, _: u32| {
                    let i = [p.q, p.k, p.v, p.o]
                        .iter()
                        .position(|&b| b == base)
                        .unwrap();
                    Ok(captured(2 + 2 * i))
                };
                build_with(geometry, &map, l, tokens, nseq, p)
            })
            .unwrap();
        }
    }

    /// Writes each case's inputs (`<case>.in<i>`) and outputs (`<case>.out<i>`: o, final state,
    /// initial state after the launch) under `GDN_AOT_DIR` for a byte comparison against another
    /// route, and prints the mean launch time over 20 back-to-back launches.
    #[test]
    #[ignore = "requires a leased GPU; GDN_AOT_DIR=<dir holding plow_gdn_prefill.aot (sm_90) or gdn_prefill_sm120.cubin>"]
    fn layer_dump() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("GDN_AOT_DIR").expect("GDN_AOT_DIR"));
        let be = Arc::new(CudaBackend::new(0)?);
        let geometry = if dir.join(OBJECT).exists() {
            let image = Image::parse(std::fs::read(dir.join(OBJECT)).unwrap())?;
            [Geometry::Hv48, Geometry::Hv32]
                .into_iter()
                .find(|&geometry| check_manifest(&image.manifest, geometry).is_ok())
                .ok_or_else(|| rejected("unrecognized test object".into()))?
        } else {
            Geometry::Hv48
        };
        let mut g = NativeGdn::load(be.clone(), &dir, geometry)?;
        let stream = be.stream_create()?;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |lo: f32, hi: f32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            lo + (hi - lo) * ((seed >> 40) as f32 / (1u64 << 24) as f32)
        };
        let cases: [(&str, &[u32]); 4] = [
            ("t8192", &[8192]),
            ("t1000", &[1000]),
            ("t1", &[1]),
            ("var4", &[300, 1, 700, 2048]),
        ];
        for (name, lens) in cases {
            let t: usize = lens.iter().map(|&l| l as usize).sum();
            let n = lens.len();
            let hv = geometry.heads() as usize;
            let elems = [
                t * 2048,
                t * 2048,
                t * hv * 128,
                t * hv * 128,
                t * hv,
                t * hv,
                n * hv * 128 * 128,
                n * hv * 128 * 128,
            ];
            let mut bufs = Vec::new();
            for (i, &e) in elems.iter().enumerate() {
                let bytes: Vec<u8> = match i {
                    0 | 1 => (0..e)
                        .flat_map(|_| ((next(-0.15, 0.15).to_bits() >> 16) as u16).to_le_bytes())
                        .collect(),
                    2 => (0..e)
                        .flat_map(|_| ((next(-1.0, 1.0).to_bits() >> 16) as u16).to_le_bytes())
                        .collect(),
                    3 | 6 => vec![0u8; e * if i == 3 { 2 } else { 4 }],
                    4 => (0..e).flat_map(|_| next(0.9, 1.0).to_le_bytes()).collect(),
                    5 => (0..e).flat_map(|_| next(0.0, 1.0).to_le_bytes()).collect(),
                    _ => (0..e)
                        .flat_map(|_| next(-0.01, 0.01).to_le_bytes())
                        .collect(),
                };
                std::fs::write(dir.join(format!("{name}.in{i}")), &bytes).unwrap();
                let m = be.alloc(0, bytes.len() as u64)?;
                be.upload(&m, 0, &bytes)?;
                bufs.push((m, bytes.len()));
            }
            be.synchronize()?;
            let views: [DeviceMem; 8] =
                std::array::from_fn(|i| DeviceMem::view(bufs[i].0.base, bufs[i].0.len));
            let run = |g: &mut NativeGdn| -> Result<()> {
                // SAFETY: the views outlive the synchronize below; one stream.
                unsafe {
                    if n == 1 {
                        g.launch(views.each_ref(), t, &stream)
                    } else {
                        g.launch_varlen(views.each_ref(), lens, &stream)
                    }
                }
            };
            run(&mut g)?;
            be.synchronize()?;
            for i in [3, 6, 7] {
                let mut out = vec![0u8; bufs[i].1];
                be.download(&bufs[i].0, 0, &mut out)?;
                std::fs::write(dir.join(format!("{name}.out{i}")), &out).unwrap();
            }
            // Same inputs again: the route must reproduce itself.
            for i in [3, 6, 7] {
                let inp = std::fs::read(dir.join(format!("{name}.in{i}"))).unwrap();
                be.upload(&bufs[i].0, 0, &inp)?;
            }
            // Uploads use the default stream; the measured kernel uses a nonblocking stream.
            be.synchronize()?;
            run(&mut g)?;
            be.synchronize()?;
            for i in [3, 6, 7] {
                let mut out = vec![0u8; bufs[i].1];
                be.download(&bufs[i].0, 0, &mut out)?;
                let first = std::fs::read(dir.join(format!("{name}.out{i}"))).unwrap();
                let diff = out.iter().zip(&first).filter(|(a, b)| a != b).count();
                println!("GDN_AOT_REPEAT {name} out{i} differ={diff}");
                assert_eq!(diff, 0, "{name} out{i} changed after restoring inputs");
            }
            let start = std::time::Instant::now();
            for _ in 0..20 {
                run(&mut g)?;
                if n > 1 {
                    be.synchronize()?;
                }
            }
            be.synchronize()?;
            println!(
                "GDN_AOT {name} tokens={t} nseq={n} us_per_launch={:.1}",
                start.elapsed().as_secs_f64() * 1e6 / 20.0
            );
        }
        Ok(())
    }

    #[test]
    fn accepts_token_endpoints_and_readonly_aliases() {
        let mut t = tensors();
        assert!(validate(&t.each_ref(), 1).is_ok());
        assert!(validate(&t.each_ref(), MAX_TOKENS).is_ok());
        t[1] = DeviceMem::view(t[0].base, t[0].len);
        assert!(validate(&t.each_ref(), MAX_TOKENS).is_ok());
    }

    #[test]
    fn rejects_invalid_launch_ranges_before_ffi() {
        let mut t = tensors();
        assert!(validate(&t.each_ref(), 0).is_err());
        assert!(validate(&t.each_ref(), MAX_TOKENS + 1).is_err());
        t[2].len = 12287;
        assert!(validate(&t.each_ref(), 1).is_err());
        t = tensors();
        t[0].base += 2;
        assert!(validate(&t.each_ref(), 1).is_err());
        t = tensors();
        t[7].base = t[6].base;
        assert!(validate(&t.each_ref(), 1).is_err());
        t = tensors();
        t[3].base = t[0].base + 16;
        assert!(validate(&t.each_ref(), 1).is_err());
        t = tensors();
        t[0].base = u64::MAX - 15;
        assert!(validate(&t.each_ref(), 1).is_err());
    }
}
