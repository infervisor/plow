//! Packed, variable-length bidirectional Hopper FA3 over a single contiguous BF16 suffix.
use super::{
    aot::{Image, Kernel},
    CudaBackend, CudaStream,
};
use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};
use std::{path::Path, sync::Arc};

const BYTES: usize = 2688;
const MIN_ROWS: u32 = 8192;
const MAX_ROWS: u32 = 8406;
const COUNTER_OFFSET: u64 = (MAX_ROWS - MIN_ROWS + 1) as u64 * 32;
const SMEM: u32 = 199680;
const FLASH: &str = "9cd61de38763d712bb6ce56e2a02cc2bf718c89f";
const CUTLASS: &str = "62750a2b75c802660e4894434dc55e839f322277";
const SENTINELS: [u64; 8] = [
    0x1111100000,
    0x2222200000,
    0x3333300000,
    0x4444400000,
    0x5555500000,
    0x6666600000,
    0x7777700000,
    0x7777700010,
];

fn suffix_index(rows: u32) -> Result<u32> {
    rows.checked_sub(MIN_ROWS)
        .filter(|_| rows <= MAX_ROWS)
        .ok_or_else(|| RuntimeError::Rejected("unsupported Edit FA3 active rows".into()))
}

#[repr(C, align(128))]
struct Params([u8; BYTES]);

impl Params {
    fn scalar(rows: u32, ptrs: [u64; 8]) -> Result<Self> {
        suffix_index(rows)?;
        let mut out = Self([0; BYTES]);
        for (&addr, offsets) in ptrs.iter().zip([
            &[0][..],
            &[104],
            &[152],
            &[2048],
            &[2256],
            &[1904, 1912, 2432, 2536],
            &[2560],
            &[2528],
        ]) {
            for &at in offsets {
                out.0[at..at + 8].copy_from_slice(&addr.to_le_bytes());
            }
        }
        // Packed CUTLASS shapes, strides, scales and scheduler parameters from the
        // upstream host builder. The full suffix range is checked by the CPU oracle.
        for (value, offsets) in [
            (
                rows,
                &[
                    8, 52, 112, 308, 368, 2056, 2116, 2264, 2292, 2312, 2320, 2352, 2376, 2384,
                    2500,
                ][..],
            ),
            (
                128,
                &[
                    12, 32, 56, 72, 88, 116, 136, 160, 176, 204, 312, 2060, 2088, 2120, 2136, 2152,
                ],
            ),
            (24, &[16, 60, 120, 208, 316, 2064, 2124, 2296, 2488, 2504]),
            (
                1,
                &[
                    20, 48, 64, 124, 212, 304, 320, 416, 432, 444, 456, 1892, 1968, 2068, 2072,
                    2112, 2128, 2132, 2288, 2300, 2304, 2408, 2492, 2496, 2516,
                ],
            ),
            (3072, &[24, 80, 128, 168, 2080, 2144]),
            (0x3e0293ee, &[1800]),
            (u32::MAX, &[1884, 1888]),
            (rows * 24, &[2368, 2400]),
            (132, &[2452]),
            (0xaaaaaaab, &[2508]),
            (4, &[2512]),
        ] {
            for &at in offsets {
                out.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(out)
    }

    fn maps(&mut self, maps: &[[u8; 128]; 3]) {
        for (i, at) in [(0, 512), (1, 768), (2, 1024), (1, 1280), (2, 1536)] {
            self.0[at..at + 128].copy_from_slice(&maps[i]);
        }
    }

    fn exemplar(rows: u32) -> Result<Self> {
        let mut p = Self::scalar(rows, SENTINELS)?;
        let maps = std::array::from_fn(|i| {
            let mut map = [0; 128];
            for (j, word) in map.chunks_exact_mut(8).enumerate() {
                word.copy_from_slice(&(0x9000000000000000 + SENTINELS[i] + j as u64).to_le_bytes());
            }
            map
        });
        p.maps(&maps);
        Ok(p)
    }
}

pub(crate) struct JointFa3 {
    be: Arc<CudaBackend>,
    kernel: Kernel,
    lse: DeviceMem,
    scheduler: DeviceMem,
}

impl JointFa3 {
    pub(crate) fn load(be: &Arc<CudaBackend>, dir: &Path, sha: &str) -> Result<Arc<Self>> {
        let invalid = || RuntimeError::Rejected("incompatible Edit FA3 object or hardware".into());
        if be.device_name() != "NVIDIA H100 80GB HBM3"
            || be.compute_capability() != (9, 0)
            || be.sm_count() != 132
        {
            return Err(invalid());
        }
        let bytes = std::fs::read(dir.join(plow_asset::packet_pipeline::EDIT_FA3_OBJECT))
            .map_err(|e| RuntimeError::Rejected(format!("Edit FA3 object: {e}")))?;
        if plow_asset::decode_objects::image_sha256(&bytes) != sha {
            return Err(invalid());
        }
        let image = Image::parse(bytes)?;
        let m = &image.manifest;
        let [entry] = m.entries.as_slice() else {
            return Err(invalid());
        };
        if m.host_stub != "edit_joint_fa3_sm90"
            || m.host_stub_version != 2
            || m.abi != "varlen-bf16-24x128"
            || m.upstream.get("flash-attention").map(String::as_str) != Some(FLASH)
            || m.upstream.get("cutlass").map(String::as_str) != Some(CUTLASS)
            || m.upstream.get("vllm-fa3-library").map(String::as_str)
                != Some("bd6e26c0947cc28b805f2e0a35b3a58355ab91dad74c109f69d8b2ad36e97429")
            || entry.sha256 != "ff1fa634ef9614551f03f4f38de21579d64a4471b69a6a9a500895b69082b26d"
            || entry.name != "joint"
            || plow_asset::decode_objects::image_sha256(entry.symbol.as_bytes())
                != "4e69cfd6244e751b3f5b111e97de8fc9d208e73ecb8ad2df37e71ee24acf45ef"
            || entry.params != [[112, BYTES as u32]]
            || entry.role != "joint"
            || entry.kv_heads != 24
            || entry.exemplars.len() != 3
        {
            return Err(invalid());
        }
        for (x, rows) in entry.exemplars.iter().zip([8192, 8193, 8406]) {
            if x.args != [i64::from(rows)]
                || x.grid != [132, 1, 1]
                || x.block != [384, 1, 1]
                || x.smem != SMEM
                || x.kernel_attrs != [[8, SMEM as i32]]
                || !x.attrs.is_empty()
                || x.params.len() != 1
                || !x.params[0].is_ascii()
                || x.params[0].len() != 2 * BYTES
                || !x.params[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .zip(Params::exemplar(rows)?.0)
                    .all(|(pair, b)| {
                        std::str::from_utf8(pair)
                            .ok()
                            .and_then(|s| u8::from_str_radix(s, 16).ok())
                            == Some(b)
                    })
            {
                return Err(invalid());
            }
        }
        // Packet attention stages and their captured mask variants share a single stream.
        let lse = be.alloc(0, 8406 * 24 * 4)?;
        // Batch one, one split, noncausal, no sorting or head swizzle. Each aligned
        // record holds cu_seqlens=[0,rows] and the scheduler's prepared sequence length.
        let mut metadata = Vec::with_capacity(COUNTER_OFFSET as usize);
        for rows in MIN_ROWS..=MAX_ROWS {
            for value in [0, rows, 0, 0, rows, 0, 0, 0] {
                metadata.extend_from_slice(&value.to_le_bytes());
            }
        }
        let scheduler = be.alloc(0, COUNTER_OFFSET + 4)?;
        be.upload(&scheduler, 0, &metadata)?;
        let kernel = Kernel::load(be, &image, entry)?;
        Ok(Arc::new(Self {
            be: be.clone(),
            kernel,
            lse,
            scheduler,
        }))
    }

    pub(crate) fn bind(self: &Arc<Self>, rows: u32, narrow: [u64; 4]) -> Result<Binding> {
        let [q, k, v, o] = narrow;
        let cu = self.scheduler.base + u64::from(suffix_index(rows)?) * 32;
        let mut p = Params::scalar(
            rows,
            [
                q,
                k,
                v,
                o,
                self.lse.base,
                cu,
                cu + 16,
                self.scheduler.base + COUNTER_OFFSET,
            ],
        )?;
        let mut maps = [[0; 128]; 3];
        for (i, addr) in [q, k, v].into_iter().enumerate() {
            let tile = if i == 0 { 128 } else { 160 };
            maps[i] = self.be.encode_tmap_tiled(
                9,
                addr,
                &[128, u64::from(rows), 24, 1],
                &[6144, 256, 0],
                &[64, tile, 1, 1],
                &[1; 4],
                0,
                3,
                2,
                0,
            )?;
        }
        p.maps(&maps);
        Ok(Binding {
            source: self.clone(),
            params: p,
        })
    }
}
impl Drop for JointFa3 {
    fn drop(&mut self) {
        let _ = self.be.module_unload(&self.kernel.module);
    }
}

pub(crate) struct Binding {
    pub(crate) source: Arc<JointFa3>,
    params: Params,
}
impl Binding {
    pub(crate) fn launch(&self, stream: &CudaStream) -> Result<()> {
        self.source.be.memset_d8_async(
            self.source.scheduler.base + COUNTER_OFFSET,
            0,
            4,
            stream,
        )?;
        self.source.be.launch_kernel(
            self.source.kernel.f,
            132,
            384,
            SMEM,
            &mut [self.params.0.as_ptr().cast_mut().cast()],
            Some(stream),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Params;
    use sha2::{Digest, Sha256};

    #[test]
    fn all_captured_edit_fa3_suffix_descriptors_match_cutlass() {
        let mut digest = Sha256::new();
        for rows in 8192..=8406 {
            digest.update(Params::exemplar(rows).unwrap().0);
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            "bd8a0ec8ec95a5a40f78243d2c738e76d4f841a2433387b8c1ffa8c009334e05"
        );
        assert!(Params::exemplar(8191).is_err());
        assert!(Params::exemplar(8407).is_err());
    }
}
