//! Split attention for the unified token batch on sm_90a.
//!
//! Decode rows riding a packed prefill launch share its GEMMs and norms, but in the prefill
//! FlashAttention each was a one-row request scanning its whole KV on a few CTAs (0.53-0.87 ms
//! per rider on Gemma-4-12B, about a standalone decode row). Here the launch's prefill attention
//! runs only the prefill requests, and after each attention segment the riders (packed rows
//! `[0, rows)`) attend through the decode object's split-KV flash decode over a slot map and a
//! merge into the same output rows (`plow_<arch>_rider_*`, `runtime/nvidia/interp_sm120.cu`).
//! The AMD route does the same with `FlashDecode` + `FlashMerge` (Part II of
//! docs/arch/17-unified-token-batch.md).
use super::gen_role::GenDecodeArgs;
use super::*;

/// `PlowRiderAttn` (interp_sm120.cu).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RiderArgs {
    opart: u64,
    mlpart: u64,
    q: u64,
    k: u64,
    v: u64,
    k_scale: u64,
    v_scale: u64,
    kv_len: u64,
    slot: u64,
    out: u64,
    /// Non-zero: `[rows, nsplit hd256, nsplit hd512, nsplit hd128]` for object ABI 2.
    dynamic: u64,
    rows: u32,
    n_head: u32,
    n_kv_head: u32,
    kv_stride: u32,
    window: u32,
    nsplit: u32,
    kv_mask: u32,
    hd: u32,
    scale: f32,
    pad: u32,
}

/// The packet's generated flash-decode object serving the hd256 sites: one launch per site on
/// a (kv heads x nsplit, rows) grid, partials and merge inside the kernel.
struct GenRider {
    function: KernelFn,
    block: u32,
    smem: u32,
    head_dim: u32,
    gqa: u32,
    kv_tile: u32,
    nsplit_max: u32,
    kv_layout: u32,
    opart: DeviceMem,
    mlpart: DeviceMem,
    /// `[batch][kv heads]` split arrivals; the kernel leaves every entry at zero.
    ctr: DeviceMem,
}

/// One attention layer of a prefill bucket: its rider launches follow segment `after`.
#[derive(Clone, Copy)]
struct Site {
    after: usize,
    args: RiderArgs,
}

/// Partials scratch: this many splits per slot at the widest batch; fewer riders split wider.
const SPLITS_PER_SLOT: u64 = 16;
const NSPLIT_CAP: u64 = 64;

/// Number of pinned host staging buffers in the `Riders::arm` ring (eliminates pageable HtoD
/// driver staging while staying race-free across async launches).
const RIDER_STAGING: usize = 4;

struct RiderStaging {
    host: crate::device::cuda::PinnedHost,
    done: CudaEvent,
    pending: bool,
}

pub(super) struct Riders {
    flash128: Option<(KernelFn, u32)>,
    flash256: (KernelFn, u32),
    flash512: (KernelFn, u32),
    merge: KernelFn,
    gf512: u32,
    gen: Option<GenRider>,
    /// Per prefill bucket, in segment order; empty = the bucket keeps riders in its prefill FA.
    sites: Vec<Vec<Site>>,
    opart: DeviceMem,
    mlpart: DeviceMem,
    /// `kv_len[batch]` then `slot[batch]`, then the captured launches' `[rows, nsplit x 3]`.
    tables: DeviceMem,
    staging: Vec<RiderStaging>,
    staging_next: usize,
    seen: Vec<u64>,
    batch: usize,
    sms: u32,
    /// Rows riding the launch being enqueued (0 = none) and their longest KV.
    rows: u32,
    max_kv: u32,
}

struct RiderFunctions {
    flash128: Option<(KernelFn, u32)>,
    flash256: (KernelFn, u32),
    flash512: (KernelFn, u32),
    merge: KernelFn,
}

fn object_abi(version: Option<u32>) -> Option<u32> {
    match version {
        None | Some(1) => Some(1),
        Some(2) => Some(2),
        _ => None,
    }
}

fn head_group(hd: u32, heads: u32, kv_heads: u32, gf512: u32, hd128: bool) -> Option<u32> {
    let group = match hd {
        128 if hd128 => 2,
        256 => 2,
        512 if gf512 > 0 => gf512,
        _ => return None,
    };
    (heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && (heads / kv_heads) % group == 0)
        .then_some(group)
}

fn stage_riders(
    host: &mut [i32],
    seen: &mut [u64],
    batch: usize,
    riders: impl ExactSizeIterator<Item = (usize, u32)>,
) -> Result<u32> {
    if riders.len() > batch || host.len() < batch * 2 || seen.len() < batch.div_ceil(64) {
        return Err(RuntimeError::Rejected(
            "rider table capacity exceeded".into(),
        ));
    }
    seen.fill(0);
    let mut max_kv = 0;
    for (i, (slot, kv_len)) in riders.enumerate() {
        if slot >= batch || slot > i32::MAX as usize || kv_len == 0 || kv_len > i32::MAX as u32 {
            return Err(RuntimeError::Rejected(
                "invalid rider slot or KV length".into(),
            ));
        }
        let bit = 1u64 << (slot % 64);
        if seen[slot / 64] & bit != 0 {
            return Err(RuntimeError::Rejected("duplicate rider slot".into()));
        }
        seen[slot / 64] |= bit;
        host[i] = kv_len as i32;
        host[batch + i] = slot as i32;
        max_kv = max_kv.max(kv_len);
    }
    Ok(max_kv)
}

fn split_count(
    a: &RiderArgs,
    rows: u32,
    max_kv: u32,
    sms: u32,
    gf: u32,
    opart: u64,
    mlpart: u64,
) -> Option<u32> {
    if rows == 0
        || max_kv == 0
        || sms == 0
        || a.n_head == 0
        || a.hd == 0
        || gf == 0
        || a.n_head % gf != 0
    {
        return None;
    }
    let heads = u64::from(rows).checked_mul(u64::from(a.n_head))?;
    let row_bytes = heads.checked_mul(u64::from(a.hd))?.checked_mul(4)?;
    let span = if a.window > 0 {
        max_kv.min(a.window)
    } else {
        max_kv
    };
    let limit = (4 * u64::from(sms))
        .div_ceil(heads / u64::from(gf))
        .min(u64::from(span.div_ceil(256)).max(1))
        .min(opart / row_bytes)
        .min(mlpart / heads.checked_mul(8)?)
        .min(NSPLIT_CAP);
    (limit > 0).then_some(limit as u32)
}

fn rider_functions(
    be: &CudaBackend,
    module: &Module,
    arch: &str,
    fp8: bool,
) -> Option<RiderFunctions> {
    let global = |name: &str| be.module_global_u32(module, name).ok().flatten();
    let abi = object_abi(be.module_global_u32(module, "plow_rider_abi").ok()?)?;
    if global("plow_rider_fp8_kv") != Some(u32::from(fp8)) {
        return None;
    }
    let f = |name: &str| be.get_function(module, &format!("plow_{arch}_{name}")).ok();
    let (s256, s512) = (global("plow_rider_smem256")?, global("plow_rider_smem512")?);
    let (f256, f512, merge) = (
        f("rider_flash256")?,
        f("rider_flash512")?,
        f("rider_merge")?,
    );
    be.set_max_dynamic_smem(f256, s256).ok()?;
    be.set_max_dynamic_smem(f512, s512).ok()?;
    let flash128 = (abi == 2)
        .then(|| {
            let smem = global("plow_rider_smem128").filter(|&bytes| bytes > 0)?;
            let function = f("rider_flash128")?;
            be.set_max_dynamic_smem(function, smem).ok()?;
            Some((function, smem))
        })
        .flatten();
    Some(RiderFunctions {
        flash128,
        flash256: (f256, s256),
        flash512: (f512, s512),
        merge,
    })
}

impl Riders {
    /// The route for `e`'s packed prefill buckets, when its decode object carries the rider
    /// kernels and every attention site's operands match the widest decode rung's (same cache,
    /// window, ring and scale: the rows riders attend are exactly what a decode step would read).
    pub(super) fn load(e: &GpuEngine, blob: &DevBlob) -> Result<Option<Self>> {
        if !RuntimeConfig::get().nv.tb_split_attn || e.packed_prefill.is_none() {
            return Ok(None);
        }
        let Some(decode) = blob.decode_progs().last().copied() else {
            return Ok(None);
        };
        let flash_ops = [DevOp::FlashDecode as u16, DevOp::FlashDecodeFp8 as u16];
        let decode_sites: Vec<&DevInst64> = decode
            .insts
            .iter()
            .filter(|d| flash_ops.contains(&d.op))
            .collect();
        let Some(first) = decode_sites.first() else {
            return Ok(None);
        };
        let fp8 = first.op == DevOp::FlashDecodeFp8 as u16;
        let Some(profile) = interpreter_profile(e.be.compute_capability()) else {
            return Ok(None);
        };
        let Some(RiderFunctions {
            flash128,
            flash256,
            flash512,
            merge,
        }) = rider_functions(&e.be, &e.module, profile.tag, fp8)
        else {
            tracing::info!(
                route = "token-batch-split-attention",
                ready = false,
                "decode object has no rider kernels"
            );
            return Ok(None);
        };
        let gf512 =
            e.be.module_global_u32(&e.module, "plow_rider_gf512")?
                .unwrap_or(1)
                .max(1);
        let ptr = |h: u16| {
            (h != TENSOR_NONE16)
                .then(|| e.devp[h as usize].base)
                .unwrap_or(0)
        };
        let (mut max_heads, mut max_hd) = (0u64, 0u64);
        let mut sites = Vec::with_capacity(e.prefill.len());
        for bucket in &e.prefill {
            // A staged layer's riders attend after its first stage, which wrote their rows.
            let flash_sites: Vec<usize> = bucket
                .flash_sites
                .iter()
                .copied()
                .filter(|&pc| bucket.stage_of.get(pc).copied().flatten().unwrap_or(0) == 0)
                .collect();
            let Some(bucket_sites) = (|| {
                // The Qwen chain runs its own segment loop (`launch_prefill_chain`) and calls
                // `launch_after` before each segment; other packets need the segmented objects.
                let chain = !bucket.qwen_segments.is_empty();
                if (!chain
                    && !uses_segmented_prefill(
                        e.seg_pf.is_some(),
                        false,
                        bucket.seg_class.len(),
                        &bucket.packet_segment_roles,
                    ))
                    || flash_sites.len() != decode_sites.len()
                {
                    return None;
                }
                let segment_of = |pc: usize| {
                    bucket
                        .segment_sites
                        .iter()
                        .position(|s| s.iter().any(|&(i, _)| i == pc))
                };
                let mut out = Vec::with_capacity(flash_sites.len());
                for (&pc, d) in flash_sites.iter().zip(&decode_sites) {
                    let p = &bucket.h_inst[pc];
                    let hd = p.i[6];
                    let seg = segment_of(pc)?;
                    let consumer = bucket.h_inst[pc + 1..]
                        .iter()
                        .position(|n| n.t.contains(&p.t[5]))
                        .and_then(|k| segment_of(pc + 1 + k));
                    // Riders read Q and write O after this segment: nothing later in it may touch them.
                    let shares_segment = bucket.segment_sites[seg].iter().any(|&(i, _)| {
                        i > pc
                            && bucket.h_inst[i]
                                .t
                                .iter()
                                .any(|&t| t == p.t[2] || t == p.t[5])
                    });
                    let pfp8 = p.op == DevOp::FlashPrefillFp8 as u16;
                    if pfp8 != fp8
                        || d.op != first.op
                        || head_group(hd, d.i[1], d.i[2], gf512, flash128.is_some()).is_none()
                        || shares_segment
                        || consumer.is_none_or(|c| c <= seg)
                        || p.t[5] == TENSOR_NONE16
                        || p.i[7] != 1
                        || (p.t[2], p.t[3], p.t[4]) != (d.t[2], d.t[3], d.t[4])
                        || (fp8 && (p.t[6], p.t[7]) != (d.t[6], d.t[7]))
                        || (p.i[2], p.i[3], p.i[5], hd) != (d.i[1], d.i[2], d.i[4], d.i[6])
                        || (p.fj[1], p.fj[2], p.fj[0]) != (d.i[3], d.i[7], d.fj[0])
                    {
                        return None;
                    }
                    max_heads = max_heads.max(u64::from(d.i[1]));
                    max_hd = max_hd.max(u64::from(hd));
                    out.push(Site {
                        after: seg,
                        args: RiderArgs {
                            q: ptr(p.t[2]),
                            k: ptr(d.t[3]),
                            v: ptr(d.t[4]),
                            k_scale: if fp8 { ptr(d.t[6]) } else { 0 },
                            v_scale: if fp8 { ptr(d.t[7]) } else { 0 },
                            out: ptr(p.t[5]),
                            n_head: d.i[1],
                            n_kv_head: d.i[2],
                            kv_stride: d.i[3],
                            window: d.i[4],
                            kv_mask: d.i[7],
                            hd,
                            scale: f32::from_bits(d.fj[0]),
                            ..Default::default()
                        },
                    });
                }
                Some(out)
            })() else {
                sites.push(Vec::new());
                continue;
            };
            sites.push(bucket_sites);
        }
        if sites.iter().all(Vec::is_empty) {
            tracing::info!(
                route = "token-batch-split-attention",
                ready = false,
                "no bucket's attention sites qualify"
            );
            return Ok(None);
        }
        let batch = e.batch;
        let partials = batch as u64 * SPLITS_PER_SLOT * max_heads;
        let opart = e.be.alloc(0, partials * max_hd * 4)?;
        let min_hd = sites
            .iter()
            .flatten()
            .map(|s| u64::from(s.args.hd))
            .min()
            .unwrap();
        // Narrower sites may split wider in the same output-partials allocation.
        let mlpart = e.be.alloc(0, partials * max_hd.div_ceil(min_hd) * 2 * 4)?;
        let tables = e.be.alloc(0, (batch * 2 * 4 + 16) as u64)?;
        // The generated decode object takes every site at its head width whose GQA ratio it
        // was compiled for (bf16 KV only); the rider kernels keep the rest.
        let gen = match e.gen_decode.as_ref() {
            Some(g) if !fp8 && RuntimeConfig::get().nv.tb_gen_decode => {
                let served = sites.iter().flatten().filter(|s| s.args.hd == g.head_dim);
                let mut heads = 0u64;
                let mut kv_heads = 0u64;
                let mut any = false;
                for s in served {
                    if s.args.n_head != s.args.n_kv_head * g.gqa {
                        return Err(RuntimeError::Rejected(
                            "generated decode object GQA ratio differs from the packet's".into(),
                        ));
                    }
                    heads = heads.max(u64::from(s.args.n_head));
                    kv_heads = kv_heads.max(u64::from(s.args.n_kv_head));
                    any = true;
                }
                any.then(|| -> Result<GenRider> {
                    let splits = batch as u64 * heads * u64::from(g.nsplit_max);
                    let ctr_bytes = batch as u64 * kv_heads * 4;
                    let ctr = e.be.alloc(0, ctr_bytes)?;
                    e.be.memset_d8(ctr.base, 0, ctr_bytes as usize)?;
                    Ok(GenRider {
                        function: g.function,
                        block: g.block,
                        smem: g.smem,
                        head_dim: g.head_dim,
                        gqa: g.gqa,
                        kv_tile: g.kv_tile,
                        nsplit_max: g.nsplit_max,
                        kv_layout: g.kv_layout,
                        opart: e.be.alloc(0, splits * u64::from(g.head_dim) * 4)?,
                        mlpart: e.be.alloc(0, splits * 2 * 4)?,
                        ctr,
                    })
                })
                .transpose()?
            }
            _ => None,
        };
        tracing::info!(
            route = "token-batch-split-attention",
            ready = true,
            fp8_kv = fp8,
            generated = gen.is_some(),
            buckets = sites.iter().filter(|s| !s.is_empty()).count(),
            sites = sites.iter().map(Vec::len).max().unwrap_or(0),
            "decode rows riding packed prefill launches attend through split-KV flash decode"
        );
        let table_bytes = (batch * 2 + 4) * 4;
        let mut staging = Vec::with_capacity(RIDER_STAGING);
        for _ in 0..RIDER_STAGING {
            staging.push(RiderStaging {
                host: e.be.host_alloc_pinned(table_bytes)?,
                done: e.be.event_create(false)?,
                pending: false,
            });
        }
        Ok(Some(Self {
            flash128,
            flash256,
            flash512,
            merge,
            gf512,
            gen,
            sites,
            opart,
            mlpart,
            tables,
            staging,
            staging_next: 0,
            seen: vec![0; batch.div_ceil(64)],
            batch,
            sms: e.be.sm_count().max(1),
            rows: 0,
            max_kv: 0,
        }))
    }

    pub(super) fn serves(&self, bucket: usize) -> bool {
        self.sites.get(bucket).is_some_and(|s| !s.is_empty())
    }

    pub(super) fn rows(&self) -> u32 {
        self.rows
    }

    /// Arm the next launch for `riders` = `(slot, kv_len)` of packed rows `0..` and stage their
    /// tables on `stream`. `riders` empty disarms.
    pub(super) fn arm(
        &mut self,
        be: &CudaBackend,
        riders: impl ExactSizeIterator<Item = (usize, u32)>,
        stream: &CudaStream,
    ) -> Result<()> {
        let n = riders.len();
        self.rows = 0;
        self.max_kv = 0;
        if n == 0 {
            return Ok(());
        }
        let slot = self.staging_next;
        self.staging_next = (slot + 1) % self.staging.len();
        if self.staging[slot].pending {
            be.event_synchronize(&self.staging[slot].done)?;
            self.staging[slot].pending = false;
        }
        {
            let words: &mut [i32] =
                bytemuck::cast_slice_mut(self.staging[slot].host.as_mut_slice());
            self.max_kv = stage_riders(words, &mut self.seen, self.batch, riders)?;
        }
        self.rows = n as u32;
        let split = |hd: u32| -> Result<i32> {
            let mut count = None;
            for site in self.sites.iter().flatten().filter(|s| s.args.hd == hd) {
                let n = self.nsplit(&site.args).ok_or_else(|| {
                    RuntimeError::Rejected("rider partials cannot hold one split".into())
                })?;
                count = Some(count.map_or(n, |c: u32| c.min(n)));
            }
            Ok(count.unwrap_or(1) as i32)
        };
        let dynamic = [n as i32, split(256)?, split(512)?, split(128)?];
        {
            let words: &mut [i32] =
                bytemuck::cast_slice_mut(self.staging[slot].host.as_mut_slice());
            words[2 * self.batch..].copy_from_slice(&dynamic);
        }
        be.poison_table(self.tables.base, (self.batch * 8) as u64, stream)?;
        // SAFETY: pinned staging slot stays untouched until `done` (recorded below) fires.
        unsafe {
            be.memcpy_htod_async(self.tables.base, self.staging[slot].host.as_slice(), stream)?;
        }
        be.event_record(&self.staging[slot].done, stream)?;
        self.staging[slot].pending = true;
        Ok(())
    }

    pub(super) fn disarm(&mut self) {
        self.rows = 0;
        self.max_kv = 0;
    }

    /// Splits per (row, head group) for the armed rows: enough items to fill the device, at
    /// least one 256-row tile each, within the partials scratch.
    fn nsplit(&self, a: &RiderArgs) -> Option<u32> {
        let gf = if a.hd == 512 { self.gf512 } else { 2 };
        split_count(
            a,
            self.rows,
            self.max_kv,
            self.sms,
            gf,
            self.opart.len,
            self.mlpart.len,
        )
    }

    fn flash(&self, hd: u32) -> (KernelFn, u32) {
        match hd {
            128 => self.flash128.expect("validated hd128 rider"),
            256 => self.flash256,
            512 => self.flash512,
            _ => unreachable!("validated rider width"),
        }
    }

    /// As [`Self::launch_after`] for a graph capture: every size is read on the device from the
    /// launch's `arm`, so one graph serves any rider count.
    pub(super) fn launch_captured(
        &self,
        be: &CudaBackend,
        bucket: usize,
        end: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(site) = self.sites[bucket].iter().find(|s| s.after + 1 == end) else {
            return Ok(());
        };
        let mut args = RiderArgs {
            opart: self.opart.base,
            mlpart: self.mlpart.base,
            kv_len: self.tables.base,
            slot: self.tables.base + (self.batch * 4) as u64,
            dynamic: self.tables.base + (self.batch * 8) as u64,
            ..site.args
        };
        let (function, smem) = self.flash(site.args.hd);
        let grid = self.sms * 4;
        let mut params = [&mut args as *mut RiderArgs as *mut std::ffi::c_void];
        be.launch_kernel(function, grid, BLOCK, smem, &mut params, Some(stream))?;
        be.launch_kernel(self.merge, grid, BLOCK, 0, &mut params, Some(stream))
    }

    /// The graph pieces of bucket `bucket`'s segments `0..segments`: each ends at a rider site.
    pub(super) fn pieces(&self, bucket: usize, segments: usize) -> Vec<(usize, usize)> {
        split_after(self.sites[bucket].iter().map(|s| s.after), segments)
    }

    /// Segments `start..end` (a graph piece between routed attention segments) cut after each
    /// rider site inside it.
    pub(super) fn split(&self, bucket: usize, start: usize, end: usize) -> Vec<(usize, usize)> {
        let afters = self.sites[bucket]
            .iter()
            .map(|s| s.after)
            .filter(|&a| a >= start && a + 1 < end);
        split_after(afters.map(|a| a - start), end - start)
            .into_iter()
            .map(|(a, b)| (a + start, b + start))
            .collect()
    }

    /// The rider attention of the site whose segment ends at `end`, if any.
    pub(super) fn launch_after(
        &self,
        be: &CudaBackend,
        bucket: usize,
        end: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let Some(site) = self.sites[bucket].iter().find(|s| s.after + 1 == end) else {
            return Ok(());
        };
        let rows = self.rows;
        let a = &site.args;
        if let Some(g) = self.gen.as_ref().filter(|g| g.head_dim == a.hd) {
            // Splits per (row, kv head): cover the SMs, at most two KV tiles per split
            // (build_catalog.py `pick_nsplit`, which the tuning classes were measured with).
            let span = if a.window > 0 {
                self.max_kv.min(a.window)
            } else {
                self.max_kv
            };
            let tiles = span.div_ceil(g.kv_tile.max(1)).max(1);
            let nsplit = self
                .sms
                .div_ceil((rows * a.n_kv_head).max(1))
                .clamp(1, g.nsplit_max)
                .min((tiles / 2).max(1));
            let mut args = GenDecodeArgs {
                opart: g.opart.base,
                mlpart: g.mlpart.base,
                q: a.q,
                k: a.k,
                v: a.v,
                kv_len: self.tables.base,
                slot: self.tables.base + (self.batch * 4) as u64,
                out: a.out,
                ctr: g.ctr.base,
                rows,
                n_head: a.n_head,
                n_kv_head: a.n_kv_head,
                kv_stride: a.kv_stride,
                window: a.window,
                nsplit,
                kv_mask: a.kv_mask,
                hd: a.hd,
                scale: a.scale,
                pad: g.kv_layout,
            };
            let mut params = [&mut args as *mut GenDecodeArgs as *mut std::ffi::c_void];
            return be.launch_kernel_grid(
                g.function,
                [a.n_kv_head * nsplit, rows, 1],
                g.block,
                g.smem,
                &mut params,
                Some(stream),
            );
        }
        let gf = if a.hd == 512 { self.gf512 } else { 2 };
        let groups = u64::from(rows) * u64::from((a.n_head / gf).max(1));
        let nsplit = self
            .nsplit(a)
            .ok_or_else(|| RuntimeError::Rejected("rider partials cannot hold one split".into()))?;
        let mut args = RiderArgs {
            opart: self.opart.base,
            mlpart: self.mlpart.base,
            kv_len: self.tables.base,
            slot: self.tables.base + (self.batch * 4) as u64,
            rows,
            nsplit,
            ..*a
        };
        let (function, smem) = self.flash(a.hd);
        let items = groups * u64::from(nsplit);
        let grid = items.min(u64::from(self.sms) * 4) as u32;
        let mut params = [&mut args as *mut RiderArgs as *mut std::ffi::c_void];
        be.launch_kernel(function, grid, BLOCK, smem, &mut params, Some(stream))?;
        let merges = u64::from(rows) * u64::from(a.n_head);
        let grid = merges.min(u64::from(self.sms) * 4) as u32;
        be.launch_kernel(self.merge, grid, BLOCK, 0, &mut params, Some(stream))
    }
}

/// Segments `0..segments` cut after each of `afters` (ascending): the graph pieces between which
/// the riders attend.
fn split_after(afters: impl Iterator<Item = usize>, segments: usize) -> Vec<(usize, usize)> {
    let mut pieces = Vec::new();
    let mut start = 0;
    for after in afters {
        pieces.push((start, after + 1));
        start = after + 1;
    }
    if start < segments {
        pieces.push((start, segments));
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::{head_group, object_abi, split_after, split_count, stage_riders, RiderArgs};

    #[test]
    fn hd128_requires_a_new_object_and_integral_gqa_groups() {
        assert_eq!(object_abi(None), Some(1));
        assert_eq!(object_abi(Some(1)), Some(1));
        assert_eq!(object_abi(Some(2)), Some(2));
        for version in [0, 3, u32::MAX] {
            assert_eq!(object_abi(Some(version)), None);
        }
        assert_eq!(head_group(128, 16, 8, 1, true), Some(2));
        assert_eq!(head_group(128, 16, 8, 1, false), None);
        assert_eq!(head_group(128, 32, 8, 1, true), Some(2));
        for (heads, kv) in [(0, 8), (16, 0), (15, 8), (16, 16), (24, 8)] {
            assert_eq!(head_group(128, heads, kv, 1, true), None);
        }
        assert_eq!(head_group(256, 16, 8, 1, false), Some(2));
        assert_eq!(head_group(512, 32, 8, 4, false), Some(4));
        assert_eq!(head_group(512, 32, 8, 0, false), None);
        assert_eq!(head_group(64, 16, 8, 1, true), None);
    }

    #[test]
    fn rider_slot_tables_preserve_order_and_reject_aliases_and_invalid_lengths() {
        let mut host = vec![0; 128 * 2 + 4];
        let mut seen = vec![0; 2];
        assert_eq!(
            stage_riders(&mut host, &mut seen, 128, [(70, 257), (2, 1)].into_iter()).unwrap(),
            257
        );
        assert_eq!(&host[..2], &[257, 1]);
        assert_eq!(&host[128..130], &[70, 2]);
        for rows in [
            vec![(70, 1), (70, 2)],
            vec![(128, 1)],
            vec![(0, 0)],
            vec![(0, u32::MAX)],
        ] {
            assert!(stage_riders(&mut host, &mut seen, 128, rows.into_iter()).is_err());
        }
        assert!(stage_riders(&mut host, &mut seen, 1, [(0, 1), (0, 2)].into_iter()).is_err());
        assert!(stage_riders(&mut host[..1], &mut seen, 128, [(0, 1)].into_iter()).is_err());
        assert!(stage_riders(&mut host, &mut [], 128, [(0, 1)].into_iter()).is_err());
        assert_eq!(
            stage_riders(&mut host, &mut seen, 128, [(70, 2)].into_iter()).unwrap(),
            2
        );
    }

    #[test]
    fn rider_splits_fit_output_and_logsum_partials_at_every_width() {
        let output = 64 * 16 * 16 * 512 * 4;
        let logsum = 64 * 16 * 16 * 4 * 8;
        for hd in [128, 256, 512] {
            let mut a = RiderArgs {
                n_head: 16,
                hd,
                ..Default::default()
            };
            for rows in [1, 2, 16, 64] {
                for kv in [1u32, 255, 256, 257, 2048, 16384] {
                    for window in [0, 128, 2048] {
                        a.window = window;
                        let n = split_count(&a, rows, kv, 132, 2, output, logsum).unwrap();
                        let span = if window == 0 { kv } else { kv.min(window) };
                        assert!(n >= 1 && n <= 64 && n <= span.div_ceil(256));
                        assert!(u64::from(rows) * 16 * u64::from(n) * u64::from(hd) * 4 <= output);
                        assert!(u64::from(rows) * 16 * u64::from(n) * 8 <= logsum);
                    }
                }
            }
        }
        let a = RiderArgs {
            n_head: 16,
            hd: 128,
            ..Default::default()
        };
        assert_eq!(
            split_count(&a, 64, 16384, 8192, 2, output, logsum),
            Some(64)
        );
        assert_eq!(
            split_count(&a, 64, 16384, 8192, 2, output, logsum / 2),
            Some(32)
        );
        assert_eq!(split_count(&a, 1, 2048, 132, 2, 0, logsum), None);
        assert_eq!(split_count(&a, 1, 2048, 132, 2, output, 0), None);
        assert_eq!(split_count(&a, 0, 2048, 132, 2, output, logsum), None);
        assert_eq!(split_count(&a, 1, 0, 132, 2, output, logsum), None);
    }

    #[test]
    fn pieces_end_at_each_attention_segment_and_cover_the_chain() {
        assert_eq!(split_after([2, 5].into_iter(), 9), [(0, 3), (3, 6), (6, 9)]);
        assert_eq!(split_after([0, 8].into_iter(), 9), [(0, 1), (1, 9)]);
        assert_eq!(split_after(std::iter::empty(), 4), [(0, 4)]);
    }

    #[test]
    fn rider_args_match_the_device_layout() {
        assert_eq!(std::mem::size_of::<super::RiderArgs>(), 11 * 8 + 10 * 4);
        assert_eq!(std::mem::size_of::<super::GenDecodeArgs>(), 9 * 8 + 10 * 4);
    }

    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS; run through gpuq"]
    fn hd128_rider_matches_fp64_attention_and_replays_dynamic_counts() {
        use crate::device::{cuda::CudaBackend, Backend};

        const HD: usize = 128;
        const HEADS: usize = 16;
        const KV_HEADS: usize = 8;
        const STRIDE: usize = 2048;
        let be = CudaBackend::new(0).unwrap();
        assert_eq!(be.compute_capability(), (9, 0));
        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let module = be
            .module_load(&std::fs::read(assets.join("interp_sm90a.cubin")).unwrap())
            .unwrap();
        let functions = super::rider_functions(&be, &module, "sm90a", false).unwrap();
        let (flash, smem) = functions.flash128.unwrap();
        let interleaved = be
            .module_global_u32(&module, "plow_kv_layout")
            .unwrap()
            .unwrap_or(0)
            == 1;
        let stream = be.stream_create().unwrap();
        let upload = |bytes: &[u8]| {
            let memory = be.alloc(0, bytes.len() as u64).unwrap();
            be.upload(&memory, 0, bytes).unwrap();
            memory
        };
        let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
        let scalar_k = |slot: usize, h: usize, p: usize| {
            ((p * 13 + slot * 7 + h) % 31) as f64 / 32.0 - 15.0 / 32.0
        };
        let scalar_v = |slot: usize, h: usize, p: usize| {
            ((p * 11 + slot * 5 + h * 3) % 29) as f64 / 32.0 - 14.0 / 32.0
        };
        for (rows, context, splits) in [
            (1usize, 1usize, 1u32),
            (1, 2040, 8),
            (8, 257, 2),
            (32, 2040, 3),
        ] {
            let slots: Vec<i32> = (0..rows).map(|r| (rows + 2 - r) as i32).collect();
            let lengths: Vec<i32> = (0..rows)
                .map(|r| context.saturating_sub(r % 7).max(1) as i32)
                .collect();
            let mut slot_lengths = vec![0; rows + 3];
            for (&slot, &len) in slots.iter().zip(&lengths) {
                slot_lengths[slot as usize] = len as usize;
            }
            let mut q = vec![0u16; rows * HEADS * HD];
            for r in 0..rows {
                for h in 0..HEADS {
                    for d in 0..HD {
                        let v = ((d + r * 3 + h * 5) % 17) as f32 / 16.0 - 0.5
                            + ((r + h) % 5) as f32 / 8.0
                            - 0.25;
                        q[(r * HEADS + h) * HD + d] = bf16(v);
                    }
                }
            }
            let mut k = vec![0x7fc0u16; (rows + 3) * KV_HEADS * STRIDE * HD];
            let mut v = k.clone();
            for (slot, &length) in slot_lengths.iter().enumerate() {
                for h in 0..KV_HEADS {
                    for p in 0..length {
                        for d in 0..HD {
                            let i = if interleaved {
                                ((slot * STRIDE + p) * KV_HEADS + h) * HD + d
                            } else {
                                ((slot * KV_HEADS + h) * STRIDE + p) * HD + d
                            };
                            k[i] = bf16(scalar_k(slot, h, p) as f32);
                            v[i] = bf16((scalar_v(slot, h, p) + (d as f64 - 64.0) / 256.0) as f32);
                        }
                    }
                }
            }
            let scale = 1.0 / (HD as f32).sqrt();
            let mut reference = vec![0f64; q.len()];
            // K is constant across dimensions; V is a token scalar plus an exact BF16 dimension offset.
            for r in 0..rows {
                for h in 0..HEADS {
                    let sum_q: f64 = q[(r * HEADS + h) * HD..(r * HEADS + h + 1) * HD]
                        .iter()
                        .map(|&x| f64::from(f32::from_bits(u32::from(x) << 16)))
                        .sum();
                    let slot = slots[r] as usize;
                    let scores: Vec<_> = (0..lengths[r] as usize)
                        .map(|p| sum_q * scalar_k(slot, h / 2, p) * f64::from(scale))
                        .collect();
                    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let (mut sum, mut weighted) = (0.0, 0.0);
                    for (p, score) in scores.iter().enumerate() {
                        let weight = (score - maximum).exp();
                        sum += weight;
                        weighted += weight * scalar_v(slot, h / 2, p);
                    }
                    for d in 0..HD {
                        reference[(r * HEADS + h) * HD + d] =
                            weighted / sum + (d as f64 - 64.0) / 256.0;
                    }
                }
            }
            let dq = upload(bytemuck::cast_slice(&q));
            let dk = upload(bytemuck::cast_slice(&k));
            let dv = upload(bytemuck::cast_slice(&v));
            let dl = upload(bytemuck::cast_slice(&lengths));
            let ds = upload(bytemuck::cast_slice(&slots));
            let dynamic = upload(bytemuck::cast_slice(&[rows as u32, 16, 32, splits]));
            let output_poison = vec![0x7fc0u16; (rows + 2) * HEADS * HD];
            let output = upload(bytemuck::cast_slice(&output_poison));
            let partial = be
                .alloc(0, (rows * HEADS * splits as usize * HD * 4) as u64)
                .unwrap();
            let stats = be
                .alloc(0, (rows * HEADS * splits as usize * 2 * 4) as u64)
                .unwrap();
            let mut args = RiderArgs {
                opart: partial.base,
                mlpart: stats.base,
                q: dq.base,
                k: dk.base,
                v: dv.base,
                kv_len: dl.base,
                slot: ds.base,
                out: output.base,
                dynamic: dynamic.base,
                rows: 1,
                n_head: HEADS as u32,
                n_kv_head: KV_HEADS as u32,
                kv_stride: STRIDE as u32,
                kv_mask: STRIDE as u32 - 1,
                nsplit: 1,
                hd: HD as u32,
                scale,
                ..Default::default()
            };
            let enqueue = |args: &mut RiderArgs| {
                let mut params = [args as *mut RiderArgs as *mut std::ffi::c_void];
                let grid = (rows as u32 * (HEADS as u32 / 2) * splits).min(be.sm_count() * 4);
                be.launch_kernel(flash, grid, super::BLOCK, smem, &mut params, Some(&stream))?;
                be.launch_kernel(
                    functions.merge,
                    (rows as u32 * HEADS as u32).min(be.sm_count() * 4),
                    super::BLOCK,
                    0,
                    &mut params,
                    Some(&stream),
                )
            };
            enqueue(&mut args).unwrap();
            be.stream_synchronize(&stream).unwrap();
            let graph = be.graph_capture(&stream, || enqueue(&mut args)).unwrap();
            for mode in 0..3 {
                let active = if mode == 2 { (rows / 2).max(1) } else { rows };
                if mode > 0 {
                    be.upload(&output, 0, bytemuck::cast_slice(&output_poison))
                        .unwrap();
                    let s = if mode == 2 {
                        splits.saturating_sub(1).max(1)
                    } else {
                        splits
                    };
                    be.upload(
                        &dynamic,
                        0,
                        bytemuck::cast_slice(&[active as u32, 16, 32, s]),
                    )
                    .unwrap();
                    be.graph_launch(&graph, &stream).unwrap();
                    be.stream_synchronize(&stream).unwrap();
                }
                let mut actual = output_poison.clone();
                be.download(&output, 0, bytemuck::cast_slice_mut(&mut actual))
                    .unwrap();
                let mut max_error = 0f64;
                for (i, &bits) in actual[..active * HEADS * HD].iter().enumerate() {
                    let value = f32::from_bits(u32::from(bits) << 16);
                    assert!(
                        value.is_finite(),
                        "rows={rows} context={context} mode={mode} index={i}"
                    );
                    let error = (f64::from(value) - reference[i]).abs();
                    max_error = max_error.max(error);
                    let f = (reference[i] as f32).to_bits();
                    let expected = (f.wrapping_add(0x7fff + ((f >> 16) & 1)) >> 16) as u16;
                    let ordered = |b: u16| if b & 0x8000 == 0 { b | 0x8000 } else { !b };
                    assert!(error <= 1e-5 || ordered(bits).abs_diff(ordered(expected)) <= 1,
                        "rows={rows} context={context} mode={mode} index={i} actual={value} reference={} error={error}", reference[i]);
                }
                assert!(
                    actual[active * HEADS * HD..].iter().all(|&x| x == 0x7fc0),
                    "rider wrote outside active rows"
                );
                eprintln!("hd128 attention: rows={rows} active={active} context={context} splits={splits} mode={mode} max_abs_error={max_error}");
            }
            be.graph_destroy(graph);
        }
        be.module_unload(&module).unwrap();
    }
}
