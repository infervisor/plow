use super::*;

/// One uploaded prefill bucket (`t == chunk size`), run under the `_pf`
/// object. Its instruction stream is host-patched per chunk (KV write row,
/// flash `seq_kv`/`q_pos0`, lm_head `a_row0`) then the covering range is
/// re-uploaded — the port of the harness's chunked-prefill inner loop.
/// Segmented-prefill object pair (T9c, first wired on Hopper): flash-class (wave-class-4)
/// segments launch on the fat `_pfseg` object (every arm, occ-1); GEMM-class segments on
/// the lean `_pfgemm` object (flash arms compiled out, 128 regs, occ-2). Segments of one
/// chunk launch SEQUENTIALLY on the engine stream — dependencies only point backward, so
/// stream order replaces cross-segment gating; counters are re-armed once per chunk.
pub(super) struct SegGemm {
    pub(super) abi: u32,
    pub(super) function: KernelFn,
    pub(super) smem: u32,
    pub(super) grid: u32,
    pub(super) block: u32,
    pub(super) _module: Module,
}

pub(super) fn validate_segment_windows(g: &crate::asset::devblob::DevProg) -> Result<()> {
    if g.l2_domains != 0
        || g.gq_seg_ofs.len() < 2
        || g.gq_seg_ofs.first() != Some(&0)
        || g.gq_seg_ofs.last().copied() != Some(g.gq_stream.len() as u32)
    {
        return Err(RuntimeError::Rejected(
            "invalid packet segment windows".into(),
        ));
    }
    for (seg, w) in g.gq_seg_ofs.windows(2).enumerate() {
        let entries = g
            .gq_stream
            .get(w[0] as usize..w[1] as usize)
            .ok_or_else(|| RuntimeError::Rejected("invalid packet queue bounds".into()))?;
        if entries.is_empty()
            || entries
                .iter()
                .any(|e| e.seg as usize != seg || e.inst as usize >= g.insts.len())
        {
            return Err(RuntimeError::Rejected(
                "invalid packet queue membership".into(),
            ));
        }
    }
    let key = |e: &packet::dev::StreamEnt| {
        (
            e.inst, e.slice, e.wait_ofs, e.succ_ofs, e.wait_len, e.succ_len, e.flags, e.seg,
        )
    };
    let mut a: Vec<_> = g.stream.iter().map(key).collect();
    let mut b: Vec<_> = g.gq_stream.iter().map(key).collect();
    a.sort_unstable();
    b.sort_unstable();
    if a != b {
        return Err(RuntimeError::Rejected(
            "packet queues do not cover the same work".into(),
        ));
    }
    for (ix, d) in g.insts.iter().enumerate() {
        let mut slices: Vec<_> = g
            .gq_stream
            .iter()
            .filter(|e| e.inst as usize == ix)
            .map(|e| e.slice)
            .collect();
        slices.sort_unstable();
        if slices != (0..u32::from(d.blocks)).collect::<Vec<_>>() {
            return Err(RuntimeError::Rejected(
                "packet queue has missing or duplicate instruction slices".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn segment_role_metadata(blob: &DevBlob, raw: &[u8]) -> Result<Option<SegmentRoles>> {
    let Some(bytes) = blob.reserved_metadata(raw, plow_asset::segment_roles::SECTION)? else {
        return Ok(None);
    };
    SegmentRoles::parse(bytes, blob).map(Some)
}

/// The narrowest decode rung whose program declares `MOE_DECODE_CUBLASLT` segments: where an
/// unset `PLOW_MOE_DEC_LT` starts routing.
pub(super) fn moe_lt_decode_packet_min(
    blob: &DevBlob,
    roles: Option<&SegmentRoles>,
) -> Option<u32> {
    roles?
        .programs
        .iter()
        .filter(|program| {
            blob.progs
                .get(program.index)
                .is_some_and(|g| g.role.is_decode_rung())
                && program
                    .roles
                    .contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT)
        })
        .filter_map(|program| blob.progs.get(program.index))
        .map(|g| packet::devbuild::program_rows(g.t))
        .min()
}

pub(super) fn prefill_needs_segment_pair(blob: &DevBlob, roles: Option<&SegmentRoles>) -> bool {
    blob.prefill_progs().iter().enumerate().any(|(index, g)| {
        g.check_coarse_single_segment().is_err()
            && roles.and_then(|roles| roles.program(index)).is_none()
    })
}

pub(super) fn prefill_can_use_segment_pair(blob: &DevBlob, roles: Option<&SegmentRoles>) -> bool {
    blob.prefill_progs().iter().enumerate().any(|(index, g)| {
        g.check_coarse_single_segment().is_err()
            && roles
                .and_then(|roles| roles.program(index))
                .is_none_or(|program| {
                    program
                        .roles
                        .contains(&plow_asset::segment_roles::INTERPRETER)
                })
    })
}

/// The widest gathered-row capacity `load_prefill` routes through the MoE cuBLASLt glue (its
/// bucket and role selection), so the decode route can size the scratch both share. 0 when no
/// bucket routes or a program does not parse — `load_prefill` reports the latter itself.
pub(super) fn prefill_moe_lt_capacity(blob: &DevBlob, roles: Option<&SegmentRoles>) -> u32 {
    let Some(min_rows) = RuntimeConfig::get().nv.moe_pf_lt_min_rows() else {
        return 0;
    };
    blob.prefill_progs()
        .iter()
        .enumerate()
        .filter(|(_, g)| g.t >= min_rows)
        .filter_map(|(index, g)| {
            let program = roles?.program(index)?;
            let selected =
                packet_role_segments_with(g, &program.roles, &blob.tensors, &roles?.objects)
                    .ok()?;
            if !selected.contains(&plow_asset::segment_roles::MOE_PREFILL_CUBLASLT) {
                return None;
            }
            moe_lt::segments(g, &blob.tensors, &selected).ok()
        })
        .map(|segments| moe_lt::max_capacity(&segments))
        .max()
        .unwrap_or(0)
}

/// Bytes the KV admission budget charges one row, the block a request's rows round up to
/// (`None`: linear), and the fixed bytes each request commits (prefix-mode live rings). `None`
/// for flat KV, which backs every slot at load and has no budget.
pub(super) fn kv_row_charge(
    vmm: Option<&VmmServe>,
    blob: &DevBlob,
    max_ctx: usize,
    batch: usize,
) -> Option<(u64, Option<u64>, u64)> {
    let vmm = vmm?;
    // The budget is what is free AFTER the sliding rings were cudaMalloc'd, so a row may only be
    // charged for what will still be MAPPED for it: the full-attention head windows, a block at a
    // time. Charging every row the ring bytes as well (total KV / rows) cost Gemma-4-26B 122880
    // B/token against a real 20480, admitted ~10 of 16 requests at 4096 tokens, and the other 6
    // waited out a whole generation: TTFT 3-4.5 s at C16. With live rings every cache maps
    // lazily and the average stays the honest bound.
    let Some(kv) = &vmm.kv else {
        // Slot-granular caches: any request commits one whole slot, charged as one block.
        let rows = (max_ctx as u64).max(1);
        let slot = vmm.rings.as_ref()?.slot_charge();
        return Some((slot.div_ceil(rows).max(1), Some(rows), 0));
    };
    let geo = kv.geometry();
    let per_token = geo.full_layers.len() as u64 * 2 * geo.kvh_full as u64 * geo.row_bytes();
    let block_rows = kv.block_rows() as u64;
    let request_bytes = match &vmm.rings {
        // Prefix admission maps `max(block, widest prefill bucket)` rows past the request
        // (`admit_packed_slot`); with the ring committed per request, charge both, so a budget
        // capped by `PLOW_KV_MEM_UTIL` bounds what admission actually maps.
        Some(rings) if kv.prefix_reuse() => {
            let pf_rows = blob
                .progs
                .iter()
                .filter(|g| g.role.is_prefill_side())
                .map(|g| g.t as u64)
                .max()
                .unwrap_or(0);
            let margin_blocks = pf_rows.max(block_rows).div_ceil(block_rows.max(1));
            Some(rings.slot_charge() + margin_blocks * block_rows * per_token)
        }
        Some(_) => None,
        None => Some(0),
    };
    if let Some(request_bytes) = request_bytes {
        if per_token > 0 && block_rows > 0 {
            return Some((per_token, Some(block_rows), request_bytes));
        }
    }
    let kv_bytes: u64 = blob
        .tensors
        .iter()
        .filter(|t| t.name.starts_with("kv."))
        .map(|t| t.bytes)
        .sum();
    let rows = (max_ctx as u64).checked_mul(batch as u64)?;
    Some((kv_bytes.checked_div(rows).filter(|&b| b > 0)?, None, 0))
}

/// `PLOW_PF_ATTN_GEMM` unset: the route's scratch comes out of the KV admission budget (sampled
/// after load; 1 GiB on Gemma-4-26B, where 133 MiB already cost one 15000-token request at C16),
/// so it loads only while that budget still admits every live request (`PLOW_DECODE_MAX_RUNG`,
/// else the batch) at the context the scratch is sized for (`attention_gemm::scratch_ctx`): no
/// budget seats every slot at a 262144 context, and longer requests are admission's to queue.
pub(super) fn attention_route_fits_kv(
    be: &CudaBackend,
    vmm: Option<&VmmServe>,
    blob: &DevBlob,
    max_ctx: usize,
    batch: usize,
    scratch: u64,
) -> bool {
    let Some((per_token, block_rows, request_bytes)) = kv_row_charge(vmm, blob, max_ctx, batch)
    else {
        return true;
    };
    let Ok((free, total)) = be.mem_info() else {
        return false;
    };
    let config = RuntimeConfig::get();
    let live = config
        .decode_max_rung
        .map_or(batch, |rung| batch.min(rung as usize)) as u64;
    let request =
        (attention_gemm::scratch_ctx(max_ctx) as u64).next_multiple_of(block_rows.unwrap_or(1));
    let need = live * (request * per_token + request_bytes);
    let budget = config.kv_admit_budget(free.saturating_sub(scratch), total);
    let fits = budget >= need;
    tracing::info!(
        fits,
        scratch_mib = scratch >> 20,
        free_mib = free >> 20,
        budget_rows = budget / per_token,
        need_rows = live * request,
        live,
        "PLOW_PF_ATTN_GEMM: KV admission after the route's scratch{}",
        if fits {
            ""
        } else {
            " is short; FlashPrefill stays native"
        }
    );
    fits
}

pub(super) trait SegmentRoleValidation: Sized {
    fn parse(bytes: &[u8], blob: &DevBlob) -> Result<Self>;
    fn validate(
        &self,
        programs: &[crate::asset::devblob::DevProg],
        prefill: &[usize],
        tensors: &[crate::asset::devblob::DevTensor],
    ) -> Result<()>;
    fn program(&self, index: usize) -> Option<&ProgramRoles>;
}
impl SegmentRoleValidation for SegmentRoles {
    fn parse(bytes: &[u8], blob: &DevBlob) -> Result<Self> {
        let value = Self::from_bytes(bytes)
            .map_err(|e| RuntimeError::Rejected(format!("segment_roles.json: {e}")))?;
        let indices: Vec<_> = blob
            .progs
            .iter()
            .enumerate()
            .filter(|(_, g)| g.role.is_prefill_side())
            .map(|(i, _)| i)
            .collect();
        value.validate(&blob.progs, &indices, &blob.tensors)?;
        for program in &value.programs {
            let fp8_pcs: Vec<_> = program
                .roles
                .iter()
                .enumerate()
                .filter(|(_, role)| **role == plow_asset::segment_roles::FP8_M1)
                .map(|(seg, _)| {
                    let g = &blob.progs[program.index];
                    g.gq_stream[g.gq_seg_ofs[seg] as usize].inst as usize
                })
                .collect();
            if !fp8_pcs.is_empty() {
                blob.with_packet_view(|p| {
                    plow_asset::fp8_m1_role::validate_all(p, program.index, &fp8_pcs)
                })
                .map_err(RuntimeError::Rejected)?;
            }
            for (seg, &role) in program.roles.iter().enumerate() {
                if matches!(
                    role,
                    plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                        | plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4
                        | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
                ) || (plow_asset::segment_roles::is_generated(role)
                    && !gen_decode::is_generated_decode(role, &value.objects))
                {
                    let g = &blob.progs[program.index];
                    let pc = g.gq_stream[g.gq_seg_ofs[seg] as usize].inst as usize;
                    if u32::from(g.insts[pc].blocks) != blob.n_cu {
                        return Err(RuntimeError::Rejected(
                            "dedicated prefill role requires one slice per packet block".into(),
                        ));
                    }
                }
            }
        }
        Ok(value)
    }
    fn validate(
        &self,
        programs: &[crate::asset::devblob::DevProg],
        prefill: &[usize],
        tensors: &[crate::asset::devblob::DevTensor],
    ) -> Result<()> {
        self.validate_schema().map_err(RuntimeError::Rejected)?;
        let mut seen = std::collections::BTreeSet::new();
        let mut used = std::collections::BTreeSet::new();
        for p in &self.programs {
            let g = programs.get(p.index).ok_or_else(|| {
                RuntimeError::Rejected("packet role program index out of bounds".into())
            })?;
            let decode = !prefill.contains(&p.index);
            let object_decode = p.roles.iter().any(|&role| {
                matches!(
                    role,
                    plow_asset::segment_roles::GEMV_CTA512
                        | plow_asset::segment_roles::FP8_M1
                        | plow_asset::segment_roles::MXFP4_MOE
                )
            });
            let projection_roles = p
                .roles
                .iter()
                .copied()
                .any(plow_asset::segment_roles::is_projection);
            let moe_decode = decode
                && p.roles
                    .contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT);
            let generated_decode = decode
                && p.roles
                    .iter()
                    .any(|&role| gen_decode::is_generated_decode(role, &self.objects));
            let library_decode = decode && (projection_roles || moe_decode || generated_decode);
            let library_prefill = !decode && p.roles.contains(&plow_asset::segment_roles::CUBLASLT);
            if !seen.insert(p.index)
                || (p.roles.contains(&plow_asset::segment_roles::FP8_M1)
                    && p.roles.contains(&plow_asset::segment_roles::GEMV_CTA512))
                || (object_decode && library_decode)
                || (decode
                    && ((!library_decode
                        && (p.index + 1 != programs.len() || programs.len() != prefill.len() + 1))
                        || (!object_decode && !library_decode)
                        || (object_decode && g.t != 1)
                        || p.roles.iter().any(|&role| {
                            !matches!(
                                role,
                                plow_asset::segment_roles::INTERPRETER
                                    | plow_asset::segment_roles::GEMV_CTA512
                                    | plow_asset::segment_roles::FP8_M1
                                    | plow_asset::segment_roles::MXFP4_MOE
                                    | plow_asset::segment_roles::CUBLASLT
                                    | plow_asset::segment_roles::NATIVE_DECODE_TC
                                    | plow_asset::segment_roles::MOE_DECODE_CUBLASLT
                            ) && !gen_decode::is_generated_decode(role, &self.objects)
                        })))
                || (!decode
                    && (p.roles.iter().any(|&role| {
                        matches!(
                            role,
                            plow_asset::segment_roles::GEMV_CTA512
                                | plow_asset::segment_roles::FP8_M1
                                | plow_asset::segment_roles::NATIVE_DECODE_TC
                                | plow_asset::segment_roles::MOE_DECODE_CUBLASLT
                        )
                    }) || (projection_roles && !library_prefill)))
            {
                return Err(RuntimeError::Rejected(
                    "invalid packet role program or decode rung".into(),
                ));
            }
            // The MoE library segments are contiguous queue windows gated by counters, so the
            // queue need not be instruction-major (the native decode objects need it).
            if decode
                && (g
                    .stream
                    .iter()
                    .any(|e| e.flags & (packet::dev::SE_FINE | packet::dev::SE_XCTR) != 0)
                    || (!moe_decode && !g.gq_stream.windows(2).all(|w| w[0].inst <= w[1].inst)))
            {
                return Err(RuntimeError::Rejected(
                    "decode segment roles require coarse local counters".into(),
                ));
            }
            packet_role_segments_with(g, &p.roles, tensors, &self.objects)?;
            if decode && projection_roles {
                cublaslt::decode_segments(g, tensors, &p.roles)?;
            }
            if moe_decode {
                moe_lt::decode_segments(g, tensors, &p.roles)?;
            }
            if generated_decode {
                gen_decode::decode_segments(g, &p.roles, &self.objects)?;
            }
            used.extend(
                p.roles
                    .iter()
                    .copied()
                    .filter(|&role| plow_asset::segment_roles::requires_object(role)),
            );
            // The native block-FP8 object serves cuBLASLt projection segments: it rides that role.
            let native = plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK;
            if p.roles.contains(&plow_asset::segment_roles::CUBLASLT)
                && self.objects.contains_key(&native)
            {
                used.insert(native);
            }
            if !p.library.is_empty() {
                if decode {
                    return Err(RuntimeError::Rejected(
                        "library attention declared on a decode rung".into(),
                    ));
                }
                used.insert(plow_asset::segment_roles::LIBRARY_PREFILL_ATTENTION);
            }
        }
        // A generated decode object is launched by the runtime alone (riders), so it may be
        // declared without a program use; every other object needs one.
        let required = self.objects.iter().filter(|(_, object)| {
            !plow_asset::segment_roles::GeneratedAbi::parse(&object.abi)
                .is_some_and(|abi| abi.decode())
        });
        if !used.iter().all(|role| self.objects.contains_key(role))
            || !required.into_iter().all(|(id, _)| used.contains(id))
        {
            return Err(RuntimeError::Rejected(
                "packet role object declaration does not match use".into(),
            ));
        }
        Ok(())
    }
    fn program(&self, index: usize) -> Option<&ProgramRoles> {
        self.programs.iter().find(|p| p.index == index)
    }
}

pub(super) struct PacketRole {
    pub(super) function: KernelFn,
    /// Generated flash-prefill direct entry, the head width its packet ops must carry, and
    /// whether it reads an FP8 KV cache (`FlashPrefillFp8` operands).
    /// (entry, head dim, FP8 KV, KV layout).
    pub(super) direct_gen: Option<(KernelFn, u32, bool, u32)>,
    /// FP8-KV sliding prefill scratch direct entry and its post-attention tail-commit kernel
    /// (`plow_kv_scratch_abi = 1`: `plow_gen_flash_prefill_scratch_direct`,
    /// `plow_gen_kv_commit_tail_fp8kv`).
    pub(super) direct_gen_scratch: Option<(KernelFn, KernelFn)>,
    /// The generated object masks media spans (`plow_attention_media_span`; `FlashPrefillFp8` i7
    /// high half, passed in the direct ABI's 8th pointer).
    pub(super) media_span: bool,
    pub(super) direct_hd512: Option<KernelFn>,
    pub(super) direct_hd256_gqa2: Option<KernelFn>,
    pub(super) direct_w8a8_glu: Option<KernelFn>,
    pub(super) grid: u32,
    pub(super) smem: u32,
    pub(super) block: u32,
    pub(super) _module: Arc<DecodeModule>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Hd512Px4DirectArgs {
    pub(super) requests: u64,
    pub(super) opart: u64,
    pub(super) mlpart: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) output: u64,
    pub(super) mapkv: u64,
    pub(super) entries: u64,
    pub(super) succs: u64,
    pub(super) counters: u64,
    pub(super) seq_q: u32,
    pub(super) kv_stride: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<Hd512Px4DirectArgs>() == 96);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Hd256Gqa2DirectArgs {
    pub(super) requests: u64,
    pub(super) opart: u64,
    pub(super) mlpart: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) output: u64,
    pub(super) mapkv: u64,
    pub(super) entries: u64,
    pub(super) succs: u64,
    pub(super) counters: u64,
    pub(super) seq_q: u32,
    pub(super) seq_kv: u32,
    pub(super) q_pos0: u32,
    pub(super) kv_stride: u32,
    pub(super) kv_mask: u32,
    pub(super) scale: f32,
}

pub(super) const _: () = assert!(std::mem::size_of::<Hd256Gqa2DirectArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Gemma4GluW8A8DirectArgs {
    pub(super) output: u64,
    pub(super) map_a: u64,
    pub(super) map_gate: u64,
    pub(super) map_up: u64,
    pub(super) input_scale: u64,
    pub(super) gate_scale: u64,
    pub(super) up_scale: u64,
    pub(super) entries: u64,
    pub(super) succs: u64,
    pub(super) counters: u64,
    pub(super) rows: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<Gemma4GluW8A8DirectArgs>() == 88);

/// `PlowGenFlashPrefill` (runtime/nvidia/gen_flash_prefill.cu). FP8-KV objects
/// (`gen_flash_prefill_fp8kv_v1`) take the k / v scale vectors in `opart` / `mlpart`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GenFlashPrefillArgs {
    pub(super) requests: u64,
    pub(super) opart: u64,
    pub(super) mlpart: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) output: u64,
    pub(super) mapkv: u64,
    pub(super) entries: u64,
    pub(super) succs: u64,
    pub(super) counters: u64,
    pub(super) seq_q: u32,
    pub(super) seq_kv: u32,
    pub(super) q_pos0: u32,
    pub(super) kv_stride: u32,
    pub(super) kv_mask: u32,
    pub(super) scale: f32,
    pub(super) n_head: u32,
    pub(super) n_kv_head: u32,
    pub(super) window: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<GenFlashPrefillArgs>() == 128);

/// `PlowGenFlashPrefillScratch` (runtime/nvidia/gen_attn_pf_hd256_sliding_fp8kv.cu):
/// `base.reserved` carries `scratch_stride`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GenFlashPrefillScratchArgs {
    pub(super) base: GenFlashPrefillArgs,
    pub(super) k_scratch: u64,
    pub(super) v_scratch: u64,
    pub(super) ks_scratch: u64,
    pub(super) vs_scratch: u64,
}

const _: () = assert!(std::mem::size_of::<GenFlashPrefillScratchArgs>() == 160);

/// `PlowKvCommitTail` (runtime/nvidia/gen_attn_pf_hd256_sliding_fp8kv.cu): copies each request's
/// tail `[max(q_pos0, kvlen - kv_stride), kvlen)` from transient scratch into the persistent ring.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct KvCommitTailArgs {
    pub(super) requests: u64,
    pub(super) k_scratch: u64,
    pub(super) v_scratch: u64,
    pub(super) ks_scratch: u64,
    pub(super) vs_scratch: u64,
    pub(super) k_ring: u64,
    pub(super) v_ring: u64,
    pub(super) ks_ring: u64,
    pub(super) vs_ring: u64,
    pub(super) n_kv_head: u32,
    pub(super) scratch_stride: u32,
    pub(super) kv_stride: u32,
    pub(super) kv_mask: u32,
}

const _: () = assert!(std::mem::size_of::<KvCommitTailArgs>() == 88);

pub(super) enum DirectSegmentArgs {
    Generated(GenFlashPrefillArgs),
    GeneratedScratch(GenFlashPrefillScratchArgs, KernelFn, KvCommitTailArgs),
    Hd512(Hd512Px4DirectArgs),
    Hd256Gqa2(Hd256Gqa2DirectArgs),
    Gemma4GluW8A8(Gemma4GluW8A8DirectArgs),
}

impl DirectSegmentArgs {
    pub(super) fn kernel_param(&mut self) -> *mut std::ffi::c_void {
        match self {
            Self::Generated(args) => args as *mut GenFlashPrefillArgs as *mut std::ffi::c_void,
            Self::GeneratedScratch(args, ..) => {
                args as *mut GenFlashPrefillScratchArgs as *mut std::ffi::c_void
            }
            Self::Hd512(args) => args as *mut Hd512Px4DirectArgs as *mut std::ffi::c_void,
            Self::Hd256Gqa2(args) => args as *mut Hd256Gqa2DirectArgs as *mut std::ffi::c_void,
            Self::Gemma4GluW8A8(args) => {
                args as *mut Gemma4GluW8A8DirectArgs as *mut std::ffi::c_void
            }
        }
    }

    pub(super) fn kv_commit_tail(&self) -> Option<(KernelFn, KvCommitTailArgs)> {
        match self {
            Self::GeneratedScratch(_, commit_fn, commit_args) => Some((*commit_fn, *commit_args)),
            _ => None,
        }
    }
}

pub(super) fn check_fp8_gemm_role(capability: Option<u32>, block: Option<u32>) -> Result<()> {
    if capability != Some(1) || block != Some(BLOCK) {
        return Err(RuntimeError::Rejected("incompatible FP8 GEMM role".into()));
    }
    Ok(())
}

pub(super) fn check_attention_role(
    arch: &str,
    capability: Option<u32>,
    block: Option<u32>,
) -> Result<()> {
    if arch != "sm90a" || capability != Some(1) || block != Some(BLOCK) {
        return Err(RuntimeError::Rejected(
            "incompatible HD256 attention role".into(),
        ));
    }
    Ok(())
}

pub(super) fn check_attention_hd512_role(
    arch: &str,
    object: &plow_asset::segment_roles::SegmentObject,
    capability: Option<u32>,
    block: Option<u32>,
    geometry: [Option<u32>; 4],
) -> Result<()> {
    let expected = object.attention.as_ref();
    let expected_abi =
        if object.abi == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64_ABI {
            5
        } else {
            1
        };
    if arch != "sm90a"
        || capability != Some(expected_abi)
        || expected.is_none_or(|a| block != Some(a.warps * 32))
        || expected.is_none_or(|a| {
            a.profile != arch
                || a.dtype != "bf16"
                || geometry
                    != [
                        Some(a.head_dim),
                        Some(a.query_tile),
                        Some(a.kv_tile),
                        Some(a.warps),
                    ]
        })
    {
        return Err(RuntimeError::Rejected(
            "incompatible HD512 attention role".into(),
        ));
    }
    Ok(())
}

pub(super) fn check_attention_hd256_role(
    arch: &str,
    object: &plow_asset::segment_roles::SegmentObject,
    capability: Option<u32>,
    expected_abi: u32,
    block: Option<u32>,
    geometry: [Option<u32>; 4],
) -> Result<()> {
    let expected = object.attention.as_ref();
    if arch != "sm90a"
        || capability != Some(expected_abi)
        || block != Some(BLOCK)
        || expected.is_none_or(|a| {
            a.profile != arch
                || a.dtype != "bf16"
                || geometry
                    != [
                        Some(a.head_dim),
                        Some(a.query_tile),
                        Some(a.kv_tile),
                        Some(a.warps),
                    ]
        })
    {
        return Err(RuntimeError::Rejected(
            "incompatible HD256 attention role".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_w8a16_prefill_m1_role_inst(
    d: &DevInst64,
    rows: u32,
    slices: usize,
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<()> {
    let reject = || RuntimeError::Rejected("invalid native SM90 W8A16 prefill GEMM role".into());
    if d.op != DevOp::GemmFp8 as u16
        || !d.is_mapless_w8a16_gemm()
        || d.i[0] != rows
        || rows != 1
        || d.i[2] % 16 != 0
        || d.i[3] != 0
        || d.i[4] != 0
        || d.i[5] != 0
        || d.fj != [0; 3]
        || d.blocks == 0
        || usize::from(d.blocks) != slices
        || [d.t[0], d.t[1], d.t[2], d.t[4]]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != 4
        || d.t[5..].iter().any(|&t| t != TENSOR_NONE16)
    {
        return Err(reject());
    }
    let extents = [
        (d.t[0], u64::from(rows) * u64::from(d.i[1]) * 2),
        (d.t[1], u64::from(rows) * u64::from(d.i[2]) * 2),
        (d.t[2], u64::from(d.i[1]) * u64::from(d.i[2])),
        (d.t[4], u64::from(d.i[1]) * 4),
    ];
    if extents.into_iter().any(|(handle, bytes)| {
        tensors
            .get(handle as usize)
            .is_none_or(|tensor| tensor.bytes < bytes)
    }) {
        return Err(reject());
    }
    Ok(())
}

pub(super) fn validate_gemv_decode_role_inst(
    d: &DevInst64,
    rows: u32,
    slices: usize,
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<()> {
    let reject = || RuntimeError::Rejected("invalid BF16 M1 GEMV512 role geometry".into());
    let k = u64::from(d.i[2]);
    if rows != 1
        || d.i[0] != 1
        || k == 0
        || k > 32768
        || k % 8 != 0
        || usize::from(d.blocks) != slices
        || d.i[1] == 0
    {
        return Err(reject());
    }
    let extent = |slot: usize, elements: u64| -> Result<()> {
        if elements == 0 {
            return Ok(());
        }
        let bytes = elements.checked_mul(2).ok_or_else(reject)?;
        if tensors
            .get(d.t[slot] as usize)
            .is_none_or(|t| t.bytes < bytes)
        {
            return Err(reject());
        }
        Ok(())
    };
    let n = u64::from(d.i[1]);
    extent(0, n)?;
    extent(2, n * k)?;
    match DevOp::from_u16(d.op) {
        Some(DevOp::Gemv) if d.i[3] == 0 => {
            extent(1, (u64::from(d.i[4]) + 1) * k)?;
        }
        Some(DevOp::GemvQkv) => {
            extent(1, k)?;
            extent(3, u64::from(d.i[3]))?;
            extent(4, u64::from(d.i[3]) * k)?;
            extent(5, u64::from(d.i[4]))?;
            extent(6, u64::from(d.i[4]) * k)?;
            n.checked_add(u64::from(d.i[3]))
                .and_then(|n| n.checked_add(u64::from(d.i[4])))
                .filter(|&n| n <= u64::from(u32::MAX))
                .ok_or_else(reject)?;
        }
        Some(DevOp::GemvGlu) if d.i[5] <= 2 => {
            extent(1, k)?;
            extent(5, n * k)?;
        }
        _ => return Err(reject()),
    }
    Ok(())
}

pub(super) fn validate_head_preparation(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        let relative = d.i[5] == packet::dev::ROPE_PAIR_RELATIVE_LOGITS;
        if d.op != DevOp::HeadNormRope as u16
            || (!relative && d.i[5] != packet::dev::ROPE_PAIR_L2_CLIP)
        {
            continue;
        }
        let extent = |slot: usize, bytes: u64| {
            blob.tensors
                .get(d.t[slot] as usize)
                .is_some_and(|t| t.bytes >= bytes)
        };
        let heads = u64::from(d.i[1]);
        let rows = u64::from(d.i[0]) * heads;
        let positive = |bits| {
            let value = f32::from_bits(bits);
            value.is_finite() && value > 0.0
        };
        let hd = if relative { 16 } else { 128 };
        let extent_out = if relative {
            packet::dev::FLASH_RELATIVE_EXTENT
        } else {
            hd
        };
        let tau = if relative { 4 } else { 3 };
        if d.i[2] != hd
            || (relative && d.i[3] != extent_out)
            || rows == 0
            || rows > u64::MAX / (u64::from(extent_out) * 2)
            || !positive(d.fj[0])
            || !positive(d.i[4])
            || d.fj[1] != 0
            || d.fj[2] != 0
            || (1..=5).any(|slot| d.t[slot] == d.t[0])
            || !extent(0, rows * u64::from(extent_out) * 2)
            || !extent(1, rows * u64::from(hd) * 2)
            || ((relative || d.t[2] != TENSOR_NONE16) && !extent(2, heads * u64::from(hd) * 2))
            || (relative && !extent(3, u64::from(hd) * u64::from(extent_out) * 2))
            || (d.t[tau] != TENSOR_NONE16 && (!extent(tau, 8) || !extent(5, u64::from(d.i[0]) * 4)))
        {
            return Err(RuntimeError::Rejected(
                "invalid head preparation operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_residual_copies(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if d.op != DevOp::Residual as u16 || d.i[7] != 1 {
            continue;
        }
        let elements = u64::from(d.i[0]);
        let fits = |slot: usize, block: u32| {
            elements
                .checked_mul(u64::from(block) + 1)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|n| {
                    blob.tensors
                        .get(d.t[slot] as usize)
                        .is_some_and(|t| t.bytes >= n)
                })
        };
        if elements == 0
            || d.t[0] == d.t[1]
            || d.t[2..].iter().any(|&h| h != TENSOR_NONE16)
            || !fits(0, d.i[1])
            || !fits(1, d.i[2])
        {
            return Err(RuntimeError::Rejected(
                "invalid BF16 residual block copy".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_residual_message_controllers(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if d.op != DevOp::AttnRes as u16 || !matches!(d.i[7], 2 | 3) {
            continue;
        }
        let pair = d.i[7] == 2;
        let inputs = if pair { 3 } else { 6 };
        let rows = u64::from(d.i[0]);
        let width = u64::from(d.i[1]);
        let epsilon = f32::from_bits(d.fj[0]);
        let fits = |slot: usize, count: u64, element_size: u64| {
            count
                .checked_mul(width)
                .and_then(|n| n.checked_mul(element_size))
                .is_some_and(|n| {
                    blob.tensors
                        .get(d.t[slot] as usize)
                        .is_some_and(|t| t.bytes >= n)
                })
        };
        if rows == 0
            || width == 0
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || d.t[1..inputs].contains(&d.t[0])
            || d.t[inputs..].iter().any(|&h| h != TENSOR_NONE16)
            || !fits(0, rows, if pair { 4 } else { 2 })
            || !(1..if pair { 3 } else { 5 }).all(|slot| fits(slot, rows, 4))
            || (!pair && !fits(5, 1, 2))
        {
            return Err(RuntimeError::Rejected(
                "invalid residual message controller operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_normalized_residual_mix(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if d.op != DevOp::AttnRes as u16 || d.i[7] != 1 {
            continue;
        }
        let [rows, width, blocks, queries, stride, query_offset, ..] = d.i.map(u64::from);
        let gamma = d.t[5] != TENSOR_NONE16;
        let bytes = |slot: usize, factors: &[u64]| {
            factors
                .iter()
                .try_fold(1u64, |n, &v| n.checked_mul(v))
                .is_some_and(|n| {
                    blob.tensors
                        .get(d.t[slot] as usize)
                        .is_some_and(|t| t.bytes >= n)
                })
        };
        let valid_eps = |slot| {
            let eps = f32::from_bits(d.fj[slot]);
            eps.is_finite() && eps > 0.0
        };
        if rows == 0
            || width == 0
            || blocks > 16
            || queries == 0
            || (blocks != 0 && stride < rows)
            || !valid_eps(0)
            || (gamma && !valid_eps(1))
            || d.t[4] != TENSOR_NONE16
            || d.t[6] != TENSOR_NONE16
            || d.t[1..].contains(&d.t[0])
            || !bytes(0, &[rows, width, queries, if gamma { 2 } else { 4 }])
            || !bytes(1, &[rows, width, 2])
            || (blocks != 0 && !bytes(2, &[blocks, stride, width, 2]))
            || !bytes(3, &[query_offset + queries, width, 4])
            || (gamma && !bytes(5, &[queries, width, 2]))
            || (d.t[7] != TENSOR_NONE16 && !bytes(7, &[rows, width, 2]))
        {
            return Err(RuntimeError::Rejected(
                "invalid normalized residual mix operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_relative_attention(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        let prefill =
            d.op == DevOp::FlashPrefill as u16 && d.t[6] == d.t[7] && d.t[7] != TENSOR_NONE16;
        let decode =
            d.op == DevOp::FlashDecode as u16 && d.fj[2] == packet::dev::FLASH_DECODE_RELATIVE;
        if !prefill && !decode {
            continue;
        }
        let (heads, kv_heads, stride, mask, window, splits) = if prefill {
            (d.i[2], d.i[3], d.fj[1], d.fj[2], d.i[5], d.i[7])
        } else {
            (d.i[1], d.i[2], d.i[3], d.i[7], d.i[4], d.i[5])
        };
        let rows = u64::from(d.i[0]);
        let head_rows = rows * u64::from(heads);
        let exists = |slot: usize, count: u64, width: u64| {
            count.checked_mul(width).is_some_and(|n| {
                blob.tensors
                    .get(d.t[slot] as usize)
                    .is_some_and(|t| t.bytes >= n)
            })
        };
        let parts = head_rows.checked_mul(u64::from(splits));
        let kv_bytes = u64::from(kv_heads)
            .checked_mul(u64::from(stride))
            .and_then(|n| n.checked_mul(if prefill { 1 } else { rows }));
        if d.i[6] != 128
            || rows == 0
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || splits == 0
            || stride == 0
            || (mask != u32::MAX && mask >= stride)
            || window > packet::dev::FLASH_RELATIVE_EXTENT
            || !f32::from_bits(d.fj[0]).is_finite()
            || [1, 2, 3, 4, 5, 6, 7]
                .iter()
                .any(|&slot| d.t[slot] == d.t[0])
            || [2, 3, 4, 5, 6, 7].iter().any(|&slot| d.t[slot] == d.t[1])
            || !parts.is_some_and(|n| exists(0, n, 512) && exists(1, n, 8))
            || !exists(2, head_rows, 256)
            || !kv_bytes.is_some_and(|n| exists(3, n, 256) && exists(4, n, 256))
            || !exists(
                7,
                head_rows,
                2 * u64::from(packet::dev::FLASH_RELATIVE_EXTENT),
            )
            || (decode && (!exists(5, rows, 4) || (d.t[6] != TENSOR_NONE16 && !exists(6, rows, 4))))
            || (prefill && d.t[5] != TENSOR_NONE16)
        {
            return Err(RuntimeError::Rejected(
                "invalid relative attention operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_gated_flash_merge(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if d.op != DevOp::FlashMerge as u16 || (d.t[4] == TENSOR_NONE16 && d.t[5] == TENSOR_NONE16)
        {
            continue;
        }
        let rows = u64::from(d.i[0]) * u64::from(d.i[1]);
        let extent = |slot: usize, count: u64, stride: u64| {
            count.checked_mul(stride).is_some_and(|need| {
                blob.tensors
                    .get(d.t[slot] as usize)
                    .is_some_and(|t| t.bytes >= need)
            })
        };
        let partials = rows.checked_mul(u64::from(d.i[2]));
        if d.i[3] != 128
            || rows == 0
            || rows > u64::from(u32::MAX)
            || d.i[2] == 0
            || d.t[3] != TENSOR_NONE16
            || [1, 2, 4, 5].iter().any(|&slot| d.t[slot] == d.t[0])
            || !extent(0, rows, 256)
            || !partials.is_some_and(|n| extent(1, n, 512) && extent(2, n, 8))
            || !extent(4, rows, 256)
            || !extent(5, rows, 2)
        {
            return Err(RuntimeError::Rejected(
                "invalid gated FlashMerge operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_moe_outer_scales(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        if !matches!(
            DevOp::from_u16(d.op),
            Some(DevOp::MoeGluMx | DevOp::MoeDownMx)
        ) || (d.t[6] == TENSOR_NONE16 && d.t[7] == TENSOR_NONE16)
        {
            continue;
        }
        let size = |slot: usize| blob.tensors.get(d.t[slot] as usize).map(|t| t.bytes);
        if d.i[7] != 2 || size(6) != Some(u64::from(d.i[3]) * 4) || size(7) != Some(4) {
            return Err(RuntimeError::Rejected(
                "invalid NVFP4 MoE outer-scale operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_grouped_nvfp4(blob: &DevBlob) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        let op = DevOp::from_u16(d.op);
        if !matches!(
            op,
            Some(DevOp::MoeAlignPf | DevOp::MoeDownMxPf | DevOp::MoeGluMxPf)
        ) {
            continue;
        }
        let fits = |slot: usize, factors: &[u64]| {
            factors
                .iter()
                .try_fold(1u64, |n, &factor| n.checked_mul(factor))
                .is_some_and(|bytes| {
                    blob.tensors
                        .get(d.t[slot] as usize)
                        .is_some_and(|t| t.bytes >= bytes)
                })
        };
        if op == Some(DevOp::MoeAlignPf) {
            let [rows, experts, topk, aligned_rows, ..] = d.i.map(u64::from);
            if aligned_rows != 0
                && (d.t[3] != d.t[4]
                    || rows == 0
                    || experts == 0
                    || topk == 0
                    || rows.saturating_mul(topk).saturating_add(63 * experts) > aligned_rows
                    || !fits(0, &[3 * experts + 1, 4])
                    || !fits(1, &[rows, topk, 8])
                    || !fits(2, &[aligned_rows, 4])
                    || !fits(3, &[aligned_rows, 8]))
            {
                return Err(RuntimeError::Rejected(
                    "invalid grouped NVFP4 alignment operands".into(),
                ));
            }
            continue;
        }
        if d.i[7] != 3 {
            continue;
        }
        if op == Some(DevOp::MoeGluMxPf) {
            let [inner, hidden, experts, slots, aligned_rows, topk, ..] = d.i.map(u64::from);
            if inner == 0
                || 2 * inner > u64::from(u32::MAX)
                || hidden == 0
                || experts == 0
                || slots == 0
                || aligned_rows < slots
                || topk == 0
                || slots % topk != 0
                || !fits(0, &[slots, inner, 2])
                || !fits(1, &[slots / topk, hidden, 2])
                || !fits(2, &[experts, 2 * inner, hidden.div_ceil(2)])
                || !fits(3, &[experts, 2 * inner, hidden.div_ceil(16)])
                || !fits(4, &[3 * experts + 1, 4])
                || !fits(5, &[aligned_rows, 8])
                || !fits(6, &[experts, 4])
                || !fits(7, &[4])
            {
                return Err(RuntimeError::Rejected(
                    "invalid grouped NVFP4 gate/up operands".into(),
                ));
            }
            continue;
        }
        let [hidden, inner, experts, slots, aligned_rows, ..] = d.i.map(u64::from);
        if hidden == 0
            || inner == 0
            || experts == 0
            || slots == 0
            || aligned_rows < slots
            || !fits(0, &[slots, hidden, 4])
            || !fits(1, &[slots, inner, 2])
            || !fits(2, &[experts, hidden, inner.div_ceil(2)])
            || !fits(3, &[experts, hidden, inner.div_ceil(16)])
            || !fits(4, &[3 * experts + 1, 4])
            || !fits(5, &[experts, 4])
            || !fits(6, &[aligned_rows, 4])
            || !fits(7, &[4])
        {
            return Err(RuntimeError::Rejected(
                "invalid grouped NVFP4 down operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_mxfp4_moe_role_inst(
    d: &DevInst64,
    rows: u32,
    slices: usize,
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<()> {
    let reject = || RuntimeError::Rejected("invalid MXFP4 MoE role geometry".into());
    if rows != 1
        || d.i[6] != rows
        || usize::from(d.blocks) != slices
        || d.i[0] == 0
        || d.i[0] > 16
        || d.i[3] == 0
        || d.i[7] > 2
        || d.t[6] != TENSOR_NONE16
        || d.t[7] != TENSOR_NONE16
    {
        return Err(reject());
    }
    let extent = |slot: usize, bytes: u64, optional: bool| -> Result<()> {
        if optional && d.t[slot] == TENSOR_NONE16 {
            return Ok(());
        }
        if d.t[slot] == TENSOR_NONE16
            || tensors
                .get(d.t[slot] as usize)
                .is_none_or(|tensor| tensor.bytes < bytes)
        {
            return Err(reject());
        }
        Ok(())
    };
    let checked = |values: &[u64]| {
        values
            .iter()
            .try_fold(1u64, |acc, &value| acc.checked_mul(value))
            .ok_or_else(reject)
    };
    let ksel = u64::from(d.i[0]);
    let experts = u64::from(d.i[3]);
    extent(2, ksel.checked_mul(8).ok_or_else(reject)?, false)?;
    match DevOp::from_u16(d.op) {
        Some(DevOp::MoeGluMx)
            if d.i[1] > 0
                && d.i[2] > 0
                && d.i[2] % 32 == 0
                && d.i[4] <= 1
                && d.i[5] <= 3
                && f32::from_bits(d.fj[0]).is_finite()
                && f32::from_bits(d.fj[1]).is_finite() =>
        {
            let inter = u64::from(d.i[1]);
            let hidden = u64::from(d.i[2]);
            let (w_row, s_row) = match d.i[7] {
                1 => (hidden, hidden.div_ceil(32)),
                2 => (hidden.div_ceil(2), hidden.div_ceil(16)),
                _ => (hidden.div_ceil(2), hidden.div_ceil(32)),
            };
            extent(0, checked(&[ksel, inter, 2])?, false)?;
            extent(1, checked(&[hidden, 2])?, false)?;
            extent(3, checked(&[experts, 2 * inter, w_row])?, false)?;
            extent(4, checked(&[experts, 2 * inter, s_row])?, false)?;
            extent(5, checked(&[experts, 2 * inter, 2])?, true)?;
        }
        Some(DevOp::MoeDownMx) if d.i[1] > 0 && d.i[2] > 0 && d.i[2] % 32 == 0 && d.i[5] == 0 => {
            let hidden = u64::from(d.i[1]);
            let inter = u64::from(d.i[2]);
            let (w_row, s_row) = match d.i[7] {
                1 => (inter, inter.div_ceil(32)),
                2 => (inter.div_ceil(2), inter.div_ceil(16)),
                _ => (inter.div_ceil(2), inter.div_ceil(32)),
            };
            extent(0, checked(&[ksel, hidden, 4])?, false)?;
            extent(1, checked(&[ksel, inter, 2])?, false)?;
            extent(3, checked(&[experts, hidden, w_row])?, false)?;
            extent(4, checked(&[experts, hidden, s_row])?, false)?;
            extent(5, checked(&[experts, hidden, 2])?, true)?;
        }
        _ => return Err(reject()),
    }
    Ok(())
}

pub(super) fn validate_attention_role_inst(
    d: &DevInst64,
    rows: u32,
    tensors: &[crate::asset::devblob::DevTensor],
    hd_required: u32,
    require_tma_map: bool,
    allow_fused: bool,
) -> Result<()> {
    let reject =
        || RuntimeError::Rejected("unsupported attention role operands or geometry".into());
    let prefill = d.op == DevOp::FlashPrefill as u16;
    let (heads, splits, hd) = if prefill {
        (d.i[2], d.i[7], d.i[6])
    } else if d.op == DevOp::FlashMerge as u16 {
        (d.i[1], d.i[2], d.i[3])
    } else {
        return Err(reject());
    };
    if rows == 0 || d.i[0] != rows || heads == 0 || splits == 0 || hd != hd_required {
        return Err(reject());
    }
    let work = rows.checked_mul(heads).ok_or_else(reject)?;
    let partials = u64::from(work)
        .checked_mul(u64::from(splits))
        .ok_or_else(reject)?;
    let output_bytes = u64::from(work) * u64::from(hd) * 2;
    let partial_bytes = partials.checked_mul(u64::from(hd) * 4).ok_or_else(reject)?;
    let ml_bytes = partials.checked_mul(8).ok_or_else(reject)?;
    let extent = |slot: usize, bytes: u64| -> Result<()> {
        if d.t[slot] == TENSOR_NONE16
            || tensors
                .get(d.t[slot] as usize)
                .is_none_or(|t| t.bytes < bytes)
        {
            return Err(reject());
        }
        Ok(())
    };
    for output in 0..if prefill { 2 } else { 1 } {
        if (0..if prefill { 5 } else { 3 }).any(|i| i != output && d.t[i] == d.t[output]) {
            return Err(reject());
        }
    }
    if prefill {
        let fused = d.t[5] != TENSOR_NONE16;
        if d.i[1] == 0
            || d.i[3] == 0
            || heads % d.i[3] != 0
            || (fused && (!allow_fused || splits != 1))
            || d.t[6] != TENSOR_NONE16
            || (require_tma_map
                && (d.t[7] == TENSOR_NONE16
                    || tensors
                        .get(d.t[7] as usize)
                        .is_none_or(|tensor| tensor.bytes != 256)))
            || (!require_tma_map && d.t[7] != TENSOR_NONE16)
            || !f32::from_bits(d.fj[0]).is_finite()
            || rows
                .div_ceil(64)
                .checked_mul(heads)
                .and_then(|v| v.checked_mul(splits))
                .is_none()
        {
            return Err(reject());
        }
        let stride = if d.fj[1] == 0 { d.i[1] } else { d.fj[1] };
        let kv_bytes = u64::from(stride)
            .checked_mul(u64::from(d.i[3]))
            .and_then(|bytes| bytes.checked_mul(u64::from(hd) * 2))
            .ok_or_else(reject)?;
        extent(0, partial_bytes)?;
        extent(1, ml_bytes)?;
        extent(2, output_bytes)?;
        extent(3, kv_bytes)?;
        extent(4, kv_bytes)?;
        if fused {
            if d.t[..5].contains(&d.t[5]) {
                return Err(reject());
            }
            extent(5, output_bytes)?;
        }
    } else {
        extent(0, output_bytes)?;
        extent(1, partial_bytes)?;
        extent(2, ml_bytes)?;
    }
    Ok(())
}

/// A generated FP8-KV flash-prefill role's op: one-split fused `FlashPrefillFp8` over bf16 Q/O,
/// e4m3 K/V [kv heads][stride][hd] and f32 row scales [kv heads][stride] (per slot).
pub(super) fn validate_fp8_kv_attention_role_inst(
    d: &DevInst64,
    rows: u32,
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<()> {
    let reject =
        || RuntimeError::Rejected("unsupported FP8-KV attention role operands or geometry".into());
    let (heads, kv_heads, hd) = (d.i[2], d.i[3], d.i[6]);
    if rows == 0
        || d.i[0] != rows
        || d.i[1] == 0
        || heads == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || packet::dev::flash_nsplit(d.i[7]) != 1
        || hd == 0
        || !f32::from_bits(d.fj[0]).is_finite()
    {
        return Err(reject());
    }
    let extent = |slot: usize, bytes: u64| -> Result<()> {
        if d.t[slot] == TENSOR_NONE16
            || tensors
                .get(d.t[slot] as usize)
                .is_none_or(|t| t.bytes < bytes)
        {
            return Err(reject());
        }
        Ok(())
    };
    let io_bytes = u64::from(rows) * u64::from(heads) * u64::from(hd) * 2;
    let stride = if d.fj[1] == 0 { d.i[1] } else { d.fj[1] };
    let kv_rows = u64::from(stride) * u64::from(kv_heads);
    extent(2, io_bytes)?;
    extent(5, io_bytes)?;
    extent(3, kv_rows * u64::from(hd))?;
    extent(4, kv_rows * u64::from(hd))?;
    extent(6, kv_rows * 4)?;
    extent(7, kv_rows * 4)?;
    if d.t[2..5].contains(&d.t[5]) {
        return Err(reject());
    }
    Ok(())
}

pub(super) fn segment_window(arg: &mut DevProgram, base: &DevProgram, seg: usize, role: bool) {
    arg.cur_seg = if role { seg as u32 } else { 0 };
    arg.gq_seg_ofs = base.gq_seg_ofs + if role { 0 } else { (seg * 4) as u64 };
    arg.gq_cursor = base.gq_cursor
        + if role {
            0
        } else {
            (seg * CTR_STRIDE as usize * 4) as u64
        };
}

pub(super) fn validate_gemma4_glu_role_inst(
    d: &DevInst64,
    rows: u32,
    tensors: &[crate::asset::devblob::DevTensor],
    gemm: &plow_asset::segment_roles::GemmCapability,
) -> Result<()> {
    let reject = || RuntimeError::Rejected("invalid Gemma-4 BF16 GemmGlu role instruction".into());
    let g = d.as_gemm_glu().ok_or_else(reject)?;
    let (n, k) = (gemm.n, gemm.k);
    if g.op != DevOp::GemmGlu as u16
        || g.m != rows
        || !gemm.rows.contains(&rows)
        || g.n != n
        || g.k != k
        || g.tmap_a == 0
        || g.a_row0 != 0
        || g.act != 0
        || g.tmap_gate == 0
        || g.tmap_up == 0
        || [g.alpha_bits, g.limit_bits, g.fj2] != [0; 3]
        || [g.fu, g.a, g.w_gate, g.w_up].contains(&TENSOR_NONE16)
        || g.a_scale != TENSOR_NONE16
        || g.g_scale != TENSOR_NONE16
        || g.u_scale != TENSOR_NONE16
        || g.bias_up != TENSOR_NONE16
    {
        return Err(reject());
    }
    let bytes = |a: u32, b: u32| {
        u64::from(a)
            .checked_mul(u64::from(b))
            .and_then(|elements| elements.checked_mul(2))
    };
    for (handle, required) in [
        (u32::from(g.fu), bytes(rows, n)),
        (u32::from(g.a), bytes(rows, k)),
        (u32::from(g.w_gate), bytes(n, k)),
        (u32::from(g.w_up), bytes(n, k)),
    ] {
        let required = required.ok_or_else(reject)?;
        if tensors
            .get(handle as usize)
            .is_none_or(|tensor| tensor.bytes < required)
        {
            return Err(reject());
        }
    }
    if [g.tmap_a, g.tmap_gate, g.tmap_up]
        .into_iter()
        .any(|handle| {
            tensors
                .get(handle as usize)
                .is_none_or(|tensor| tensor.bytes != 128)
        })
    {
        return Err(reject());
    }
    Ok(())
}

pub(super) fn validate_gemma4_w8a8_glu_role_inst(
    d: &DevInst64,
    rows: u32,
    tensors: &[crate::asset::devblob::DevTensor],
    gemm: &plow_asset::segment_roles::GemmCapability,
) -> Result<()> {
    let reject = || RuntimeError::Rejected("invalid Gemma-4 W8A8 GemmGlu role instruction".into());
    let g = d.as_gemm_glu().ok_or_else(reject)?;
    let (n, k) = (gemm.n, gemm.k);
    if g.op != DevOp::GemmGluFp8 as u16
        || g.m != rows
        || !gemm.rows.contains(&rows)
        || g.n != n
        || g.k != k
        || g.tmap_a == 0
        || g.a_row0 != 0
        || g.act != 0
        || g.tmap_gate == 0
        || g.tmap_up == 0
        || [g.alpha_bits, g.limit_bits, g.fj2] != [0; 3]
        || [g.fu, g.a, g.w_gate, g.a_scale, g.g_scale, g.w_up, g.u_scale].contains(&TENSOR_NONE16)
        || g.bias_up != TENSOR_NONE16
    {
        return Err(reject());
    }
    let matrix_bytes = |a: u32, b: u32, element_bytes: u64| {
        u64::from(a)
            .checked_mul(u64::from(b))
            .and_then(|elements| elements.checked_mul(element_bytes))
    };
    for (handle, required) in [
        (u32::from(g.fu), matrix_bytes(rows, n, 2)),
        (u32::from(g.a), matrix_bytes(rows, k, 1)),
        (u32::from(g.w_gate), matrix_bytes(n, k, 1)),
        (u32::from(g.a_scale), Some(u64::from(rows) * 4)),
        (u32::from(g.g_scale), Some(u64::from(n) * 4)),
        (u32::from(g.w_up), matrix_bytes(n, k, 1)),
        (u32::from(g.u_scale), Some(u64::from(n) * 4)),
    ] {
        let required = required.ok_or_else(reject)?;
        if tensors
            .get(handle as usize)
            .is_none_or(|tensor| tensor.bytes < required)
        {
            return Err(reject());
        }
    }
    if [g.tmap_a, g.tmap_gate, g.tmap_up]
        .into_iter()
        .any(|handle| {
            tensors
                .get(handle as usize)
                .is_none_or(|tensor| tensor.bytes != 128)
        })
    {
        return Err(reject());
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn packet_role_segments(
    g: &crate::asset::devblob::DevProg,
    roles: &[u8],
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<Vec<u8>> {
    packet_role_segments_with(g, roles, tensors, &std::collections::BTreeMap::new())
}

/// `objects` supplies role descriptors; a role without one keeps the legacy Gemma-4 shape.
pub(super) fn packet_role_segments_with(
    g: &crate::asset::devblob::DevProg,
    roles: &[u8],
    tensors: &[crate::asset::devblob::DevTensor],
    objects: &std::collections::BTreeMap<u8, SegmentObject>,
) -> Result<Vec<u8>> {
    let gemm = |role: u8| {
        objects
            .get(&role)
            .map_or_else(
                || plow_asset::segment_roles::legacy_gemm(role),
                |object| object.gemm_or_legacy(role),
            )
            .ok_or_else(|| RuntimeError::Rejected("GEMM role has no shape".into()))
    };
    let attention_shape = |role: u8| {
        objects
            .get(&role)
            .map_or_else(
                || plow_asset::segment_roles::legacy_attention_shape(role),
                |object| object.attention_shape_or_legacy(role),
            )
            .ok_or_else(|| RuntimeError::Rejected("attention role has no shape".into()))
    };
    validate_segment_windows(g)?;
    if roles.len() + 1 != g.gq_seg_ofs.len()
        || roles
            .iter()
            .any(|&role| role > plow_asset::segment_roles::MAX_ROLE)
        || (g.role.is_packed_sibling()
            && roles.iter().any(|&role| {
                matches!(
                    role,
                    plow_asset::segment_roles::PREFILL_ATTENTION
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                ) || plow_asset::segment_roles::is_generated(role)
            }))
    {
        return Err(RuntimeError::Rejected(
            "invalid packet segment role count or id".into(),
        ));
    }
    let mut selected = Vec::new();
    for (seg, bounds) in g.gq_seg_ofs.windows(2).enumerate() {
        let entries = g
            .gq_stream
            .get(bounds[0] as usize..bounds[1] as usize)
            .ok_or_else(|| RuntimeError::Rejected("invalid packet role queue window".into()))?;
        if entries.is_empty()
            || entries
                .iter()
                .any(|e| e.seg as usize != seg || e.inst as usize >= g.insts.len())
        {
            return Err(RuntimeError::Rejected(
                "invalid packet role stream entry".into(),
            ));
        }
        let role = roles[seg];
        if role != plow_asset::segment_roles::INTERPRETER {
            if matches!(
                role,
                plow_asset::segment_roles::MOE_PREFILL_CUBLASLT
                    | plow_asset::segment_roles::MOE_DECODE_CUBLASLT
            ) {
                // A library segment of two complete instructions (grouped GLU + DOWN), on
                // prefill three (+ the combine), four (W8A8: + the fu quant) or eight (W8A8 with
                // the router prologue: + RmsNorm, router, align, activation quant), on decode four
                // (+ the combine/NRN layer tail);
                // the route itself (`moe_lt::segments`, `moe_lt::decode_segments`) checks them
                // when switched on.
                let pcs: std::collections::BTreeSet<_> = entries.iter().map(|e| e.inst).collect();
                let complete = pcs.iter().all(|&pc| {
                    let mut slices: Vec<_> = entries
                        .iter()
                        .filter(|e| e.inst == pc)
                        .map(|e| e.slice)
                        .collect();
                    slices.sort_unstable();
                    slices == (0..u32::from(g.insts[pc as usize].blocks)).collect::<Vec<_>>()
                        && !g
                            .gq_stream
                            .iter()
                            .chain(&g.stream)
                            .any(|e| e.inst == pc && e.seg as usize != seg)
                });
                let tails: &[usize] = if role == plow_asset::segment_roles::MOE_DECODE_CUBLASLT {
                    &[4, 5]
                } else {
                    &[3, 4, 8]
                };
                if !(pcs.len() == 2 || tails.contains(&pcs.len())) || !complete {
                    return Err(RuntimeError::Rejected(
                        "MoE cuBLASLt segment requires two (prefill: or three, four or eight, \
                         decode: or four) complete instructions"
                            .into(),
                    ));
                }
                selected.push(role);
                continue;
            }
            if role == plow_asset::segment_roles::W8A16_PREFILL_M1 {
                let pcs: std::collections::BTreeSet<_> = entries.iter().map(|e| e.inst).collect();
                for &pc in &pcs {
                    if g.gq_stream
                        .iter()
                        .any(|e| e.inst == pc && e.seg as usize != seg)
                        || g.stream
                            .iter()
                            .any(|e| e.inst == pc && e.seg as usize != seg)
                    {
                        return Err(RuntimeError::Rejected(
                            "native W8A16 segment requires complete instructions".into(),
                        ));
                    }
                    let slices = entries.iter().filter(|e| e.inst == pc).count();
                    validate_w8a16_prefill_m1_role_inst(
                        &g.insts[pc as usize],
                        g.t,
                        slices,
                        tensors,
                    )?;
                    let mut actual: Vec<_> = entries
                        .iter()
                        .filter(|e| e.inst == pc)
                        .map(|e| e.slice)
                        .collect();
                    actual.sort_unstable();
                    if actual != (0..u32::from(g.insts[pc as usize].blocks)).collect::<Vec<_>>() {
                        return Err(RuntimeError::Rejected(
                            "native W8A16 segment omits or duplicates packet work".into(),
                        ));
                    }
                }
                let fields = |e: &packet::dev::StreamEnt| {
                    (
                        e.inst, e.slice, e.wait_ofs, e.succ_ofs, e.wait_len, e.succ_len, e.flags,
                        e.seg,
                    )
                };
                let mut queue: Vec<_> = entries.iter().map(fields).collect();
                let mut stream: Vec<_> = g
                    .stream
                    .iter()
                    .filter(|e| e.seg as usize == seg)
                    .map(fields)
                    .collect();
                queue.sort_unstable();
                stream.sort_unstable();
                if queue != stream {
                    return Err(RuntimeError::Rejected(
                        "native W8A16 segment queue does not match packet stream".into(),
                    ));
                }
                selected.push(role);
                continue;
            }
            let ix = entries[0].inst;
            let d = &g.insts[ix as usize];
            if entries.iter().any(|e| e.inst != ix)
                || g.gq_stream
                    .iter()
                    .any(|e| (e.inst == ix) != (e.seg as usize == seg))
                || g.stream
                    .iter()
                    .any(|e| (e.inst == ix) != (e.seg as usize == seg))
            {
                return Err(RuntimeError::Rejected(
                    "packet role requires one complete isolated instruction".into(),
                ));
            }
            if role == plow_asset::segment_roles::FP8_PREFILL_GEMM {
                if d.op != DevOp::GemmFp8 as u16 || d.i[0] != g.t || d.i[6] == 0 || d.i[7] == 0 {
                    return Err(RuntimeError::Rejected(
                        "FP8 GEMM role requires mapped GEMMs".into(),
                    ));
                }
            } else if gen_decode::is_generated_decode(role, objects) {
                if !matches!(
                    DevOp::from_u16(d.op),
                    Some(DevOp::FlashDecode | DevOp::FlashMerge)
                ) {
                    return Err(RuntimeError::Rejected(
                        "generated flash-decode role requires a FlashDecode or its FlashMerge"
                            .into(),
                    ));
                }
            } else if plow_asset::segment_roles::is_generated(role)
                && d.op == DevOp::FlashPrefillFp8 as u16
            {
                validate_fp8_kv_attention_role_inst(d, g.t, tensors)?;
            } else if plow_asset::segment_roles::is_generated(role) {
                if d.op != DevOp::FlashPrefill as u16 || d.i[7] != 1 || d.t[5] == TENSOR_NONE16 {
                    return Err(RuntimeError::Rejected(
                        "generated flash-prefill role requires one-split fused FlashPrefill".into(),
                    ));
                }
                let mapped = d.t[7] != TENSOR_NONE16;
                validate_attention_role_inst(d, g.t, tensors, d.i[6], mapped, true)?;
            } else if role == plow_asset::segment_roles::PREFILL_ATTENTION {
                validate_attention_role_inst(d, g.t, tensors, 256, false, false)?;
            } else if matches!(
                role,
                plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
            ) {
                if d.op != DevOp::FlashPrefill as u16 {
                    return Err(RuntimeError::Rejected(
                        "HD512 WG32 role requires FlashPrefill".into(),
                    ));
                }
                validate_attention_role_inst(d, g.t, tensors, 512, true, true)?;
                if role == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64 {
                    let shape = attention_shape(role)?;
                    if shape
                        .rows
                        .as_deref()
                        .is_none_or(|rows| !rows.contains(&g.t))
                        || shape.window != 0
                        || d.i[2] != shape.n_head
                        || d.i[3] != shape.n_kv_head
                        || d.i[5] != 0
                        || d.i[7] != 1
                        || d.t[5] == TENSOR_NONE16
                    {
                        return Err(RuntimeError::Rejected(
                            "HD512 px4 BQ64 role requires its fixed global attention shape".into(),
                        ));
                    }
                }
            } else if matches!(
                role,
                plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
            ) {
                let sliding =
                    if role == plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32 {
                        let shape = attention_shape(role)?;
                        shape.rows.as_deref().is_none_or(|rows| rows.contains(&g.t))
                            && d.op == DevOp::FlashPrefill as u16
                            && d.i[2] == shape.n_head
                            && d.i[3] == shape.n_kv_head
                            && d.i[5] == shape.window
                            && d.i[6] == 256
                            && d.i[7] == 1
                            && d.t[5] != TENSOR_NONE16
                    } else {
                        d.is_hd256_gqa2_sliding_prefill()
                    };
                if !sliding {
                    return Err(RuntimeError::Rejected(
                        "HD256 role requires exact Gemma sliding attention".into(),
                    ));
                }
                validate_attention_role_inst(d, g.t, tensors, 256, true, true)?;
            } else if role == plow_asset::segment_roles::GEMV_CTA512 {
                validate_gemv_decode_role_inst(d, g.t, g.stream_ofs.len(), tensors)?;
            } else if role == plow_asset::segment_roles::MXFP4_MOE {
                validate_mxfp4_moe_role_inst(d, g.t, g.stream_ofs.len(), tensors)?;
            } else if role == plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4 {
                validate_gemma4_glu_role_inst(d, g.t, tensors, &gemm(role)?)?;
            } else if role == plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4 {
                validate_gemma4_w8a8_glu_role_inst(d, g.t, tensors, &gemm(role)?)?;
            } else if role == plow_asset::segment_roles::FP8_M1
                && (g.t != 1 || d.op != DevOp::GemmFp8 as u16)
            {
                return Err(RuntimeError::Rejected(
                    "invalid FP8 M1 role instruction".into(),
                ));
            }
            let mut queue: Vec<_> = entries
                .iter()
                .map(|e| {
                    (
                        e.inst, e.slice, e.wait_ofs, e.succ_ofs, e.wait_len, e.succ_len, e.flags,
                        e.seg,
                    )
                })
                .collect();
            let mut stream: Vec<_> = g
                .stream
                .iter()
                .filter(|e| e.seg as usize == seg)
                .map(|e| {
                    (
                        e.inst, e.slice, e.wait_ofs, e.succ_ofs, e.wait_len, e.succ_len, e.flags,
                        e.seg,
                    )
                })
                .collect();
            queue.sort_unstable();
            stream.sort_unstable();
            let mut slices: Vec<_> = entries.iter().map(|e| e.slice).collect();
            slices.sort_unstable();
            if slices != (0..u32::from(d.blocks)).collect::<Vec<_>>() || queue != stream {
                return Err(RuntimeError::Rejected(
                    "packet role queue omits or duplicates packet work".into(),
                ));
            }
        }
        selected.push(role);
    }
    Ok(selected)
}

pub(super) fn packet_role_index(roles: &[u8], segment: usize) -> Option<usize> {
    roles
        .get(segment)
        .copied()
        .filter(|&role| plow_asset::segment_roles::requires_object(role))
        .map(|role| role as usize - 1)
}

pub(super) fn hd512_prefill_segments_have_role(program: &DevProg, roles: &[u8]) -> bool {
    program.stream.iter().all(|entry| {
        let Some(inst) = program.insts.get(entry.inst as usize) else {
            return false;
        };
        let hd512 = inst.op == DevOp::FlashPrefill as u16 && inst.i[6] == 512;
        !hd512
            || roles.get(entry.seg as usize).is_some_and(|role| {
                matches!(
                    *role,
                    plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                ) || plow_asset::segment_roles::is_generated(*role)
            })
    })
}

pub(super) struct SegPf {
    pub(super) f_flash: KernelFn,
    pub(super) glu_quant_cached: Option<KernelFn>,
    pub(super) glu_quant_cached_q: Option<KernelFn>,
    pub(super) glu_quant_any_width: bool,
    pub(super) quant_cached: Option<KernelFn>,
    /// `plow_quant_cached` ABI 2: also takes 8-aligned rows below 4096 wide.
    pub(super) quant_any_width: bool,
    pub(super) norm_rms_pf: Option<KernelFn>,
    /// `plow_norm_rms_pf` ABI 2: a grid covering the rows runs the RmsNorm one block per row.
    pub(super) norm_rms_row_grid: bool,
    pub(super) rope_pf: Option<KernelFn>,
    pub(super) smem_flash: u32,
    pub(super) grid_flash: u32,
    pub(super) f_gemm: KernelFn,
    pub(super) smem_gemm: u32,
    pub(super) grid_gemm: u32,
    /// T31: the GEMM object's launch block size (`plow_block_pfgemm` global; 256 = legacy).
    pub(super) block_gemm: u32,
    pub(super) small_gemm: Option<SegGemm>,
    /// T12: dedicated hd512 flash object (`interp_<tag>_pffa.cubin` in the pair dir,
    /// optional). Class-2 segments (PLOW_PF_SEG_FA512) launch here.
    pub(super) fa512: Option<(KernelFn, u32, u32)>,
    /// Exact packed BF16 HD256/GQA2 local attention. Class-3 segments launch here.
    pub(super) fa256_gqa2: Option<(KernelFn, u32, u32)>,
    pub(super) class_policy: crate::asset::devblob::SegmentClassPolicy,
    /// Both objects skip padding rows whose slot is -1 (`PLOW_NV_MASKED_PADDING`).
    pub(super) masked_padding: bool,
    pub(super) _m_flash: Module,
    pub(super) _m_gemm: Module,
    pub(super) _m_fa512: Option<Module>,
    pub(super) _m_fa256_gqa2: Option<Module>,
}

impl SegPf {
    pub(super) fn gemm(&self, small: bool) -> (KernelFn, u32, u32, u32) {
        if small {
            let alt = self
                .small_gemm
                .as_ref()
                .expect("validated small GEMM segment");
            (alt.function, alt.grid, alt.block, alt.smem)
        } else {
            (self.f_gemm, self.grid_gemm, self.block_gemm, self.smem_gemm)
        }
    }
}

pub(super) struct KvTensorMap {
    pub(super) tensor: usize,
    pub(super) pair: [usize; 2],
    pub(super) rows: u32,
    pub(super) hd: u32,
    pub(super) heads: u32,
    pub(super) box_rows: u32,
    pub(super) interleaved: bool,
    pub(super) stride: u64,
    pub(super) batch: usize,
}

pub(super) fn kv_tensor_maps(
    tensors: &[crate::asset::devblob::DevTensor],
    recipes: &[packet::rope::GenTensor],
    batch: usize,
) -> Result<Vec<KvTensorMap>> {
    let mut maps: Vec<KvTensorMap> = Vec::new();
    for g in recipes
        .iter()
        .filter(|g| g.kind == packet::rope::GEN_TMAP_KV_PAIR)
    {
        let reject = || {
            RuntimeError::Rejected(format!(
                "GEN_TMAP_KV_PAIR tensor {} has invalid targets, extent or geometry",
                g.tensor
            ))
        };
        let tensor = g.tensor as usize;
        let pair = [g.aux as usize, g.scale as usize];
        let box_rows = if g.factor == 0.0 {
            32
        } else if g.factor.is_finite()
            && g.factor.fract() == 0.0
            && matches!(g.factor as u32, 16 | 32 | 64)
        {
            g.factor as u32
        } else {
            return Err(reject());
        };
        let interleaved = match g.low {
            0.0 => false,
            1.0 => true,
            _ => return Err(reject()),
        };
        if batch == 0
            || g.ctx == 0
            || g.hd == 0
            || g.hd % 64 != 0
            || !g.frac.is_finite()
            || g.frac < 1.0
            || g.frac > u32::MAX as f64
            || g.frac.fract() != 0.0
            || pair[0] == pair[1]
            || pair.contains(&tensor)
            || g.ctx % box_rows != 0
            || tensors.get(tensor).is_none_or(|t| t.bytes != 256)
            || recipes.iter().filter(|r| r.tensor == g.tensor).count() != 1
            || recipes.iter().any(|r| pair.contains(&(r.tensor as usize)))
        {
            return Err(reject());
        }
        let heads = g.frac as u32;
        let stride = u64::from(g.ctx)
            .checked_mul(u64::from(g.hd))
            .and_then(|bytes| bytes.checked_mul(u64::from(heads)))
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(reject)?;
        let bytes = stride.checked_mul(batch as u64).ok_or_else(reject)?;
        if pair.iter().any(|&id| {
            tensors
                .get(id)
                .is_none_or(|t| t.bytes % batch as u64 != 0 || t.bytes != bytes)
        }) || maps.iter().any(|map| {
            map.pair.iter().any(|id| pair.contains(id))
                && (map.pair != pair
                    || map.rows != g.ctx
                    || map.hd != g.hd
                    || map.heads != heads
                    || map.interleaved != interleaved)
        }) {
            return Err(reject());
        }
        maps.push(KvTensorMap {
            tensor,
            pair,
            rows: g.ctx,
            hd: g.hd,
            heads,
            box_rows,
            interleaved,
            stride,
            batch,
        });
    }
    Ok(maps)
}

impl KvTensorMap {
    pub(super) fn slot_bindings(
        &self,
        ptrs: &[u64],
        slot: usize,
        descriptor: u64,
    ) -> Result<[(usize, u64); 3]> {
        let reject = || RuntimeError::Rejected("invalid per-slot KV tensormap address".into());
        if slot >= self.batch || descriptor == 0 || descriptor % 128 != 0 {
            return Err(reject());
        }
        let offset = self.stride.checked_mul(slot as u64).ok_or_else(reject)?;
        let mut bindings = [
            (self.tensor, descriptor),
            (self.pair[0], 0),
            (self.pair[1], 0),
        ];
        for (id, address) in &mut bindings[1..] {
            let base = *ptrs.get(*id).ok_or_else(reject)?;
            if base == 0 || base % 16 != 0 {
                return Err(reject());
            }
            *address = base.checked_add(offset).ok_or_else(reject)?;
            address.checked_add(self.stride).ok_or_else(reject)?;
        }
        Ok(bindings)
    }

    pub(super) fn encode_slot(
        &self,
        be: &CudaBackend,
        ptrs: &[u64],
        slot: usize,
        descriptor: &DeviceMem,
    ) -> Result<[(usize, u64); 3]> {
        let bindings = self.slot_bindings(ptrs, slot, descriptor.base)?;
        for (i, &(_, base)) in bindings[1..].iter().enumerate() {
            let bytes = be.encode_tmap_kv3(
                base,
                self.rows,
                self.hd,
                self.heads,
                self.box_rows,
                self.interleaved,
            )?;
            be.upload(descriptor, (i * 128) as u64, &bytes)?;
        }
        Ok(bindings)
    }
}

pub(super) fn uses_segmented_prefill(
    segmented_objects: bool,
    qwen_chain: bool,
    segments: usize,
    roles: &[u8],
) -> bool {
    segmented_objects
        && !qwen_chain
        && (segments > 1
            || roles
                .iter()
                .any(|&role| role != plow_asset::segment_roles::INTERPRETER))
}

pub(super) struct PrefillBucket {
    /// Chunk size this bucket was compiled for.
    pub(super) t: u32,
    /// Per-segment wave class (8 = GEMM-class, 4 = flash-class) when the program is
    /// wave-class segmented AND the SegPf pair is loaded; empty = single launch.
    pub(super) seg_class: Vec<u8>,
    /// Unique instruction sites in each segment for the opt-in timing diagnostic.
    pub(super) segment_sites: Vec<Vec<(usize, u16)>>,
    pub(super) segment_gq_lo: Vec<u32>,
    pub(super) small_gemm_segments: Vec<bool>,
    pub(super) qwen_segments: Vec<Option<DevInst64>>,
    /// Per external GDN segment, the decode step operands its riders read (`qwen_ride_operands`).
    pub(super) qwen_ride_ops: Vec<Option<[u16; 5]>>,
    pub(super) packet_segment_roles: Vec<u8>,
    pub(super) cublaslt_segments: Vec<Option<CublasLtDecodeRoute>>,
    /// `PLOW_PREFILL_LIGHT`: lone norm / residual / GLU segments as light launches.
    pub(super) light_segments: Vec<Option<cublaslt::LightRoute>>,
    /// `PLOW_MOE_PF_LT`: grouped-expert segments served by cuBLASLt grouped matmuls.
    pub(super) moe_lt_segments: Vec<Option<moe_lt::MoeLtRoute>>,
    /// `PLOW_PF_ATTN_GEMM`: `FlashPrefill` segments served by the vendor-GEMM route.
    pub(super) attention_gemm_segments: Vec<Option<attention_gemm::Site>>,
    /// `FlashPrefill(Fp8)` hd512 segments served by the library route (`lib_attention.rs`).
    pub(super) lib_attention_segments: Vec<Option<lib_attention::Site>>,
    /// `PlowProgram` kernarg (shares `tensors` + `gq_cursor` with the decode path).
    pub(super) kernarg: DevProgram,
    /// Device instruction stream (patched per chunk over `inst_range`).
    pub(super) d_inst: DeviceMem,
    /// Host copy of the instructions for the per-chunk patch.
    pub(super) h_inst: Vec<DevInst64>,
    /// Contiguous instruction window covering every patch site.
    pub(super) inst_range: std::ops::Range<usize>,
    /// KV-writing `HeadNormRope` sites (`j[0] != 0`): patch `i[3] = c0`.
    pub(super) rope_sites: Vec<usize>,
    /// `FlashPrefill` sites: patch `i[1] = c0+real`, `i[4] = c0`.
    pub(super) flash_sites: Vec<usize>,
    /// Packed-prefill stage of each instruction (`packed_prefill::stage_map`); empty when the
    /// packet does not stage its sliding layers.
    pub(super) stage_of: Vec<Option<u16>>,
    /// Stages this bucket runs (0 = unstaged).
    pub(super) stages: usize,
    /// lm_head GEMM sites (`M == 1`): patch `i[4] = real-1`.
    pub(super) lmhead_sites: Vec<usize>,
    /// MoE RAGGED TAIL: `(inst, i-field)` of the Gemma MoE prefill ops that carry the row count
    /// (`kvrow::PREFILL_ROW_FIELDS`). Rewritten to the launch's REAL rows so padding is never
    /// routed: the grouped GEMMs take their work from `MoeAlignGemmaPf`'s table, and a
    /// 129-row chunk in the 512 bucket otherwise spends ~3/4 of its MoE time on pad rows.
    /// MoE rows are independent, so real rows compute exactly what they did.
    pub(super) moe_row_sites: Vec<(usize, usize)>,
    /// Row count `moe_row_sites` currently hold on the device.
    pub(super) moe_rows: u32,
    /// Qwen3.5 `QwenGdnConvPrefill` sites: patch `i[2] = real`, `i[3] = t`. The conv history
    /// (the decode step's taps) is rewritten from the chunk's last rows, so a padded chunk must
    /// end at the real rows; the kernel zeroes the pad rows' outputs. With the native GDN launch
    /// also sized to the real rows, a Qwen chunk pads like any other bucket instead of running
    /// the sub-bucket tail token by token through decode steps (a 1000-token prompt on the
    /// 128/1024/4096 ladder was 7 x 128 + 104 x 24 ms steps = 2.85 s to the first token).
    pub(super) qwen_conv_sites: Vec<usize>,
    /// Qwen3.5 KV writers (`QwenHeadNormRope` with a context): the packed slot table binds t7.
    pub(super) qwen_rope_sites: Vec<usize>,
    /// `FlashMerge` sites — neutered (`i[0] = 0`) in PX-1 batched mode, where
    /// the flash op runs the fused (`nsplit=1`, `t5=at`) epilogue per request.
    pub(super) merge_sites: Vec<usize>,
    /// For Qwen4 QSA prefill packets: exclusive position threshold below which dense
    /// `FlashPrefill` rows remain live (`(budget + 1) * 4 - 1`); rows at `pos >= limit`
    /// are unconditionally overwritten by `Qwen4Qsa(mode=4)`. `None` on non-QSA packets.
    pub(super) qsa_dense_limit: Option<u32>,
    /// This bucket runs the fp8-KV opcodes (`HeadNormRopeFp8`/`FlashPrefillFp8`).
    /// PX-1 batched prefill is NOT available for them: the fp8 arm spends t6/t7
    /// on the k/v dequant scales, not on the request table, so the batched patch
    /// would overwrite a scale handle with a slot map.
    pub(super) fp8_kv: bool,
    /// Whether the one-time PX-1 batched-mode patch has been applied (t6 = the
    /// slot-map / request-table handles, t5 = fused output, merge neutered).
    pub(super) batch_patched: bool,
    /// This bucket's combined counter+cursor slab (its GQ cursor sits at
    /// the tail; `ctr_bytes` is the full reset size).
    pub(super) d_ctr: DeviceMem,
    pub(super) ctr_bytes: usize,
    /// The bucket's other tables, kept alive for the engine's lifetime.
    pub(super) _tables: Vec<DeviceMem>,
}

pub(super) fn prefill_patch_range(sites: impl Iterator<Item = usize>) -> std::ops::Range<usize> {
    sites.fold(0..0, |range, ix| {
        if range.is_empty() {
            ix..ix + 1
        } else {
            range.start.min(ix)..range.end.max(ix + 1)
        }
    })
}

pub(super) fn qwen_prefill_segments(
    program: &crate::asset::devblob::DevProg,
    tensors: &[crate::asset::devblob::DevTensor],
) -> Result<Vec<Option<DevInst64>>> {
    if !program
        .insts
        .iter()
        .any(|i| i.op == DevOp::QwenGdnPrefill as u16)
    {
        return Ok(Vec::new());
    }
    if program.l2_domains != 0 || !(1..=8192).contains(&program.t) {
        return Err(RuntimeError::Rejected(
            "unsupported Qwen prefill topology".into(),
        ));
    }
    let segments = program
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(0);
    if segments == 0 || segments > 2048 {
        return Err(RuntimeError::Rejected(
            "invalid Qwen prefill segment count".into(),
        ));
    }
    if program.gq_seg_ofs.len() != segments + 1
        || program.gq_seg_ofs.first() != Some(&0)
        || program.gq_seg_ofs.last().copied() != Some(program.gq_stream.len() as u32)
    {
        return Err(RuntimeError::Rejected(
            "invalid native GDN queue windows".into(),
        ));
    }
    for (seg, bounds) in program.gq_seg_ofs.windows(2).enumerate() {
        let entries = program
            .gq_stream
            .get(bounds[0] as usize..bounds[1] as usize)
            .ok_or_else(|| RuntimeError::Rejected("invalid native GDN queue range".into()))?;
        if entries.iter().any(|e| e.seg as usize != seg) {
            return Err(RuntimeError::Rejected(
                "native GDN queue crosses segment boundaries".into(),
            ));
        }
    }
    let mut external = vec![None; segments];
    for (ix, inst) in program.insts.iter().enumerate() {
        if inst.op != DevOp::QwenGdnPrefill as u16 {
            continue;
        }
        let hk = inst.i[1];
        let hv = inst.i[2];
        if inst.i[0] != program.t
            || hk != 16
            || !(hv == 48 || hv == 32)
            || inst.i[3] != 128
            || inst.i[4] != 128
            || !f32::from_bits(inst.fj[0]).is_finite()
            || (f32::from_bits(inst.fj[0]) - 1.0 / 128_f32.sqrt()).abs() > f32::EPSILON
        {
            return Err(RuntimeError::Rejected(
                "unsupported native GDN geometry".into(),
            ));
        }
        let rows = u64::from(program.t);
        let qk_row = u64::from(hk) * 128 * 2;
        let vo_row = u64::from(hv) * 128 * 2;
        let gate_row = u64::from(hv) * 4;
        let state_bytes = u64::from(hv) * 128 * 128 * 4;
        let required = [
            rows * vo_row,
            rows * qk_row,
            rows * qk_row,
            rows * vo_row,
            rows * gate_row,
            rows * gate_row,
            state_bytes,
            state_bytes,
        ];
        for (&handle, bytes) in inst.t.iter().zip(required) {
            if tensors.get(handle as usize).is_none_or(|t| t.bytes < bytes) {
                return Err(RuntimeError::Rejected(
                    "native GDN tensor is missing or undersized".into(),
                ));
            }
        }
        let seg = program
            .stream
            .iter()
            .find(|e| e.inst as usize == ix)
            .ok_or_else(|| {
                RuntimeError::Rejected("native GDN instruction has no stream entry".into())
            })?
            .seg as usize;
        if program
            .stream
            .iter()
            .any(|e| (e.inst as usize == ix) != (e.seg as usize == seg))
            || external[seg].is_some()
        {
            return Err(RuntimeError::Rejected(
                "native GDN must occupy one isolated segment".into(),
            ));
        }
        if !program.gq_stream.iter().any(|e| e.inst as usize == ix)
            || program
                .gq_stream
                .iter()
                .any(|e| (e.inst as usize == ix) != (e.seg as usize == seg))
        {
            return Err(RuntimeError::Rejected(
                "native GDN queue segment is not isolated".into(),
            ));
        }
        external[seg] = Some(*inst);
    }
    Ok(external)
}

/// Per external GDN segment, what its riders' decode step reads: the conv output the qkv prep
/// consumes (`t[3]`) and the gate prep's a, b, A_log and dt_bias (`t[2..6]`), from the nearest
/// preceding prep instructions in program order. `None` leaves the segment's one-row requests
/// to the scan.
pub(super) fn qwen_ride_operands(
    program: &crate::asset::devblob::DevProg,
    external: &[Option<DevInst64>],
    tensors: &[crate::asset::devblob::DevTensor],
) -> Vec<Option<[u16; 5]>> {
    let rows = u64::from(program.t);
    external
        .iter()
        .enumerate()
        .map(|(seg, inst)| {
            inst.as_ref()?;
            let ix = program
                .stream
                .iter()
                .find(|e| {
                    e.seg as usize == seg
                        && program
                            .insts
                            .get(e.inst as usize)
                            .is_some_and(|d| d.op == DevOp::QwenGdnPrefill as u16)
                })?
                .inst as usize;
            let before = &program.insts[..ix];
            let qkv = before
                .iter()
                .rev()
                .find(|d| d.op == DevOp::QwenGdnQkvPrep as u16)?;
            let gate = before
                .iter()
                .rev()
                .find(|d| d.op == DevOp::QwenGdnGatePrep as u16)?;
            let ops = [qkv.t[3], gate.t[2], gate.t[3], gate.t[4], gate.t[5]];
            let need = [rows * 20480, rows * 96, rows * 96, 96, 96];
            ops.iter()
                .zip(need)
                .all(|(&h, bytes)| tensors.get(h as usize).is_some_and(|t| t.bytes >= bytes))
                .then_some(ops)
        })
        .collect()
}

/// Every symbol `list` names, at its value, on the loaded `module`.
pub(super) fn check_object_requirements(
    be: &CudaBackend,
    module: &Module,
    list: &[plow_asset::object_requirements::Requirement],
    what: &str,
) -> Result<()> {
    let mut failure = None;
    let read = |symbol: &str| match be.module_global_u32(module, symbol) {
        Ok(value) => value,
        Err(error) => {
            failure = Some(error);
            None
        }
    };
    let result = plow_asset::object_requirements::check(list, read, what);
    if let Some(error) = failure {
        return Err(error);
    }
    result.map_err(RuntimeError::Rejected)
}

/// Slot `slot` of a slot-major recurrent buffer `[slots][stride]`.
pub(super) fn state_slot(
    state: &DeviceMem,
    slot: usize,
    slots: usize,
    stride: u64,
) -> Result<DeviceMem> {
    if slots == 0 || slot >= slots || state.len != slots as u64 * stride {
        return Err(RuntimeError::Rejected(
            "invalid recurrent state slot extent".into(),
        ));
    }
    Ok(DeviceMem::view(state.base + slot as u64 * stride, stride))
}

/// The packet's `recurrent_state` section as the engine drives it: buffer handles with their
/// per-slot stride, the active-mask handle, the packed-prefill initial-state scratch.
pub(super) struct RecurrentState {
    pub(super) active: usize,
    pub(super) tensors: Vec<(usize, u64)>,
    pub(super) initstate: Option<(usize, u64)>,
    pub(super) prefill_updates_state: bool,
}

pub(super) struct NvDenseNsplitProg {
    pub(super) d_inst: u64,
    pub(super) sites: Vec<crate::exec::kvrow::NvSplitSite>,
    pub(super) lo: usize,
    pub(super) _hi: usize,
    pub(super) image: Option<Vec<DevInst64>>,
}

pub(super) struct NvDenseNsplit {
    pub(super) progs: Vec<NvDenseNsplitProg>,
    pub(super) baked: u32,
    pub(super) cur: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PackedAdmission {
    Pending,
    /// Out of device memory at this retire epoch, since this instant: retried on a retire, or
    /// after [`KV_MEMORY_RETRY`] (another model may have freed memory).
    Waiting(u64, std::time::Instant),
    /// Another slot is prefilling this prompt's shared prefix; admit once its checkpoint is
    /// published (`vmm_inflight_prefix`), or after [`INFLIGHT_WAIT_LIMIT`] regardless.
    WaitingPrefix(std::time::Instant),
    /// The prompt's boundary is still coming back from the host tier; admit once its blocks are
    /// on the device, or after [`RESTORE_WAIT_LIMIT`] regardless (the gather then waits on the
    /// copy in the engine stream, stalling every other row).
    WaitingRestore(std::time::Instant),
    Ready,
}

pub(super) const RESTORE_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);

/// A packed admission that ran out of device memory retries after this long.
pub(super) const KV_MEMORY_RETRY: std::time::Duration = std::time::Duration::from_millis(100);

/// Longest a request waits on another slot's prefill before it prefills the shared rows
/// itself — a safety valve; the owner's prompt-end publish or retirement releases it first.
pub(super) const INFLIGHT_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);

/// The external GDN prefill library has a fixed state layout: every `QwenGdnPrefill` state
/// operand (`t[6]`) must be a declared recurrent buffer of that stride, with or without a
/// section, before any launch.
pub(super) fn validate_residual_conv(
    blob: &DevBlob,
    recurrent: Option<&RecurrentState>,
) -> Result<()> {
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        let op = DevOp::from_u16(d.op);
        if !matches!(op, Some(DevOp::QwenGdnConv | DevOp::QwenGdnConvPrefill)) || d.i[4] == 0 {
            continue;
        }
        let prefill = op == Some(DevOp::QwenGdnConvPrefill);
        let channels = u64::from(d.i[0]);
        let group = u64::from(d.i[4]);
        let rows = u64::from(d.i[2]);
        let padded = if prefill { u64::from(d.i[3]) } else { rows };
        let scale = f32::from_bits(d.fj[0]);
        let bytes = |slot: usize| blob.tensors.get(d.t[slot] as usize).map(|t| t.bytes);
        let extent = |slot: usize, cols: u64, count: u64| {
            cols.checked_mul(count)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|n| bytes(slot).is_some_and(|b| b >= n))
        };
        let declared =
            recurrent.and_then(|state| state.tensors.iter().find(|&&(h, _)| h == d.t[3] as usize));
        if channels == 0
            || channels % group != 0
            || d.i[1] != 4
            || rows == 0
            || padded < rows
            || !scale.is_finite()
            || scale <= 0.0
            || d.fj[2] != 0
            || (d.t[5] != TENSOR_NONE16 && (d.t[7] == TENSOR_NONE16 || !extent(5, channels, rows)))
            || (1..=7).any(|slot| d.t[slot] == d.t[0])
            || [1, 2, 4, 5, 6, 7].iter().any(|&slot| d.t[slot] == d.t[3])
            || !extent(0, channels, padded)
            || !extent(1, channels, rows)
            || !extent(2, channels, 4)
            || declared.is_none_or(|&(_, stride)| stride != channels * 6)
            || (!prefill && !extent(3, channels * 3, rows))
            || (!prefill && d.t[4] != TENSOR_NONE16 && !extent(4, 2, rows))
            || (d.t[6] != TENSOR_NONE16 && !extent(6, channels / group * 4, rows))
            || (d.t[7] != TENSOR_NONE16 && !extent(7, channels, rows))
        {
            return Err(RuntimeError::Rejected(
                "invalid recurrent residual conv operands".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn check_gdn_state_operands(
    prefill: &[&crate::asset::devblob::DevProg],
    recurrent: Option<&RecurrentState>,
) -> Result<()> {
    for inst in prefill
        .iter()
        .flat_map(|p| p.insts.iter())
        .filter(|i| i.op == DevOp::QwenGdnPrefill as u16)
    {
        let expected = u64::from(inst.i[2]) * u64::from(inst.i[3]) * u64::from(inst.i[4]) * 4;
        let declared = recurrent
            .and_then(|r| r.tensors.iter().find(|&&(h, _)| h == inst.t[6] as usize))
            .map(|&(_, stride)| stride);
        if declared != Some(expected) {
            return Err(RuntimeError::Rejected(format!(
                "GDN prefill state operand {} is not a declared recurrent buffer of stride {expected}",
                inst.t[6]
            )));
        }
    }
    Ok(())
}

/// The engine's recurrent state from the packet's section, validated against its tensor table
/// at `slots` physical slots. A packet carrying state-class tensors or the active-mask input
/// without the section predates the contract and is refused.
pub(super) fn recurrent_state_from(
    manifest: Option<&plow_asset::recurrent_state::Manifest>,
    tensors: &[crate::asset::devblob::DevTensor],
    slots: usize,
) -> Result<Option<RecurrentState>> {
    let Some(manifest) = manifest else {
        if let Some(tensor) = tensors
            .iter()
            .find(|t| t.name.starts_with("state.") || t.name == "in.active")
        {
            return Err(RuntimeError::Rejected(format!(
                "packet tensor {} needs a recurrent_state section; re-emit the packet with the current compiler",
                tensor.name
            )));
        }
        return Ok(None);
    };
    let facts = |handle: u16| {
        tensors
            .get(handle as usize)
            .map(|t| plow_asset::recurrent_state::TensorFacts {
                bytes: t.bytes,
                initialized: t.init.is_some(),
            })
    };
    manifest
        .validate(slots as u32, facts)
        .map_err(RuntimeError::Rejected)?;
    // A buffer the section omits would keep another request's history across slot reuse.
    if let Some((handle, tensor)) = tensors.iter().enumerate().find(|(handle, t)| {
        t.name.starts_with("state.")
            && !manifest
                .buffers
                .iter()
                .any(|b| usize::from(b.tensor) == *handle)
    }) {
        return Err(RuntimeError::Rejected(format!(
            "packet tensor {} (handle {handle}) is a state-class tensor the recurrent_state section does not declare",
            tensor.name
        )));
    }
    let view =
        |b: &plow_asset::recurrent_state::Buffer| (b.tensor as usize, u64::from(b.slot_bytes));
    Ok(Some(RecurrentState {
        active: manifest.active as usize,
        tensors: manifest.buffers.iter().map(view).collect(),
        initstate: manifest.prefill_initstate.as_ref().map(view),
        prefill_updates_state: manifest.prefill_updates_state,
    }))
}
