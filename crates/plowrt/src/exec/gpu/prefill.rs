use super::*;

impl GpuEngine {
    /// Whether packet-selected or legacy opt-in cross-request prefill is active.
    /// The mux routes all prefill through [`Self::prefill_batched`] and takes
    /// each request's first token from a decode step of its last prompt token.
    pub fn pf_batch_enabled(&self) -> bool {
        self.pf_batch.is_some()
    }

    pub fn prefill_turn(&self) -> usize {
        self.prefill_turn % self.batch.max(1)
    }

    pub fn advance_prefill_turn(&mut self, slot: usize) {
        self.prefill_turn = (slot + 1) % self.batch.max(1);
    }

    /// Largest prefill bucket's row count — the mux's per-launch token budget.
    pub fn pf_max_rows(&self) -> usize {
        self.prefill.last().map_or(0, |b| b.t as usize)
    }

    pub fn pf_request_max_rows(&self) -> usize {
        self.packed_prefill
            .as_ref()
            .and_then(|p| p.max_request_rows)
            .map_or_else(|| self.pf_max_rows(), |rows| rows as usize)
    }

    /// Rows a request writes per sliding stage of a packed launch (0: unstaged); media spans must
    /// not cross a stage boundary either.
    pub fn pf_stage_rows(&self) -> usize {
        self.packed_prefill
            .as_ref()
            .and_then(|p| p.stage_rows)
            .map_or(0, |rows| rows as usize)
    }

    /// Packed padding rows mask to slot -1 (the objects skip them) instead of continuing a
    /// request's rows.
    pub(super) fn packed_padding_limit(&self) -> Option<u32> {
        self.packed_prefill
            .as_ref()
            .and_then(|p| p.max_request_rows)
            .or(self
                .seg_pf
                .as_ref()
                .is_some_and(|sp| sp.masked_padding)
                .then(|| self.pf_max_rows() as u32))
    }

    /// Rows admission maps for a sequence of `total` = prompt + max_tokens rows: every row its
    /// launches can write, so the launch-time backstops never need a page admission did not
    /// take. Past `total` that is one decode quantum (a multistep launch or the lookahead step
    /// runs past the last kept token) and, only where padding is unmasked, the bucket pad a
    /// packed launch charges to one prefilling request.
    pub(super) fn admission_rows(&self, total: usize, prompt: usize) -> usize {
        admission_rows(
            total,
            prompt,
            crate::serve::policy::decode_k_capacity() as usize + 1,
            self.packed_padding_limit()
                .is_none()
                .then(|| self.pf_max_rows()),
            self.max_ctx,
        )
    }

    /// Pack budget for `avail` waiting prefill rows (PX-1 batched path), in
    /// rows. Delegates to [`Self::pick_prefill_bucket`] so the batched and
    /// serialized paths share ONE policy — the cost-aware pick that charges
    /// each launch its real weight-restream cost. It had its own copy of the
    /// minimize-padded-rows rule, which cascaded the same way: a 8190-row pack
    /// budgeted 4096 where `[8192]` is one launch with 2 rows of padding.
    ///
    /// Still keeps a cold 4.5k-row pack out of the ~45%-padded 8192 bucket:
    /// `[4096, tail]` stays cheaper than a single `[8192]` under the cost model.
    pub fn pf_pack_budget(&self, avail: usize) -> usize {
        if self.prefill.is_empty() {
            return 0;
        }
        self.prefill[self.pick_prefill_bucket(avail, usize::MAX)].t as usize
    }

    /// The rung a launch of `rows` rows runs: the smallest bucket holding them (the token batch's
    /// pick), the widest when none does. Not [`Self::pf_pack_budget`], which is the first launch of
    /// the cheapest cover and can be narrower than `rows` (4260 rows: 4160, then a tail).
    pub fn pf_cover_rows(&self, rows: usize) -> usize {
        cover_rung(self.prefill.iter().map(|b| b.t as usize), rows)
    }

    /// The prefill bucket ladder, ascending rows.
    pub fn pf_bucket_ladder(&self) -> Vec<usize> {
        self.prefill.iter().map(|b| b.t as usize).collect()
    }

    /// Rows to slice off a request with `rem` prefill rows still unsent, under per-launch
    /// `cap`. Plans the WHOLE remainder, so the slice lands on a rung that fills exactly
    /// instead of leaving a stranded tail: 8192 rows under a 4224 cap runs [4096, 4096]
    /// (no padding) where clamping to the cap first ran [4224, 3968->4096] (128 padded rows).
    pub fn pf_plan_slice(&self, rem: usize, cap: usize) -> usize {
        if self.prefill.is_empty() {
            return rem.min(cap);
        }
        let rung = self.prefill[self.pick_prefill_bucket(rem, cap)].t as usize;
        rem.min(cap).min(rung.max(1))
    }

    /// The CUDA arm as the backend-neutral step planner (`crate::sched::step`) sees it: one
    /// fair-split launch per tick under the widest bucket, every waiting request may join it
    /// and may be cut to fit, and under the unified token batch the decode rows ride along.
    /// The per-tick row cap itself (`pf_pack_budget` over the waiting rows, minus decode rows)
    /// is a bucket-cost decision this engine keeps, so it is handed to the planner as the
    /// tick cap rather than re-derived there.
    pub fn step_backend(&self) -> crate::sched::step::Backend {
        crate::sched::step::Backend {
            step_budget: u32::try_from(self.pf_max_rows()).unwrap_or(u32::MAX),
            packing: true,
            split_spans: true,
            decode_rows_join_prefill: false,
            span_policy: Some(crate::sched::prefill::SpanPolicy::Greedy),
        }
    }

    /// Bring up the `_pf` prefill object and upload every prefill bucket program.
    /// Port of the harness `prep_prog` for the prefill objects:
    /// upload tables, verify the single coarse segment, and precompute the
    /// per-chunk patch sites. Returns `Err` (prefill then disabled) if the cubin
    /// grid disagrees with `n_cu`, a bucket is segmented, or the GQ appendix is
    /// missing.
    pub(super) fn load_prefill(
        be: &Arc<CudaBackend>,
        pf: InterpImage,
        blob: &DevBlob,
        assets_dir: &Path,
        d_tens: u64,
        devp: &[DeviceMem],
        grid: u32,
        interp_tag: &str,
        segment_roles: Option<&SegmentRoles>,
        packed: Option<&plow_asset::packed_prefill::Manifest>,
        cublaslt_backend: Option<&cublaslt::ProjectionBackend>,
        moe_lt_shared: Option<Arc<moe_lt::MoeLt>>,
        light_pf: Option<KernelFn>,
        requirements: Option<&plow_asset::object_requirements::Manifest>,
        tp: rank::TpKernarg,
    ) -> Result<(
        KernelFn,
        u32,
        Module,
        Vec<PrefillBucket>,
        Option<SegPf>,
        u32,
    )> {
        let packed_requests = packed.is_some();
        let mut inferred_policy = crate::asset::devblob::SegmentClassPolicy::default();
        for program in blob.prefill_progs() {
            let policy = program.inferred_segment_policy();
            inferred_policy.pure_mode = inferred_policy.pure_mode.max(policy.pure_mode);
            inferred_policy.fa512_mode = inferred_policy.fa512_mode.max(policy.fa512_mode);
            inferred_policy.fa256_gqa2 |= policy.fa256_gqa2;
        }
        let config = crate::config::RuntimeConfig::get();
        if let Some(mode) = config.nv.pf_seg_pure.as_deref() {
            inferred_policy.pure_mode = match mode {
                "1" => 1,
                "fp8" => 2,
                "w8a16" => 3,
                _ => 0,
            };
        }
        if let Some(mode) = config.nv.pf_seg_fa512.as_deref() {
            inferred_policy.fa512_mode = match mode {
                "1" => 1,
                "all" => 2,
                _ => 0,
            };
        }
        if config.nv.pf_seg_fa256_gqa2 {
            inferred_policy.fa256_gqa2 = true;
        }
        let module = be.module_load(&pf.image)?;
        // The decode site checked the packet's declaration; this object runs the same regular
        // programs and must read their flag layout too.
        {
            use plow_asset::speech_flag_layout as layout;
            let used = layout::first_protected(
                blob.progs
                    .iter()
                    .flat_map(|p| &p.insts)
                    .map(|d| (d.op, d.fj[2], d.i)),
            );
            let have = be.module_global_u32(&module, layout::OBJECT_SYMBOL)?;
            let required = layout::required_layout(
                blob.progs
                    .iter()
                    .flat_map(|p| &p.insts)
                    .map(|d| (d.op, d.fj[2], d.i)),
            );
            layout::check(required, used, have)
                .map_err(|e| RuntimeError::Rejected(format!("prefill interpreter: {e}")))?;
        }
        if let Some(requirements) = requirements {
            check_object_requirements(be, &module, &requirements.prefill, "prefill interpreter")?;
        }
        check_norm_weight_offset(be, &module, blob)?;
        let needs_non_pow2 = packet_needs_non_pow2_kv_ring(blob);
        check_kv_ring_mod_abi(be, &module, needs_non_pow2, "prefill interpreter")?;
        Self::check_packet_pairing_suffix(be, &module, assets_dir, "_pf")?;
        if let Some(limit) = crate::config::RuntimeConfig::debug_max_inst() {
            be.module_global_set_u32(&module, "plow_debug_max_inst_pf", limit)?;
        }
        let kname = crate::config::RuntimeConfig::get()
            .nv
            .kernel_pf
            .clone()
            .unwrap_or(pf.entry);
        let f_pf = be.get_function(&module, &kname)?;

        // Same contract as decode: `--nv-smem-pf` / PLOW_NV_SMEM_PF override >
        // the cubin's own `plow_arena_bytes_pf` metadata > legacy default.
        let smem_pf: u32 = match crate::config::RuntimeConfig::get().nv.smem_pf {
            Some(v) => v,
            None => be
                .module_global_u32(&module, "plow_arena_bytes_pf")?
                .unwrap_or(SMEM_PF),
        };
        be.set_max_dynamic_smem(f_pf, smem_pf)?;

        // Fine-gated packets select the segmented pair from their own asset directory.
        // The bundle's own `objects/` (or an explicit `--pf-seg-dir`) holds its configured pair.
        let small_gemm_path = crate::config::RuntimeConfig::get()
            .nv
            .pf_seg_gemm_small
            .as_deref();
        let configured_seg_dir = crate::asset::serve::objects_dir(assets_dir);
        let suffix = if packed_requests { "pfpacked" } else { "pf" };
        let kv_suffix = if packed.is_some_and(|p| p.version == 2) {
            "_fp8kv"
        } else {
            ""
        };
        let bundled_segment_pair = ["seg", "gemm"].into_iter().all(|role| {
            assets_dir
                .join(format!(
                    "interp_{interp_tag}_{suffix}{role}{kv_suffix}.cubin"
                ))
                .is_file()
        });
        let segment_dir = configured_seg_dir.or_else(|| {
            (prefill_needs_segment_pair(blob, segment_roles)
                || (bundled_segment_pair && prefill_can_use_segment_pair(blob, segment_roles)))
            .then(|| assets_dir.to_path_buf())
        });
        if small_gemm_path.is_some() && segment_dir.is_none() {
            return Err(RuntimeError::Rejected(
                "PLOW_PF_SEG_GEMM_SMALL requires PLOW_PF_SEG_DIR".into(),
            ));
        }
        let mut fa_hd512_capability = None;
        let seg_pf = match segment_dir {
            Some(dir) => {
                if !packed_requests
                    && blob.progs.iter().flat_map(|p| &p.insts).any(|inst| {
                        inst.op == DevOp::HeadNormRopeFp8 as u16
                            || inst.op == DevOp::FlashPrefillFp8 as u16
                    })
                {
                    return Err(RuntimeError::Device(
                        "FP8-KV segmented prefill requires a compiled packed request contract"
                            .into(),
                    ));
                }
                let load = |file: &str,
                            sym: &str,
                            suffix: &str,
                            arena: &str|
                 -> Result<(Module, KernelFn, u32, u32)> {
                    let img = std::fs::read(dir.join(file)).map_err(|e| {
                        RuntimeError::Device(format!("segmented prefill object: read {file}: {e}"))
                    })?;
                    if let Some(pack) = packed {
                        pack.validate_object(|name| cubin::global_u32(&img, name))
                            .map_err(|e| RuntimeError::Rejected(format!("{file}: {e}")))?;
                    }
                    let m = be.module_load(&img)?;
                    check_norm_weight_offset(be, &m, blob)?;
                    check_kv_ring_mod_abi(be, &m, needs_non_pow2, file)?;
                    Self::check_packet_pairing_suffix(be, &m, assets_dir, suffix)?;
                    // Every object built from interp_sm120.cu carries its own suffixed copy of
                    // the instruction cap; only the decode module's copy was ever set, so a
                    // prefill fault could not be bisected. `e.inst` indexes the whole program
                    // and segments share it, so one N caps seg and gemm on the same scale.
                    if let Some(limit) = crate::config::RuntimeConfig::debug_max_inst() {
                        be.module_global_set_u32(
                            &m,
                            &format!("plow_debug_max_inst{suffix}"),
                            limit,
                        )?;
                    }
                    let f = be.get_function(&m, sym)?;
                    let sm = be.module_global_u32(&m, arena)?.unwrap_or(smem_pf);
                    be.set_max_dynamic_smem(f, sm)?;
                    let occ = be.occupancy_blocks_per_sm(f, BLOCK, sm as usize)?;
                    Ok((m, f, sm, occ * be.sm_count()))
                };
                let seg_file = format!("interp_{interp_tag}_{suffix}seg{kv_suffix}.cubin");
                let gemm_file = format!("interp_{interp_tag}_{suffix}gemm{kv_suffix}.cubin");
                let seg_sym_name = format!("interp_{interp_tag}_{suffix}seg");
                let gemm_sym_name = format!("interp_{interp_tag}_{suffix}gemm");
                let seg_sym = format!("_Z{}{}11PlowProgram", seg_sym_name.len(), seg_sym_name);
                let gemm_sym = format!("_Z{}{}11PlowProgram", gemm_sym_name.len(), gemm_sym_name);
                let seg_global_suffix = format!("_{suffix}seg");
                let gemm_global_suffix = format!("_{suffix}gemm");
                let seg_arena = format!("plow_arena_bytes{seg_global_suffix}");
                let gemm_arena = format!("plow_arena_bytes{gemm_global_suffix}");
                let (m1, f1, s1, g1) = load(&seg_file, &seg_sym, &seg_global_suffix, &seg_arena)?;
                let (m2, f2, s2, _g2unused) =
                    load(&gemm_file, &gemm_sym, &gemm_global_suffix, &gemm_arena)?;
                if inferred_policy.pure_mode == 3
                    && be.module_global_u32(
                        &m2,
                        &format!("plow_w8a16_gemm_abi{gemm_global_suffix}"),
                    )? != Some(1)
                {
                    return Err(RuntimeError::Rejected(format!(
                        "w8a16 segments require a compatible W8A16 GEMM object: {gemm_file}"
                    )));
                }
                // T31: the GEMM object may declare its own launch block size (384-thread ws).
                let gemm_block = format!("plow_block{gemm_global_suffix}");
                let blk2 = be.module_global_u32(&m2, &gemm_block)?.unwrap_or(BLOCK);
                let g2 = be.occupancy_blocks_per_sm(f2, blk2, s2 as usize)? * be.sm_count();
                let small_gemm = if let Some(path) = small_gemm_path {
                    if blk2 != 384 {
                        return Err(RuntimeError::Rejected(
                            "small GEMM selection requires a WS384 default GEMM object".into(),
                        ));
                    }
                    let img = std::fs::read(path).map_err(|e| {
                        RuntimeError::Device(format!("PLOW_PF_SEG_GEMM_SMALL: read {path}: {e}"))
                    })?;
                    if let Some(pack) = packed {
                        pack.validate_object(|name| cubin::global_u32(&img, name))
                            .map_err(RuntimeError::Rejected)?;
                    }
                    let module = be.module_load(&img)?;
                    let abi = be
                        .module_global_u32(
                            &module,
                            &format!("plow_gemm_shape_abi{gemm_global_suffix}"),
                        )?
                        .unwrap_or(0);
                    let block =
                        be.module_global_u32(&module, &format!("plow_block{gemm_global_suffix}"))?;
                    if !matches!(abi, 1 | 2 | 3 | 4)
                        || block != Some(if abi == 4 { 384 } else { BLOCK })
                    {
                        return Err(RuntimeError::Rejected(
                            "small GEMM object requires native BF16 TMA ABI 1-4 with its ABI block size"
                                .into(),
                        ));
                    }
                    let function = be.get_function(&module, &gemm_sym)?;
                    let smem = be
                        .module_global_u32(
                            &module,
                            &format!("plow_arena_bytes{gemm_global_suffix}"),
                        )?
                        .filter(|v| *v > 0)
                        .ok_or_else(|| {
                            RuntimeError::Rejected(
                                "small GEMM object is missing its shared-memory requirement".into(),
                            )
                        })?;
                    be.set_max_dynamic_smem(function, smem)?;
                    let block = block.expect("validated small GEMM block");
                    let grid =
                        be.occupancy_blocks_per_sm(function, block, smem as usize)? * be.sm_count();
                    if grid == 0 {
                        return Err(RuntimeError::Rejected(
                            "small GEMM object has no resident blocks".into(),
                        ));
                    }
                    tracing::info!(path, grid, smem, "experimental small GEMM object loaded");
                    Some(SegGemm {
                        abi,
                        function,
                        smem,
                        grid,
                        block,
                        _module: module,
                    })
                } else {
                    None
                };
                // Optional third object (T12): dedicated hd512 flash. Only loaded when the
                // file exists. Class 2 follows the packet (hd512 flash isolated -> mode 1);
                // `PLOW_PF_SEG_FA512=all` is the explicit hd256 extension. An hd256-capable object
                // no longer upgrades an unset knob to `all`, which re-classed a packet emitted for
                // `PLOW_SEG_FA512=1`.
                let fa_file = format!("interp_{interp_tag}_{suffix}fa{kv_suffix}.cubin");
                let fa = if dir.join(&fa_file).exists() {
                    let fa_sym_name = format!("interp_{interp_tag}_{suffix}fa");
                    let fa_sym = format!("_Z{}{}11PlowProgram", fa_sym_name.len(), fa_sym_name);
                    let fa_global_suffix = format!("_{suffix}fa");
                    let fa_arena = format!("plow_arena_bytes{fa_global_suffix}");
                    let (m3, f3, s3, g3) = load(&fa_file, &fa_sym, &fa_global_suffix, &fa_arena)?;
                    let hd256_capability =
                        be.module_global_u32(&m3, &format!("plow_fa_hd256{fa_global_suffix}"))?;
                    fa_hd512_capability =
                        be.module_global_u32(&m3, &format!("plow_fa_hd512{fa_global_suffix}"))?;
                    // PLOW_PF_SEG_FA512=all classes hd256 FlashPrefill onto this object too,
                    // but its hd256 arm exists only when built PLOW_BUILD_FA_HD256=1 —
                    // without it the dispatch hits a bare __trap(): LAUNCH_FAILED, poisoned
                    // context, dead engine, every request 503. Refuse the mismatch here, the
                    // way a missing object is already refused. Absent symbol = older cubin,
                    // unconstrained (same convention as plow_arena_bytes).
                    if inferred_policy.fa512_mode == 2
                        && hd256_capability == Some(0)
                        && config.nv.pf_seg_fa512.is_none()
                    {
                        inferred_policy.fa512_mode = 1;
                    }
                    if inferred_policy.fa512_mode == 2 && hd256_capability == Some(0) {
                        return Err(RuntimeError::Device(format!(
                            "PLOW_PF_SEG_FA512=all classes hd256 flash onto {fa_file}, but that \
                             object was built without its hd256 arm (PLOW_BUILD_FA_HD256=1) — \
                             it would trap on the first hd256 segment. Rebuild the object, or re-emit \
                             the packet with PLOW_SEG_FA512=1 (the runtime value must match it)."
                        )));
                    }
                    Some((m3, f3, s3, g3))
                } else {
                    None
                };
                let gqa2_file = format!("interp_{interp_tag}_{suffix}fa256_gqa2.cubin");
                let gqa2_explicit = config.nv.pf_seg_fa256_gqa2;
                let gqa2_packed = packed_requests && !packed.is_some_and(|p| p.version != 1);
                // The object is picked up automatically when it sits in the object dir, but
                // only for a packet it can serve: an unpacked prefill keeps its FA object (and
                // the policy is cleared below), where refusing would have killed engine load
                // for a file the operator never asked for. An explicit request still refuses.
                if inferred_policy.fa256_gqa2
                    && !gqa2_explicit
                    && !gqa2_packed
                    && dir.join(&gqa2_file).exists()
                {
                    tracing::warn!(
                        file = %gqa2_file,
                        "HD256/GQA2 object present but the packet has no packed BF16 KV metadata; \
                         sliding segments stay on the FA object"
                    );
                }
                let fa256_gqa2 = if inferred_policy.fa256_gqa2
                    && (gqa2_explicit || (gqa2_packed && dir.join(&gqa2_file).exists()))
                {
                    if !gqa2_packed {
                        return Err(RuntimeError::Rejected(
                            "HD256/GQA2 attention segmentation requires packed BF16 KV metadata"
                                .into(),
                        ));
                    }
                    let file = gqa2_file;
                    let sym_name = format!("interp_{interp_tag}_{suffix}fa");
                    let sym = format!("_Z{}{}11PlowProgram", sym_name.len(), sym_name);
                    let global_suffix = format!("_{suffix}fa");
                    let arena = format!("plow_arena_bytes{global_suffix}");
                    let (module, function, smem, grid) = load(&file, &sym, &global_suffix, &arena)?;
                    if be.module_global_u32(&module, "plow_attention_sm90_hd256_gqa2_abi")?
                        != Some(1)
                    {
                        return Err(RuntimeError::Rejected(format!(
                            "{file} is missing HD256/GQA2 attention ABI 1"
                        )));
                    }
                    Some((module, function, smem, grid))
                } else {
                    None
                };
                tracing::info!(
                    grid_flash = g1,
                    grid_gemm = g2,
                    smem_flash = s1,
                    smem_gemm = s2,
                    block_gemm = blk2,
                    fa512 = fa.is_some(),
                    fa256_gqa2 = fa256_gqa2.is_some(),
                    "segmented prefill pair loaded"
                );
                let (m_fa, fa512) = match fa {
                    Some((m3, f3, s3, g3)) => (Some(m3), Some((f3, s3, g3))),
                    None => (None, None),
                };
                let (m_fa256_gqa2, fa256_gqa2) = match fa256_gqa2 {
                    Some((module, function, smem, grid)) => {
                        (Some(module), Some((function, smem, grid)))
                    }
                    None => (None, None),
                };
                if fa512.is_none() {
                    inferred_policy.fa512_mode = 0;
                }
                if fa256_gqa2.is_none() {
                    inferred_policy.fa256_gqa2 = false;
                }
                let masked = plow_asset::packed_prefill::MASKED_PADDING_CAPABILITY;
                let masked_padding = be.module_global_u32(&m1, masked)? == Some(1)
                    && be.module_global_u32(&m2, masked)? == Some(1);
                let glu_quant_abi = be.module_global_u32(
                    &m1,
                    &format!("plow_glu_quant_cache_abi{seg_global_suffix}"),
                )?;
                let glu_quant_cached = if matches!(glu_quant_abi, Some(1 | 2)) {
                    Some(
                        be.get_function(&m1, &format!("plow_glu_quant_cached{seg_global_suffix}"))?,
                    )
                } else {
                    None
                };
                let glu_quant_cached_q = if glu_quant_cached.is_some()
                    && be.module_global_u32(
                        &m1,
                        &format!("plow_glu_quant_cache_q_abi{seg_global_suffix}"),
                    )? == glu_quant_abi
                {
                    Some(be.get_function(
                        &m1,
                        &format!("plow_glu_quant_cached_q{seg_global_suffix}"),
                    )?)
                } else {
                    None
                };
                let quant_cached_abi = be
                    .module_global_u32(&m1, &format!("plow_quant_cached_abi{seg_global_suffix}"))?;
                let quant_cached = if matches!(quant_cached_abi, Some(1 | 2)) {
                    Some(be.get_function(&m1, &format!("plow_quant_cached{seg_global_suffix}"))?)
                } else {
                    None
                };
                let norm_rms_abi =
                    be.module_global_u32(&m1, &format!("plow_norm_rms_pf_abi{seg_global_suffix}"))?;
                let norm_rms_pf = if matches!(norm_rms_abi, Some(1 | 2)) {
                    Some(be.get_function(&m1, &format!("plow_norm_rms_pf{seg_global_suffix}"))?)
                } else {
                    None
                };
                let rope_pf = if be
                    .module_global_u32(&m1, &format!("plow_rope_pf_abi{seg_global_suffix}"))?
                    == Some(1)
                {
                    Some(be.get_function(&m1, &format!("plow_rope_pf{seg_global_suffix}"))?)
                } else {
                    None
                };
                let sp = SegPf {
                    glu_quant_cached,
                    glu_quant_cached_q,
                    glu_quant_any_width: glu_quant_abi == Some(2),
                    quant_cached,
                    quant_any_width: quant_cached_abi == Some(2),
                    norm_rms_pf,
                    norm_rms_row_grid: norm_rms_abi == Some(2),
                    rope_pf,
                    masked_padding,
                    f_flash: f1,
                    smem_flash: s1,
                    grid_flash: g1,
                    f_gemm: f2,
                    smem_gemm: s2,
                    grid_gemm: g2,
                    block_gemm: blk2,
                    small_gemm,
                    fa512,
                    fa256_gqa2,
                    class_policy: inferred_policy,
                    _m_flash: m1,
                    _m_gemm: m2,
                    _m_fa512: m_fa,
                    _m_fa256_gqa2: m_fa256_gqa2,
                };
                Some(sp)
            }
            _ => None,
        };
        let seg_mode = seg_pf.is_some();

        let occ = be.occupancy_blocks_per_sm(f_pf, BLOCK, smem_pf as usize)?;
        let grid_pf = occ * be.sm_count();

        let upload_pod = |bytes: &[u8]| -> Result<DeviceMem> {
            let mem = be.alloc(0, bytes.len().max(4) as u64)?;
            if !bytes.is_empty() {
                be.upload(&mem, 0, bytes)?;
            }
            Ok(mem)
        };
        let mut buckets = Vec::new();
        // The decode route's owner when it has one (same stream; see its load).
        let mut moe_lt = moe_lt_shared;
        let attention_route = attention_gemm::object(assets_dir).is_some();
        for g in blob.prefill_progs() {
            // Wave-class segmented programs are legal exactly when the SegPf pair is
            // loaded: segments launch per class in order. Otherwise the coarse
            // single-segment contract holds as before.
            let program_index = blob
                .progs
                .iter()
                .position(|p| std::ptr::eq(p, g))
                .expect("prefill belongs to blob");
            let declared_roles =
                segment_roles.and_then(|r| Some((r.program(program_index)?, &r.objects)));
            let mut qwen_segments = qwen_prefill_segments(g, &blob.tensors)?;
            let qwen_ride_ops = qwen_ride_operands(g, &qwen_segments, &blob.tensors);
            let packet_segment_roles = if let Some((p, objects)) = declared_roles {
                if qwen_segments.is_empty() && !seg_mode {
                    qwen_segments = vec![None; p.roles.len()];
                }
                let selected = packet_role_segments_with(g, &p.roles, &blob.tensors, objects)?;
                tracing::info!(
                    program_index,
                    launches = p.roles.len(),
                    gemm_launches = selected.iter().filter(|&&x| x == 1).count(),
                    attention_launches = selected
                        .iter()
                        .filter(|&&role| {
                            matches!(
                                role,
                                plow_asset::segment_roles::PREFILL_ATTENTION
                                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                            )
                        })
                        .count(),
                    "packet segment roles loaded"
                );
                selected
            } else {
                Vec::new()
            };
            if fa_hd512_capability == Some(0)
                && !hd512_prefill_segments_have_role(g, &packet_segment_roles)
            {
                return Err(RuntimeError::Device(
                    "HD256-only segmented attention object requires every HD512 prefill segment \
                     to use the packet's HD512 attention role"
                        .into(),
                ));
            }
            let projection_segments =
                if packet_segment_roles.contains(&plow_asset::segment_roles::CUBLASLT) {
                    cublaslt::prefill_segments(g, &blob.tensors, &packet_segment_roles, interp_tag)?
                } else {
                    Vec::new()
                };
            let seg_class = if !qwen_segments.is_empty() {
                vec![4; qwen_segments.len()]
            } else if let Some(segmented) = seg_pf.as_ref() {
                g.seg_classes_with(segmented.class_policy)?
            } else {
                g.check_coarse_single_segment()?;
                Vec::new()
            };
            let mut segment_sites = vec![Vec::new(); seg_class.len()];
            for entry in &g.stream {
                if let Some(sites) = segment_sites.get_mut(entry.seg as usize) {
                    let site = (entry.inst as usize, g.insts[entry.inst as usize].op);
                    if !sites.contains(&site) {
                        sites.push(site);
                    }
                }
            }
            for sites in &mut segment_sites {
                sites.sort_unstable();
            }
            for (seg, &role) in packet_segment_roles.iter().enumerate() {
                if !matches!(
                    role,
                    plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                        | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
                ) && !plow_asset::segment_roles::is_generated(role)
                {
                    continue;
                }
                let [site] = segment_sites[seg].as_slice() else {
                    return Err(RuntimeError::Rejected(
                        "direct packet role requires one instruction per segment".into(),
                    ));
                };
                let inst = &g.insts[site.0];
                let lo = g.gq_seg_ofs[seg] as usize;
                let hi = g.gq_seg_ofs[seg + 1] as usize;
                let entries = &g.gq_stream[lo..hi];
                if entries.len() != grid_pf as usize
                    || entries.iter().enumerate().any(|(slice, entry)| {
                        entry.inst as usize != site.0
                            || entry.slice as usize != slice
                            || entry.flags & packet::dev::SE_XCTR != 0
                    })
                    || inst.blocks != grid_pf as u16
                {
                    return Err(RuntimeError::Rejected(
                        "direct packet role requires an exact ordered grid".into(),
                    ));
                }
                let px4_shape = (role
                    == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64)
                    .then(|| {
                        segment_roles
                            .and_then(|r| r.objects.get(&role))
                            .and_then(|object| object.attention_shape_or_legacy(role))
                    })
                    .flatten();
                if role == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                    && (site.1 != DevOp::FlashPrefill as u16
                        || inst.i[0] != g.t
                        || px4_shape.as_ref().is_none_or(|s| {
                            s.rows
                                .as_deref()
                                .is_none_or(|rows| !rows.contains(&inst.i[0]))
                                || inst.i[2..8] != [s.n_head, s.n_kv_head, 0, s.window, 512, 1]
                        })
                        || inst.t[5] == TENSOR_NONE16
                        || inst.t[6] != TENSOR_NONE16
                        || inst.fj[0] != 1.0f32.to_bits()
                        || inst.fj[1] == 0
                        || inst.fj[2] != u32::MAX)
                {
                    return Err(RuntimeError::Rejected(
                        "HD512 px4 direct role requires exact Gemma-4 geometry".into(),
                    ));
                }
                let generated_fp8 = segment_roles
                    .and_then(|r| r.objects.get(&role))
                    .and_then(|object| plow_asset::segment_roles::GeneratedAbi::parse(&object.abi))
                    .is_some_and(|abi| abi.fp8_kv());
                if plow_asset::segment_roles::is_generated(role)
                    && (if generated_fp8 {
                        site.1 != DevOp::FlashPrefillFp8 as u16
                            || inst.t[6] == TENSOR_NONE16
                            || inst.t[7] == TENSOR_NONE16
                    } else {
                        site.1 != DevOp::FlashPrefill as u16 || inst.t[6] != TENSOR_NONE16
                    } || inst.i[0] != g.t
                        || segment_roles
                            .and_then(|r| r.objects.get(&role))
                            .and_then(|object| object.attention.as_ref())
                            .is_none_or(|a| inst.i[6] != a.head_dim))
                {
                    return Err(RuntimeError::Rejected(
                        "generated direct role requires its catalog geometry".into(),
                    ));
                }
            }
            let small_gemm_segments = if seg_pf.as_ref().is_some_and(|s| s.small_gemm.is_some()) {
                let abi = seg_pf
                    .as_ref()
                    .and_then(|s| s.small_gemm.as_ref())
                    .expect("checked")
                    .abi;
                let selected = small_gemm_segments(g, &seg_class, abi)?;
                tracing::info!(
                    bucket = g.t,
                    selected = selected.iter().filter(|&&s| s).count(),
                    total = selected.len(),
                    "small GEMM segment selection"
                );
                selected
            } else {
                Vec::new()
            };
            let want_seg = if g.l2_domains != 0 {
                g.l2_domains as usize + 1
            } else if seg_mode || !qwen_segments.is_empty() {
                seg_class.len().max(1) + 1
            } else {
                2
            };
            if g.gq_stream.is_empty() || g.gq_seg_ofs.len() != want_seg {
                return Err(RuntimeError::Device(format!(
                    "prefill bucket T={} has no single-segment GQ appendix (n_seg bounds: {:?}) — \
                     recompile with `PLOW_UNISEG=1 plowc` (GQ-capable, single segment)",
                    g.t, g.gq_seg_ofs
                )));
            }
            g.check_gq_topological()?;

            let mut h_inst = g.insts.clone();
            for inst in &mut h_inst {
                if inst.op == DevOp::QwenGdnPrefill as u16 {
                    inst.op = DevOp::Nop as u16;
                }
            }
            let moe_segments = match config.nv.moe_pf_lt_min_rows() {
                Some(min_rows)
                    if g.t >= min_rows
                        && packet_segment_roles
                            .contains(&plow_asset::segment_roles::MOE_PREFILL_CUBLASLT) =>
                {
                    moe_lt::segments(g, &blob.tensors, &packet_segment_roles)?
                }
                _ => Vec::new(),
            };
            let moe_instructions = moe_lt::instructions(&moe_segments);
            // Only buckets that run the per-segment launch loop: the route replaces a launch.
            let mut attention_gemm_segments = if attention_route
                && g.t >= config.nv.pf_attn_gemm_min_rows
                && seg_mode
                && seg_class.len() > 1
                && qwen_segments.is_empty()
                && packet_kv_layout(&blob) == plow_asset::live_kv::LAYOUT_HEAD_MAJOR
            {
                let mut sites =
                    attention_gemm::sites(g, &blob.tensors, devp, blob.decode_prog()?.t as usize);
                // A generated role was selected at emit for exactly these segments.
                for (site, &role) in sites.iter_mut().zip(&packet_segment_roles) {
                    if plow_asset::segment_roles::is_generated(role) {
                        *site = None;
                    }
                }
                sites
            } else {
                Vec::new()
            };
            // The packet's declared library segments; their native role stays the fallback.
            let declared_library = declared_roles.map_or(&[][..], |(p, _)| &p.library[..]);
            // The declaration is validated whether or not the route runs.
            let lib_attention_segments = if declared_library.is_empty() {
                Vec::new()
            } else {
                let abi = declared_roles
                    .and_then(|(_, objects)| {
                        objects.get(&plow_asset::segment_roles::LIBRARY_PREFILL_ATTENTION)
                    })
                    .and_then(|o| plow_asset::segment_roles::LibraryAbi::parse(&o.abi))
                    .ok_or_else(|| {
                        RuntimeError::Rejected(format!(
                            "program {program_index}: declared library attention without a \
                             supported library object"
                        ))
                    })?;
                let layout = match abi.layout {
                    plow_asset::segment_roles::LibraryKvLayout::HeadMajor => {
                        plow_asset::live_kv::LAYOUT_HEAD_MAJOR
                    }
                    plow_asset::segment_roles::LibraryKvLayout::RowInterleaved => {
                        plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED
                    }
                };
                if packet_kv_layout(&blob) != layout {
                    return Err(RuntimeError::Rejected(format!(
                        "program {program_index}: declared library attention reads a KV layout \
                         the packet does not have"
                    )));
                }
                let mut sites = lib_attention::sites(
                    g,
                    &blob.tensors,
                    devp,
                    blob.decode_prog()?.t as usize,
                    &abi,
                );
                for (seg, site) in sites.iter_mut().enumerate() {
                    if !declared_library.contains(&(seg as u32)) {
                        *site = None;
                    }
                }
                if let Some(seg) = declared_library
                    .iter()
                    .find(|&&seg| sites.get(seg as usize).is_none_or(Option::is_none))
                {
                    return Err(RuntimeError::Rejected(format!(
                        "program {program_index}: declared library attention segment {seg} is \
                         not a library site"
                    )));
                }
                if !config.nv.pf_attn_library {
                    tracing::info!(
                        program_index,
                        "PLOW_PF_ATTN_LIBRARY=0: declared native roles run"
                    );
                    Vec::new()
                } else if !qwen_segments.is_empty() || (seg_mode && seg_class.len() > 1) {
                    // The Qwen chain launches segment by segment (or graph pieces cut at the
                    // library segments); other prefill needs the segmented path.
                    // The packet's selection wins over the runtime attention-GEMM knob.
                    for (gemm, site) in attention_gemm_segments.iter_mut().zip(&sites) {
                        if site.is_some() {
                            *gemm = None;
                        }
                    }
                    sites
                } else {
                    return Err(RuntimeError::Rejected(format!(
                        "program {program_index}: declared library attention needs segmented \
                         prefill (PLOW_PF_ATTN_LIBRARY=0 runs the native roles)"
                    )));
                }
            };
            // Lone norm / residual / GLU segments of the Lt-routed buckets: light launches.
            let light_segments = match light_pf {
                Some(_)
                    if !projection_segments.is_empty() && seg_mode && qwen_segments.is_empty() =>
                {
                    let library: Vec<Option<usize>> = (0..g.gq_seg_ofs.len().saturating_sub(1))
                        .map(|seg| {
                            projection_segments
                                .get(seg)
                                .copied()
                                .flatten()
                                .map(|p| p.instruction)
                                .or(attention_gemm_segments
                                    .get(seg)
                                    .copied()
                                    .flatten()
                                    .map(|site| site.instruction))
                                .or(lib_attention_segments
                                    .get(seg)
                                    .copied()
                                    .flatten()
                                    .map(|site| site.instruction))
                        })
                        .collect();
                    cublaslt::prefill_light_segments(g, &library)
                }
                _ => Vec::new(),
            };
            let cached_quant_function = seg_pf.as_ref().and_then(|sp| sp.glu_quant_cached);
            let cached_quant_segments =
                if cached_quant_function.is_some() && seg_mode && qwen_segments.is_empty() {
                    cublaslt::prefill_glu_quant_segments(
                        g,
                        seg_pf.as_ref().is_some_and(|sp| sp.glu_quant_any_width),
                    )
                    .into_iter()
                    .filter(|(seg, _)| packet_role_index(&packet_segment_roles, *seg).is_none())
                    .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
            let plain_quant_function = seg_pf.as_ref().and_then(|sp| sp.quant_cached);
            let plain_quant_segments =
                if plain_quant_function.is_some() && seg_mode && qwen_segments.is_empty() {
                    cublaslt::prefill_plain_quant_segments(
                        g,
                        seg_pf.as_ref().is_some_and(|sp| sp.quant_any_width),
                    )
                    .into_iter()
                    .filter(|(seg, _)| packet_role_index(&packet_segment_roles, *seg).is_none())
                    .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
            let norm_rms_function = seg_pf.as_ref().and_then(|sp| sp.norm_rms_pf);
            let norm_rms_segments =
                if norm_rms_function.is_some() && seg_mode && qwen_segments.is_empty() {
                    cublaslt::prefill_norm_rms_segments(g)
                        .into_iter()
                        .filter(|(seg, _)| packet_role_index(&packet_segment_roles, *seg).is_none())
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
            // The Qwen3.5 chain's pointwise segments as light launches (`PLOW_GDN_LIGHT_OCC`
            // blocks per SM each) of `plow_<arch>_light_pf`, which lives in the DECODE object
            // (`light_pf`) and instantiates the prefill fast paths. Buckets below 1024 rows, and
            // a grid reaching the rows, keep the windows: QwenRmsNorm picks its reduction by rows
            // vs grid, and the light outputs must stay the window's. Chosen here so the waits
            // rewrite below names them: a light launch signals no counter, so its consumers'
            // gates must drop to stream order or the next window spins forever.
            let qwen_light_grid = crate::config::RuntimeConfig::get()
                .nv
                .gdn_light_occ
                .saturating_mul(blob.n_cu);
            let has_qwen_rms = g.insts.iter().any(|d| d.op == DevOp::QwenRmsNorm as u16);
            let qwen_light_pf = light_pf.filter(|_| {
                !qwen_segments.is_empty()
                    && qwen_light_grid > 0
                    && if has_qwen_rms {
                        g.t >= 1024 && qwen_light_grid < g.t
                    } else {
                        g.t >= 128
                    }
            });
            let qwen_light = match qwen_light_pf {
                Some(_) => {
                    let library: Vec<Option<usize>> = (0..g.gq_seg_ofs.len().saturating_sub(1))
                        .map(|seg| {
                            (projection_segments.get(seg).is_some_and(Option::is_some)
                                || qwen_segments.get(seg).is_some_and(Option::is_some)
                                || packet_role_index(&packet_segment_roles, seg).is_some())
                            .then_some(0)
                        })
                        .collect();
                    cublaslt::qwen_light_segments(g, &library, false, None)
                }
                None => Vec::new(),
            };
            let rope_function = seg_pf.as_ref().and_then(|sp| sp.rope_pf);
            let rope_segments = if rope_function.is_some() && seg_mode && qwen_segments.is_empty() {
                cublaslt::prefill_rope_segments(g)
                    .into_iter()
                    .filter(|(seg, _)| packet_role_index(&packet_segment_roles, *seg).is_none())
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let light_instructions: Vec<(usize, usize)> = light_segments
                .iter()
                .chain(&qwen_light)
                .flat_map(|(seg, insts)| insts.iter().map(move |&i| (*seg, i)))
                .chain(
                    cached_quant_segments
                        .iter()
                        .chain(&plain_quant_segments)
                        .chain(&norm_rms_segments)
                        .chain(&rope_segments)
                        .flat_map(|(seg, insts)| insts.iter().map(move |&i| (*seg, i))),
                )
                .chain(moe_instructions.iter().copied())
                .collect();
            let cublaslt_waits = if projection_segments.is_empty()
                && cached_quant_segments.is_empty()
                && plain_quant_segments.is_empty()
                && norm_rms_segments.is_empty()
                && rope_segments.is_empty()
                && moe_instructions.is_empty()
                && qwen_light.is_empty()
                && attention_gemm_segments.iter().all(Option::is_none)
                && lib_attention_segments.iter().all(Option::is_none)
            {
                None
            } else {
                // Library launches do not signal counters: their consumers rely on stream order.
                // This must cover the attention-GEMM sites even with no Lt projections: naming
                // none of them leaves their consumers waiting on a counter a library launch never
                // signals, and the prefill spins forever holding the GPU. That is reachable only
                // as (native dense) x (t >= pf_attn_gemm_min_rows), which is why it survived.
                let library: Vec<Option<usize>> = (0..g.gq_seg_ofs.len().saturating_sub(1))
                    .map(|seg| {
                        projection_segments
                            .get(seg)
                            .copied()
                            .flatten()
                            .map(|p| p.instruction)
                            .or(attention_gemm_segments
                                .get(seg)
                                .copied()
                                .flatten()
                                .map(|site| site.instruction))
                            .or(lib_attention_segments
                                .get(seg)
                                .copied()
                                .flatten()
                                .map(|site| site.instruction))
                    })
                    .collect();
                Some(cublaslt::ordered_waits_for(
                    g,
                    &library,
                    &light_instructions,
                )?)
            };
            let cublaslt_segments = if projection_segments.is_empty() {
                Vec::new()
            } else {
                cublaslt::prepare_routes(
                    cublaslt_backend.ok_or_else(|| {
                        RuntimeError::Rejected(
                            "cuBLASLt prefill roles require the BF16 library backend".into(),
                        )
                    })?,
                    None,
                    projection_segments,
                    &mut h_inst,
                    devp,
                    None,
                    config.nv.lt_pair,
                    false,
                    &[],
                    None,
                    None,
                    &[],
                    &[],
                )?
            };
            let seg_dir = crate::asset::serve::objects_dir(assets_dir);
            let mut moe_lt_segments = Vec::new();
            for segment in &moe_segments {
                let route = match segment {
                    Some(segment) => {
                        if moe_lt.as_ref().is_none_or(|owner| !owner.fits(segment)) {
                            let lt = match cublaslt_backend {
                                Some(cublaslt::ProjectionBackend::Lt(lt)) => Arc::clone(lt),
                                _ => crate::device::cuda::lt::Lt::load(be, Some(assets_dir))?,
                            };
                            let directories: Vec<&Path> =
                                seg_dir.as_deref().into_iter().chain([assets_dir]).collect();
                            moe_lt = Some(moe_lt::MoeLt::load(
                                be,
                                &lt,
                                &directories,
                                interp_tag,
                                segment,
                                0,
                            )?);
                        }
                        let owner = moe_lt.as_ref().expect("loaded above");
                        Some(owner.route(segment, &mut h_inst, devp)?)
                    }
                    None => None,
                };
                moe_lt_segments.push(route);
            }
            if !moe_instructions.is_empty() {
                tracing::info!(
                    bucket = g.t,
                    layers = moe_instructions.len() / 2,
                    "MoE prefill experts routed to cuBLASLt grouped matmuls"
                );
            }
            let waits = cublaslt_waits.as_deref().unwrap_or(&g.waits);
            // Every launch path of a multi-segment bucket runs its segments as ordered launches.
            let gates = (config.nv.pf_segment_gates
                && seg_mode
                && seg_class.len() > 1
                && qwen_segments.is_empty())
            .then(|| segment_gates::segment_local(g, waits))
            .flatten();
            if let Some(gates) = &gates {
                tracing::debug!(
                    bucket = g.t,
                    dropped_waits = gates.dropped_waits,
                    dropped_succs = gates.dropped_succs,
                    "prefill gates across segment boundaries dropped"
                );
            }
            let d_inst = upload_pod(pod_bytes(&h_inst))?;
            let d_stream = upload_pod(pod_bytes(gates.as_ref().map_or(&g.stream, |x| &x.stream)))?;
            let d_sofs = upload_pod(pod_bytes(&g.stream_ofs))?;
            let d_slen = upload_pod(pod_bytes(&g.stream_len))?;
            let d_waits = upload_pod(pod_bytes(gates.as_ref().map_or(waits, |x| &x.waits)))?;
            let d_succs = upload_pod(pod_bytes(gates.as_ref().map_or(&g.succs, |x| &x.succs)))?;
            let d_gq_stream = upload_pod(pod_bytes(
                gates.as_ref().map_or(&g.gq_stream, |x| &x.gq_stream),
            ))?;
            let d_gq_seg = upload_pod(pod_bytes(&g.gq_seg_ofs))?;
            // Combined counter/cursor slab (plan: counter improvements #1):
            // the bucket's own GQ cursor sits at its counter block's tail, so
            // ONE fill re-arms both and no cursor is shared with the decode
            // program or other buckets. `ctr_bytes` is the full reset size.
            // ONE CURSOR LINE PER GQ SEGMENT: an L2-placed blob (PLOW_NV_PLACE)
            // carries P per-domain windows in gq_seg_ofs, and the placed
            // interpreter fetch-adds PLOW_CTR(gq_cursor, domain) — sizing for a
            // single line would put domains 1..P-1 past the allocation.
            let ctr_only = g.n_counter as usize * CTR_STRIDE as usize * 4;
            let cursor_off = ctr_only.max(4);
            let cursor_lines = g.gq_seg_ofs.len().saturating_sub(1).max(1);
            let ctr_bytes = cursor_off + cursor_lines * CTR_STRIDE as usize * 4;
            let (d_ctr, [counter_view, cursor_view]) =
                slab_carve(be, [cursor_off, cursor_lines * CTR_STRIDE as usize * 4])?;

            let kernarg = DevProgram {
                insts: d_inst.base,
                stream: d_stream.base,
                stream_ofs: d_sofs.base,
                stream_len: d_slen.base,
                waits: d_waits.base,
                succs: d_succs.base,
                counters: counter_view.base,
                tensors: d_tens,
                trace: 0,
                cur_seg: 0,
                l2_domains: 0,
                hier_base: 0,
                n_seg: seg_class.len().max(1) as u32,
                gq_stream: d_gq_stream.base,
                gq_seg_ofs: d_gq_seg.base,
                gq_cursor: cursor_view.base,
                xctr: tp.xctr,
                peer_scratch: tp.peer_scratch,
                rank: tp.rank,
                n_gpu: tp.n_gpu,
                seg_ofs: 0,
                prefill_spans: 0,
                prefill_parked: 0,
                n_prefill_spans: 0,
                n_prefill_rows: 0,
                token_batch: 0,
            };

            // Precompute the per-chunk patch sites (harness inner loop): KV-write
            // HeadNormRope (j[0]!=0), FlashPrefill, the M==1 lm_head GEMM, and
            // (PX-1 batched mode) the FlashMerge sites to neuter.
            let (mut rope, mut flash, mut lmhead, mut merge) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            // fp8-KV packets emit the Fp8 TWINS of these opcodes. They carry the
            // SAME operands at the same indices (rope: i[3]=out_row0,
            // fj[1]=out_stride; flash: i[1]=seq_kv, i[4]=q_pos0 — see the
            // HEADNORM_ROPE_FP8 / FLASH_PREFILL_FP8 arms in interp_sm120.cu), so
            // they need the IDENTICAL per-chunk patch. Matching only the bf16
            // opcodes left every fp8 chunk after the first writing its KV at
            // row 0 and reading with q_pos0=0 — a silent wrong answer for any
            // prompt long enough to need a second prefill launch (measured: a
            // single-launch prompt is correct, 8192+2048 is not), and a prefill
            // that also LOOKS 1.75x faster because the flash never grows past
            // the first chunk's keys (PX-17 measured exactly that on main).
            let mut fp8_kv = false;
            let mut moe_rows = Vec::new();
            let mut qwen_conv = Vec::new();
            let mut qwen_rope = Vec::new();
            for (ix, inst) in g.insts.iter().enumerate() {
                if (inst.op == DevOp::QwenGdnConvPrefill as u16 && inst.i[2] == g.t)
                    || (inst.op == DevOp::Qwen4Ple as u16 && inst.i[5] == 2 && inst.i[2] == g.t)
                    || (inst.op == DevOp::Qwen4Qsa as u16
                        && inst.i[5] == 1
                        && inst.i[4] == 1
                        && inst.i[2] == g.t)
                {
                    qwen_conv.push(ix);
                }
                if inst.op == DevOp::QwenHeadNormRope as u16 && inst.i[4] != 0 {
                    qwen_rope.push(ix);
                }
                if matches!(
                    DevOp::from_u16(inst.op),
                    Some(
                        DevOp::MoeRouterGemmaPf
                            | DevOp::MoeAlignGemmaPf
                            | DevOp::MoeCombineNormGemmaPf
                            | DevOp::MoeRouterTopkPf
                            | DevOp::MoeCombinePf
                    )
                ) {
                    if let Some(crate::exec::kvrow::RowField::Rows(f)) =
                        crate::exec::kvrow::prefill_row_field(inst.op)
                    {
                        // Same guard as `rebase_chunk_rows`: only a field that IS the bucket width.
                        if inst.i[f] == g.t {
                            moe_rows.push((ix, f));
                        }
                    }
                }
                if (inst.op == DevOp::HeadNormRope as u16
                    || inst.op == DevOp::HeadNormRopeFp8 as u16)
                    && inst.fj[1] != 0
                {
                    fp8_kv |= inst.op == DevOp::HeadNormRopeFp8 as u16;
                    rope.push(ix);
                } else if inst.op == DevOp::FlashPrefill as u16
                    || inst.op == DevOp::FlashPrefillFp8 as u16
                {
                    fp8_kv |= inst.op == DevOp::FlashPrefillFp8 as u16;
                    flash.push(ix);
                } else if inst.op == DevOp::FlashMerge as u16 {
                    merge.push(ix);
                } else if (inst.op == DevOp::Gemm as u16
                    || inst.op == DevOp::GemmSmall as u16
                    || inst.op == DevOp::GemmMed as u16)
                    && inst.i[0] == 1
                {
                    lmhead.push(ix);
                } else if inst.op == DevOp::Gemv as u16
                    && inst.i[0] == 1
                    && g.t > 1
                    && inst.i[4] == g.t - 1
                {
                    // Qwen3.5 prefill head (devgen qwen35.rs): one GEMV row at the bucket's
                    // last row. A padded chunk must read its last REAL row instead.
                    lmhead.push(ix);
                }
            }

            let mut light_routes: Vec<Option<cublaslt::LightRoute>> = Vec::new();
            if let Some(function) = light_pf {
                for (seg, insts) in &light_segments {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::prefill_light_route(
                        be, function, kernarg, g, insts,
                    ));
                }
            }
            if let Some(function) = qwen_light_pf {
                let qsa_pf = moe_lt.as_ref().and_then(|m| m.qwen4_qsa_pf());
                let qsa_idx_pf = moe_lt.as_ref().and_then(|m| m.qwen4_qsa_idx_pf());
                let qsa_topk_pf = moe_lt.as_ref().and_then(|m| m.qwen4_qsa_topk_pf());
                let pf_route_align = moe_lt.as_ref().and_then(|m| m.qwen4_pf_route_align());
                for (seg, insts) in &qwen_light {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::qwen_light_route(
                        be,
                        function,
                        kernarg,
                        g,
                        insts,
                        qwen_light_grid,
                        qsa_pf,
                        qsa_idx_pf,
                        qsa_topk_pf,
                        pf_route_align,
                    ));
                }
                tracing::info!(
                    route = "qwen-light",
                    bucket = g.t,
                    segments = qwen_light.len(),
                    instructions = qwen_light.iter().map(|(_, i)| i.len()).sum::<usize>(),
                    grid = qwen_light_grid,
                    "Qwen prefill pointwise segments as light launches"
                );
            }
            if let Some(function) = cached_quant_function {
                for (seg, insts) in &cached_quant_segments {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::prefill_glu_quant_route(
                        be,
                        function,
                        seg_pf.as_ref().and_then(|sp| sp.glu_quant_cached_q),
                        kernarg,
                        g,
                        insts,
                    ));
                }
                if !cached_quant_segments.is_empty() {
                    tracing::info!(
                        bucket = g.t,
                        segments = cached_quant_segments.len(),
                        "prefill cached GLU quant routes"
                    );
                }
            }
            if let Some(function) = plain_quant_function {
                for (seg, insts) in &plain_quant_segments {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::prefill_glu_quant_route(
                        be, function, None, kernarg, g, insts,
                    ));
                }
            }
            if let Some(function) = norm_rms_function {
                for (seg, insts) in &norm_rms_segments {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::prefill_norm_rms_route(
                        be,
                        function,
                        kernarg,
                        g,
                        insts,
                        seg_pf.as_ref().is_some_and(|sp| sp.norm_rms_row_grid),
                    ));
                }
                if !norm_rms_segments.is_empty() {
                    tracing::info!(
                        bucket = g.t,
                        segments = norm_rms_segments.len(),
                        "prefill NormResidual+RmsNorm routes"
                    );
                }
            }
            if let Some(function) = rope_function {
                for (seg, insts) in &rope_segments {
                    if light_routes.len() <= *seg {
                        light_routes.resize_with(seg + 1, || None);
                    }
                    light_routes[*seg] = Some(cublaslt::prefill_rope_route(
                        be, function, kernarg, g, insts,
                    ));
                }
                if !rope_segments.is_empty() {
                    tracing::info!(
                        bucket = g.t,
                        segments = rope_segments.len(),
                        "prefill HeadNormRope routes"
                    );
                }
            }
            if !light_segments.is_empty() {
                tracing::info!(
                    bucket = g.t,
                    segments = light_segments.len(),
                    "prefill light segments"
                );
            }
            let stage_of = if packed.is_some_and(|p| p.stage_rows.is_some()) {
                plow_asset::packed_prefill::stage_map(&g.insts)
            } else {
                Vec::new()
            };
            let stages = stage_of
                .iter()
                .flatten()
                .map(|&k| usize::from(k) + 1)
                .max()
                .unwrap_or(0);
            let qsa_dense_limit = g
                .insts
                .iter()
                .find(|inst| {
                    inst.op == DevOp::Qwen4Qsa as u16
                        && inst.i[5] == 4
                        && inst.i[4] == 1
                        && inst.i[7] > 0
                })
                .map(|inst| (inst.i[7] + 1).saturating_mul(4).saturating_sub(1));
            buckets.push(PrefillBucket {
                t: g.t,
                stage_of,
                stages,
                seg_class: seg_class.clone(),
                segment_sites,
                segment_gq_lo: g.gq_seg_ofs.iter().copied().take(seg_class.len()).collect(),
                small_gemm_segments,
                qwen_segments,
                qwen_ride_ops,
                packet_segment_roles,
                cublaslt_segments,
                light_segments: light_routes,
                moe_lt_segments,
                attention_gemm_segments,
                lib_attention_segments,
                kernarg,
                d_inst,
                h_inst,
                inst_range: prefill_patch_range(
                    rope.iter()
                        .chain(&flash)
                        .chain(&lmhead)
                        .chain(&merge)
                        .chain(&qwen_conv)
                        .chain(&qwen_rope)
                        .copied(),
                ),
                rope_sites: rope,
                flash_sites: flash,
                lmhead_sites: lmhead,
                merge_sites: merge,
                moe_row_sites: moe_rows,
                moe_rows: g.t,
                qwen_conv_sites: qwen_conv,
                qwen_rope_sites: qwen_rope,
                qsa_dense_limit,
                fp8_kv,
                batch_patched: false,
                d_ctr,
                ctr_bytes,
                _tables: vec![
                    d_stream,
                    d_sofs,
                    d_slen,
                    d_waits,
                    d_succs,
                    d_gq_stream,
                    d_gq_seg,
                ],
            });
        }
        if buckets.is_empty() {
            return Err(RuntimeError::Device(
                "blob has no prefill buckets (only the T=1 decode program)".into(),
            ));
        }
        // Only complete segmented chains avoid launching f_pf at the decode grid.
        if grid_pf != grid
            && grid != 2 * grid_pf
            && !buckets.iter().all(|b| {
                uses_segmented_prefill(
                    seg_mode,
                    !b.qwen_segments.is_empty(),
                    b.seg_class.len(),
                    &b.packet_segment_roles,
                )
            })
        {
            return Err(RuntimeError::Device(format!(
                "prefill grid {grid_pf} ({occ}/SM × {} SMs) != decode grid {grid} (n_cu {}) — \
                 ordinary prefill launches must share the decode grid",
                be.sm_count(),
                blob.n_cu
            )));
        }
        buckets.sort_by_key(|b| b.t);
        Ok((f_pf, smem_pf, module, buckets, seg_pf, grid_pf))
    }

    /// Consume the whole prompt for slot `b` through the prefill bucket chain
    /// (chunked per the largest bucket), leaving slot `b`'s KV cache built to
    /// `prompt.len()` rows and `in.ids[0]` holding the first generated token —
    /// the exact postcondition of the decode-only consumption loop, so
    /// `step_slots()` continues from here unchanged. Port of
    /// `gemma4_sm120_chat.cu`'s `PLOW_PREFILL=1` path.
    ///
    /// The prefill programs address the KV cache slot-relative (the legacy
    /// single-ring headnorm/flash formulas), so for `b > 0` the `kv.*` entries
    /// of the tensor table are repointed at slot `b`'s ring for the duration
    /// of the chunk chain, then restored to the batch-major bases the decode
    /// program expects. Serialized per slot — the engine mutex already makes
    /// prefill and decode mutually exclusive.
    ///
    /// Requires `begin_slot()` to have validated the sequence budget first.
    pub fn prefill_slot(&mut self, b: usize, prompt: &[u32]) -> Result<u32> {
        let r = self.prefill_slot_unchecked(b, prompt);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn prefill_slot_unchecked(&mut self, b: usize, prompt: &[u32]) -> Result<u32> {
        loop {
            match self.prefill_chunk(b, prompt, usize::MAX)? {
                PrefillStep::Done(tok) => return Ok(tok),
                PrefillStep::Progress(_) => {}
            }
        }
    }

    /// Advance slot `b`'s prefill by ONE chunk (bucket capped at `cap` rows —
    /// the serve-layer interleave bound; `usize::MAX` = uncapped). The frontier
    /// lives in `pos[b]` (`begin_slot` resets it to 0), which also keeps the
    /// batched-decode unfed-row garbage KV write landing in exactly the row
    /// the next chunk overwrites — so decode ticks may interleave between
    /// chunks without corrupting the partially-built cache. On the final chunk
    /// the first generated token is read back (`PrefillStep::Done`), the exact
    /// postcondition of the whole-prompt [`Self::prefill_slot`].
    /// MoE ragged tail (see `PrefillBucket::moe_row_sites`): point the bucket's MoE row operands
    /// at `rows` real rows and enqueue that window on the engine stream, ahead of the launch.
    /// `PLOW_RAGGED_CHUNK=0` keeps the padded bucket width (the control arm).
    /// Qwen3.5 conv prefill sites of a packed launch: `i[2]` = the real rows, `i[3]` = the bucket.
    pub(super) fn patch_qwen_conv(&mut self, bi: usize, rows: u32) -> Result<()> {
        let sz = std::mem::size_of::<DevInst64>();
        let b = &mut self.prefill[bi];
        if b.qwen_conv_sites.is_empty() {
            return Ok(());
        }
        for &ix in &b.qwen_conv_sites {
            b.h_inst[ix].i[2] = rows;
            if b.h_inst[ix].op != DevOp::Qwen4Qsa as u16 {
                b.h_inst[ix].i[3] = b.t;
            }
        }
        let lo = *b.qwen_conv_sites.iter().min().expect("non-empty");
        let hi = *b.qwen_conv_sites.iter().max().expect("non-empty") + 1;
        // SAFETY: h_inst lives on self past the launch's stream synchronize.
        unsafe {
            self.be.memcpy_htod_async(
                b.d_inst.base + (lo * sz) as u64,
                pod_bytes(&b.h_inst[lo..hi]),
                &self.stream,
            )
        }
    }

    pub(super) fn patch_moe_rows(&mut self, bi: usize, rows: u32) -> Result<()> {
        let sz = std::mem::size_of::<DevInst64>();
        let b = &mut self.prefill[bi];
        let rows = if RuntimeConfig::get().amd.ragged_chunk {
            rows
        } else {
            b.t
        };
        if b.moe_row_sites.is_empty() || b.moe_rows == rows {
            return Ok(());
        }
        for &(ix, f) in &b.moe_row_sites {
            b.h_inst[ix].i[f] = rows;
        }
        b.moe_rows = rows;
        let lo = b.moe_row_sites.first().expect("non-empty").0;
        let hi = b.moe_row_sites.last().expect("non-empty").0 + 1;
        // SAFETY: h_inst lives on self past the launch's stream synchronize.
        unsafe {
            self.be.memcpy_htod_async(
                b.d_inst.base + (lo * sz) as u64,
                pod_bytes(&b.h_inst[lo..hi]),
                &self.stream,
            )
        }
    }

    pub fn prefill_chunk(&mut self, b: usize, prompt: &[u32], cap: usize) -> Result<PrefillStep> {
        let r = self.prefill_chunk_unchecked(b, prompt, cap);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn prefill_chunk_unchecked(
        &mut self,
        b: usize,
        prompt: &[u32],
        cap: usize,
    ) -> Result<PrefillStep> {
        // Unpacked, a staged bucket writes every stage at once: hold the chunk to one stage.
        let cap = cap.min(
            self.packed_prefill
                .as_ref()
                .and_then(|p| p.stage_rows)
                .map_or_else(|| self.pf_request_max_rows(), |rows| rows as usize),
        );
        let Some(f_pf) = self.f_pf else {
            return Err(RuntimeError::Rejected("prefill object not loaded".into()));
        };
        if self.prefill.is_empty() {
            return Err(RuntimeError::Rejected("no prefill buckets".into()));
        }
        // Batched mode owns the bucket instruction streams (t5/t6/merge are
        // patched to the batched contract) — the serialized chunk path must
        // never launch against them.
        if self.pf_batch.is_some() && self.packed_prefill.is_none() {
            return Err(RuntimeError::Rejected(
                "packed prefill: serialized prefill_chunk disabled — use prefill_batched".into(),
            ));
        }
        if b >= self.batch {
            return Err(RuntimeError::Rejected(format!(
                "slot {b} out of range (engine batch {})",
                self.batch
            )));
        }
        let n = prompt.len();
        if n == 0 {
            return Err(RuntimeError::Rejected("empty prompt".into()));
        }
        if n > self.max_ctx {
            return Err(RuntimeError::ContextLength(format!(
                "prompt {n} exceeds the compiled context {}",
                self.max_ctx
            )));
        }
        // VMM: first chunk of a fresh sequence consults the prefix cache —
        // a hit shares the whole-block prefix and moves the frontier there.
        if self.pos[b] == 0 && self.vmm_prefix_enabled() && !self.prefix_attach_off[b] {
            self.attach_prompt(b, prompt)?;
        }
        let c0 = self.pos[b] as usize;
        debug_assert!(c0 < n, "prefill_chunk past the prompt end");
        let cap = self.state_capture_cap(b, prompt, c0, cap);

        if self
            .packed_prefill
            .as_ref()
            .is_some_and(|p| p.kv_scratch.is_some())
        {
            if self.pf_batch.is_none() {
                return Err(RuntimeError::Rejected(
                    "kv_scratch prefill requires packed prefill (pf_batch)".into(),
                ));
            }
            let real = (n - c0).min(cap);
            if c0 + real < n {
                self.prefill_batched_unchecked(&[PfBatchReq {
                    slot: b,
                    prompt,
                    c0,
                    len: real,
                }])?;
                if self.vmm_prefix_enabled() {
                    let br = self
                        .vmm
                        .as_ref()
                        .and_then(|v| v.kv.as_ref())
                        .map(|kv| kv.block_rows())
                        .unwrap_or(32);
                    let prev_blocks = c0 as u32 / br;
                    let new_blocks = (c0 + real) as u32 / br;
                    if new_blocks > prev_blocks {
                        let chunk_boundary = new_blocks * br;
                        self.record_prompt_prefix(b, prompt, chunk_boundary as usize);
                        self.vmm_publish(b, chunk_boundary);
                    }
                }
                return Ok(PrefillStep::Progress(c0 + real));
            }
            if n - c0 > 1 {
                self.prefill_batched_unchecked(&[PfBatchReq {
                    slot: b,
                    prompt,
                    c0,
                    len: n - c0 - 1,
                }])?;
            }
            let mut toks = Vec::with_capacity(1);
            self.step_slots(&[(b, prompt[n - 1])], &mut toks)?;
            return Ok(PrefillStep::Done(toks[0]));
        }

        // The chunk launches against slot b's prebuilt tensor table (the
        // kernarg selects it) — the shared table is never touched, so decode
        // and other slots' sequences cannot observe a shifted table.
        let real = self.run_one_prefill_chunk(f_pf, b, prompt, c0, cap)?;
        self.pos[b] = (c0 + real) as u32;
        if self.kv_blocks().is_some_and(|bs| bs.captures_state()) {
            self.record_prompt_prefix(b, prompt, c0 + real);
            self.state_capture_publish(b, n);
        }

        if c0 + real < n {
            if self.vmm_prefix_enabled() {
                let br = self
                    .vmm
                    .as_ref()
                    .and_then(|v| v.kv.as_ref())
                    .map(|kv| kv.block_rows())
                    .unwrap_or(32);
                let prev_blocks = c0 as u32 / br;
                let new_blocks = (c0 + real) as u32 / br;
                if new_blocks > prev_blocks {
                    let chunk_boundary = new_blocks * br;
                    self.record_prompt_prefix(b, prompt, chunk_boundary as usize);
                    self.vmm_publish(b, chunk_boundary);
                }
            }
            return Ok(PrefillStep::Progress(c0 + real));
        }
        // VMM: prefill finished — publish the prompt's whole sharing blocks
        // and the boundary's sliding-window snapshot into the prefix cache.
        // The consumed prompt also seeds the slot's row-token record so the
        // sequence's GENERATED blocks can publish at the next begin_slot.
        if self.vmm_prefix_enabled() {
            self.record_prompt_prefix(b, prompt, prompt.len());
            self.vmm_publish(b, n.saturating_sub(1) as u32);
            self.vmm_prefill_done(b);
        }
        // in.ids[0] now holds the first generated token (argmax over the last
        // real prompt row) — identical to decode-only step n_prompt-1.
        let mut out = [0u8; 4];
        self.be.download(&self.devp[self.t_ids], 0, &mut out)?;
        Ok(PrefillStep::Done(i32::from_le_bytes(out) as u32))
    }

    /// Pick the prefill bucket for `rem` remaining rows under `cap`.
    ///
    /// Default policy minimizes `padded_rows + CHUNK_COST × launches` (see
    /// [`pf_chunk_cost_rows`]). A launch is NOT free — it re-streams every
    /// layer's weights — so minimizing padded rows alone is the wrong
    /// objective: it cascades a just-under-rung tail down the ladder, e.g.
    /// 8190 rows ran `[4096, 2048, 1024, 512, 128, 128, 128, 128]` (8 launches)
    /// where the 2-row-padded `[8192]` cover is one. Measured on sm_120 /
    /// gemma-4-12B, that single case cost **+25% TTFT**, and an 8390-row prompt
    /// finished 317 ms SOONER than an 8190-row one. Charging each launch its
    /// real cost removes the whole staircase (ms/tok across the 8.2k–10.4k
    /// boundary band went 0.133–0.175 → 0.129–0.139).
    ///
    /// A 4137-row prompt runs `[4096, 128]` = 4224 padded rows; a 4500-row pack
    /// still takes `[4096, …]` rather than the ~45%-padded single `[8192]`.
    pub(super) fn pick_prefill_bucket(&self, rem: usize, cap: usize) -> usize {
        let allowed = |t: usize| t <= cap;
        // Fall back to the smallest bucket when the cap is under every rung.
        let smallest = 0usize; // buckets are sorted by t
                               // Cost-aware pick: minimize `padded_rows + CHUNK_COST × launches`.
                               //
                               // Minimizing padded rows ALONE cascades a just-under-rung tail into a
                               // pile of tiny launches — 8190 rows ran [4096,2048,1024,512,128×4], 8
                               // launches, measured 28% SLOWER than an 8390-row prompt's [8192,128,128]
                               // (1434 ms vs 1117 ms: 200 MORE tokens finished 317 ms sooner). Charging
                               // each launch `PF_CHUNK_COST_ROWS` makes the 2-row-padded 8192 cover
                               // win, which is what the hardware actually prefers.
        let n_allowed = self
            .prefill
            .iter()
            .take_while(|b| allowed(b.t as usize))
            .count();
        if n_allowed == 0 {
            return smallest;
        }
        if self.encoder {
            // Past the widest allowed rung the launch splits and `prefill_chunk` reports Progress.
            return self.prefill[..n_allowed]
                .iter()
                .position(|b| b.t as usize >= rem)
                .unwrap_or(n_allowed - 1);
        }
        // NO top-rung shortcut: "largest rung that still fills" is not optimal. Under a
        // 4224-row top rung an 8192-row prompt takes [4224, 3968->4096] = 128 padded rows,
        // where [4096, 4096] is the same two launches with none. The DP below already
        // considers the top rung, so it picks it whenever it really is best.
        //
        // Every rung is a multiple of the smallest, so quantizing the
        // state on it bounds the table at `top_rung / smallest_rung` entries
        // (64 for the shipped 128…8192 ladder).
        let unit = (self.prefill[smallest].t as usize).max(1);
        let chunk_cost = PF_CHUNK_COST_ROWS;
        let goal = rem.div_ceil(unit);
        // best[s] = (cost of consuming s units, first rung of that plan)
        let mut best = vec![(usize::MAX, smallest); goal + 1];
        best[0] = (0, smallest);
        for s in 1..=goal {
            // The goal state plans the TRUE remainder: an appended rung that is not a multiple of
            // the unit (1088 on a 128-row unit) covers a 1030-row prompt, the rounded-up 1152 do not.
            let left = (s * unit).min(rem);
            for (i, bkt) in self.prefill.iter().take(n_allowed).enumerate() {
                let t = bkt.t as usize;
                // `t >= unit` ⇒ `next < s`, so the table fills in one pass.
                let next = left.saturating_sub(t).div_ceil(unit);
                let (prev, _) = best[next];
                if prev == usize::MAX {
                    continue;
                }
                let cost = prev + t + chunk_cost;
                if cost < best[s].0 {
                    best[s] = (cost, i);
                }
            }
        }
        best[goal].1
    }

    /// Slot `b`'s immutable prefill tensor table (built once at load).
    pub(super) fn tens_slot_base(&self, b: usize) -> u64 {
        if b == 0 {
            self.d_tens.base
        } else {
            self.d_tens_slots[b - 1].base
        }
    }

    /// One prefill chunk at frontier `c0` (the harness's inner-loop body) —
    /// bucket pick, instruction patch, ids/pos/kvlen upload, one cooperative
    /// launch. KV lands wherever the tensor table currently points
    /// (`bind_kv_slot`). Returns the number of real rows consumed.
    /// The serialized chunk's bucket and real rows. A packet with bidirectional media spans
    /// (`act.mm_span`) never ends a chunk inside a run of span ids: it cuts back to the run, or
    /// takes the smallest bucket holding a run that starts the chunk.
    pub(super) fn span_safe_chunk(
        &self,
        bi: usize,
        prompt: &[u32],
        c0: usize,
        rem: usize,
        cap: usize,
    ) -> Result<(usize, usize)> {
        let real = rem.min(self.prefill[bi].t as usize);
        if !self.mm_spans {
            return Ok((bi, real));
        }
        let safe =
            plow_asset::multimodal::span_chunk_rows(prompt, c0, real, cap, self.pf_stage_rows());
        if safe == 0 {
            return Err(RuntimeError::Rejected(
                "a media span does not fit one prefill chunk".into(),
            ));
        }
        if safe <= real {
            return Ok((bi, safe));
        }
        let wider = self.prefill.iter().position(|p| p.t as usize >= safe);
        wider.map(|wider| (wider, safe)).ok_or_else(|| {
            RuntimeError::Rejected("a media span does not fit one prefill bucket".into())
        })
    }

    pub(super) fn run_one_prefill_chunk(
        &mut self,
        f_pf: KernelFn,
        b: usize,
        prompt: &[u32],
        c0: usize,
        cap: usize,
    ) -> Result<usize> {
        let n = prompt.len();
        let rem = n - c0;
        let sz = std::mem::size_of::<DevInst64>();

        // Every bucket row writes its KV at row c0 + t, pad rows included; past the compiled
        // context that row is the next head's window (or past the slot's reservation).
        let room = if self.encoder {
            usize::MAX
        } else {
            self.max_ctx - c0
        };
        let bi = self.pick_prefill_bucket(rem, cap.min(room));
        let (bi, real) = self.span_safe_chunk(bi, prompt, c0, rem, cap.min(room))?;
        let tc = self.prefill[bi].t as usize;
        if tc > room {
            return Err(RuntimeError::ContextLength(format!(
                "prefill chunk at {c0}: no bucket fits the {room} rows left of the compiled context {}",
                self.max_ctx
            )));
        }

        // VMM: the bucket writes all tc rows (pad rows write garbage past
        // `real`) — map the chunk's full row span before launching.
        if let Some(v) = &mut self.vmm {
            if let Some(rings) = &mut v.rings {
                rings.ensure_slot(b)?;
            }
            v.ensure_rows(b, ((c0 + tc) as u32).min(self.max_ctx as u32))?;
        }

        if self.packed_prefill.is_some() && self.prefill[bi].batch_patched {
            let pack = self.packed_prefill.as_ref().unwrap();
            let bucket = &mut self.prefill[bi];
            if let Some(terminal) = &self.packed_terminal {
                terminal.patch_discarded_tail(bucket, false);
            }
            for &pc in &bucket.rope_sites {
                pack.bind_request(&mut bucket.h_inst[pc], false);
            }
            for &pc in &bucket.flash_sites {
                pack.bind_request(&mut bucket.h_inst[pc], false);
            }
            for &pc in &bucket.merge_sites {
                pack.bind_request(&mut bucket.h_inst[pc], false);
            }
            for &pc in bucket.qwen_rope_sites.iter().chain(&bucket.qwen_conv_sites) {
                pack.bind_request(&mut bucket.h_inst[pc], false);
            }
            for inst in &mut bucket.h_inst {
                if inst.op == DevOp::Qwen4Qsa as u16 && inst.i[4] == 1 && matches!(inst.i[5], 2..=4)
                {
                    pack.bind_request(inst, false);
                }
            }
            bucket.batch_patched = false;
        }
        // Patch this bucket's instruction stream for the chunk, then enqueue
        // the covering window as an async H2D on the engine stream.
        self.pf_terminal_row = (real - 1) as u32;
        {
            let b = &mut self.prefill[bi];
            for &ix in &b.rope_sites {
                b.h_inst[ix].i[3] = c0 as u32;
            }
            for &ix in &b.flash_sites {
                b.h_inst[ix].i[1] = (c0 + real) as u32;
                b.h_inst[ix].i[4] = c0 as u32;
            }
            for &ix in &b.lmhead_sites {
                b.h_inst[ix].i[4] = (real - 1) as u32;
            }
            for &ix in &b.qwen_conv_sites {
                b.h_inst[ix].i[2] = real as u32;
                if b.h_inst[ix].op != DevOp::Qwen4Qsa as u16 {
                    b.h_inst[ix].i[3] = tc as u32;
                }
            }
            if !b.inst_range.is_empty() {
                let bytes = pod_bytes(&b.h_inst[b.inst_range.clone()]);
                // SAFETY: h_inst lives on self past the stream_synchronize below.
                unsafe {
                    self.be.memcpy_htod_async(
                        b.d_inst.base + (b.inst_range.start * sz) as u64,
                        bytes,
                        &self.stream,
                    )?;
                }
            }
        }

        self.patch_moe_rows(bi, real as u32)?;

        // ids (real tokens + zero pad) and absolute positions for the chunk.
        // Reuse pre-allocated buffers (sized to max prefill bucket t).
        self.pf_ids.resize(tc, 0);
        self.pf_pos.resize(tc, 0);
        for i in 0..tc {
            self.pf_ids[i] = if i < real { prompt[c0 + i] as i32 } else { 0 };
            self.pf_pos[i] = (c0 + i) as i32;
        }
        let kvlen_bytes = ((c0 + real) as i32).to_le_bytes();
        self.pf_stage.upload_batch(
            &self.be,
            &self.stream,
            &[
                (
                    self.devp[self.t_ids].base,
                    bytemuck::cast_slice(&self.pf_ids[..tc]),
                ),
                (
                    self.devp[self.t_pos].base,
                    bytemuck::cast_slice(&self.pf_pos[..tc]),
                ),
                (self.devp[self.t_kvlen].base, &kvlen_bytes),
            ],
        )?;
        if let (Some(ple), Some(t_ple)) = (self.ple.as_mut(), self.t_ple_emb) {
            if c0 == 0 {
                ple.reset_slot(b);
            } else {
                let eos = ple.table.eos_token_id;
                let prev1 = prompt.get(c0 - 1).map_or(eos, |&t| i64::from(t));
                let prev2 = c0
                    .checked_sub(2)
                    .and_then(|i| prompt.get(i))
                    .map_or(eos, |&t| i64::from(t));
                ple.restore_slot(b, [prev2, prev1]);
            }
            let ed = ple.table.embed_dim;
            self.ple_buf.clear();
            self.ple_buf.resize(tc * ed, 0);
            ple.gather_slot_seq(b, &prompt[c0..c0 + real], &mut self.ple_buf[..real * ed]);
            // SAFETY: self.ple_buf lives on self past the stream synchronize below.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[t_ple].base,
                    bytemuck::cast_slice(&self.ple_buf),
                    &self.stream,
                )?;
            }
        }

        let (ctr_base, ctr_bytes, mut arg) = {
            let bkt = &self.prefill[bi];
            (bkt.d_ctr.base, bkt.ctr_bytes, bkt.kernarg)
        };
        // Slot selection is a kernarg field: the launch reads slot b's
        // prebuilt tensor table (kv.* shifted to its ring), through the shared
        // prefill table for b > 0.
        arg.tensors = match (&self.d_tens_pf, b) {
            (Some(pf), 1..) => {
                self.be
                    .memcpy_dtod_async(pf.base, self.tens_slot_base(b), pf.len, &self.stream)?;
                pf.base
            }
            _ => self.tens_slot_base(b),
        };
        // One async fill re-arms the bucket's counters AND its tail GQ cursor.
        self.be
            .memset_d8_async(ctr_base, 0, ctr_bytes, &self.stream)?;

        if self.attention_gemm.is_some() || self.lib_attention.is_some() {
            self.attention_requests.clear();
            self.attention_requests
                .push([0, real as u32, b as u32, (c0 + real) as u32]);
            if let Some(limit) = self.prefill[bi].qsa_dense_limit {
                trim_qsa_dense_requests(&mut self.attention_requests, limit);
            }
        }
        // All uploads/memsets are enqueued on the engine stream — the launch
        // follows them in stream order (no context sync needed).
        self.launch_prefill_chain(bi, arg, f_pf, b, c0, n, tc, true)?;
        self.buckets.record(self.prefill_family, real, tc, None);
        Ok(real)
    }

    pub(super) fn prefill_segment_kernel(
        &self,
        bi: usize,
        seg: usize,
        class: u8,
    ) -> Result<(KernelFn, u32, u32, u32)> {
        let sp = self.seg_pf.as_ref().expect("segmented prefill loaded");
        if let Some(index) = packet_role_index(&self.prefill[bi].packet_segment_roles, seg) {
            let role = self.packet_roles[index]
                .as_ref()
                .expect("validated packet role object");
            return Ok((role.function, role.grid, role.block, role.smem));
        }
        if class == 4 {
            return Ok((sp.f_flash, sp.grid_flash, BLOCK, sp.smem_flash));
        }
        if class == 2 {
            let (function, smem, grid) = sp.fa512.ok_or_else(|| {
                RuntimeError::Device("class-2 segment without the pffa object".into())
            })?;
            return Ok((function, grid, BLOCK, smem));
        }
        if class == 3 {
            let (function, smem, grid) = sp.fa256_gqa2.ok_or_else(|| {
                RuntimeError::Device("class-3 segment without the HD256/GQA2 object".into())
            })?;
            return Ok((function, grid, BLOCK, smem));
        }
        let (function, grid, block, smem) =
            sp.gemm(self.prefill[bi].small_gemm_segments.get(seg) == Some(&true));
        Ok((function, grid, block, smem))
    }

    pub(super) fn direct_packet_segment(
        &self,
        bi: usize,
        seg: usize,
        arg: &DevProgram,
    ) -> Result<Option<(KernelFn, DirectSegmentArgs)>> {
        let Some(index) = packet_role_index(&self.prefill[bi].packet_segment_roles, seg) else {
            return Ok(None);
        };
        let role = self.packet_roles[index]
            .as_ref()
            .expect("validated packet role object");
        if role.direct_gen.is_none()
            && role.direct_hd512.is_none()
            && role.direct_hd256_gqa2.is_none()
            && role.direct_w8a8_glu.is_none()
        {
            return Ok(None);
        }
        let [(pc, _)] = self.prefill[bi].segment_sites[seg].as_slice() else {
            return Err(RuntimeError::Rejected(
                "direct attention role lost its single instruction".into(),
            ));
        };
        let inst = &self.prefill[bi].h_inst[*pc];
        // FlashPrefillFp8 carries its packed request table as an i[4] handle (bit 31); the
        // bf16 op in t[6].
        if role
            .direct_gen
            .is_some_and(|(_, _, fp8, _)| fp8 != (inst.op == DevOp::FlashPrefillFp8 as u16))
        {
            return Err(RuntimeError::Rejected(
                "generated role KV dtype differs from its packet op".into(),
            ));
        }
        let fp8_requests = match role.direct_gen {
            Some((_, _, true, _)) => {
                if inst.i[4] & (1 << 31) == 0 {
                    if self
                        .packed_prefill
                        .as_ref()
                        .is_some_and(|p| p.kv_scratch.is_some())
                        && inst.i[5] > 0
                        && inst.fj[1] < self.max_ctx as u32
                    {
                        return Err(RuntimeError::Rejected(
                            "kv_scratch sliding attention requires packed batch patching before graph capture"
                                .into(),
                        ));
                    }
                    return Ok(None);
                }
                Some(u16::try_from(inst.i[4] & !(1 << 31)).map_err(|_| {
                    RuntimeError::Rejected("direct FP8-KV attention request handle".into())
                })?)
            }
            _ => None,
        };
        if fp8_requests.is_none()
            && (role.direct_gen.is_some()
                || role.direct_hd512.is_some()
                || role.direct_hd256_gqa2.is_some())
            && inst.t[6] == TENSOR_NONE16
        {
            return Ok(None);
        }
        // The packed attention table is runtime-appended (`PfBatch::h_req_attn`), past `devp`.
        let req_attn = self
            .pf_batch
            .as_ref()
            .map(|pb| (pb.h_req_attn, pb.d_req_attn.base));
        let tensor = |handle: u16| {
            self.devp
                .get(handle as usize)
                .map(|memory| memory.base)
                .or_else(|| {
                    req_attn
                        .filter(|(h, _)| *h == u32::from(handle))
                        .map(|(_, base)| base)
                })
                .ok_or_else(|| RuntimeError::Rejected("direct attention tensor handle".into()))
        };
        let entries = arg.gq_stream
            + u64::from(self.prefill[bi].segment_gq_lo[seg])
                * std::mem::size_of::<packet::dev::StreamEnt>() as u64;
        if let Some((function, _, _, kv_layout)) = role.direct_gen {
            if let Some(requests) = fp8_requests {
                let span = packet::dev::flash_span(inst.i[7]);
                if span.is_some() && !role.media_span {
                    return Err(RuntimeError::Rejected(
                        "generated attention object does not mask media spans".into(),
                    ));
                }
                if let Some(span) = span {
                    let rows = u64::from(inst.i[0]) * 4;
                    if !self.devp.get(span as usize).is_some_and(|m| m.len >= rows) {
                        return Err(RuntimeError::Rejected(
                            "direct attention media span extent".into(),
                        ));
                    }
                }
                let base = GenFlashPrefillArgs {
                    requests: tensor(requests)?,
                    opart: tensor(inst.t[6])?,
                    mlpart: tensor(inst.t[7])?,
                    q: tensor(inst.t[2])?,
                    k: tensor(inst.t[3])?,
                    v: tensor(inst.t[4])?,
                    output: tensor(inst.t[5])?,
                    // FP8-KV objects read this slot as the MmSpanExtent rows (0 = causal).
                    mapkv: match span {
                        Some(span) => tensor(span)?,
                        None => 0,
                    },
                    entries,
                    succs: arg.succs,
                    counters: arg.counters,
                    seq_q: inst.i[0],
                    seq_kv: inst.i[1],
                    q_pos0: 0,
                    kv_stride: inst.fj[1],
                    kv_mask: inst.fj[2],
                    scale: f32::from_bits(inst.fj[0]),
                    n_head: inst.i[2],
                    n_kv_head: inst.i[3],
                    window: inst.i[5],
                    reserved: 0,
                };
                if let Some(ks) = self
                    .packed_prefill
                    .as_ref()
                    .and_then(|p| p.kv_scratch)
                    .filter(|_| inst.i[5] > 0 && inst.fj[1] < self.max_ctx as u32)
                {
                    let Some((scratch_fa, commit_fn)) = role.direct_gen_scratch else {
                        return Err(RuntimeError::Rejected(
                            "kv_scratch sliding attention requires plow_kv_scratch_abi = 1".into(),
                        ));
                    };
                    let pb = self.pf_batch.as_ref().ok_or_else(|| {
                        RuntimeError::Rejected(
                            "kv_scratch requires packed prefill (pf_batch)".into(),
                        )
                    })?;
                    let (k_scratch, v_scratch, ks_scratch, vs_scratch) = (
                        tensor(ks.pair[0])?,
                        tensor(ks.pair[1])?,
                        tensor(ks.scales[0])?,
                        tensor(ks.scales[1])?,
                    );
                    let mut scratch_base = base;
                    scratch_base.reserved = ks.rows;
                    let commit_args = KvCommitTailArgs {
                        // Commit ALL requests in the packed batch (including `qlen = 1` riders
                        // stripped from `d_req_attn`) BEFORE `riders.launch_after` runs!
                        requests: pb.d_req.base,
                        k_scratch,
                        v_scratch,
                        ks_scratch,
                        vs_scratch,
                        k_ring: base.k,
                        v_ring: base.v,
                        ks_ring: base.opart,
                        vs_ring: base.mlpart,
                        n_kv_head: inst.i[3],
                        scratch_stride: ks.rows,
                        kv_stride: inst.fj[1],
                        kv_mask: inst.fj[2],
                    };
                    return Ok(Some((
                        scratch_fa,
                        DirectSegmentArgs::GeneratedScratch(
                            GenFlashPrefillScratchArgs {
                                base: scratch_base,
                                k_scratch,
                                v_scratch,
                                ks_scratch,
                                vs_scratch,
                            },
                            commit_fn,
                            commit_args,
                        ),
                    )));
                }
                return Ok(Some((function, DirectSegmentArgs::Generated(base))));
            }
            return Ok(Some((
                function,
                DirectSegmentArgs::Generated(GenFlashPrefillArgs {
                    requests: tensor(inst.t[6])?,
                    opart: tensor(inst.t[0])?,
                    mlpart: tensor(inst.t[1])?,
                    q: tensor(inst.t[2])?,
                    k: tensor(inst.t[3])?,
                    v: tensor(inst.t[4])?,
                    output: tensor(inst.t[5])?,
                    // The op's GEN_TMAP_KV_PAIR (per-slot table when packed), as role 14 gets it;
                    // an object without a TMA path ignores it.
                    mapkv: if inst.t[7] == TENSOR_NONE16 {
                        0
                    } else {
                        tensor(inst.t[7])?
                    },
                    entries,
                    succs: arg.succs,
                    counters: arg.counters,
                    seq_q: inst.i[0],
                    seq_kv: inst.i[1],
                    q_pos0: inst.i[4],
                    kv_stride: inst.fj[1],
                    kv_mask: inst.fj[2],
                    scale: f32::from_bits(inst.fj[0]),
                    n_head: inst.i[2],
                    n_kv_head: inst.i[3],
                    window: inst.i[5],
                    reserved: kv_layout,
                }),
            )));
        }
        if let Some(function) = role.direct_hd512 {
            return Ok(Some((
                function,
                DirectSegmentArgs::Hd512(Hd512Px4DirectArgs {
                    requests: tensor(inst.t[6])?,
                    opart: tensor(inst.t[0])?,
                    mlpart: tensor(inst.t[1])?,
                    q: tensor(inst.t[2])?,
                    k: tensor(inst.t[3])?,
                    v: tensor(inst.t[4])?,
                    output: tensor(inst.t[5])?,
                    mapkv: tensor(inst.t[7])?,
                    entries,
                    succs: arg.succs,
                    counters: arg.counters,
                    seq_q: inst.i[0],
                    kv_stride: inst.fj[1],
                }),
            )));
        }
        if let Some(function) = role.direct_hd256_gqa2 {
            return Ok(Some((
                function,
                DirectSegmentArgs::Hd256Gqa2(Hd256Gqa2DirectArgs {
                    requests: tensor(inst.t[6])?,
                    opart: tensor(inst.t[0])?,
                    mlpart: tensor(inst.t[1])?,
                    q: tensor(inst.t[2])?,
                    k: tensor(inst.t[3])?,
                    v: tensor(inst.t[4])?,
                    output: tensor(inst.t[5])?,
                    mapkv: tensor(inst.t[7])?,
                    entries,
                    succs: arg.succs,
                    counters: arg.counters,
                    seq_q: inst.i[0],
                    seq_kv: inst.i[1],
                    q_pos0: inst.i[4],
                    kv_stride: inst.fj[1],
                    kv_mask: inst.fj[2],
                    scale: f32::from_bits(inst.fj[0]),
                }),
            )));
        }
        if let Some(function) = role.direct_w8a8_glu {
            return Ok(Some((
                function,
                DirectSegmentArgs::Gemma4GluW8A8(Gemma4GluW8A8DirectArgs {
                    output: tensor(inst.t[0])?,
                    map_a: tensor(u16::try_from(inst.i[6]).map_err(|_| {
                        RuntimeError::Rejected("direct W8A8 GLU A map handle".into())
                    })?)?,
                    map_gate: tensor(u16::try_from(inst.i[7]).map_err(|_| {
                        RuntimeError::Rejected("direct W8A8 GLU gate map handle".into())
                    })?)?,
                    map_up: tensor(u16::try_from(inst.i[3]).map_err(|_| {
                        RuntimeError::Rejected("direct W8A8 GLU up map handle".into())
                    })?)?,
                    input_scale: tensor(inst.t[3])?,
                    gate_scale: tensor(inst.t[4])?,
                    up_scale: tensor(inst.t[6])?,
                    entries,
                    succs: arg.succs,
                    counters: arg.counters,
                    rows: inst.i[0],
                }),
            )));
        }
        Ok(None)
    }

    /// The whole chain, and for a bucket with routed attention segments the ranges between
    /// them (what a routed launch runs), including rider-captured variants so mixed prefill+decode
    /// bursts never pay lazy graph capture on the serving thread.
    pub(super) fn warm_seg_graphs(&mut self, bi: usize, arg: &DevProgram) -> Result<()> {
        let segments = self.prefill[bi].seg_class.len();
        let has_riders = self.riders.as_ref().is_some_and(|r| r.serves(bi));
        self.ensure_seg_graph(bi, arg, 0..segments)?;
        if has_riders {
            self.ensure_seg_graph_with(bi, arg, 0..segments, true)?;
        }
        if let Some(boundary) = self.shared_tail.as_ref().map(|t| t.boundary_segment(bi)) {
            self.ensure_seg_graph(bi, arg, 0..boundary)?;
            self.ensure_seg_graph(bi, arg, boundary..segments)?;
        }
        let gemm = self.attention_gemm.is_some();
        let lib = self.lib_attention.is_some();
        for (g, l) in [(gemm, false), (false, lib), (gemm, lib)] {
            if g || l {
                for (start, end) in self.seg_graph_pieces(bi, g, l) {
                    self.ensure_seg_graph(bi, arg, start..end)?;
                    if has_riders {
                        self.ensure_seg_graph_with(bi, arg, start..end, true)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The non-empty segment ranges between bucket `bi`'s routed attention segments.
    /// `gemm` / `lib`: which routes the launch runs.
    pub(super) fn seg_graph_pieces(&self, bi: usize, gemm: bool, lib: bool) -> Vec<(usize, usize)> {
        let bucket = &self.prefill[bi];
        let mut pieces = Vec::new();
        let mut start = 0;
        for seg in 0..bucket.seg_class.len() {
            if (gemm
                && bucket
                    .attention_gemm_segments
                    .get(seg)
                    .is_some_and(Option::is_some))
                || (lib
                    && bucket
                        .lib_attention_segments
                        .get(seg)
                        .is_some_and(Option::is_some))
            {
                if start < seg {
                    pieces.push((start, seg));
                }
                start = seg + 1;
            }
        }
        if start < bucket.seg_class.len() {
            pieces.push((start, bucket.seg_class.len()));
        }
        pieces
    }

    /// The routed attention segments in `range`, on the staged grouped launch or per request.
    pub(super) fn run_routed_segments(
        &mut self,
        bi: usize,
        range: std::ops::Range<usize>,
        grouped: bool,
        rows: u32,
        index: &mut usize,
        gemm: bool,
    ) -> Result<()> {
        for seg in range {
            if let (true, Some(Some(site)), Some(route)) = (
                self.lib_attention_routed,
                self.prefill[bi].lib_attention_segments.get(seg),
                self.lib_attention.as_ref(),
            ) {
                route.run_site(site, &self.stream)?;
                if let Some(riders) = self.riders.as_ref().filter(|r| r.rows() > 0) {
                    riders.launch_after(&self.be, bi, seg + 1, &self.stream)?;
                }
                continue;
            }
            if let (true, Some(Some(site)), Some(route)) = (
                gemm,
                self.prefill[bi].attention_gemm_segments.get(seg),
                self.attention_gemm.as_mut(),
            ) {
                if grouped {
                    route.run_site(*index, &self.stream)?;
                } else {
                    route.run(site, &self.attention_requests, rows, &self.stream)?;
                }
                *index += 1;
                if let Some(riders) = self.riders.as_ref().filter(|r| r.rows() > 0) {
                    riders.launch_after(&self.be, bi, seg + 1, &self.stream)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn ensure_seg_graph(
        &mut self,
        bi: usize,
        arg: &DevProgram,
        range: std::ops::Range<usize>,
    ) -> Result<()> {
        self.ensure_seg_graph_with(bi, arg, range, false)
    }

    /// `riders`: the graph also runs the token-batch rider attention after each attention
    /// segment, sized on the device by the launch's `Riders::arm` (its own cache key).
    /// A graph is built on its slot's first use, when the prefix cache may already hold the
    /// device at its pressure floor: out of memory, the cache gives some back and the build is
    /// retried once instead of failing the request.
    pub(super) fn ensure_seg_graph_with(
        &mut self,
        bi: usize,
        arg: &DevProgram,
        range: std::ops::Range<usize>,
        riders: bool,
    ) -> Result<()> {
        const RELIEF: u64 = 512 << 20;
        match self.build_seg_graph(bi, arg, range.clone(), riders) {
            Err(e) if e.device_code() == Some(2) => {
                let relieved = self
                    .vmm
                    .as_ref()
                    .and_then(|v| v.kv.as_ref())
                    .is_some_and(|kv| kv.relieve(RELIEF));
                tracing::warn!(error = %e, bucket = bi, relieved, "seg graph out of memory; relieving the prefix cache");
                if !relieved {
                    return Err(e);
                }
                self.build_seg_graph(bi, arg, range, riders)
            }
            r => r,
        }
    }

    /// Bit of the `seg_graphs` key's `end` distinguishing packed (`batch_patched = true`) from
    /// single-request (`batch_patched = false`) bucket graphs so switching never discards warmed
    /// graphs.
    const BATCH_PATCHED_GRAPH_BIT: usize = 1 << 29;

    fn seg_graph_key(
        &self,
        bi: usize,
        tensors: u64,
        start: usize,
        end: usize,
        riders: bool,
    ) -> (usize, u64, usize, usize) {
        let patched = usize::from(self.prefill[bi].batch_patched);
        (
            bi,
            tensors,
            start,
            end | (usize::from(riders) << 31) | (patched * Self::BATCH_PATCHED_GRAPH_BIT),
        )
    }

    pub(super) fn build_seg_graph(
        &mut self,
        bi: usize,
        arg: &DevProgram,
        range: std::ops::Range<usize>,
        riders: bool,
    ) -> Result<()> {
        let key = self.seg_graph_key(bi, arg.tensors as u64, range.start, range.end, riders);
        if self.seg_graphs.contains_key(&key) {
            return Ok(());
        }
        let seg_class = self.prefill[bi].seg_class[range.clone()].to_vec();
        let has_external = self.prefill[bi]
            .cublaslt_segments
            .iter()
            .any(Option::is_some)
            || self.prefill[bi].light_segments.iter().any(Option::is_some)
            || self.prefill[bi].moe_lt_segments.iter().any(Option::is_some)
            || self
                .packed_prefill
                .as_ref()
                .is_some_and(|p| p.kv_scratch.is_some())
            || self.prefill[bi].packet_segment_roles.iter().any(|&role| {
                matches!(
                    role,
                    plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                        | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                        | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
                )
            });
        let g = if has_external || riders {
            let capture_stream = self.be.stream_create()?;
            let mut untouched: Vec<_> = self.prefill[bi]
                .moe_lt_segments
                .iter()
                .flatten()
                .flat_map(moe_lt::MoeLtRoute::glue)
                .collect();
            // Interpreter segments never touch cuBLASLt's workspace, so the workspace memset a
            // library call captures may run beside the segment that precedes it.
            for (seg, &class) in seg_class.iter().enumerate() {
                let (function, ..) = self.prefill_segment_kernel(bi, seg + range.start, class)?;
                if !untouched.contains(&function) {
                    untouched.push(function);
                }
            }
            for role in self.packet_roles.iter().flatten() {
                if let Some((scratch_fa, commit_fn)) = role.direct_gen_scratch {
                    for f in [scratch_fa, commit_fn] {
                        if !untouched.contains(&f) {
                            untouched.push(f);
                        }
                    }
                }
            }
            let rider_route = self.riders.as_ref().filter(|_| riders);
            self.be
                .graph_capture_hoisting(&capture_stream, &untouched, || {
                    for (seg, &class) in seg_class.iter().enumerate() {
                        let seg = seg + range.start;
                        if let Some(r) = rider_route.filter(|_| seg > range.start) {
                            r.launch_captured(&self.be, bi, seg, &capture_stream)?;
                        }
                        if let Some(Some(route)) = self.prefill[bi].cublaslt_segments.get(seg) {
                            route.run(&capture_stream)?;
                            continue;
                        }
                        if let Some(Some(route)) = self.prefill[bi].light_segments.get(seg) {
                            route.run_with(&capture_stream, arg.tensors)?;
                            continue;
                        }
                        if let Some(Some(route)) = self.prefill[bi].moe_lt_segments.get(seg) {
                            route.run(&capture_stream)?;
                            continue;
                        }
                        let (function, grid, block, smem) =
                            self.prefill_segment_kernel(bi, seg, class)?;
                        if let Some((direct, mut direct_arg)) =
                            self.direct_packet_segment(bi, seg, arg)?
                        {
                            let mut params = [direct_arg.kernel_param()];
                            self.be.launch_cooperative(
                                direct,
                                grid,
                                block,
                                smem,
                                &mut params,
                                Some(&capture_stream),
                            )?;
                            if let Some((commit_fn, mut commit_args)) = direct_arg.kv_commit_tail()
                            {
                                let mut cparams = [&mut commit_args as *mut KvCommitTailArgs
                                    as *mut std::ffi::c_void];
                                self.be.launch_kernel_grid(
                                    commit_fn,
                                    [self.grid_pf, 1, 1],
                                    256,
                                    0,
                                    &mut cparams,
                                    Some(&capture_stream),
                                )?;
                            }
                            continue;
                        }
                        let mut node_arg = *arg;
                        node_arg.cur_seg = seg as u32;
                        let mut params =
                            [&mut node_arg as *mut DevProgram as *mut std::ffi::c_void];
                        self.be.launch_cooperative(
                            function,
                            grid,
                            block,
                            smem,
                            &mut params,
                            Some(&capture_stream),
                        )?;
                    }
                    // A window ending at attention must include that segment's rider.
                    if let Some(r) = rider_route.filter(|_| !range.is_empty()) {
                        r.launch_captured(&self.be, bi, range.end, &capture_stream)?;
                    }
                    Ok(())
                })?
        } else {
            let mut blobs: Vec<DevProgram> = range
                .clone()
                .map(|i| {
                    let mut node_arg = *arg;
                    node_arg.cur_seg = i as u32;
                    node_arg
                })
                .collect();
            let nodes: Vec<_> = seg_class
                .iter()
                .enumerate()
                .map(|(seg, &class)| self.prefill_segment_kernel(bi, seg + range.start, class))
                .collect::<Result<Vec<_>>>()?;
            let mut ptrs: Vec<*mut std::ffi::c_void> = blobs
                .iter_mut()
                .map(|bb| bb as *mut DevProgram as *mut std::ffi::c_void)
                .collect();
            self.be.graph_build_chain(&nodes, &mut ptrs)?
        };
        self.seg_graphs.insert(key, g);
        tracing::info!(
            nodes = seg_class.len(),
            first = range.start,
            external = has_external,
            bucket = bi,
            "seg graph built"
        );
        Ok(())
    }

    /// The packed launch's riders (its leading one-row requests, rows `0..pack.len()`): one
    /// decode GDN step over their slot states, slots from the staged request table, so a rider
    /// costs a row of the step kernel instead of a 64-row chunk of the scan and two state copies.
    /// Geometry and scale are the ones `qwen_prefill_segments` validated; eps is the decode
    /// emitter's (devgen `QwenGdnStep`, 1e-6).
    pub(super) fn packed_gdn_ride(
        &self,
        t: &[u16; 8],
        ops: [u16; 5],
        state: &DeviceMem,
        pack: &[(usize, u32)],
    ) -> Result<()> {
        let (f, grid) = self
            .gdn_ride
            .ok_or_else(|| RuntimeError::Rejected("GDN ride kernel is not loaded".into()))?;
        let table = self
            .pf_batch
            .as_ref()
            .map(|pb| pb.d_req.base)
            .ok_or_else(|| {
                RuntimeError::Rejected("GDN ride needs the staged request table".into())
            })?;
        let gdn = self
            .qwen_prefill
            .as_ref()
            .ok_or_else(|| RuntimeError::Rejected("GDN ride requires qwen_prefill".into()))?;
        let stride = gdn.state_bytes();
        let (hk, hv) = (gdn.hk(), gdn.hv());
        for &(slot, _) in pack {
            state_slot(state, slot, self.batch, stride)?;
        }
        // The table row is {q0, qlen, slot, kvlen} after the request count, so the slot column
        // starts 12 bytes in.
        let at = |h: u16| self.devp[h as usize].base;
        let mut args = gen_decode::GdnStepArgs {
            out: at(t[0]),
            qkv: at(ops[0]),
            a: at(ops[1]),
            b: at(ops[2]),
            alog: at(ops[3]),
            dt_bias: at(ops[4]),
            state: state.base,
            table: table + 12,
            n: pack.len() as u32,
            tstride: 4,
            hk,
            hv,
            kdim: 128,
            vdim: 128,
            alog_f32: 0,
            pad: 0,
            scale: 1.0 / 128_f32.sqrt(),
            eps: 1e-6,
            active: 0,
        };
        let mut params = [&mut args as *mut gen_decode::GdnStepArgs as *mut std::ffi::c_void];
        self.be.launch_kernel_grid(
            f,
            [grid, 1, 1],
            BLOCK,
            GDN_RIDE_SMEM,
            &mut params,
            Some(&self.stream),
        )
    }

    /// The packed launch's `pack` slot states (requests `first..`) copied between `state` (per
    /// slot) and `scratch` (contiguous, request order): one `state_copy` launch reading the
    /// slots from the staged request table, or one memcpy per request when the object lacks
    /// the kernel.
    pub(super) fn packed_state_copy(
        &self,
        scratch: &DeviceMem,
        state: &DeviceMem,
        pack: &[(usize, u32)],
        first: usize,
        to_scratch: bool,
    ) -> Result<()> {
        let stride = self
            .qwen_prefill
            .as_ref()
            .map_or(crate::device::cuda::qwen_gdn::STATE_BYTES, |g| {
                g.state_bytes()
            });
        let table = self.pf_batch.as_ref().map(|pb| pb.d_req.base);
        if let (Some(f), Some(table)) = (self.state_copy, table) {
            for &(slot, _) in pack {
                state_slot(state, slot, self.batch, stride)?;
            }
            // Mirrors `PlowStateCopy` (interp_sm120.cu); the table row is {q0, qlen, slot, kvlen}
            // after the request count.
            #[repr(C)]
            struct StateCopyArgs {
                scratch: u64,
                slots: u64,
                table: u64,
                n: u32,
                units: u32,
                to_scratch: u32,
                tstride: u32,
                tslot: u32,
                pad: u32,
            }
            let units = (stride / 16) as u32;
            let mut args = StateCopyArgs {
                scratch: scratch.base,
                slots: state.base,
                table: table + 4 + first as u64 * 16,
                n: pack.len() as u32,
                units,
                to_scratch: u32::from(to_scratch),
                tstride: 4,
                tslot: 2,
                pad: 0,
            };
            let mut params = [&mut args as *mut StateCopyArgs as *mut std::ffi::c_void];
            return self.be.launch_kernel_grid(
                f,
                [units.div_ceil(BLOCK * 4), pack.len() as u32, 1],
                BLOCK,
                0,
                &mut params,
                Some(&self.stream),
            );
        }
        for (i, &(slot, _)) in pack.iter().enumerate() {
            let view = state_slot(state, slot, self.batch, stride)?;
            let at = scratch.base + i as u64 * stride;
            let (dst, src) = if to_scratch {
                (at, view.base)
            } else {
                (view.base, at)
            };
            self.be.memcpy_dtod_async(dst, src, stride, &self.stream)?;
        }
        Ok(())
    }

    /// The graph pieces of a Qwen chain bucket: each external GDN segment starts a piece (its
    /// host-side work runs before the piece, its Nop window inside it) and each rider site's
    /// consumer segment starts one (`Riders::launch_after` runs before it).
    pub(super) fn qwen_chain_pieces(&self, bi: usize) -> Vec<(usize, usize)> {
        let bucket = &self.prefill[bi];
        let n = bucket.qwen_segments.len();
        let mut cuts: Vec<usize> = bucket
            .qwen_segments
            .iter()
            .enumerate()
            .filter_map(|(seg, external)| external.is_some().then_some(seg))
            .collect();
        // A library segment is a piece of its own: routed, it launches instead of its graph.
        for (seg, site) in bucket.lib_attention_segments.iter().enumerate() {
            if site.is_some() {
                cuts.extend([seg, seg + 1]);
            }
        }
        // CUDA 13.4 cuBLASLt grouped BLK128x128_32F x VEC128_32F corrupts random 256-col tiles
        // across CUDA graph replays with distinct weight pointers; run those segments eagerly.
        for (seg, route) in bucket.moe_lt_segments.iter().enumerate() {
            if route
                .as_ref()
                .is_some_and(moe_lt::MoeLtRoute::is_fp8_blk_grouped)
            {
                cuts.extend([seg, seg + 1]);
            }
        }
        if let Some(riders) = &self.riders {
            cuts.extend(riders.pieces(bi, n).into_iter().map(|(_, end)| end));
        }
        split_chain_pieces(n, cuts)
    }

    /// One Qwen chain segment on `stream`: its cuBLASLt route, its light launch, or its
    /// interpreter / role window (an external GDN segment's host work is not here).
    pub(super) fn qwen_chain_segment(
        &self,
        bi: usize,
        seg: usize,
        arg: &mut DevProgram,
        f_pf: KernelFn,
        stream: &CudaStream,
    ) -> Result<()> {
        let bucket = &self.prefill[bi];
        if let Some(Some(route)) = bucket.cublaslt_segments.get(seg) {
            return route.run(stream);
        }
        if let Some(Some(route)) = bucket.light_segments.get(seg) {
            return route.run_with(stream, arg.tensors);
        }
        if let Some(Some(route)) = bucket.moe_lt_segments.get(seg) {
            return route.run(stream);
        }
        let role = packet_role_index(&bucket.packet_segment_roles, seg).map(|index| {
            self.packet_roles[index]
                .as_ref()
                .expect("validated packet role object")
        });
        segment_window(arg, &bucket.kernarg, seg, role.is_some());
        let mut params = [arg as *mut DevProgram as *mut std::ffi::c_void];
        self.be
            .launch_cooperative(
                role.map_or(f_pf, |r| r.function),
                role.map_or(self.grid_pf, |r| r.grid),
                role.map_or(BLOCK, |r| r.block),
                role.map_or(self.smem_pf, |r| r.smem),
                &mut params,
                Some(stream),
            )
            // Under CUDA_LAUNCH_BLOCKING a device fault surfaces here: name the segment.
            .map_err(|e| {
                tracing::warn!(
                    seg,
                    role = role.is_some(),
                    error = %e,
                    "qwen prefill segment launch failed"
                );
                e
            })
    }

    /// Bit of the `seg_graphs` key's `end` that marks a Qwen chain piece.
    const QWEN_GRAPH_BIT: usize = 1 << 30;

    /// The graph of Qwen chain piece `range` for `arg.tensors`, captured on first use: every
    /// launch inside takes per-bucket arguments only (per-tick data reaches the kernels through
    /// the instruction patch and the device tables, both written on the stream ahead of it).
    pub(super) fn ensure_qwen_seg_graph(
        &mut self,
        bi: usize,
        arg: &DevProgram,
        f_pf: KernelFn,
        range: std::ops::Range<usize>,
    ) -> Result<()> {
        let key = (
            bi,
            arg.tensors as u64,
            range.start,
            range.end | Self::QWEN_GRAPH_BIT,
        );
        if self.seg_graphs.contains_key(&key) {
            return Ok(());
        }
        let capture_stream = self.be.stream_create()?;
        let mut node_arg = *arg;
        let g = self.be.graph_capture_hoisting(&capture_stream, &[], || {
            for seg in range.clone() {
                self.qwen_chain_segment(bi, seg, &mut node_arg, f_pf, &capture_stream)?;
            }
            Ok(())
        })?;
        self.seg_graphs.insert(key, g);
        tracing::debug!(
            nodes = range.len(),
            first = range.start,
            bucket = bi,
            "qwen chain graph piece built"
        );
        Ok(())
    }

    /// Capture every piece of the packed Qwen chain buckets at load, so no tick pays for it.
    pub(super) fn warm_qwen_seg_graphs(&mut self) -> Result<usize> {
        let Some(f_pf) = self.f_pf else {
            return Ok(0);
        };
        let mut built = 0;
        for bi in 0..self.prefill.len() {
            if self.prefill[bi].qwen_segments.is_empty() {
                continue;
            }
            let arg = self.prefill[bi].kernarg;
            for (start, end) in self.qwen_chain_pieces(bi) {
                if end == start + 1
                    && self.prefill[bi]
                        .moe_lt_segments
                        .get(start)
                        .and_then(Option::as_ref)
                        .is_some_and(moe_lt::MoeLtRoute::is_fp8_blk_grouped)
                {
                    continue;
                }
                self.ensure_qwen_seg_graph(bi, &arg, f_pf, start..end)?;
                built += 1;
            }
        }
        Ok(built)
    }

    /// An external GDN segment's host-side work: the pad-row memset, then the chunk's scan
    /// (one sequence, or packed: the riders' decode step, gather, varlen scan, scatter).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qwen_gdn_segment(
        &mut self,
        bi: usize,
        seg: usize,
        inst: DevInst64,
        b: usize,
        c0: usize,
        n: usize,
        tc: usize,
        qwen_pack: &[(usize, u32)],
        qwen_ride: usize,
        synchronize: bool,
    ) -> Result<()> {
        let t = &inst.t;
        // A padded chunk scans the real rows only: the recurrent state must end at
        // the last prompt token. Pad rows of the output are zeroed so the layers
        // after it see finite activations. A packed launch's real rows are its
        // requests' rows, contiguous from row 0.
        let real = if qwen_pack.is_empty() {
            (n - c0).min(tc)
        } else {
            qwen_pack
                .iter()
                .map(|&(_, rows)| rows as usize)
                .sum::<usize>()
                .min(tc)
        };
        let (core_row_bytes, stride) = self.qwen_prefill.as_ref().map_or(
            (
                crate::device::cuda::qwen_gdn::CORE_ROW_BYTES as usize,
                crate::device::cuda::qwen_gdn::STATE_BYTES,
            ),
            |g| (g.core_row_bytes() as usize, g.state_bytes()),
        );
        if real < tc {
            let core = &self.devp[t[0] as usize];
            self.be.memset_d8_async(
                core.base + (real * core_row_bytes) as u64,
                0,
                (tc - real) * core_row_bytes,
                &self.stream,
            )?;
        }
        // The library's fixed state layout: its operand must be a declared recurrent buffer
        // of that stride.
        let declared = self
            .recurrent
            .as_ref()
            .and_then(|r| r.tensors.iter().find(|&&(h, _)| h == t[6] as usize))
            .map(|&(_, stride)| stride);
        if declared != Some(stride) {
            return Err(RuntimeError::Rejected(
                "GDN prefill state operand is not a declared recurrent buffer of the library's slot stride".into(),
            ));
        }
        let state_index = t[6] as usize;
        if qwen_pack.is_empty() {
            self.state_materialize(b, Some(state_index))?;
        }
        let state = &self.devp[state_index];
        if qwen_pack.is_empty() {
            let native = self
                .qwen_prefill
                .as_mut()
                .expect("validated Qwen prefill adapter");
            let slot_state = state_slot(state, b, self.batch, stride)?;
            let tensors = [
                &self.devp[t[1] as usize],
                &self.devp[t[2] as usize],
                &self.devp[t[3] as usize],
                &self.devp[t[0] as usize],
                &self.devp[t[4] as usize],
                &self.devp[t[5] as usize],
                &self.devp[t[7] as usize],
                &slot_state,
            ];
            // Packet loading validates tensor extents and fixed kernel geometry.
            unsafe {
                native.launch(tensors, real, &self.stream)?;
            }
            return Ok(());
        }
        // Packed: the leading one-row decode requests (riders) step their own
        // slot states with the decode kernel; the rest scan as N sequences over
        // N contiguous state slots: gather the requests' slot states into the
        // initial scratch, scan, scatter the finals back (stream order, so the
        // next layer's gather is safe).
        let ride_ops = self.prefill[bi].qwen_ride_ops.get(seg).copied().flatten();
        let ride = match ride_ops {
            Some(_) if self.gdn_ride.is_some() => qwen_ride.min(qwen_pack.len()),
            _ => 0,
        };
        let ride = if qwen_pack[..ride].iter().all(|&(_, rows)| rows == 1) {
            ride
        } else {
            0
        };
        if ride > 0 {
            for &(slot, _) in &qwen_pack[..ride] {
                self.state_materialize(slot, Some(state_index))?;
            }
            self.packed_gdn_ride(t, ride_ops.expect("checked"), state, &qwen_pack[..ride])?;
            if synchronize {
                self.be.stream_synchronize(&self.stream).map_err(|e| {
                    tracing::warn!(error = %e, "packed GDN ride failed");
                    e
                })?;
            }
        }
        let scan = &qwen_pack[ride..];
        if scan.is_empty() {
            return Ok(());
        }
        let nseq = scan.len() as u64;
        let init = &self.devp[self
            .recurrent_initstate
            .expect("packed GDN chain declares its initstate scratch")];
        let out = &self.devp[t[7] as usize];
        if init.len < nseq * stride || out.len < nseq * stride {
            return Err(RuntimeError::Rejected(
                "packed Qwen prefill exceeds the GDN state scratch".into(),
            ));
        }
        // An attached request whose state stayed in its block reads it from there (the attach
        // copied none of it into the slot).
        let sources: smallvec::SmallVec<[Option<u64>; 16]> = scan
            .iter()
            .map(|&(slot, _)| self.state_source(slot, state_index))
            .collect();
        if sources.iter().any(Option::is_some) {
            let srcs: smallvec::SmallVec<[u64; 16]> = scan
                .iter()
                .zip(&sources)
                .map(|(&(slot, _), src)| src.unwrap_or(state.base + slot as u64 * stride))
                .collect();
            self.state_init_gather(&srcs)?;
            for (&(slot, _), src) in scan.iter().zip(&sources) {
                if src.is_some() {
                    self.state_consumed(slot, state_index);
                }
            }
        } else {
            self.packed_state_copy(init, state, scan, ride, true)?;
        }
        if synchronize {
            self.be.stream_synchronize(&self.stream).map_err(|e| {
                tracing::warn!(error = %e, "packed GDN gather failed");
                e
            })?;
        }
        let init_view = DeviceMem::view(init.base, nseq * stride);
        let out_view = DeviceMem::view(out.base, nseq * stride);
        let (qk_row, vo_row, gate_row) =
            self.qwen_prefill
                .as_ref()
                .map_or((4096u64, 12288u64, 192u64), |g| {
                    (
                        u64::from(g.hk()) * 128 * 2,
                        u64::from(g.hv()) * 128 * 2,
                        u64::from(g.hv()) * 4,
                    )
                });
        let from = |h: u16, row: u64| {
            let m = &self.devp[h as usize];
            let skip = ride as u64 * row;
            DeviceMem::view(m.base + skip, m.len.saturating_sub(skip))
        };
        let rows = [
            from(t[1], qk_row),
            from(t[2], qk_row),
            from(t[3], vo_row),
            from(t[0], vo_row),
            from(t[4], gate_row),
            from(t[5], gate_row),
        ];
        let lens: Vec<u32> = scan.iter().map(|&(_, rows)| rows).collect();
        let native = self
            .qwen_prefill
            .as_mut()
            .expect("validated Qwen prefill adapter");
        let tensors = [
            &rows[0], &rows[1], &rows[2], &rows[3], &rows[4], &rows[5], &out_view, &init_view,
        ];
        unsafe {
            native.launch_varlen(tensors, &lens, &self.stream)?;
        }
        if synchronize {
            self.be.stream_synchronize(&self.stream).map_err(|e| {
                tracing::warn!(error = %e, "packed GDN scan failed");
                e
            })?;
        }
        self.packed_state_copy(out, state, scan, ride, false)?;
        if synchronize {
            self.be.stream_synchronize(&self.stream).map_err(|e| {
                tracing::warn!(error = %e, "packed GDN scatter failed");
                e
            })?;
        }
        Ok(())
    }

    pub(super) fn launch_prefill_chain(
        &mut self,
        bi: usize,
        mut arg: DevProgram,
        f_pf: KernelFn,
        b: usize,
        c0: usize,
        n: usize,
        tc: usize,
        synchronize: bool,
    ) -> Result<()> {
        if self.rank_bind.as_ref().is_some_and(|r| r.tp > 1) {
            self.rank_arm(&[2, bi as u64, b as u64, c0 as u64, n as u64, tc as u64])?;
        }
        let synchronize = synchronize || crate::config::RuntimeConfig::get().nv.pf_trace_log;
        let qwen_pack = std::mem::take(&mut self.qwen_pack);
        let qwen_ride = std::mem::take(&mut self.qwen_ride);
        // SEGMENTED MODE (SegPf): one launch per wave-class segment, in blob order,
        // alternating the fat (flash) and lean occ-2 (GEMM) objects. Sequential stream
        // launches make cross-segment gates trivially satisfied (dependencies only point
        // backward); counters were re-armed ONCE above and persist across the segments.
        // cuLaunchCooperativeKernel snapshots the param buffer at enqueue, so mutating
        // `arg.cur_seg` between launches is sound.
        let seg_class = self.prefill[bi].seg_class.clone();
        // Rows armed by `Riders::arm` attend only through the segmented chains below (the Qwen
        // chain's own loop calls `launch_after` before each segment).
        let riding = self.riders.as_ref().is_some_and(|r| r.rows() > 0);
        if riding
            && self.prefill[bi].qwen_segments.is_empty()
            && !uses_segmented_prefill(
                self.seg_pf.is_some(),
                false,
                seg_class.len(),
                &self.prefill[bi].packet_segment_roles,
            )
        {
            return Err(RuntimeError::Rejected(
                "token-batch riders need a segmented prefill chain".into(),
            ));
        }
        // len 1 = a force_uniseg small bucket: ONE launch on the full fat _pf object beats
        // ~480 segment launches (T18) — take the single-launch path below.
        if !self.prefill[bi].qwen_segments.is_empty() {
            // PLOW_PF_SEG_TIME=1: one event pair per segment, classes 8 = cuBLASLt route,
            // 5 = host GDN kernel + its (Nop) interpreter segment, 4 = fat interpreter segment.
            let rt = crate::config::RuntimeConfig::get();
            let seg_time = rt.nv.pf_seg_time;
            let qsa_skip_dense =
                self.prefill[bi].qsa_dense_limit.is_some() && self.attention_requests.is_empty();
            self.lib_attention_routed = false;
            if !qsa_skip_dense
                && self.prefill[bi]
                    .lib_attention_segments
                    .iter()
                    .any(Option::is_some)
            {
                if let Some(lib) = self.lib_attention.as_mut() {
                    self.lib_attention_routed =
                        lib.begin_launch(&self.attention_requests, tc as u32, &self.stream)?;
                }
            }
            let lib_routed = self.lib_attention_routed;
            // Packed chunks replay the chain as graph pieces between the per-tick launches
            // (`PLOW_GDN_PF_GRAPH`); the per-segment loop below serves the unpacked chunks and
            // the timing / synchronizing diagnostics.
            if !qwen_pack.is_empty()
                && !seg_time
                && !synchronize
                && rt.nv.pf_seg_graph
                && rt.nv.gdn_pf_graph
            {
                for (start, end) in self.qwen_chain_pieces(bi) {
                    if riding {
                        let riders = self.riders.as_ref().expect("riding");
                        riders.launch_after(&self.be, bi, start, &self.stream)?;
                    }
                    if let Some(inst) = self.prefill[bi].qwen_segments[start] {
                        self.qwen_gdn_segment(
                            bi,
                            start,
                            inst,
                            b,
                            c0,
                            n,
                            tc,
                            &qwen_pack,
                            qwen_ride,
                            synchronize,
                        )?;
                    }
                    if qsa_skip_dense
                        && self.prefill[bi]
                            .lib_attention_segments
                            .get(start)
                            .is_some_and(Option::is_some)
                    {
                        continue;
                    }
                    if lib_routed {
                        if let Some(Some(site)) = self.prefill[bi].lib_attention_segments.get(start)
                        {
                            let lib = self.lib_attention.as_ref().expect("routed");
                            lib.run_site(site, &self.stream)?;
                            continue;
                        }
                    }
                    if end == start + 1 {
                        if let Some(Some(route)) = self.prefill[bi].moe_lt_segments.get(start) {
                            if route.is_fp8_blk_grouped() {
                                route.run(&self.stream)?;
                                continue;
                            }
                        }
                    }
                    self.ensure_qwen_seg_graph(bi, &arg, f_pf, start..end)?;
                    let key = (bi, arg.tensors as u64, start, end | Self::QWEN_GRAPH_BIT);
                    let graph = self.seg_graphs.get(&key).expect("built");
                    self.be.graph_launch(graph, &self.stream)?;
                }
                return Ok(());
            }
            let mut evs: Vec<(usize, u8, CudaEvent, CudaEvent)> = Vec::new();
            for seg in 0..self.prefill[bi].qwen_segments.len() {
                let external = self.prefill[bi].qwen_segments[seg];
                // The riders of the attention site whose segment just completed attend before
                // its consumer segment starts (`Riders::load` placed every site this way).
                if riding {
                    let riders = self.riders.as_ref().expect("riding");
                    riders.launch_after(&self.be, bi, seg, &self.stream)?;
                }
                let mut e0 = if seg_time {
                    let e = self.be.event_create(true)?;
                    self.be.event_record(&e, &self.stream)?;
                    Some(e)
                } else {
                    None
                };
                let class = if self.prefill[bi]
                    .cublaslt_segments
                    .get(seg)
                    .is_some_and(Option::is_some)
                {
                    8
                } else if external.is_some() {
                    5
                } else {
                    4
                };
                let mut done =
                    |this: &Self, evs: &mut Vec<(usize, u8, CudaEvent, CudaEvent)>| -> Result<()> {
                        if let Some(e0) = e0.take() {
                            let e1 = this.be.event_create(true)?;
                            this.be.event_record(&e1, &this.stream)?;
                            evs.push((seg, class, e0, e1));
                        }
                        Ok(())
                    };
                if let Some(Some(route)) = self.prefill[bi].cublaslt_segments.get(seg) {
                    route.run(&self.stream)?;
                    done(self, &mut evs)?;
                    continue;
                }
                if qsa_skip_dense
                    && self.prefill[bi]
                        .lib_attention_segments
                        .get(seg)
                        .is_some_and(Option::is_some)
                {
                    done(self, &mut evs)?;
                    continue;
                }
                if lib_routed {
                    if let Some(Some(site)) = self.prefill[bi].lib_attention_segments.get(seg) {
                        let lib = self.lib_attention.as_ref().expect("routed");
                        lib.run_site(site, &self.stream)?;
                        done(self, &mut evs)?;
                        continue;
                    }
                }
                if let Some(Some(route)) = self.prefill[bi].light_segments.get(seg) {
                    route.run_with(&self.stream, arg.tensors)?;
                    done(self, &mut evs)?;
                    continue;
                }
                if let Some(Some(route)) = self.prefill[bi].moe_lt_segments.get(seg) {
                    route.run(&self.stream)?;
                    done(self, &mut evs)?;
                    continue;
                }
                if let Some(inst) = external {
                    self.qwen_gdn_segment(
                        bi,
                        seg,
                        inst,
                        b,
                        c0,
                        n,
                        tc,
                        &qwen_pack,
                        qwen_ride,
                        synchronize,
                    )?;
                }
                let role =
                    packet_role_index(&self.prefill[bi].packet_segment_roles, seg).map(|index| {
                        self.packet_roles[index]
                            .as_ref()
                            .expect("validated packet role object")
                    });
                segment_window(&mut arg, &self.prefill[bi].kernarg, seg, role.is_some());
                let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
                self.be
                    .launch_cooperative(
                        role.map_or(f_pf, |r| r.function),
                        role.map_or(self.grid_pf, |r| r.grid),
                        role.map_or(BLOCK, |r| r.block),
                        role.map_or(self.smem_pf, |r| r.smem),
                        &mut params,
                        Some(&self.stream),
                    )
                    // Under CUDA_LAUNCH_BLOCKING a device fault surfaces here: name the segment.
                    .map_err(|e| {
                        tracing::warn!(
                            seg,
                            class,
                            role = role.is_some(),
                            error = %e,
                            "qwen prefill segment launch failed"
                        );
                        e
                    })?;
                done(self, &mut evs)?;
            }
            if seg_time {
                self.be.stream_synchronize(&self.stream)?;
                let mut by_class = [0f64; 3]; // [cuBLASLt(8), GDN(5), fat(4)]
                let mut n_by = [0u32; 3];
                let mut per: Vec<(usize, u8, f32)> = Vec::with_capacity(evs.len());
                for (seg, cls, e0, e1) in &evs {
                    let ms = self.be.event_elapsed_ms(e0, e1)?;
                    let ix = match cls {
                        8 => 0,
                        5 => 1,
                        _ => 2,
                    };
                    by_class[ix] += ms as f64;
                    n_by[ix] += 1;
                    per.push((*seg, *cls, ms));
                }
                tracing::info!(
                    lt_ms = format!("{:.1}", by_class[0]).as_str(),
                    gdn_ms = format!("{:.1}", by_class[1]).as_str(),
                    fat_ms = format!("{:.1}", by_class[2]).as_str(),
                    n_lt = n_by[0],
                    n_gdn = n_by[1],
                    n_fat = n_by[2],
                    "qwen seg-class wall time (chunk)"
                );
                per.sort_by(|a, b| b.2.total_cmp(&a.2));
                let top: Vec<String> = per
                    .iter()
                    .take(10)
                    .map(|(i, c, ms)| format!("seg{i}(c{c})={ms:.2}ms"))
                    .collect();
                tracing::info!(top = top.join(" ").as_str(), "slowest segments");
                let mut by_sites: std::collections::BTreeMap<Vec<(usize, u16)>, (u32, f64)> =
                    std::collections::BTreeMap::new();
                for (seg, _, e0, e1) in &evs {
                    let sites = self.prefill[bi].segment_sites[*seg].clone();
                    let summary = by_sites.entry(sites).or_default();
                    summary.0 += 1;
                    summary.1 += self.be.event_elapsed_ms(e0, e1)? as f64;
                }
                for (sites, (count, elapsed_ms)) in by_sites {
                    let sites = sites
                        .iter()
                        .map(|(pc, op)| format!("pc{pc}:{}", devop_name(*op as u32)))
                        .collect::<Vec<_>>()
                        .join("+");
                    tracing::info!(
                        sites,
                        count,
                        elapsed_ms = format!("{elapsed_ms:.3}"),
                        "segment-site wall time (chunk)"
                    );
                }
            }
        } else if uses_segmented_prefill(
            self.seg_pf.is_some(),
            false,
            seg_class.len(),
            &self.prefill[bi].packet_segment_roles,
        ) {
            // T35 (PLOW_PF_SEG_GRAPH=1): submit the whole per-chunk segment chain as ONE
            // CUDA graph. Per-node kernargs (cur_seg baked per node) are copied at build;
            // everything else in `arg` is constant per (bucket, slot tensor table), which
            // keys the cache. Falls through to the loop under the timing diagnostic.
            let rt = crate::config::RuntimeConfig::get();
            let seg_time_probe = rt.nv.pf_seg_time;
            // The route's GEMM shapes follow each launch's KV lengths: not capturable. A routed
            // launch runs the graph pieces between its attention segments; a pack of short
            // slices keeps the whole graph and the native kernel.
            let min_rows = rt.nv.pf_attn_gemm_min_rows;
            let gemm_routed = self.attention_gemm.is_some()
                && self.prefill[bi]
                    .attention_gemm_segments
                    .iter()
                    .any(Option::is_some)
                && self.attention_requests.iter().any(|r| r[1] >= min_rows);
            self.lib_attention_routed = false;
            // A windowed body (pf_seg_window) keeps the native role.
            if self.pf_seg_window.is_none()
                && self.prefill[bi]
                    .lib_attention_segments
                    .iter()
                    .any(Option::is_some)
            {
                if let Some(lib) = self.lib_attention.as_mut() {
                    self.lib_attention_routed =
                        lib.begin_launch(&self.attention_requests, tc as u32, &self.stream)?;
                }
            }
            let lib_routed = self.lib_attention_routed;
            let routed = gemm_routed || lib_routed;
            // One table upload per launch serves every routed segment; `false` = shapes the
            // grouped path cannot take, served per request instead.
            let grouped = if gemm_routed {
                let sites: Vec<attention_gemm::Site> = self.prefill[bi]
                    .attention_gemm_segments
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                let route = self.attention_gemm.as_mut().expect("routed");
                route.begin_launch(&sites, &self.attention_requests, tc as u32, &self.stream)?
            } else {
                false
            };
            let mut routed_index = 0;
            if !seg_time_probe && rt.nv.pf_seg_graph {
                let tensors = arg.tensors as u64;
                if riding && !routed {
                    let range = self.pf_seg_window.clone().unwrap_or(0..seg_class.len());
                    let key = self.seg_graph_key(bi, tensors, range.start, range.end, true);
                    self.ensure_seg_graph_with(bi, &arg, range, true)?;
                    let graph = self.seg_graphs.get(&key).expect("built");
                    self.be.graph_launch(graph, &self.stream)?;
                    if synchronize {
                        self.be.stream_synchronize(&self.stream)?;
                    }
                    return Ok(());
                }
                // Capture sliding-layer riders inside each inter-FA4 piece (`riders = true`)
                // instead of shattering the 7 routed pieces into 31 unwarmed pieces + 48 host
                // rider launches. Routed global FA4 segments run their own riders in
                // `run_routed_segments`.
                let capture_riders = riding;
                let pieces = if let Some(window) = self.pf_seg_window.clone() {
                    vec![(window.start, window.end)]
                } else if routed {
                    self.seg_graph_pieces(bi, gemm_routed, lib_routed)
                } else {
                    vec![(0, seg_class.len())]
                };
                let mut next = 0;
                let rows = tc as u32;
                for (start, end) in pieces {
                    self.run_routed_segments(
                        bi,
                        next..start,
                        grouped,
                        rows,
                        &mut routed_index,
                        gemm_routed,
                    )?;
                    self.ensure_seg_graph_with(bi, &arg, start..end, capture_riders)?;
                    let key = self.seg_graph_key(bi, tensors, start, end, capture_riders);
                    let graph = self.seg_graphs.get(&key).expect("built");
                    self.be.graph_launch(graph, &self.stream)?;
                    next = end;
                }
                let rest = next..seg_class.len();
                self.run_routed_segments(bi, rest, grouped, rows, &mut routed_index, gemm_routed)?;
                if synchronize {
                    if let Err(e) = self.be.stream_synchronize(&self.stream) {
                        tracing::warn!(
                            error = %e,
                            error_code = ?e.device_code(),
                            fatal = e.is_fatal(),
                            slot = b,
                            bucket = bi,
                            bucket_t = tc,
                            chunk_start = c0,
                            prompt_len = n,
                            "prefill chunk (seg graph): stream sync failed"
                        );
                        return Err(e);
                    }
                }
                if rt.nv.pf_trace_log {
                    if let Ok(Some(sdump)) = self.trace_summary_pf() {
                        tracing::info!("prefill {sdump}");
                    }
                }
                return Ok(());
            }
            // PLOW_PF_SEG_TIME=1: per-CLASS wall attribution via one event pair per segment
            // (diagnostic; events cost ~us each — never on by default).
            let seg_time = seg_time_probe;
            let mut evs: Vec<(usize, u8, CudaEvent, CudaEvent)> = Vec::new();
            let window = self.pf_seg_window.clone().unwrap_or(0..seg_class.len());
            for (seg, &cls) in seg_class.iter().enumerate() {
                if riding && seg > window.start && seg <= window.end {
                    let riders = self.riders.as_ref().expect("riding");
                    riders.launch_after(&self.be, bi, seg, &self.stream)?;
                }
                if !window.contains(&seg) {
                    continue;
                }
                if let (true, Some(Some(site)), Some(route)) = (
                    lib_routed,
                    self.prefill[bi].lib_attention_segments.get(seg),
                    self.lib_attention.as_ref(),
                ) {
                    route.run_site(site, &self.stream)?;
                    continue;
                }
                if let (true, Some(Some(site)), Some(route)) = (
                    gemm_routed,
                    self.prefill[bi].attention_gemm_segments.get(seg),
                    self.attention_gemm.as_mut(),
                ) {
                    let timed = if seg_time {
                        let e0 = self.be.event_create(true)?;
                        self.be.event_record(&e0, &self.stream)?;
                        Some(e0)
                    } else {
                        None
                    };
                    if grouped {
                        route.run_site(routed_index, &self.stream)?;
                    } else {
                        route.run(site, &self.attention_requests, tc as u32, &self.stream)?;
                    }
                    routed_index += 1;
                    if let Some(e0) = timed {
                        let e1 = self.be.event_create(true)?;
                        self.be.event_record(&e1, &self.stream)?;
                        evs.push((seg, cls, e0, e1));
                    }
                    continue;
                }
                if let Some(Some(route)) = self.prefill[bi].light_segments.get(seg) {
                    if seg_time {
                        let e0 = self.be.event_create(true)?;
                        let e1 = self.be.event_create(true)?;
                        self.be.event_record(&e0, &self.stream)?;
                        route.run_with(&self.stream, arg.tensors)?;
                        self.be.event_record(&e1, &self.stream)?;
                        evs.push((seg, cls, e0, e1));
                    } else {
                        route.run_with(&self.stream, arg.tensors)?;
                    }
                    continue;
                }
                if let Some(Some(route)) = self.prefill[bi].cublaslt_segments.get(seg) {
                    // Time the Lt route too under PLOW_PF_SEG_TIME. Skipping it made the
                    // per-site report silently exclude EVERY cuBLASLt projection — on
                    // Gemma-4-26B that is 1025 of the segments, so the report read
                    // "MoE is 93 % of prefill" when it only meant 93 % of what was
                    // measured. Class 0 is the GEMM bucket these shapes belong to.
                    if seg_time {
                        let e0 = self.be.event_create(true)?;
                        let e1 = self.be.event_create(true)?;
                        self.be.event_record(&e0, &self.stream)?;
                        route.run(&self.stream)?;
                        self.be.event_record(&e1, &self.stream)?;
                        evs.push((seg, 0, e0, e1));
                    } else {
                        route.run(&self.stream)?;
                    }
                    continue;
                }
                if let Some(Some(route)) = self.prefill[bi].moe_lt_segments.get(seg) {
                    if seg_time {
                        let e0 = self.be.event_create(true)?;
                        let e1 = self.be.event_create(true)?;
                        self.be.event_record(&e0, &self.stream)?;
                        route.run(&self.stream)?;
                        self.be.event_record(&e1, &self.stream)?;
                        evs.push((seg, cls, e0, e1));
                    } else {
                        route.run(&self.stream)?;
                    }
                    continue;
                }
                arg.cur_seg = seg as u32;
                let role =
                    packet_role_index(&self.prefill[bi].packet_segment_roles, seg).map(|index| {
                        self.packet_roles[index]
                            .as_ref()
                            .expect("validated packet role object")
                    });
                let (f, gr, blk, sm) = self.prefill_segment_kernel(bi, seg, cls)?;
                let direct = self.direct_packet_segment(bi, seg, &arg)?;
                let go = |f: KernelFn, params: &mut [*mut std::ffi::c_void]| -> Result<()> {
                    let launched =
                        self.be
                            .launch_cooperative(f, gr, blk, sm, params, Some(&self.stream));
                    // Under CUDA_LAUNCH_BLOCKING a device fault surfaces here: name the segment.
                    launched.map_err(|e| {
                        tracing::warn!(seg, cls, error = %e, "prefill segment launch failed");
                        e
                    })
                };
                if seg_time {
                    tracing::debug!(
                        segment = seg,
                        class = cls,
                        grid = gr,
                        block = blk,
                        smem = sm,
                        packet_role = role.is_some(),
                        direct = direct.is_some(),
                        "prefill segment launch"
                    );
                    let e0 = self.be.event_create(true)?;
                    let e1 = self.be.event_create(true)?;
                    self.be.event_record(&e0, &self.stream)?;
                    if let Some((function, mut direct_arg)) = direct {
                        let mut params = [direct_arg.kernel_param()];
                        go(function, &mut params)?;
                        if let Some((commit_fn, mut commit_args)) = direct_arg.kv_commit_tail() {
                            let mut cparams =
                                [&mut commit_args as *mut KvCommitTailArgs
                                    as *mut std::ffi::c_void];
                            self.be.launch_kernel_grid(
                                commit_fn,
                                [self.grid_pf, 1, 1],
                                256,
                                0,
                                &mut cparams,
                                Some(&self.stream),
                            )?;
                        }
                    } else {
                        let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
                        go(f, &mut params)?;
                    }
                    self.be.event_record(&e1, &self.stream)?;
                    evs.push((seg, cls, e0, e1));
                } else {
                    if let Some((function, mut direct_arg)) = direct {
                        let mut params = [direct_arg.kernel_param()];
                        go(function, &mut params)?;
                        if let Some((commit_fn, mut commit_args)) = direct_arg.kv_commit_tail() {
                            let mut cparams =
                                [&mut commit_args as *mut KvCommitTailArgs
                                    as *mut std::ffi::c_void];
                            self.be.launch_kernel_grid(
                                commit_fn,
                                [self.grid_pf, 1, 1],
                                256,
                                0,
                                &mut cparams,
                                Some(&self.stream),
                            )?;
                        }
                    } else {
                        let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
                        go(f, &mut params)?;
                    }
                }
            }
            if seg_time {
                self.be.stream_synchronize(&self.stream)?;
                let mut by_class = [0f64; 3]; // [gemm(8), flash-fat(4), fa512(2)]
                let mut n_by = [0u32; 3];
                for (_, cls, e0, e1) in &evs {
                    let ix = match cls {
                        8 => 0,
                        4 => 1,
                        _ => 2,
                    };
                    by_class[ix] += self.be.event_elapsed_ms(e0, e1)? as f64;
                    n_by[ix] += 1;
                }
                tracing::info!(
                    gemm_ms = format!("{:.1}", by_class[0]).as_str(),
                    fat_ms = format!("{:.1}", by_class[1]).as_str(),
                    fa_ms = format!("{:.1}", by_class[2]).as_str(),
                    n_gemm = n_by[0],
                    n_fat = n_by[1],
                    n_fa = n_by[2],
                    "seg-class wall time (chunk)"
                );
                // Top-10 slowest segments, to attribute inside a class.
                let mut per: Vec<(usize, u8, f32)> = Vec::with_capacity(evs.len());
                for (seg, cls, e0, e1) in &evs {
                    per.push((*seg, *cls, self.be.event_elapsed_ms(e0, e1)?));
                }
                per.sort_by(|a, b| b.2.total_cmp(&a.2));
                let top: Vec<String> = per
                    .iter()
                    .take(10)
                    .map(|(i, c, ms)| format!("seg{i}(c{c})={ms:.2}ms"))
                    .collect();
                tracing::info!(top = top.join(" ").as_str(), "slowest segments");
                let mut by_sites: std::collections::BTreeMap<Vec<(usize, u16)>, (u32, f64)> =
                    std::collections::BTreeMap::new();
                for (seg, _, e0, e1) in &evs {
                    let sites = self.prefill[bi].segment_sites[*seg].clone();
                    let summary = by_sites.entry(sites).or_default();
                    summary.0 += 1;
                    summary.1 += self.be.event_elapsed_ms(e0, e1)? as f64;
                }
                for (sites, (count, elapsed_ms)) in by_sites {
                    let sites = sites
                        .iter()
                        .map(|(pc, op)| format!("pc{pc}:{}", devop_name(*op as u32)))
                        .collect::<Vec<_>>()
                        .join("+");
                    tracing::info!(
                        sites,
                        count,
                        elapsed_ms = format!("{elapsed_ms:.3}"),
                        "segment-site wall time (chunk)"
                    );
                }
            }
        } else {
            let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
            self.be.launch_cooperative(
                f_pf,
                self.grid_pf,
                BLOCK,
                self.smem_pf,
                &mut params,
                Some(&self.stream),
            )?;
        }
        if synchronize {
            if let Err(e) = self.be.stream_synchronize(&self.stream) {
                tracing::warn!(
                    error = %e,
                    error_code = ?e.device_code(),
                    fatal = e.is_fatal(),
                    slot = b,
                    bucket = bi,
                    bucket_t = tc,
                    chunk_start = c0,
                    prompt_len = n,
                    grid = self.grid,
                    block = BLOCK,
                    smem = self.smem_pf,
                    "prefill chunk: stream sync failed"
                );
                return Err(e);
            }
        }

        // Per-op attribution hook: with a `-DPLOW_NV_TRACE=1` prefill cubin and
        // `--pf-trace-log` / PLOW_PF_TRACE_LOG=1, dump block 0's gate/body/signal
        // per opcode after each chunk.
        if crate::config::RuntimeConfig::get().nv.pf_trace_log {
            if let Ok(Some(s)) = self.trace_summary_pf() {
                tracing::info!("prefill {s}");
            }
        }

        Ok(())
    }

    /// One-time PX-1 batched-mode patch of bucket `bi`'s instruction stream:
    /// KV-write `HeadNormRope` t6 = the per-row slot map; `FlashPrefill` t6 =
    /// the request table and (non-fused buckets) t5 = the fused `n.at` output;
    /// `FlashMerge` neutered (`i[0]=0` — the flash epilogue already normalized
    /// and wrote the bf16); lm_head `a_row0 = 0` (row 0 always holds a real
    /// row; the argmax result is unused — the first token comes from a batched
    /// decode step of the last prompt token). One covering-window upload.
    pub(super) fn ensure_batch_patch(&mut self, bi: usize) -> Result<()> {
        if self.prefill[bi].batch_patched {
            return Ok(());
        }
        if let Some(pack) = &self.packed_prefill {
            let b = &mut self.prefill[bi];
            if let Some(terminal) = &self.packed_terminal {
                terminal.patch_discarded_tail(b, true);
            }
            let h_req_attn = self.pf_batch.as_ref().map(|pb| pb.h_req_attn);
            for &pc in b.rope_sites.iter().chain(&b.flash_sites) {
                let stage = b.stage_of.get(pc).copied().flatten();
                pack.bind_request_stage(&mut b.h_inst[pc], true, stage);
                // An unstaged flash site attends the attention table (riders left out).
                if let (Some(h), None) = (h_req_attn, stage) {
                    let d = &mut b.h_inst[pc];
                    if d.op == DevOp::FlashPrefill as u16 {
                        d.t[6] = h as u16;
                    } else if d.op == DevOp::FlashPrefillFp8 as u16 {
                        d.i[4] = plow_asset::packed_prefill::FP8_REQUEST_TAG | h;
                    }
                }
            }
            for &pc in &b.merge_sites {
                pack.bind_request(&mut b.h_inst[pc], true);
            }
            for &pc in b.qwen_rope_sites.iter().chain(&b.qwen_conv_sites) {
                pack.bind_request(&mut b.h_inst[pc], true);
            }
            for inst in &mut b.h_inst {
                if inst.op == DevOp::Qwen4Qsa as u16 && inst.i[4] == 1 && matches!(inst.i[5], 2..=4)
                {
                    pack.bind_request(inst, true);
                }
            }
            for &pc in &b.lmhead_sites {
                b.h_inst[pc].i[4] = 0;
            }
            if !b.inst_range.is_empty() {
                let offset = b.inst_range.start * std::mem::size_of::<DevInst64>();
                self.be.memcpy_htod(
                    b.d_inst.base + offset as u64,
                    pod_bytes(&b.h_inst[b.inst_range.clone()]),
                )?;
                self.be.synchronize()?;
            }
            b.batch_patched = true;
            return Ok(());
        }
        let (h_slot, h_req_attn, at_sites) = {
            let pb = self.pf_batch.as_ref().expect("pf_batch checked by caller");
            (pb.h_slot, pb.h_req_attn, pb.at_sites.clone())
        };
        let sz = std::mem::size_of::<DevInst64>();
        let b = &mut self.prefill[bi];
        if b.flash_sites.len() != at_sites.len() {
            return Err(RuntimeError::Device(format!(
                "pf-batch: bucket T={} has {} flash sites, fused bucket has {}",
                b.t,
                b.flash_sites.len(),
                at_sites.len()
            )));
        }
        for (k, &ix) in b.flash_sites.iter().enumerate() {
            let (t5, hd) = at_sites[k];
            if b.h_inst[ix].i[6] != hd {
                return Err(RuntimeError::Device(format!(
                    "pf-batch: bucket T={} flash site {k} hd {} != fused bucket's {hd}",
                    b.t, b.h_inst[ix].i[6]
                )));
            }
            if b.h_inst[ix].t[5] == TENSOR_NONE16 {
                b.h_inst[ix].t[5] = t5 as u16;
            }
            b.h_inst[ix].t[6] = h_req_attn as u16;
        }
        for &ix in &b.rope_sites {
            b.h_inst[ix].t[6] = h_slot as u16;
        }
        for &ix in &b.merge_sites {
            b.h_inst[ix].i[0] = 0;
        }
        for &ix in &b.lmhead_sites {
            b.h_inst[ix].i[4] = 0;
        }
        if !b.inst_range.is_empty() {
            let bytes = pod_bytes(&b.h_inst[b.inst_range.clone()]);
            self.be
                .memcpy_htod(b.d_inst.base + (b.inst_range.start * sz) as u64, bytes)?;
        }
        b.batch_patched = true;
        Ok(())
    }

    /// PX-1: run ONE batched prefill launch over the packed chunks of `reqs`
    /// (in order — request r's rows occupy the tile rows after request r-1's).
    /// The GEMMs see one M = Σ len matrix (weights read once, shared across
    /// requests); attention runs per-request-serial against each request's own
    /// seq-slot KV (block-diagonal by construction — see d_flash_prefill_mux);
    /// each row's KV write lands in its own slot's batch-major ring at its own
    /// absolute position. Advances `pos[slot]` per request. The mux packs to
    /// `n-1` prompt rows and takes the first generated token from a batched
    /// decode step of the last prompt token (`step_slots`), so no lm_head
    /// readback happens here.
    pub fn prefill_batched(&mut self, reqs: &[PfBatchReq]) -> Result<()> {
        let r = self.prefill_batched_unchecked(reqs);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn prefill_batched_unchecked(&mut self, reqs: &[PfBatchReq]) -> Result<()> {
        let chunks =
            reqs.iter()
                .map(|r| {
                    let end = r.c0.checked_add(r.len).ok_or_else(|| {
                        RuntimeError::Rejected("packed chunk end overflow".into())
                    })?;
                    let tokens = r.prompt.get(r.c0..end).ok_or_else(|| {
                        RuntimeError::Rejected("packed chunk outside prompt".into())
                    })?;
                    Ok(PackedTokenReq {
                        slot: r.slot,
                        tokens,
                        c0: r.c0,
                        prompt_len: r.prompt.len(),
                        embedding_token: None,
                    })
                })
                .collect::<Result<smallvec::SmallVec<[_; 16]>>>()?;
        self.packed_token_body(&chunks)?;
        for r in reqs {
            self.pos[r.slot] = (r.c0 + r.len) as u32;
            if crate::config::RuntimeConfig::get().nv.pf_trace_log {
                tracing::info!(
                    target: "pf_trace",
                    slot = r.slot,
                    c0 = r.c0,
                    len = r.len,
                    prompt = r.prompt.len(),
                    mapped = self.vmm.as_ref().and_then(|v| v.kv.as_ref()).map_or(u32::MAX, |kv| kv.mapped_rows(r.slot)),
                    "packed prefill request done"
                );
            }
            // The history follows every chunk: the prompt's next chunk may ride a token batch,
            // which checks its frontier against it.
            if self.vmm_prefix_enabled() {
                let end = r.c0 + r.len;
                self.record_prompt_prefix(r.slot, r.prompt, end);
                self.state_capture_publish(r.slot, r.prompt.len());
            }
            if self.vmm_prefix_enabled() && r.c0 + r.len + 1 >= r.prompt.len() {
                self.vmm_publish(r.slot, r.prompt.len().saturating_sub(1) as u32);
                self.vmm_prefill_done(r.slot);
            }
        }
        Ok(())
    }

    pub(super) fn packed_token_body(&mut self, reqs: &[PackedTokenReq<'_>]) -> Result<()> {
        self.packed_token_body_inner(reqs, true, &[])
    }

    pub(super) fn packed_token_body_enqueue(&mut self, reqs: &[PackedTokenReq<'_>]) -> Result<()> {
        self.packed_token_body_inner(reqs, false, &[])
    }

    pub(super) fn packed_token_body_inner(
        &mut self,
        reqs: &[PackedTokenReq<'_>],
        synchronize: bool,
        device_ids: &[(u32, u32)],
    ) -> Result<()> {
        // A parked launch reads this staging asynchronously and nothing has drained the stream
        // since. Waiting on its event costs nothing once the device is past those copies — in the
        // steady state it is, they precede that launch's kernel — and throttles a host that runs
        // ahead, which is what was missing.
        if !synchronize {
            if let Some(pipe) = self.pipe.as_ref() {
                self.be.event_synchronize(&pipe.body_ev)?;
            }
        }
        let Some(f_pf) = self.f_pf else {
            return Err(RuntimeError::Rejected("prefill object not loaded".into()));
        };
        if self.pf_batch.is_none() {
            return Err(RuntimeError::Rejected("packed prefill not enabled".into()));
        }
        if reqs.is_empty() {
            return Ok(());
        }
        let request_plan = if self.packed_prefill.is_some() {
            let total = reqs
                .iter()
                .try_fold(0usize, |n, r| n.checked_add(r.tokens.len()))
                .ok_or_else(|| RuntimeError::Rejected("packed row overflow".into()))?;
            let bucket = self
                .prefill
                .iter()
                .find(|b| b.t as usize >= total)
                .ok_or_else(|| RuntimeError::Rejected("packed bucket overflow".into()))?;
            let requests: Vec<_> = reqs
                .iter()
                .map(|r| plow_asset::packed_prefill::Request {
                    slot: r.slot,
                    start: r.c0,
                    len: r.tokens.len(),
                    prompt: r.prompt_len,
                })
                .collect();
            Some(
                plow_asset::packed_prefill::plan_with_limit(
                    &requests,
                    &self.pos,
                    bucket.t as usize,
                    self.max_ctx,
                    // Padding rows mask to slot -1 only on objects that skip them; otherwise
                    // they continue the last request's rows (its own later writes cover them).
                    self.packed_padding_limit(),
                )
                .map_err(RuntimeError::Rejected)?,
            )
        } else {
            None
        };
        let mut total = 0usize;
        for r in reqs {
            if r.slot >= self.batch {
                return Err(RuntimeError::Rejected(format!(
                    "slot {} out of range (engine batch {})",
                    r.slot, self.batch
                )));
            }
            let end =
                r.c0.checked_add(r.tokens.len())
                    .ok_or_else(|| RuntimeError::Rejected("packed chunk end overflow".into()))?;
            if r.tokens.is_empty() || end > r.prompt_len {
                return Err(RuntimeError::Rejected(format!(
                    "pf-batch: bad chunk c0={} len={} prompt={}",
                    r.c0,
                    r.tokens.len(),
                    r.prompt_len
                )));
            }
            if r.c0 != self.pos[r.slot] as usize {
                return Err(RuntimeError::Rejected(format!(
                    "pf-batch: slot {} frontier {} != chunk c0 {}",
                    r.slot, self.pos[r.slot], r.c0
                )));
            }
            if end > self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "pf-batch: chunk end {} exceeds compiled context {}",
                    end, self.max_ctx
                )));
            }
            total = total
                .checked_add(r.tokens.len())
                .ok_or_else(|| RuntimeError::Rejected("packed row overflow".into()))?;
        }
        // Covering bucket for the pack: smallest T >= Σ len (minimal padding).
        let bi = self
            .prefill
            .iter()
            .position(|b| b.t as usize >= total)
            .ok_or_else(|| {
                RuntimeError::Rejected(format!(
                    "pf-batch: pack of {total} rows exceeds the largest bucket"
                ))
            })?;
        let lookahead = self.prefill[bi].t as usize;
        if let (Some(plan), Some(v)) = (&request_plan, &mut self.vmm) {
            for &(slot, end) in &plan.mapped_ends {
                if let Some(rings) = &mut v.rings {
                    rings.ensure_slot(slot)?;
                }
                v.ensure_rows(slot, end)?;
            }
            // Hint the row the NEXT pack can reach (one bucket ahead, capped at the prompt) so
            // the pre-mapper maps that block while this pack runs. Hinting the chunk end only
            // covered a chunk ending within 128 rows of a block boundary; every other chunk
            // crossing into a new block mapped it synchronously here: 32 map+set_access calls,
            // ~2 ms of idle GPU per 1024-row chunk (nsys, Qwen3.8-27B 4K c32).
            for r in reqs {
                let end = r.c0.saturating_add(r.tokens.len());
                let next = end.saturating_add(lookahead).min(r.prompt_len);
                v.advise(r.slot, u32::try_from(next).unwrap_or(u32::MAX));
            }
        }
        self.ensure_batch_patch(bi)?;
        // Packed rows are contiguous from row 0, so the first `total` rows are the real ones.
        self.patch_moe_rows(bi, total as u32)?;
        self.patch_qwen_conv(bi, total as u32)?;
        let tc = self.prefill[bi].t as usize;
        let riding = std::mem::take(&mut self.pf_riders);
        let decode_rows = if riding > 0
            && riding < reqs.len()
            && request_plan.is_some()
            && !self.pf_seg_prefix
            && reqs[..riding].iter().all(|r| r.tokens.len() == 1)
        {
            riding
        } else {
            0
        };
        let riding = if decode_rows > 0 && self.riders.as_ref().is_some_and(|r| r.serves(bi)) {
            decode_rows
        } else {
            0
        };

        // Stage ids/pos/slot rows + the request table, then upload. `pf_batch`
        // is taken out for the duration so `self` stays borrowable.
        let mut pb = self.pf_batch.take().expect("checked Some");
        pb.kvlen_buf[0] = reqs
            .iter()
            .map(|r| (r.c0 + r.tokens.len()) as i32)
            .max()
            .unwrap_or(0);
        let staged = (|| -> Result<()> {
            self.pf_ids.resize(tc, 0);
            self.pf_pos.resize(tc, 0);
            pb.slot_buf.resize(tc, 0);
            pb.req_buf.clear();
            pb.req_buf.push(reqs.len() as i32);
            let mut cur = 0usize;
            for r in reqs {
                for (k, &token) in r.tokens.iter().enumerate() {
                    self.pf_ids[cur + k] = r.embedding_token.unwrap_or(token) as i32;
                    self.pf_pos[cur + k] = (r.c0 + k) as i32;
                    pb.slot_buf[cur + k] = r.slot as i32;
                }
                pb.req_buf.extend_from_slice(&[
                    cur as i32,
                    r.tokens.len() as i32,
                    r.slot as i32,
                    (r.c0 + r.tokens.len()) as i32,
                ]);
                cur += r.tokens.len();
            }
            if let (Some(ple), Some(t_ple)) = (self.ple.as_mut(), self.t_ple_emb) {
                let ed = ple.table.embed_dim;
                self.ple_buf.clear();
                self.ple_buf.resize(tc * ed, 0);
                let mut pcur = 0usize;
                for r in reqs {
                    if r.c0 == 0 {
                        ple.reset_slot(r.slot);
                    }
                    let len = r.tokens.len();
                    ple.gather_slot_seq(
                        r.slot,
                        r.tokens,
                        &mut self.ple_buf[pcur * ed..(pcur + len) * ed],
                    );
                    pcur += len;
                }
                // SAFETY: self.ple_buf lives on self past the synchronize below.
                unsafe {
                    self.be.memcpy_htod_async(
                        self.devp[t_ple].base,
                        bytemuck::cast_slice(&self.ple_buf),
                        &self.stream,
                    )?;
                }
            }
            // Trailing pad rows continue the LAST request's positions (legacy
            // pad semantics: garbage KV past a frontier lands in rows that
            // slot's own next writes overwrite before they become readable).
            let last = reqs.last().expect("non-empty");
            let (mut p, s) = (last.c0 + last.tokens.len(), last.slot as i32);
            for k in cur..tc {
                self.pf_ids[k] = 0;
                self.pf_pos[k] = p.min(self.max_ctx - 1) as i32;
                pb.slot_buf[k] = s;
                p += 1;
            }
            if let Some(plan) = &request_plan {
                self.pf_pos.copy_from_slice(&plan.positions);
                pb.slot_buf.copy_from_slice(&plan.slots);
                pb.req_buf.clone_from(&plan.table);
                // A staged bucket's sliding layers write and attend stage by stage. Riders write
                // in stage 0 (one row each) and leave every stage's span table.
                let stages = self.prefill[bi].stages;
                if let Some(rows) = self.packed_prefill.as_ref().and_then(|p| p.stage_rows) {
                    use plow_asset::packed_prefill::{plan_stage, stage_slots};
                    pb.stage_buf.resize_with(2 * stages, Vec::new);
                    for k in 0..stages {
                        let mut table =
                            plan_stage(plan, k, rows as usize).map_err(RuntimeError::Rejected)?;
                        if riding > 0 {
                            table.drain(1..1 + 4 * riding);
                            table[0] -= riding as i32;
                        }
                        pb.stage_buf[2 * k] =
                            stage_slots(plan, k, rows as usize).map_err(RuntimeError::Rejected)?;
                        pb.stage_buf[2 * k + 1] = table;
                    }
                }
            }
            // Riders leave the attention's request table (they attend in `riders`); the chain's
            // other per-request sites keep every request.
            pb.req_attn_buf.clone_from(&pb.req_buf);
            if riding > 0 {
                pb.req_attn_buf.drain(1..1 + 4 * riding);
                pb.req_attn_buf[0] -= riding as i32;
            }
            if let Some(riders) = self.riders.as_mut() {
                riders.arm(
                    &self.be,
                    reqs[..riding].iter().map(|r| (r.slot, (r.c0 + 1) as u32)),
                    &self.stream,
                )?;
            }
            for m in [&pb.d_slot, &pb.d_req, &pb.d_req_attn] {
                self.be.poison_table(m.base, m.len, &self.stream)?;
            }
            if let Some(pack) = self
                .packed_prefill
                .as_ref()
                .filter(|_| request_plan.is_some())
            {
                for stage in &pack.stages {
                    for t in [stage.slot as usize, stage.request as usize] {
                        self.be
                            .poison_table(self.devp[t].base, self.devp[t].len, &self.stream)?;
                    }
                }
            }
            let mut uploads: smallvec::SmallVec<[(u64, &[u8]); 16]> = smallvec::SmallVec::new();
            uploads.push((
                self.devp[self.t_ids].base,
                bytemuck::cast_slice(&self.pf_ids[..tc]),
            ));
            uploads.push((
                self.devp[self.t_pos].base,
                bytemuck::cast_slice(&self.pf_pos[..tc]),
            ));
            uploads.push((pb.d_slot.base, bytemuck::cast_slice(&pb.slot_buf[..tc])));
            uploads.push((pb.d_req.base, bytemuck::cast_slice(&pb.req_buf)));
            uploads.push((pb.d_req_attn.base, bytemuck::cast_slice(&pb.req_attn_buf)));
            uploads.push((
                self.devp[self.t_kvlen].base,
                bytemuck::cast_slice(&pb.kvlen_buf),
            ));
            if request_plan.is_some() {
                if let Some(pack) = self.packed_prefill.as_ref() {
                    for (stage, bufs) in pack
                        .stages
                        .iter()
                        .zip(pb.stage_buf.chunks(2))
                        .take(self.prefill[bi].stages)
                    {
                        uploads.push((
                            self.devp[stage.slot as usize].base,
                            bytemuck::cast_slice(&bufs[0][..tc]),
                        ));
                        uploads.push((
                            self.devp[stage.request as usize].base,
                            bytemuck::cast_slice(&bufs[1]),
                        ));
                    }
                }
            }
            self.pf_stage
                .upload_batch(&self.be, &self.stream, &uploads)?;
            // Rows whose token only the device knows, overwritten after the staged upload.
            let parked = !synchronize;
            if !device_ids.is_empty() {
                let d_last = self
                    .pipe
                    .as_ref()
                    .ok_or_else(|| {
                        RuntimeError::Rejected(
                            "device-sourced rows need the decode pipeline".into(),
                        )
                    })?
                    .d_last
                    .base;
                let ids_base = self.devp[self.t_ids].base;
                for &(row, slot) in device_ids {
                    self.be.memcpy_dtod_async(
                        ids_base + u64::from(row) * 4,
                        d_last + u64::from(slot) * 4,
                        4,
                        &self.stream,
                    )?;
                }
            }
            if parked {
                if let Some(pipe) = self.pipe.as_ref() {
                    self.be.event_record(&pipe.body_ev, &self.stream)?;
                }
            }
            Ok(())
        })();
        self.pf_batch = Some(pb);
        if let Err(error) = staged {
            if let Some(riders) = self.riders.as_mut() {
                riders.disarm();
            }
            let _ = self.be.stream_synchronize(&self.stream);
            return Err(error);
        }

        let (ctr_base, ctr_bytes, mut arg) = {
            let b = &self.prefill[bi];
            (b.d_ctr.base, b.ctr_bytes, b.kernarg)
        };
        if self.attention_gemm.is_some() || self.lib_attention.is_some() {
            self.attention_requests.clear();
            let mut q0 = 0u32;
            for (i, r) in reqs.iter().enumerate() {
                let len = r.tokens.len() as u32;
                if i >= riding {
                    self.attention_requests
                        .push([q0, len, r.slot as u32, r.c0 as u32 + len]);
                }
                q0 += len;
            }
            if let Some(limit) = self.prefill[bi].qsa_dense_limit {
                trim_qsa_dense_requests(&mut self.attention_requests, limit);
            }
        }
        // The Qwen3.5 chain's requests (slot, rows), riders included: its conv and GDN
        // segments run one sequence per request (riders step their GDN state through
        // `gdn_ride` and attend through `Riders`); `launch_prefill_chain` takes the list.
        self.qwen_pack.clear();
        if !self.prefill[bi].qwen_segments.is_empty() {
            self.qwen_pack
                .extend(reqs.iter().map(|r| (r.slot, r.tokens.len() as u32)));
        }
        self.tb_launched = true;
        // One async fill re-arms the bucket's counters AND its tail GQ cursor.
        let launched = (|| -> Result<()> {
            self.be
                .memset_d8_async(ctr_base, 0, ctr_bytes, &self.stream)?;
            if self.packed_prefill.is_some() {
                self.dump_prefill_acts(bi, arg, f_pf, reqs, total, tc, ctr_base, ctr_bytes)?;
                self.pf_seg_window = self
                    .shared_tail
                    .as_ref()
                    .filter(|_| self.pf_seg_prefix)
                    .map(|tail| 0..tail.boundary_segment(bi));
                // The Qwen chain's leading decode rows take the GDN step kernel instead of the
                // scan, whether or not they also ride the attention through `Riders`.
                self.qwen_ride = decode_rows;
                let chain = self.launch_prefill_chain(
                    bi,
                    arg,
                    f_pf,
                    reqs[0].slot,
                    reqs[0].c0,
                    total,
                    tc,
                    synchronize,
                );
                self.pf_seg_window = None;
                chain
            } else {
                let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
                self.be.launch_cooperative(
                    f_pf,
                    self.grid_pf,
                    BLOCK,
                    self.smem_pf,
                    &mut params,
                    Some(&self.stream),
                )
            }
        })();
        if let Some(riders) = self.riders.as_mut() {
            riders.disarm();
        }
        if let Err(error) = launched {
            // A pack the chain never took must not feed the next single-request launch.
            self.qwen_pack.clear();
            let _ = self.be.stream_synchronize(&self.stream);
            return Err(error);
        }
        self.buckets
            .record(crate::obs::bucket::Family::Prefill, total, tc, None);
        if synchronize {
            if let Err(e) = self.be.stream_synchronize(&self.stream) {
                tracing::warn!(
                    error = %e,
                    error_code = ?e.device_code(),
                    fatal = e.is_fatal(),
                    requests = reqs.len(),
                    bucket = bi,
                    rows = total,
                    grid = self.grid_pf,
                    block = BLOCK,
                    smem = self.smem_pf,
                    "batched prefill: stream sync failed"
                );
                return Err(e);
            }
        }

        tracing::debug!(
            requests = reqs.len(),
            rows = total,
            bucket_t = tc,
            slots = ?reqs.iter().map(|r| r.slot).collect::<Vec<_>>(),
            "gpu: batched prefill launch"
        );
        if pf_packlog_on() {
            // One line per launch → parsed into R-per-launch histograms by the
            // RTX-12 packing bench. chunks = per-request packed rows (this tick).
            use std::fmt::Write as _;
            let mut chunks = String::new();
            for (i, r) in reqs.iter().enumerate() {
                let _ = write!(
                    chunks,
                    "{}{}",
                    if i == 0 { "" } else { "," },
                    r.tokens.len()
                );
            }
            eprintln!(
                "PACKLOG R={} rows={} bucket={} chunks=[{}]",
                reqs.len(),
                total,
                tc,
                chunks
            );
        }
        Ok(())
    }
}

fn trim_qsa_dense_requests(reqs: &mut Vec<attention_gemm::Request>, limit: u32) {
    let past = |r: &attention_gemm::Request| r[3].saturating_sub(r[1]) >= limit;
    let first = reqs.iter().position(|r| !past(r));
    let Some(first) = first else {
        reqs.clear();
        return;
    };
    let last = reqs.iter().rposition(|r| !past(r)).expect("non-empty");
    if last + 1 < reqs.len() {
        reqs.truncate(last + 1);
    }
    if first > 0 {
        reqs.drain(..first);
    }
    if let Some(tail) = reqs.last_mut() {
        let c0 = tail[3].saturating_sub(tail[1]);
        if tail[3] > limit {
            tail[1] = limit - c0;
            tail[3] = limit;
        }
    }
}

fn split_chain_pieces(n: usize, mut cuts: Vec<usize>) -> Vec<(usize, usize)> {
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts {
        if cut > start && cut < n {
            pieces.push((start, cut));
            start = cut;
        }
    }
    if start < n {
        pieces.push((start, n));
    }
    pieces
}

#[cfg(test)]
mod chain_piece_tests {
    use super::{split_chain_pieces, trim_qsa_dense_requests};

    #[test]
    fn qsa_dense_attention_requests_clamps_and_stays_contiguous() {
        // Chunk past sparse boundary: skips dense FA4 completely.
        let mut reqs = vec![[0, 8192, 0, 16384]];
        trim_qsa_dense_requests(&mut reqs, 2051);
        assert!(reqs.is_empty());
        // Chunk 0 (0..8192): clamps to 2051 dense rows.
        let mut reqs = vec![[0, 8192, 0, 8192]];
        trim_qsa_dense_requests(&mut reqs, 2051);
        assert_eq!(reqs, vec![[0, 2051, 0, 2051]]);
        // Mixed pack: trims leading/trailing sparse-only requests, keeps interior contiguous.
        let mut reqs = vec![
            [0, 64, 0, 4096],
            [64, 128, 1, 128],
            [192, 64, 2, 4096],
            [256, 3000, 3, 3000],
            [3256, 64, 4, 8192],
        ];
        trim_qsa_dense_requests(&mut reqs, 2051);
        assert_eq!(
            reqs,
            vec![[64, 128, 1, 128], [192, 64, 2, 4096], [256, 2051, 3, 2051]]
        );
    }

    #[test]
    fn fp8_blk_grouped_cuts_isolate_singleton_eager_pieces() {
        // Segments 3 and 7 are fp8_blk_grouped -> cuts [3, 4, 7, 8] isolate (3,4) and (7,8).
        let pieces = split_chain_pieces(10, vec![3, 4, 7, 8]);
        assert_eq!(pieces, vec![(0, 3), (3, 4), (4, 7), (7, 8), (8, 10)]);
        // Boundary segments (0 and n-1) stay isolated without empty pieces.
        assert_eq!(
            split_chain_pieces(5, vec![0, 1, 4, 5]),
            vec![(0, 1), (1, 4), (4, 5)]
        );
    }
}
