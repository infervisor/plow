use super::*;

impl AmdEngine {
    pub fn overlap_evidence(&self, rank: usize) -> AmdOverlapRankEvidence {
        let range = |name: String, address_space, start, len: u64| AmdOwnedRange {
            name,
            address_space,
            start,
            end: start.checked_add(len).unwrap_or(u64::MAX),
        };
        let mut ranges = Vec::with_capacity(self.devp.len() + 3);
        ranges.push(range(
            "d_tens".into(),
            "device",
            self.d_tens.base,
            self.d_tens.len,
        ));
        ranges.extend(
            self.tensor_names
                .iter()
                .zip(&self.devp)
                .filter(|(name, _)| !packet::names::is_checkpoint_weight(name))
                .map(|(name, mem)| range(format!("devp:{name}"), "device", mem.base, mem.len)),
        );
        ranges.push(range(
            "h_scalar".into(),
            "host_pinned",
            self.h_scalar.as_ptr() as usize as u64,
            self.h_scalar.len() as u64,
        ));
        if let Some(mem) = &self.d_trace {
            ranges.push(range("d_trace".into(), "device", mem.base, mem.len));
        }
        let queue_ids = if self.be.queue_count() == 0 {
            Vec::new()
        } else {
            vec![self.be.queue_identity()]
        };
        AmdOverlapRankEvidence {
            rank,
            queue_count: self.be.queue_count(),
            prefill_ranges: ranges.clone(),
            decode_ranges: ranges,
            prefill_queue_ids: queue_ids.clone(),
            decode_queue_ids: queue_ids,
        }
    }

    /// Bring the engine up from a compiled blob and a directory of gfx950 code
    /// objects.
    ///
    /// With `checkpoint`, the model weights are bound by tensor name and the
    /// engine produces real tokens. Without it, every tensor is still allocated
    /// and the schedule still runs at full size — so the TIMING is real and the
    /// TOKENS are not. That mode exists because it isolates dispatch cost from
    /// a multi-minute weight upload, and it must never be mistaken for the
    /// other; the load log says which one you got.
    pub fn load(
        be: Arc<HsaBackend>,
        blob_path: &Path,
        hsaco_dir: &Path,
        checkpoint: Option<&Path>,
    ) -> Result<Self> {
        Self::load_rank(be, blob_path, hsaco_dir, checkpoint, None, None)
    }

    /// Bring up the VMM-backed KV pool, or `None` to keep the flat allocation.
    ///
    /// **This is growth, not paging.** One contiguous VA reservation per
    /// (full layer, K|V) spans the whole `[batch][kvh][max_ctx][hd]` tensor —
    /// exactly the shape `devgen` declares — so the tensor table keeps ONE base
    /// per tensor and [`AmdEngine::kv_rebase`]'s `base + slot·stride` is
    /// unchanged. Physical granules are mapped at each sequence's decode
    /// frontier. There is no block table and no indirection in the hot loop.
    ///
    /// What it buys: a slot's HBM follows its live context instead of
    /// `max_ctx`. On Gemma-4-31B (10 full layers, `kvh_full` 4, `hd_full` 512
    /// bf16) the head window is `max_ctx * 1024 B` and the granule is 2 MiB, so
    /// at `max_ctx` 16384 that is 16 MiB in 8 blocks of 2048 rows each.
    /// MEASURED at B=8, ~1k live context: 75.55 GiB resident vs 83.05 flat —
    /// **7.50 GiB of the 10.0 GiB full-layer reservation reclaimed**, TPOT
    /// unchanged (38.0 vs 39.0 ms). The ratio is `max_ctx / live_ctx`, so it
    /// grows with the emitted context: at 128k the same pool would hold 2.5 GiB
    /// of an 80 GiB tensor.
    ///
    /// Every failure is a warn + `None` — the flat path is always correct, so a
    /// missing `config.json` or a geometry the blob does not match must not
    /// stop the engine loading. The route is automatic when the flat tensor slab
    /// exceeds VRAM; `--amd-vmm-kv=true|false` / `PLOW_VMM_KV=1|0` overrides it.
    ///
    /// Only FULL-attention `kv.{l}.k`/`.v` are backed. Sliding-window rings are
    /// bounded by `window`, not by context, so they have nothing to grow into,
    /// and fp8 scale tensors are 1/128th the size — both stay flat, which is
    /// also what the CUDA path does.
    pub(super) fn vmm_bringup(
        be: &Arc<HsaBackend>,
        blob: &DevBlob,
        checkpoint: Option<&Path>,
        hsaco_kv: Option<&plow_asset::serve_manifest::KvGeometry>,
        batch: usize,
        required: bool,
    ) -> Option<VmmKv> {
        let configured = crate::config::RuntimeConfig::get().amd.vmm_kv;
        if !select_vmm_kv(configured, required) {
            return None;
        }
        if configured.is_none() {
            tracing::info!("flat tensor slab exceeds VRAM; enabling VMM KV");
        }
        if !be.has_vmm() {
            tracing::warn!("PLOW_VMM_KV=1 but this ROCr has no hsa_amd_vmem_* — vmm off");
            return None;
        }
        let ckpt = checkpoint?;
        let find = |name: &str| blob.tensors.iter().position(|t| t.name == name);
        let bytes_of = |name: &str| find(name).map(|i| blob.tensors[i].bytes);
        let packet_max_ctx = (bytes_of("in.pos")? / 4) as u32;
        let batch = u32::try_from(batch).ok()?;

        let kv = match hsaco_kv {
            Some(kv) => Some(kv.clone()),
            None => plow_asset::serve_manifest::KvGeometry::from_config(ckpt),
        };
        let mut geo = match kv.and_then(|kv| VmmGeometry::from_kv(&kv, packet_max_ctx, batch)) {
            Some(g) => g,
            None => {
                tracing::warn!("vmm off: no usable KV geometry in the serve manifest");
                return None;
            }
        };
        // KV dtype from the blob, not from config.json: the emitter declares
        // `kv.{l}.k_scale` iff that layer's cache is fp8 e4m3 (1 B/elem).
        // Presence is the discriminator — byte size alone is ambiguous
        // (2x ring vs 2x elem).
        geo.elem = match geo.full_layers.first() {
            Some(&l) => match find(&format!("kv.{l}.k_scale")) {
                Some(_) => 1,
                None => 2,
            },
            None => return None,
        };
        // Every full layer's declared bytes must equal the batch-major shape at
        // that elem. A mismatch is geometry drift, and backing a VA range the
        // kernel indexes differently is a silent wrong token.
        for &l in &geo.full_layers {
            for t in ["k", "v"] {
                match bytes_of(&format!("kv.{l}.{t}")) {
                    Some(b) if b == geo.full_tensor_bytes() => {}
                    other => {
                        tracing::warn!(
                            layer = l,
                            declared = ?other,
                            expected = geo.full_tensor_bytes(),
                            "vmm off: full-layer KV bytes mismatch"
                        );
                        return None;
                    }
                }
            }
        }

        // The block is the GROWTH quantum. On ROCr `hsa_amd_vmem_set_access`
        // costs ~3-4 us per CALL and is flat in size (measured, gfx950/ROCm
        // 7.2.4 — `tests/hsa_vmm.rs`), where CUDA measured `cuMemSetAccess` at
        // ~69 us per 2 MiB granule. That 20x is why the AMD default is the
        // granule itself instead of the 64 MiB-class block the CUDA feasibility
        // review settled on: the finest quantum the hardware can map costs
        // nothing extra here, and finer means less HBM held per slot.
        // 0 = query the device granularity (2 MiB measured on gfx950).
        let block_hint = (crate::config::RuntimeConfig::get().vmm_block_mib() as u64) << 20;
        let block_hint = match block_hint {
            0 => VmmOps::granularity(&**be).ok()?,
            b => b,
        };
        match VmmKv::new(Arc::clone(be) as Arc<dyn VmmOps>, geo, block_hint, 0) {
            Ok(mut kv) => {
                kv.enable_block_recycling(crate::memory::vmm::kv_pool_cap());
                if crate::config::RuntimeConfig::get().vmm_deferred_reclaim() {
                    kv.enable_deferred_reclaim();
                }
                Some(kv)
            }
            Err(e) => {
                tracing::warn!(error = %e, "vmm off: pool bringup failed");
                None
            }
        }
    }

    /// Bring up ONE RANK of a tensor-parallel group.
    ///
    /// With `tp = None` this is [`AmdEngine::load`] and every path below is the
    /// single-GPU one, bit-for-bit. With `Some`, three things change and nothing
    /// else does:
    ///
    /// 1. weights bind this rank's **shard** (`crate::asset::shard`);
    /// 2. `act.og_tp`/`act.dg_tp` are bound into the **peer region** instead of
    ///    ordinary VRAM, so the row-parallel partials are peer-visible;
    /// 3. the kernarg carries `rank`/`n_gpu`/`xctr`/`peer_scratch`.
    ///
    /// The blob's own declared TP degree must match the group's — see the check
    /// below, which is the difference between a clear refusal and a rank
    /// silently binding a quarter of a weight it needed all of.
    pub fn load_rank(
        be: Arc<HsaBackend>,
        blob_path: &Path,
        hsaco_dir: &Path,
        checkpoint: Option<&Path>,
        tp: Option<TpBind>,
        shared_ckpt: Option<Arc<crate::asset::checkpoint::Checkpoint>>,
    ) -> Result<Self> {
        let t_rank = Instant::now();
        crate::knob_spec::check_assets(blob_path)?;
        let image = crate::asset::packet_image::PacketImage::open(blob_path)?;
        let _build = image.build_info().ok().flatten();
        let raw = &image.raw;
        let arch = EngineDevice::arch(&*be);
        if let Some(target) = image.blob.abi(raw)?.and_then(|a| a.target) {
            target
                .check_hsa(&arch)
                .map_err(|e| RuntimeError::Rejected(format!("{}: {e}", blob_path.display())))?;
        }
        let n_cu_dev = EngineDevice::sm_count(&*be);
        // ACCEPT L2-DOMAIN PLACEMENT AND CHECK IT AT OBJECT LOAD, rather than making the operator
        // assert it by env. scripts/build_gfx942.sh now ships -DPLOW_L2_PLACE_DISPATCH by default
        // and plowc places gfx942 blobs by default, so the env gate had become a broken default:
        // a stock build would emit a placed blob and then refuse to load it. The real guard is
        // stronger than the env var ever was -- `plow_l2_place_dispatch_1` is checked against the
        // OBJECT below, so a genuinely mismatched pairing is still refused, by inspection instead
        // of by assertion. PLOW_L2_PLACE_DISPATCH=1 still works for anyone scripting it.
        let mut blob = image.blob.clone();
        crate::asset::serve::refuse_concat_features(&blob, raw)?;
        let shards = crate::asset::shard::DeclaredShards::from_blob(&blob, &raw)?;
        // BEFORE anything reads the blob's geometry: `max_ctx`, the KV slot
        // stride, the VMM geometry and the prefill planner all derive from the
        // tensor table, so narrowing here is the whole change and none of them
        // learns about it.
        if let Some(want) = crate::config::RuntimeConfig::get().amd.live_ctx {
            crate::exec::ctx_bound::narrow(&mut blob, want)?;
        }
        let has_fine_xctr = blob
            .progs
            .iter()
            .flat_map(|p| &p.stream)
            .any(|e| e.flags & SE_XCTR != 0);
        let tp_audit_compact = tp.is_some()
            && crate::config::RuntimeConfig::get().amd.tp_audit_compact
            && !has_fine_xctr;
        if tp_audit_compact {
            let status_id = tp.expect("checked").xstatus_id;
            for p in &mut blob.progs {
                patch_tp_xaudit(&mut p.insts, status_id);
            }
        }
        // WHICH PHASE is L2-placed, not "is anything placed". `Builder::finish` skips placement
        // per PROGRAM when that program is segmented, and AMD prefill always is -- so a normal
        // gfx942 blob has a PLACED DECODE program and UNPLACED prefill ones. Requiring the
        // dispatch axis on every object would then reject the stock build over its prefill
        // objects, which correctly do not carry it (the axis is scoped to the decode rows because
        // a set-wide define deadlocks -- see scripts/build_gfx942.sh).
        //
        // WHICH PROGRAMS ARE DECODE. Every program whose ROLE is a decode rung
        // (`packet::devbuild::ProgramRole`, stamped once at blob load); everything else is
        // prefill-side. This used to be the index boundary `decode_rung_lo`, which a merged
        // program table cannot carry (`docs/arch/19-packet-extensions.md`).
        validate_decode_dispatch(
            blob.progs
                .iter()
                .enumerate()
                .filter(|(_, p)| p.role.is_decode_rung()),
        )?;
        let max_decode_batch = blob.decode_phase().map(|p| p.t).max().unwrap_or(1);

        // THIS USED TO ASK `p.t == 1` / `p.t > 1`, WHICH IS A BUG A BATCHED BLOB ALREADY HAD.
        // A decode program emitted at `PLOW_DECODE_BATCH=16` has `t == 16`, so it counted as a
        // PREFILL program: its (correct, default-on) L2 placement was attributed to the prefill
        // object, which is not built with the axis, and every batched gfx942 blob was refused
        // at load unless it was re-emitted with PLOW_L2_PLACE=0 — giving up the -12% placement
        // win to work around a misclassification. Splitting by ROLE asks each object about
        // the programs it will actually be handed.
        let decode_l2_placed = blob.decode_phase().any(|p| p.l2_domains > 0);
        let prefill_l2_placed = blob.prefill_phase().any(|p| p.l2_domains > 0);

        // The blob's n_cu is the grid the schedule was COMPILED for. A device
        // with a different CU count cannot run it: `stream_ofs`/`stream_len` are
        // [n_cu] and workgroup w reads slot w, so a smaller grid silently drops
        // every stream above it and a larger one reads past the table.
        //
        // `--amd-oversub` / PLOW_OVERSUB=1 (expert): accept an OVERSUBSCRIBED
        // grid — blob.n_cu a
        // multiple of the device's CU count — to co-locate several workgroups
        // per CU so one workgroup's gate poll hides behind a sibling's body.
        // The launch grid follows blob.n_cu, so this is only sound when the
        // OBJECT's resource envelope actually fits that many co-resident
        // workgroups (e.g. the occ4 profile at 2/CU: 104 VGPR, 30.7 KB LDS);
        // the persistent kernel SPINS on counters, so a non-resident workgroup
        // is not "slow", it is a DEADLOCK. No occupancy oracle is consulted
        // here — that is why this is env-gated instead of a default. L2-domain
        // placement must be OFF in the blob (the wg->domain map assumes
        // grid == n_cu_dev).
        let oversub_ok = blob.n_cu > n_cu_dev
            && blob.n_cu % n_cu_dev == 0
            && crate::config::RuntimeConfig::get().amd.oversub;
        if blob.n_cu != n_cu_dev && !oversub_ok {
            return Err(RuntimeError::Device(format!(
                "blob compiled for n_cu={} but this device has {n_cu_dev} CUs — \
                 recompile the packet with --n-cu {n_cu_dev} (or, for an oversubscribed \
                 grid on a co-resident object, set PLOW_OVERSUB=1)",
                blob.n_cu
            )));
        }
        if blob.progs.is_empty() {
            return Err(RuntimeError::Device("blob carries no programs".into()));
        }

        // The blob's declared sharding and the caller's group must agree, and
        // the mismatch is refused HERE, before a byte of the checkpoint is read.
        //
        // Without this a sharded blob on the single-GPU path dies ~60 GiB later
        // at the first projection with `SIZE MISMATCH
        // model.layers.0.self_attn.q_proj.weight (blob says 5505024 B,
        // checkpoint has 22020096 B)` — which names the symptom, not the cause,
        // and reads as a corrupt packet rather than as "you asked for one GPU
        // and handed me a four-way shard". The blob knows the answer (`DevTp`,
        // recovered from its own collectives); nobody was asking it.
        //
        // The reverse mismatch is worse and equally refused: an UNSHARDED blob
        // run under a TP group has no `XReduce` at all, so the ranks would each
        // compute the whole layer, never reduce, and produce N identical
        // single-GPU tokens at N times the cost — a "working" run that has
        // silently done nothing parallel.
        let n_gpu = tp.map_or(1, |t| t.n_gpu);
        let rank = tp.map_or(0, |t| t.rank);
        match (blob.tp, tp) {
            (Some(b), _) if b.n_gpu != n_gpu => {
                return Err(RuntimeError::Device(format!(
                    "this packet is SHARDED for tp={} (hidden={}, partial slot {} B) but \
                     this engine is bringing up {n_gpu} rank(s). Every projection in it \
                     is 1/{} wide, so binding it here would fail at the first weight \
                     with a size mismatch. Run it on {} devices, or recompile: \
                     plowc ... --num-gpus {n_gpu}",
                    b.n_gpu, b.hidden, b.slot_bytes, b.n_gpu, b.n_gpu
                )));
            }
            (None, Some(_)) => {
                return Err(RuntimeError::Device(format!(
                    "this packet carries NO collective, so it is compiled for a single \
                     GPU, but a TP group of {n_gpu} was requested. Each rank would run \
                     the whole model and never all-reduce — {n_gpu} identical tokens for \
                     {n_gpu} times the hardware. Recompile: plowc ... --num-gpus {n_gpu}"
                )));
            }
            _ => {}
        }
        if let (Some(b), Some(t)) = (blob.tp, tp) {
            // `dg_tp` is bound at this offset and peers read it at the offset
            // THEY were told. devgen bakes one value into every program's
            // `XReduce.i[2]`; if the host's differs, each rank publishes its
            // `down` partial where no peer looks and the reduction silently sums
            // stale memory.
            if b.slot_bytes != t.slot_b {
                return Err(RuntimeError::Device(format!(
                    "peer layout disagrees with the packet: the host binds partial slot \
                     B at {} B but the packet's XReduce reads it at {} B. Every rank's \
                     `down` partial would land where no peer reads it.",
                    t.slot_b, b.slot_bytes
                )));
            }
            if rank >= n_gpu {
                return Err(RuntimeError::Device(format!(
                    "rank {rank} is outside a group of {n_gpu}"
                )));
            }
        }

        // --- scheduler selection -------------------------------------------
        // Default is the global queue on both phases; it is bit-exact to static
        // and measured faster (the kernel side has GQ beating static prefill by
        // 8.4% on 31B at T=1024). It is downgraded, never silently: no GQ
        // appendix in the blob, or no `_gq` object on disk, and this says so.
        let has_gq = blob.progs.iter().all(|p| !p.gq_stream.is_empty());
        let rt = &crate::config::RuntimeConfig::get().amd;
        let mut sched_prefill = Sched::GlobalQueue;
        let mut sched_decode = Sched::GlobalQueue;
        if let Some(v) = rt.global_queue.as_deref() {
            let s = if v != "0" {
                Sched::GlobalQueue
            } else {
                Sched::Static
            };
            sched_prefill = s;
            sched_decode = s;
        }
        match rt.static_sched.as_deref() {
            Some("decode") => sched_decode = Sched::Static,
            Some("prefill") => sched_prefill = Sched::Static,
            Some(_) => {
                sched_prefill = Sched::Static;
                sched_decode = Sched::Static;
            }
            None => {}
        }
        if !has_gq && (sched_prefill == Sched::GlobalQueue || sched_decode == Sched::GlobalQueue) {
            tracing::info!("blob carries no GQ appendix — both phases fall back to static");
            sched_prefill = Sched::Static;
            sched_decode = Sched::Static;
        }

        let variant = Variant::detect(&blob.progs);
        // Which MLA/MoE-prefill object the PREFILL phase needs — scanned from
        // every program (the prefill buckets carry these opcodes, the decode
        // program never does), so a bucket-only decode packet stays `None` and
        // a whole-layer GLM/Kimi/DeepSeek prefill packet selects the object
        // that actually has the arms instead of silently falling back to
        // `interp_prefill{,_gq}.elf`, whose `default:` case does not trap.
        let prefill_arm = PrefillArm::detect(&blob.progs);

        // THE WIDEST GEMV EACH OBJECT WILL BE HANDED, split the way the objects
        // are. The decode program runs on the decode object; every prefill
        // bucket runs on the prefill object OR the flash object (a flash segment
        // is a prefill segment), so both of those must cover the prefill maximum.
        // Split rather than one global max because the buckets are compiled
        // independently: prefill and flash take `op_gemm.h`'s default MM=1 and
        // legitimately serve the M=1 lm_head GEMV, and folding a batched decode's
        // M into their requirement would refuse them for work they never do.
        // The ROLE is the split, NOT `progs.len() - 1`: with a DECODE BATCH
        // LADDER the last four programs are also decode, and putting them in the prefill half
        // asks the prefill object to cover a batched decode's GEMV — which it legitimately was
        // not built for, so a laddered blob refused itself at load with "widest GEMV asks for
        // M=8 ... interp_prefill_fp8_gq.elf was compiled PLOW_GEMV_MM=1". Loudly, which is the
        // guard working; the other shape of that mistake is rows 1..7 left STALE with no fault.
        let need_m_decode = required_gemv_m(blob.decode_phase());
        let need_m_prefill = required_gemv_m(blob.prefill_phase());
        // Split the same way as the GEMV bucket, and for the same reason: the K3/KDA arms are in
        // BOTH buckets (a K3 layer runs the same graph at T=1 and T>1), so each object has to be
        // asked about the phase it actually serves rather than about the blob as a whole.
        let need_k3_decode = required_k3_op(blob.decode_phase());
        let need_k3_prefill = required_k3_op(blob.prefill_phase());
        let need_qwen_decode = required_qwen_gdn_op(blob.decode_phase());
        let need_qwen_prefill = required_qwen_gdn_op(blob.prefill_phase());
        let need_kda_chunk_decode = required_kda_chunk(blob.decode_phase());
        let need_kda_chunk_prefill = required_kda_chunk(blob.prefill_phase());
        // Op 125 descriptor version 3 is the batched-rung chain's own object.
        let kda_decode_fused = |wide: bool| {
            blob.decode_phase()
                .flat_map(|p| p.insts.iter())
                .any(|i| i.op == DevOp::KdaDecodeFused as u16 && (i.i[7] == 3) == wide)
        };
        let need_kda_decode_fused = kda_decode_fused(false).then_some(());
        let need_kda_decode_wide = kda_decode_fused(true);
        let need_decode_mla_segments = blob.decode_phase().try_fold(false, |need, p| {
            Ok::<_, RuntimeError>(
                need || decode_segment_kinds(p)?
                    .iter()
                    .any(|kind| matches!(kind, DecodeSegmentKind::MlaAttention)),
            )
        })?;
        let need_grouped_moe = blob.decode_phase().try_fold(false, |need, p| {
            Ok::<_, RuntimeError>(
                need || decode_segment_kinds(p)?
                    .iter()
                    .any(|kind| matches!(kind, DecodeSegmentKind::GroupedMoeMxfp4 { .. })),
            )
        })?;
        let graph_phase_segments = graph_phase_xreduce_segments(
            blob_path,
            &blob.progs,
            crate::config::RuntimeConfig::get().amd.phase_objects,
        )?;
        let need_graph_phase_xreduce = graph_phase_segments.iter().any(|s| !s.is_empty());
        let need_xreduce_wave_rs = need_graph_phase_xreduce
            || blob.prefill_phase().any(|p| {
                p.stream
                    .iter()
                    .any(|e| e.flags & packet::dev::SE_XR_WAVE_RS != 0)
            });
        let marked_op = |p: &DevProg, op: DevOp| {
            p.stream.iter().any(|e| {
                e.flags & packet::dev::SE_KDA_INTRA_WAVE_ITEMS != 0
                    && p.insts.get(e.inst as usize).map(|d| d.op) == Some(op as u16)
            })
        };
        let need_kda_intra_wave_items = blob
            .prefill_phase()
            .any(|p| marked_op(p, DevOp::KdaChunkIntra));
        let need_kda_carry_regstate = blob
            .prefill_phase()
            .any(|p| marked_op(p, DevOp::KdaChunkCarry));
        let marked_wu = |p: &DevProg, keys: bool| {
            p.stream.iter().any(|e| {
                e.flags & packet::dev::SE_KDA_WU_LEAN != 0
                    && p.insts
                        .get(e.inst as usize)
                        .is_some_and(|d| d.op == DevOp::KdaChunkWu as u16 && (d.i[5] == 1) == keys)
            })
        };
        let need_kda_wu_lean = blob.prefill_phase().any(|p| marked_wu(p, false));
        let need_gemm_group = blob
            .prefill_phase()
            .any(|p| p.insts.iter().any(|i| i.op == DevOp::GemmGroupPf as u16));
        let need_kda_carry_keyfeed = blob.prefill_phase().any(|p| marked_wu(p, true));
        if let Some(p) = blob
            .prefill_phase()
            .find(|p| p.insts.iter().any(|i| i.op == DevOp::KdaDecodeFused as u16))
        {
            return Err(RuntimeError::Device(format!(
                "KdaDecodeFused is decode-only, but prefill program T={} dispatches it",
                p.t
            )));
        }
        let need_a4w4_decode = required_moe_pf_a4w4(blob.decode_phase());
        let need_moe_pf_atomic_decode = required_moe_pf_accum(blob.decode_phase(), 4);
        let need_moe_pf_det_decode = required_moe_pf_accum(blob.decode_phase(), 5);
        let need_kda_conv_step_db = required_kda_conv_step_db(blob.decode_phase());
        let legacy_kda_decode = first_op_in(blob.decode_phase(), KDA_CONV_STEP_DB_REPLACED_OPS);
        if let Some(p) = blob.prefill_phase().find(|p| {
            p.insts
                .iter()
                .any(|i| i.op == DevOp::KdaConvStateStepG as u16)
        }) {
            return Err(RuntimeError::Device(format!(
                "KdaConvStateStepG is B1 decode-only, but prefill program T={} dispatches it",
                p.t
            )));
        }
        if let Some(p) = blob.decode_phase().find(|p| {
            p.t != 1
                && p.insts
                    .iter()
                    .any(|i| i.op == DevOp::KdaConvStateStepG as u16)
        }) {
            return Err(RuntimeError::Device(format!(
                "KdaConvStateStepG is B1-only, but decode program T={} dispatches it",
                p.t
            )));
        }
        // Gemma-4 MoE, both halves, per phase. Same silent-NOP argument as K3 above.
        let need_gm_decode = first_op_in(blob.decode_phase(), MOE_GEMMA_OPS);
        let need_gm_prefill = first_op_in(blob.prefill_phase(), MOE_GEMMA_OPS);
        let need_gmpf_decode = first_op_in(blob.decode_phase(), MOE_GEMMA_PF_OPS);
        let need_gmpf_prefill = first_op_in(blob.prefill_phase(), MOE_GEMMA_PF_OPS);
        // The KV-encoding SWAP, split per phase for the same reason: the decode object carries
        // FLASH_*_DECODE and the prefill object FLASH_*_PREFILL, so asking each about the blob as
        // a whole would refuse a decode object for a prefill opcode it never runs.
        let need_fp8kv_decode = required_kv_op(blob.decode_phase(), FP8_KV_OPS);
        let need_fp8kv_prefill = required_kv_op(blob.prefill_phase(), FP8_KV_OPS);
        let need_bf16kv_decode = required_kv_op(blob.decode_phase(), BF16_KV_OPS);
        let need_bf16kv_prefill = required_kv_op(blob.prefill_phase(), BF16_KV_OPS);
        // The fp8 WEIGHT axis, per phase for the same reason; the flash object dispatches
        // none of these arms.
        let need_fp8w_decode = first_op_in(blob.decode_phase(), FP8_WEIGHT_OPS);
        let need_fp8w_prefill = first_op_in(blob.prefill_phase(), FP8_WEIGHT_OPS);
        // Will derive_segments route any FlashMlaPrefill segment to the flash object?
        // Then that object MUST carry the V2 arm — the dispatch default is a silent skip.
        let need_mla_v2 = mla_pf_v2_enabled()
            && blob.prefill_phase().any(|p| {
                (p.t >= 2048
                    || p.insts.iter().any(|i| {
                        i.op == DevOp::FlashMlaPrefill as u16
                            && (i.t[7] != packet::dev::TENSOR_NONE16
                                || (i.i[7] >> 8) & 0xff > 1
                                || (i.i[6] >> 9) & 1 == 1)
                    }))
                    && p.insts
                        .iter()
                        .any(|i| i.op == DevOp::FlashMlaPrefill as u16)
            });
        let need_mla_v2_fp8 = mla_pf_v2_enabled()
            && blob.prefill_phase().any(|p| {
                (p.t >= 2048
                    || p.insts.iter().any(|i| {
                        i.op == DevOp::FlashMlaPrefillFp8 as u16
                            && ((i.i[7] >> 8) & 0xff > 1 || i.fj[2] != 0 || sparse_fp8(i))
                    }))
                    && p.insts
                        .iter()
                        .any(|i| i.op == DevOp::FlashMlaPrefillFp8 as u16)
            });
        let need_moe_stage2_lean = blob.prefill_phase().any(has_moe_stage2_mxfp4_segment);
        let need_moe_ep = blob.prefill_phase().any(has_moe_prefill_ep);
        let need_moe_stage1_lean =
            need_moe_ep || blob.prefill_phase().any(has_moe_stage1_mxfp4_segment);
        let need_moe_combine_lean = blob.prefill_phase().any(has_moe_combine_segment);
        let need_moe_fp8_pf = crate::config::RuntimeConfig::get().amd.moe_fp8_pf
            && blob.prefill_phase().any(has_moe_fp8_segment);
        let need_attn_res_f32mix = blob
            .prefill_phase()
            .any(|p| p.insts.iter().any(lean_attn_res_f32mix_inst64));
        if need_moe_ep {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "replicated-input MoE EP requires gfx950 specialist objects, but this device is {arch}"
                )));
            }
            let bind = tp.ok_or_else(|| {
                RuntimeError::Device(
                    "replicated-input MoE EP packet requires a tensor-parallel binding".into(),
                )
            })?;
            if blob
                .prefill_phase()
                .flat_map(|p| &p.insts)
                .filter_map(moe_ep_degree)
                .any(|degree| degree != bind.n_gpu)
            {
                return Err(RuntimeError::Device(format!(
                    "replicated-input MoE EP packet topology does not match TP{}",
                    bind.n_gpu
                )));
            }
            let extra =
                moe_prefill_ep_extra_bytes(blob.prefill_phase(), &blob.tensors, bind.n_gpu)?;
            let allowed = crate::config::RuntimeConfig::get()
                .amd
                .moe_prefill_ep_max_extra_bytes
                .ok_or_else(|| RuntimeError::Device(format!(
                    "replicated-input MoE EP requires {extra} additional resident bytes per rank for decode-safe companion weights; set PLOW_MOE_PREFILL_EP_MAX_EXTRA_BYTES to an audited capacity >= that value"
                )))?;
            if extra > allowed {
                return Err(RuntimeError::Device(format!(
                    "replicated-input MoE EP requires {extra} additional resident bytes per rank, exceeding the audited {allowed}-byte allowance"
                )));
            }
            tracing::info!(
                extra_resident_bytes_per_rank = extra,
                "accepted decode-safe MoE EP companion-weight budget"
            );
        }
        let need_mla_materialized = blob.prefill_phase().any(|p| {
            p.insts.iter().any(|d| {
                d.op == DevOp::MlaMaterializePack as u16
                    || d.op == DevOp::FlashMlaMaterializedPrefill as u16
            })
        });
        if need_mla_materialized && arch != "gfx950" {
            return Err(RuntimeError::Device(format!(
                "materialized MLA prefill requires gfx950, but this device is {arch}"
            )));
        }
        let has_mla_fold = |p: &DevProg| p.insts.iter().any(amd_mla_fold::native);
        let use_mla_fold = blob.progs.iter().any(has_mla_fold);
        if use_mla_fold
            && (arch != "gfx942"
                || tp.is_none_or(|t| t.n_gpu != 8)
                || blob.decode_phase().any(has_mla_fold))
        {
            return Err(RuntimeError::Device(
                "native MLA fold requires gfx942 TP8 prefill".into(),
            ));
        }
        let has_gemm_lt = |p: &DevProg| p.insts.iter().any(|d| d.op == DevOp::GemmLtPf as u16);
        let use_gemm_lt = blob.progs.iter().any(has_gemm_lt)
            || (arch == "gfx950"
                && crate::config::RuntimeConfig::get().amd.gemm_group_lt
                && blob
                    .progs
                    .iter()
                    .flat_map(|p| &p.insts)
                    .any(|d| d.op == DevOp::GemmGroupPf as u16));
        let gemma_gemm_lt = blob
            .progs
            .iter()
            .flat_map(|p| &p.insts)
            .any(|d| d.op == DevOp::GemmLtPf as u16 && d.i[3] == 3);
        if use_gemm_lt
            && (!amd_gemm_lt::arch_matches(&blob.progs, &arch)
                || !amd_gemm_lt::topology_matches(&blob.progs, tp.as_ref().map(|b| b.n_gpu)))
        {
            return Err(RuntimeError::Device(
                "hipBLASLt projection requires a qualified gfx942/gfx950 topology and mode".into(),
            ));
        }
        let has_gemm_blk = |p: &DevProg| p.insts.iter().any(|d| d.op == DevOp::GemmBlkPf as u16);
        let use_gemm_blk = blob.progs.iter().any(has_gemm_blk);
        if use_gemm_blk
            && (arch != "gfx942"
                || tp.is_none_or(|b| b.n_gpu != 8)
                || blob.decode_phase().any(has_gemm_blk))
        {
            return Err(RuntimeError::Device(
                "block-scale FP8 projection requires gfx942 TP8 prefill".into(),
            ));
        }
        let wants_gemma4_glu =
            arch == "gfx942" && blob.prefill_phase().any(amd_gemma4_glu::program_candidate);
        let wants_gemma4_glu_fp8 = arch == "gfx942"
            && blob
                .prefill_phase()
                .any(amd_gemma4_glu::program_fp8_candidate);
        let wants_gemma4_down = arch == "gfx942"
            && blob
                .prefill_phase()
                .any(amd_gemma4_glu::program_down_candidate);
        let wants_gemma4_output = arch == "gfx942"
            && blob
                .prefill_phase()
                .any(amd_gemma4_glu::program_output_candidate);
        // Weights and scale grids the route binds in its own layout (shuffled, doubled).
        let gemm_blk_bound = if use_gemm_blk {
            amd_gemm_blk::bound_weights(&blob.progs)?
        } else {
            Default::default()
        };
        let native_ocp_weights = if arch == "gfx950" {
            native_ocp_fp8_weights(&blob.progs)
        } else {
            Default::default()
        };
        let has_index_tp = |p: &DevProg| p.insts.iter().any(|d| d.op == DevOp::IndexTpPf as u16);
        let use_index_tp = blob.progs.iter().any(has_index_tp);
        if use_index_tp
            && (arch != "gfx942"
                || tp.is_none_or(|b| b.n_gpu != 8)
                || blob.decode_phase().any(has_index_tp)
                || !crate::device::Backend::peer(&*be).is_some_and(|p| p.peer_host_writable()))
        {
            return Err(RuntimeError::Device(
                "TP indexer requires gfx942 TP8 prefill with host-mapped peer status".into(),
            ));
        }
        let has_moe_aiter =
            |p: &DevProg| p.insts.iter().any(|d| d.op == DevOp::MoeAiterFp8Pf as u16);
        let use_moe_aiter = blob.progs.iter().any(has_moe_aiter);
        let resident_tables = amd_moe_aiter::resident_tables(&blob.progs, &blob.tensors)?;
        // i[7] = 2 is the gfx950 companion slab: bound per layer like the resident layout.
        let use_resident_moe = resident_tables.iter().any(Option::is_some)
            || blob
                .progs
                .iter()
                .flat_map(|p| &p.insts)
                .any(|d| d.op == DevOp::MoeAiterFp8Pf as u16 && d.i[7] == 2);
        if use_moe_aiter
            && (!matches!(arch.as_str(), "gfx942" | "gfx950") || tp.is_none_or(|b| b.n_gpu != 8))
        {
            return Err(RuntimeError::Device(
                "AITER MoE requires gfx942 or gfx950 TP8".into(),
            ));
        }
        let use_sparse_mla = crate::config::RuntimeConfig::get().amd.mla_pf_aiter;
        check_sparse_fp8_packet(
            &blob.progs,
            &blob.tensors,
            &arch,
            hsaco_dir.join(amd_sparse_mla::OBJECT16).exists(),
        )?;
        check_dsa_select_local(
            &blob.progs,
            &blob.tensors,
            &arch,
            tp.is_some_and(|t| t.n_gpu == 8),
        )?;
        check_xalltoall_heads(&blob.progs, &blob.tensors, &arch)?;
        if use_sparse_mla && arch != "gfx942" {
            return Err(RuntimeError::Device(
                "sparse AITER MLA requires gfx942".into(),
            ));
        }
        let need_xr_attnres = blob
            .prefill_phase()
            .any(|p| p.insts.iter().any(xreduce_attnres_inst));

        // --- code objects ---------------------------------------------------
        // Resolve the symbol immediately after each load: the HSA backend
        // creates a fresh executable per load, so a later load makes an earlier
        // handle unreachable even though its resolved kernel object stays valid.
        //
        // The packet's `build.json` says which arms the PREFILL object must have
        // been compiled with; `check_prefill_object` refuses a pairing that does
        // not, because the AMD `default:` writes nothing rather than trapping.
        // Read once, here, so a broken manifest fails before any object is
        // loaded rather than between two of them.
        let requires = build_requires(blob_path)?;
        let packet_decode_requires = packet_decode_arm_requirements(blob.decode_phase());
        let packet_prefill_requires = packet_prefill_arm_requirements(blob.prefill_phase());
        let mut modules = Vec::new();
        let mut k_xaudit = None;
        let mut k_state_clear = None;
        let mut k_token_capture = None;
        let mut prefill_moe_align_bm64 = false;
        let state_clear_device = crate::config::RuntimeConfig::get().amd.state_clear_device;
        // Task-13 per-rung co-load: an optional SECOND decode object for the low
        // rungs (PLOW_HSACO_LOWRUNG=<dir>), so rung 1-2 traffic runs the tight
        // single-slot codegen while wide rungs keep the batched object. Same
        // resolution, same pairing checks, different directory.
        let lowrung_dir = crate::config::RuntimeConfig::get()
            .amd
            .hsaco_lowrung
            .clone()
            // DISCOVERED, not required. `scripts/build_gfx942.sh PLOW_DECODE_TIERS=…`
            // writes the matched objects to `<objdir>/lowrung<w>/`, and until now the only
            // thing that turned them into a `dir:w` spec was a loop in
            // `scripts/glm53_serve_inner.sh` — so every OTHER caller (bringup_gate.sh, a
            // bare `plowrt serve`, anyone following docs/BUILD.md) silently served without
            // them even when they sat right there next to the object it did load.
            //
            // That is not a small default. `PLOW_GEMV_MM` is a compiled CEILING, so a
            // rung-1 packet running a width-4 object computes four rows per decode GEMV and
            // discards three: building the tiers and naming them is worth +24.9% output
            // tok/s and -20.7% TPOT at concurrency 1 on GLM-5.3 TP8
            // (docs/amd/tp-bringup-mi300x.md §7b), and the campaign that froze that
            // baseline had `hsaco_lowrung: None`.
            //
            // An explicit setting still wins, and an empty one still means "off" — this
            // only fills in the value the directory layout already implies.
            .or_else(|| {
                let name = object_name(Phase::Decode, variant, prefill_arm, sched_decode);
                let found = discover_lowrung_tiers(hsaco_dir, &name);
                // LOGGED, because a derived decision is the one thing an env dump cannot show.
                // `serve_replay` records what the operator set; this is what the layout decided
                // for them, and the difference between the two is 24.9% output tok/s.
                match &found {
                    Some(spec) => tracing::info!(
                        spec = %spec,
                        "decode tiers discovered next to the object dir (PLOW_HSACO_LOWRUNG unset)"
                    ),
                    None => tracing::info!(
                        dir = %hsaco_dir.display(),
                        "no decode tiers: no matching {name} in lowrung<w>/ beside the object dir. A packet whose \
                         decode ladder is wider than 1 runs the wide object's body at every rung \
                         — build them with scripts/build_gfx942.sh PLOW_DECODE_TIERS=…"
                    ),
                }
                found
            })
            .filter(|d| !d.is_empty());
        let mut dense_prefill_object = false;
        // ARMED-ness of the decode object, for the one status line at the end of load.
        // Every decode object opened must carry it, low rungs included: a ladder whose
        // rungs disagree runs the hierarchy on some ticks and not others.
        let mut decode_objects = 0usize;
        let mut decode_objects_gate_hier = 0usize;
        let mut prefill_objects = 0usize;
        let mut prefill_objects_gate_hier = 0usize;
        let mut dense_flash_object = false;
        type LK = (HsaKernel, bool);
        let mut load_one_in = |phase: Phase,
                               sched: Sched,
                               dir: &Path,
                               gemv_need: Option<u32>|
         -> Result<LK> {
            let name = object_name(phase, variant, prefill_arm, sched);
            let path = dir.join(&name);
            // WHICH OBJECT, BY NAME, AT INFO — and this line is not cosmetic.
            //
            // `variant` and `prefill_arm` are DETECTED from the packet's opcodes
            // ([`Variant::detect`]), so which object a run opens is a DERIVED fact, not a build
            // choice, and nothing printed it. `Variant::detect` matches `GemvFp8` and the three
            // fp8-KV flash ops; it does NOT match the block-scaled `*Fp8Blk` family, so a
            // GLM-5.2 packet — every one of whose fp8 kernels is block-scaled — detects as
            // `Bf16` and runs on `interp_decode_gq.elf`. That is correct (the `*Fp8Blk` cases in
            // interp.hip are outside `#if PLOW_FP8`, deliberately), but it is the opposite of
            // what the object names suggest, and a whole campaign of decode-kernel arms was
            // built into `interp_decode_fp8_gq.elf` and measured against a run that never
            // opened it. Its ablation — delete the kernel entirely — read as "the packet costs
            // the same", which was taken as evidence for a protocol floor that does not exist.
            // Rebuilt into the object this line names, the same ablation moves the token by
            // 11.8% (perf-data/plow-gfx942/glm52-packet-protocol-xcd.md).
            tracing::info!(object = %name, path = %path.display(), ?phase, ?variant, ?prefill_arm, ?sched,
                           "code object");
            let image = std::fs::read(&path).map_err(|e| {
                if phase == Phase::Prefill && prefill_arm != PrefillArm::None {
                    RuntimeError::Device(format!(
                        "code object {}: {e} — this packet's prefill programs contain {} \
                         opcodes, which requires {name} in {}, and it is not there. Build it \
                         (scripts/build_gfx950.sh with {}), or serve a packet that does not \
                         need it; falling back to an object without the arms is the AMD \
                         `default:`-does-not-trap bug this check exists to prevent.",
                        path.display(),
                        match prefill_arm {
                            PrefillArm::MlaMoe => "MLA+MoE prefill",
                            PrefillArm::MlaMoeA4w4 => "MLA+A4W4 MoE prefill",
                            PrefillArm::Mla => "MLA prefill",
                            PrefillArm::K3 => "Kimi-K3 block",
                            PrefillArm::K3Moe => "Kimi-K3 block + grouped MoE prefill",
                            PrefillArm::K3MoeA4w4 => "Kimi-K3 block + grouped A4W4 MoE prefill",
                            PrefillArm::None => unreachable!(),
                        },
                        hsaco_dir.display(),
                        match prefill_arm {
                            PrefillArm::MlaMoe => "PLOW_MOE_PREFILL=1",
                            PrefillArm::MlaMoeA4w4 =>
                                "PLOW_MOE_PREFILL=1 PLOW_MOE_PF_A4W4=1 PLOW_MXFP4=1",
                            PrefillArm::Mla => "PLOW_MLA_PREFILL=1",
                            PrefillArm::K3 => "PLOW_K3=1 PLOW_MLA_PREFILL=1",
                            PrefillArm::K3Moe => {
                                "PLOW_K3=1 PLOW_MLA_PREFILL=1 PLOW_MOE_PREFILL=1"
                            }
                            PrefillArm::K3MoeA4w4 => {
                                "PLOW_K3=1 PLOW_MLA_PREFILL=1 PLOW_MOE_PREFILL=1 \
                                 PLOW_MOE_PF_A4W4=1 PLOW_MXFP4=1"
                            }
                            PrefillArm::None => unreachable!(),
                        },
                    ))
                } else {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                }
            })?;
            check_interpreter_waves(
                elf_symbol_u32(&image, "plow_geom_PLOW_WG_WAVES"),
                phase,
                &path,
            )?;
            let syms = elf_symbol_names(&image);
            if phase == Phase::Prefill {
                prefill_moe_align_bm64 = syms.contains(&"plow_moe_align_bm64_1");
                if blob.prefill_phase().any(has_moe_aiter) && !prefill_moe_align_bm64 {
                    return Err(RuntimeError::Device(
                        "AITER MoE requires an MPF_BM=64 align object".into(),
                    ));
                }
            }
            check_gate_hier_object(&syms, &path, phase, sched)?;
            if phase == Phase::Decode {
                decode_objects += 1;
                decode_objects_gate_hier += usize::from(syms.contains(&GATE_HIER_SYM));
            } else {
                prefill_objects += 1;
                prefill_objects_gate_hier += usize::from(syms.contains(&GATE_HIER_SYM));
            }
            let packed_prefill_abi = syms.contains(&PACKED_PREFILL_ABI_SYM);
            let dense = syms.contains(&"plow_packed_prefill_dense_consumers_1");
            match phase {
                Phase::Prefill => dense_prefill_object = dense,
                Phase::Flash => dense_flash_object = dense,
                _ => {}
            }
            if let (Phase::Prefill, Some(req)) = (phase, requires.as_ref()) {
                check_prefill_object(&syms, &path, req)?;
            }
            if phase == Phase::Prefill {
                check_prefill_object(&syms, &path, &packet_prefill_requires)?;
            }
            if let (Phase::Decode, Some(req)) = (phase, requires.as_ref()) {
                check_decode_object(
                    &syms,
                    &path,
                    req,
                    need_moe_pf_atomic_decode,
                    need_moe_pf_det_decode,
                )?;
            }
            if phase == Phase::Decode {
                check_decode_object(
                    &syms,
                    &path,
                    &packet_decode_requires,
                    need_moe_pf_atomic_decode,
                    need_moe_pf_det_decode,
                )?;
            }
            if let (Phase::Decode, true, Some(bind)) = (phase, syms.contains(&XR_TAGGED_SYM), tp) {
                // A tagged one-shot object spins on data tags instead of the xctr gate;
                // it finds its region from the status id every collective carries and
                // needs a blob whose XReduce packets keep the parity/width contract, at
                // most 8 peers (one tag word per rank), and the compact TP audit (the
                // exact copy audit reads the counter gate the tagged arm never bumps).
                // Refuse here rather than trap on the device.
                if bind.n_gpu > 8 {
                    return Err(RuntimeError::Device(format!(
                        "{} ({XR_TAGGED_SYM}): tagged one-shot XReduce supports at most 8 \
                         ranks, got TP{}",
                        path.display(),
                        bind.n_gpu
                    )));
                }
                if !crate::config::RuntimeConfig::get().amd.tp_audit_compact {
                    return Err(RuntimeError::Device(format!(
                        "{} ({XR_TAGGED_SYM}): tagged one-shot XReduce requires the compact TP \
                         audit; unset PLOW_TP_AUDIT_COMPACT=0 or build with PLOW_XR_TAGGED=0",
                        path.display()
                    )));
                }
                let slot = crate::exec::tp::PeerLayout::xr_tag_slot_cfg();
                if slot % 256 != 0 || slot < crate::exec::tp::PeerLayout::XR_TAG_SLOT {
                    return Err(RuntimeError::Device(format!(
                        "PLOW_XR_TAG_SLOT={slot} must be a multiple of 256 and at least {}",
                        crate::exec::tp::PeerLayout::XR_TAG_SLOT
                    )));
                }
                let want = (slot != crate::exec::tp::PeerLayout::XR_TAG_SLOT)
                    .then(|| format!("plow_xr_tag_slot_{slot}"));
                let have = syms
                    .iter()
                    .copied()
                    .find(|s| s.starts_with("plow_xr_tag_slot_"));
                if have != want.as_deref() {
                    return Err(RuntimeError::Device(format!(
                        "{} ({XR_TAGGED_SYM}): object tag slot marker {have:?} does not match \
                         PLOW_XR_TAG_SLOT={slot}; build the decode objects with the same value",
                        path.display()
                    )));
                }
                crate::exec::amd_tp::check_xr_tagged_blob(
                    &blob.progs,
                    blob.tp.map_or(0, |b| b.hidden),
                )
                .map_err(|e| {
                    RuntimeError::Device(format!("{} ({XR_TAGGED_SYM}): {e}", path.display()))
                })?;
            }
            // The W_ofold fusion's arm lives in the FLASH object (the V2 MLA-prefill arm's
            // ofold epilogue), and it additionally needs the V2 routing itself: without
            // PLOW_MLA_PF_V2=1 the MLA segments run on the 8-wave prefill kernel, which
            // ignores packet i[6] and leaves unnormalized f32 partials for the fused GEMM
            // to read as bf16 — finite, fluent, wrong. Both must hold to serve this blob.
            if let (Phase::Flash, Some(req)) = (phase, requires.as_ref()) {
                if req.iter().any(|r| r == "PLOW_GLM_OFOLD=1") {
                    if !crate::config::RuntimeConfig::get().amd.mla_pf_v2 {
                        return Err(RuntimeError::Device(
                            "this packet fuses MlaMergeFold+o_proj (W_ofold) and REQUIRES the \
                             V2 MLA-prefill routing: serve with PLOW_MLA_PF_V2=1, or emit \
                             without PLOW_GLM_OFOLD"
                                .into(),
                        ));
                    }
                    if !syms.iter().any(|s| s.contains("plow_glm_ofold_arm")) {
                        return Err(RuntimeError::Device(format!(
                            "packet/object MISMATCH: this packet requires PLOW_GLM_OFOLD=1 \
                             but {} lacks the ofold-aware V2 arm (plow_glm_ofold_arm) — its \
                             flash would write unnormalized f32 partials that the fused \
                             o-GEMM reads as bf16 garbage. Rebuild the flash object from a \
                             tree that carries the arm.",
                            path.display()
                        )));
                    }
                }
                // The DSA SPARSE V2 prefill arm (op 51 t[7] = the per-64-query-tile union
                // table). Same two-part check as ofold above and for the same reason, but a
                // strictly worse failure if it is skipped: the fallback is not garbage that a
                // reader would notice, it is FULL CAUSAL ATTENTION on a model trained sparse —
                // a finite, fluent answer to a different question. Both halves must hold.
                //
                //   * the V2 ROUTING, because without it the MLA segments run on the 8-wave
                //     prefill kernel, whose `exec_flash_mla_prefill` never reads t[7] on op 51
                //     (it now traps there instead, but refusing at load says why).
                //   * the ARM ITSELF, because PLOW_DSA_PF_ARM is off by default: the gathered
                //     instantiation raised the flash object's spill 98 -> 287 for every blob,
                //     so a stock object genuinely has no gathered body to dispatch.
                check_dsa_pf_arm(
                    &syms,
                    &path,
                    req,
                    crate::config::RuntimeConfig::get().amd.mla_pf_v2,
                )?;
                check_mla_nope_arm(&syms, &path, req)?;
            }
            // The standalone flash object contains only flash-prefill arms. Model and
            // GEMV capability checks belong to the general prefill/decode objects; applying
            // them here rejects the intentionally model-neutral flash object.
            if phase != Phase::Flash {
                let need = match phase {
                    Phase::Decode => gemv_need.unwrap_or(need_m_decode),
                    Phase::Prefill => need_m_prefill,
                    Phase::Flash => unreachable!(),
                };
                check_gemv_capacity(&syms, &path, need)?;
                // A decode tier (`gemv_need = Some(w)`) serves only the rungs up to `w`.
                let fused: Vec<&DevProg> = match phase {
                    Phase::Decode => blob.decode_progs(),
                    Phase::Prefill => blob.prefill_progs(),
                    Phase::Flash => unreachable!(),
                }
                .into_iter()
                .filter(|p| gemv_need.is_none_or(|w| p.t <= w))
                .collect();
                check_fused_gemv_capacity(&syms, &path, fused)?;
            }
            if phase == Phase::Decode {
                check_xargmax_capacity(&syms, &path, gemv_need.unwrap_or(max_decode_batch))?;
                check_dec_stage_capacity(&image, &syms, &path, blob.decode_phase())?;
                check_dsa_decode_batch(&syms, &path, blob.decode_phase(), arch == "gfx942")?;
                check_sparse_fp8_object(&syms, &path, blob.decode_phase(), true)?;
            } else if phase == Phase::Flash {
                check_sparse_fp8_object(&syms, &path, blob.prefill_phase(), false)?;
            }
            // Whether this object carries the PLOW_K3 arms the packet dispatches. Refused here
            // rather than tolerated, because AMD's dispatch default is a silent NOP: the run
            // would otherwise complete on untouched buffers instead of failing.
            let need_k3 = match phase {
                Phase::Decode => need_k3_decode,
                Phase::Prefill => need_k3_prefill,
                Phase::Flash => None,
            };
            check_k3_arms(&syms, &path, need_k3)?;
            check_qwen_gdn_arms(
                &syms,
                &path,
                match phase {
                    Phase::Decode => need_qwen_decode,
                    Phase::Prefill => need_qwen_prefill,
                    Phase::Flash => None,
                },
            )?;
            if phase != Phase::Flash {
                let phase_progs = if phase == Phase::Decode {
                    blob.decode_phase()
                } else {
                    blob.prefill_phase()
                };
                check_compiled_opcode_markers(&syms, &path, phase_progs.clone())?;
                check_materialized_residual_input(&syms, &path, phase_progs)?;
            }
            let need_chunk = match phase {
                Phase::Decode => need_kda_chunk_decode,
                Phase::Prefill => need_kda_chunk_prefill,
                Phase::Flash => None,
            };
            check_kda_chunk(&syms, &path, need_chunk)?;
            if phase == Phase::Decode {
                check_moe_pf_a4w4(&syms, &path, need_a4w4_decode)?;
                check_kda_conv_step_db(&syms, &path, need_kda_conv_step_db, legacy_kda_decode)?;
            }
            let (need_gm, need_gmpf) = match phase {
                Phase::Decode => (need_gm_decode, need_gmpf_decode),
                Phase::Prefill => (need_gm_prefill, need_gmpf_prefill),
                Phase::Flash => (None, None),
            };
            check_moe_gemma_arms(&syms, &path, need_gm, need_gmpf)?;
            if phase == Phase::Flash && need_mla_v2 && !syms.contains(&MLA_PF_V2_SYM) {
                return Err(RuntimeError::Device(format!(
                    "PLOW_MLA_PF_V2=1 routes FlashMlaPrefill segments to {}, but it was \
                     compiled without the V2 arm (no `{MLA_PF_V2_SYM}`). The dispatch default \
                     writes NOTHING, so those packets would silently skip. Rebuild the flash \
                     object (`-DPLOW_MLA_PF_V2_ARM=ON` in runtime/CMakeLists.txt; \
                     scripts/build_gfx942.sh enables it) or unset PLOW_MLA_PF_V2.",
                    path.display()
                )));
            }
            if phase == Phase::Flash && need_mla_v2_fp8 && !syms.contains(&MLA_PF_V2_FP8_SYM) {
                return Err(RuntimeError::Device(format!(
                    "PLOW_MLA_PF_V2=1 routes FlashMlaPrefillFp8 segments to {}, but it was \
                     compiled without the fp8 V2 arm (no `{MLA_PF_V2_FP8_SYM}`). Rebuild the \
                     fp8-KV flash object or unset PLOW_MLA_PF_V2.",
                    path.display()
                )));
            }
            // L2-PLACED BLOB vs OBJECT. This is the guard the PLOW_L2_PLACE_DISPATCH env var used
            // to stand in for, moved to where it can be VERIFIED. A placed program's `seg` is an
            // L2 domain, not a wave class, so an object built without the axis would run every
            // packet on the wrong domain -- plausible output, inverted locality, no error.
            let phase_l2_placed = match phase {
                Phase::Decode => decode_l2_placed,
                Phase::Prefill | Phase::Flash => prefill_l2_placed,
            };
            if phase_l2_placed && !syms.contains(&L2_DISPATCH_SYM) {
                return Err(RuntimeError::Device(l2_pairing_refusal(&path, phase)));
            }
            // Whether this object's KV ENCODING matches the packet's. Both directions — the axis
            // is a swap, so each object is missing an arm the other has.
            let (need_fp8, need_bf16) = match phase {
                Phase::Decode => (need_fp8kv_decode, need_bf16kv_decode),
                Phase::Prefill | Phase::Flash => (need_fp8kv_prefill, need_bf16kv_prefill),
            };
            check_kv_encoding(&syms, &path, need_fp8, need_bf16)?;
            let need_fp8_weights = match phase {
                Phase::Decode => need_fp8w_decode,
                Phase::Prefill => need_fp8w_prefill,
                Phase::Flash => None,
            };
            check_fp8_weight_arms(&syms, &path, need_fp8_weights)?;
            if let (Phase::Prefill, Some(req)) = (phase, requires.as_ref()) {
                check_prefill_geometry(&image, &path, req)?;
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let m = EngineDevice::module_load(&*be, &image).map_err(|e| {
                RuntimeError::Device(format!(
                    "{name}: {e} — a BUNDLED object gives exactly this; was it \
                     run through clang-offload-bundler --unbundle?"
                ))
            })?;
            let sym = symbol_name(phase, sched, &arch);
            let k = EngineDevice::get_function(&*be, &m, &sym)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {sym}: {e}")))?;
            if phase == Phase::Decode && tp_audit_compact && k_xaudit.is_none() {
                k_xaudit = Some(
                    EngineDevice::get_function(&*be, &m, "plow_xctr_audit").map_err(|e| {
                        RuntimeError::Device(format!(
                            "{name}: compact TP audit requested but plow_xctr_audit is absent: {e}"
                        ))
                    })?,
                );
            }
            if phase == Phase::Decode && state_clear_device && k_state_clear.is_none() {
                k_state_clear = Some(
                    EngineDevice::get_function(&*be, &m, "plow_state_clear").map_err(|e| {
                        RuntimeError::Device(format!(
                            "{name}: device recurrent-state clear requested but \
                                 plow_state_clear is absent: {e}. Rebuild the decode object"
                        ))
                    })?,
                );
            }
            if phase == Phase::Decode
                && k_token_capture.is_none()
                && syms.contains(&"plow_token_capture")
            {
                k_token_capture = Some(EngineDevice::get_function(&*be, &m, "plow_token_capture")?);
            }
            // STALE-OBJECT REFUSAL. An object's kernarg segment is its explicit
            // args, 8-aligned, plus the COv5 implicit block — a FIXED 256 B tail
            // that hipcc emits only when the kernel uses a hidden arg (the flash
            // object does not, and reports the bare struct size; prefill and
            // decode do, and report that + 256). Those are the only two legal
            // values for a kernel whose one argument is `PlowProgram`, and both
            // are DERIVED from `size_of::<DevProgram>()` below rather than
            // written as literals — the struct has grown twice already
            // (128 -> 136 with `seg_ofs`, 136 -> 144 with `l2_domains`), and a
            // literal here goes stale exactly when it is most needed.
            //
            // This matters because the launcher writes that implicit block at
            // OUR `size_of::<DevProgram>()`. An object built against a different
            // struct loads and resolves happily, then reads its own fields, or
            // its block/grid dimensions, from the wrong offsets and faults
            // somewhere unrelated. Refuse it by name here instead.
            const IMPLICIT: u32 = 256;
            let want = (std::mem::size_of::<DevProgram>() as u32 + 7) & !7;
            let got = k.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; this build's PlowProgram needs {want} \
                     (or {} with the COv5 implicit block) — the code object is STALE. Rebuild it \
                     with scripts/build_gfx950.sh. A mismatched object does not fail to load; it \
                     faults mid-run.",
                    want + IMPLICIT
                )));
            }
            modules.push(m);
            Ok((k, packed_prefill_abi))
        };

        let (k_prefill, packed_prefill_prefill_abi) =
            load_one_in(Phase::Prefill, sched_prefill, hsaco_dir, None)?;
        let (k_decode, _) = load_one_in(Phase::Decode, sched_decode, hsaco_dir, None)?;
        // Task-13: the low-rung decode tier ladder. Each tier's pairing checks
        // run with ITS need (the widest rung it will serve), not the blob-wide
        // max — an MM=4 object legitimately serves rungs 1-2 of a B=32 blob.
        // `PLOW_HSACO_LOWRUNG` is either `<dir>` (max 2) or
        // `dir:max[,dir:max]...`; selection takes the narrowest
        // tier that fits, so the list is sorted ascending here.
        let mut decode_tiers: Vec<(u32, HsaKernel)> = Vec::new();
        if let Some(spec) = &lowrung_dir {
            let mut tiers: Vec<(String, u32)> = Vec::new();
            if spec.contains(':') {
                for ent in spec.split(',').filter(|s| !s.is_empty()) {
                    let (d, m) = ent.rsplit_once(':').ok_or_else(|| {
                        RuntimeError::Device(format!(
                            "PLOW_HSACO_LOWRUNG entry `{ent}`: expected dir:max"
                        ))
                    })?;
                    let m: u32 = m.parse().map_err(|_| {
                        RuntimeError::Device(format!(
                            "PLOW_HSACO_LOWRUNG entry `{ent}`: max `{m}` is not a u32"
                        ))
                    })?;
                    tiers.push((d.to_string(), m));
                }
            } else {
                tiers.push((spec.clone(), 2));
            }
            tiers.sort_by_key(|&(_, m)| m);
            for (d, max) in tiers {
                let (k, _) = load_one_in(Phase::Decode, sched_decode, Path::new(&d), Some(max))?;
                decode_tiers.push((max, k));
            }
        }
        // Flash follows the PREFILL scheduler — a flash segment is a prefill
        // segment. Optional: without it every segment runs class 8, which is
        // correct and merely slower.
        let flash_load = load_one_in(Phase::Flash, sched_prefill, hsaco_dir, None);
        let flash_error = flash_load.as_ref().err().map(ToString::to_string);
        let k_flash =
            resolve_flash_object_load(flash_load, need_mla_v2 || need_mla_v2_fp8)?.map(|(k, _)| k);
        if let (None, Some(e)) = (&k_flash, flash_error) {
            tracing::info!(%e, "no flash object — flash segments run on the 8-wave interpreter");
        }
        let seg_geom_rules = match crate::config::RuntimeConfig::get().amd.seg_geom.as_deref() {
            Some(spec) => seg_geom::parse(spec)?,
            None => Vec::new(),
        };
        let (k_prefill_alt, k_flash_alt) = match crate::config::RuntimeConfig::get()
            .amd
            .seg_alt_dir
            .as_deref()
        {
            Some(dir) => {
                let (kp, _) = load_one_in(Phase::Prefill, sched_prefill, dir, None)?;
                let kf = match &k_flash {
                    Some(_) => Some(load_one_in(Phase::Flash, sched_prefill, dir, None)?.0),
                    None => None,
                };
                (Some(kp), kf)
            }
            None => (None, None),
        };
        drop(load_one_in);

        let mut need_mla_small = false;
        if arch == "gfx942" && mla_pf_v2_enabled() {
            for p in blob.prefill_phase() {
                let segments = derive_segments(p)?.len();
                need_mla_small |= segment::small_mla_segments(p, segments)
                    .into_iter()
                    .any(|pure| pure);
            }
        }
        let k_mla_small = if need_mla_small {
            Some(segment::load_small_mla(
                &be,
                hsaco_dir,
                blob_path,
                &arch,
                sched_prefill,
                variant == Variant::Fp8Kv,
                false,
                &mut modules,
            )?)
        } else {
            None
        };

        let mut need_mla_split = false;
        for p in blob.prefill_phase() {
            need_mla_split |= !mla_prefill::split_sites(p, &blob.tensors)?.0.is_empty();
        }
        let k_mla_split = if need_mla_split {
            Some(segment::load_small_mla(
                &be,
                hsaco_dir,
                blob_path,
                &arch,
                sched_prefill,
                true,
                true,
                &mut modules,
            )?)
        } else {
            None
        };

        let k_decode_mla = if need_decode_mla_segments {
            const MARKER: &str = "plow_decode_mla_segment_object_1";
            let name = format!("interp_decode_mla{}.elf", sched_decode.suffix());
            let path = hsaco_dir.join(&name);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "decode MLA segments require packet-paired object {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            if !syms.contains(&MARKER)
                || !syms.contains(&"plow_packet_hash_lo")
                || !syms.contains(&"plow_packet_hash_hi")
            {
                return Err(RuntimeError::Device(format!(
                    "{} is not a packet-paired decode MLA segment object",
                    path.display()
                )));
            }
            check_gate_hier_object(&syms, &path, Phase::Decode, sched_decode)?;
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let symbol = format!("plow_interp_decode_mla_{arch}{}", sched_decode.suffix());
            let kernel = EngineDevice::get_function(&*be, &module, &symbol)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = (std::mem::size_of::<DevProgram>() as u32 + 7) & !7;
            let got = kernel.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; decode MLA interpreter needs {want} (or {} with implicit args)",
                    want + IMPLICIT
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let k_xreduce_wave_rs = if need_xreduce_wave_rs {
            const MARKER: &str = "plow_xreduce_wave_rs_segments_1";
            let name = format!("interp_xreduce{}.elf", sched_prefill.suffix());
            let path = hsaco_dir.join(&name);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "marked XReduceTwoShot segments require {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            if !syms.contains(&MARKER)
                || !syms.contains(&"plow_packet_hash_lo")
                || !syms.contains(&"plow_packet_hash_hi")
            {
                return Err(RuntimeError::Device(format!(
                    "{} is not a packet-paired XReduce wave-RS segment object",
                    path.display()
                )));
            }
            if need_graph_phase_xreduce {
                for marker in [
                    "plow_phase_inventory_xreduce_only_1",
                    "plow_phase_xreduce_wave64_occ2_nospill_1",
                ] {
                    if !syms.contains(&marker) {
                        return Err(RuntimeError::Device(format!(
                            "{} lacks graph phase-object marker `{marker}`",
                            path.display()
                        )));
                    }
                }
                check_compiled_opcode_marker_set(&syms, &path, [DevOp::XReduceTwoShot])?;
            }
            if prefill_l2_placed && !syms.contains(&L2_DISPATCH_SYM) {
                return Err(RuntimeError::Device(l2_pairing_refusal(
                    &path,
                    Phase::Prefill,
                )));
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let symbol = format!("plow_interp_xreduce_{arch}{}", sched_prefill.suffix());
            let kernel = EngineDevice::get_function(&*be, &module, &symbol)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}")))?;
            const IMPLICIT: u32 = 256;
            const MAX_LDS: u32 = 16 * 1024;
            let want = (std::mem::size_of::<DevProgram>() as u32 + 7) & !7;
            let got = kernel.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; XReduce interpreter needs {want} (or {} with implicit args)",
                    want + IMPLICIT
                )));
            }
            let lds = HsaBackend::kernel_lds_bytes(&kernel);
            if lds > MAX_LDS || kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{name}: XReduce specialist resource gate failed: lds={lds}, private={} B",
                    kernel.private_segment_size()
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let k_mla_v2_sv_raw = if arch == "gfx950" && variant != Variant::Fp8Kv && need_mla_v2 {
            let name = format!("interp_mla_v2_sv{}.elf", sched_prefill.suffix());
            let path = hsaco_dir.join(&name);
            if !path.exists() {
                tracing::info!(object = %path.display(),
                    "no raw MLA V2+SV object — pure segments use the interpreter fallback");
                None
            } else {
                let load = (|| -> Result<(Module, HsaKernel)> {
                    let image = std::fs::read(&path).map_err(|e| {
                        RuntimeError::Device(format!("code object {}: {e}", path.display()))
                    })?;
                    let syms = elf_symbol_names(&image);
                    check_mla_v2_sv_raw_symbols(&syms, &path, prefill_l2_placed)?;
                    check_interpreter_waves(
                        elf_symbol_u32(&image, "plow_geom_PLOW_WG_WAVES"),
                        Phase::Flash,
                        &path,
                    )?;
                    check_packet_pairing_stamp(&image, blob_path, &path)?;
                    let module = EngineDevice::module_load(&*be, &image)?;
                    let symbol = symbol_name(Phase::Flash, sched_prefill, &arch);
                    let kernel =
                        EngineDevice::get_function(&*be, &module, &symbol).map_err(|e| {
                            RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}"))
                        })?;
                    const IMPLICIT: u32 = 256;
                    // The GQ twin contributes one 8-byte shared cursor after the 58,368-byte
                    // flash arena; the static twin contains only the arena.
                    const MAX_LDS: u32 = 58_376;
                    let want = (std::mem::size_of::<DevProgram>() as u32 + 7) & !7;
                    let got = kernel.kernarg_size();
                    if got != want && got != want + IMPLICIT {
                        return Err(RuntimeError::Device(format!(
                            "{name}: kernarg segment is {got} B; raw MLA ABI needs {want} \
                             (or {} with COv5 implicit args)",
                            want + IMPLICIT
                        )));
                    }
                    let lds = HsaBackend::kernel_lds_bytes(&kernel);
                    if lds > MAX_LDS || kernel.private_segment_size() != 0 {
                        return Err(RuntimeError::Device(format!(
                            "{name}: raw MLA resource gate failed: LDS={lds} (max {MAX_LDS}), \
                             private={} (required 0)",
                            kernel.private_segment_size()
                        )));
                    }
                    Ok((module, kernel))
                })();
                match load {
                    Ok((module, kernel)) => {
                        modules.push(module);
                        Some(kernel)
                    }
                    Err(e) => {
                        tracing::warn!(%e,
                            "raw MLA V2+SV object rejected — using the interpreter fallback");
                        None
                    }
                }
            }
        } else {
            None
        };

        let mut packed_kda_ops: Vec<DevOp> = blob
            .prefill_phase()
            .flat_map(|prog| &prog.insts)
            .filter_map(|inst| DevOp::ALL.iter().copied().find(|op| *op as u16 == inst.op))
            .filter(|op| {
                matches!(
                    op,
                    DevOp::KdaStateStep
                        | DevOp::KdaConv3
                        | DevOp::KdaStateStepG
                        | DevOp::KdaChunkPrepare
                        | DevOp::KdaChunkIntra
                        | DevOp::KdaChunkWu
                        | DevOp::KdaChunkCarry
                )
            })
            .collect();
        packed_kda_ops.sort_unstable_by_key(|op| *op as u16);
        packed_kda_ops.dedup_by_key(|op| *op as u16);
        let mut load_packed_family = |stem: &str,
                                      symbol_base: &str,
                                      phase: Phase,
                                      markers: &[&str],
                                      fp8_kv: Option<bool>,
                                      required_ops: &[DevOp]|
         -> Result<Option<HsaKernel>> {
            let name = format!("{stem}{}.elf", sched_prefill.suffix());
            let path = hsaco_dir.join(&name);
            if !path.exists() {
                return Ok(None);
            }
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!("code object {}: {e}", path.display()))
            })?;
            let syms = elf_symbol_names(&image);
            if !syms.contains(&PACKED_PREFILL_ABI_SYM)
                || markers.iter().any(|marker| !syms.contains(marker))
            {
                return Err(RuntimeError::Device(format!(
                    "packed-prefill family object {} must advertise `{PACKED_PREFILL_ABI_SYM}` \
                         and markers {:?}; refusing a stale or wrong-family object",
                    path.display(),
                    markers
                )));
            }
            if sched_prefill == Sched::GlobalQueue
                && prefill_l2_placed
                && !syms.contains(&L2_DISPATCH_SYM)
            {
                return Err(RuntimeError::Device(l2_pairing_refusal(&path, phase)));
            }
            check_interpreter_waves(
                elf_symbol_u32(&image, "plow_geom_PLOW_WG_WAVES"),
                phase,
                &path,
            )?;
            check_compiled_opcode_marker_set(&syms, &path, required_ops.iter().copied())?;
            if let Some(want_fp8) = fp8_kv {
                let has_fp8 = syms.contains(&FP8_KV_SYM);
                check_packed_family_kv_encoding(has_fp8, want_fp8)
                    .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let symbol = format!("{symbol_base}_{arch}{}", sched_prefill.suffix());
            let kernel = EngineDevice::get_function(&*be, &module, &symbol)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = (std::mem::size_of::<DevProgram>() as u32 + 7) & !7;
            let got = kernel.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; packed family ABI needs {want} \
                         (or {} with implicit args)",
                    want + IMPLICIT
                )));
            }
            modules.push(module);
            Ok(Some(kernel))
        };
        let packed_kv_infix = if variant == Variant::Fp8Kv {
            "_fp8kv"
        } else {
            ""
        };
        let kda_family_route = crate::config::RuntimeConfig::get().amd.kda_family_route;
        // Token-batch body programs (`TOKEN_BATCH_PROG`): they need the `_tb` family objects
        // and the shared descriptor storage below.
        let has_bodies = blob.prefill_phase().any(|g| g.role.is_token_batch_body());
        // THE PACKED ROUTE FOLLOWS THE PACKET. Unset, it is on exactly when the blob carries
        // packed-prefill siblings or token-batch bodies — the emitter's half of the contract —
        // and a family object those programs need is then a load error by name, not a
        // `None` the mux discovers as "co-packing never fires". `PLOW_PACKED_PREFILL_ROUTE=0`
        // is the rollback.
        let has_siblings = blob.prefill_phase().any(|g| g.role.is_packed_sibling());
        let packed_route = crate::config::RuntimeConfig::get()
            .amd
            .packed_prefill_route
            .unwrap_or(has_siblings || has_bodies);
        let k_packed_mla_norm = if packed_route {
            load_packed_family(
                &format!("interp_packed_mla_norm{packed_kv_infix}"),
                "plow_interp_packed_mla_norm",
                Phase::Prefill,
                &[PACKED_PREFILL_MLA_NORM_SEG_SYM],
                Some(variant == Variant::Fp8Kv),
                &[],
            )?
        } else {
            None
        };
        let packed_nope = blob
            .prefill_phase()
            .any(|g| g.role.is_packed_sibling() && packed_mla_nope(g));
        let k_packed_mla_flash = if packed_route {
            load_packed_family(
                &format!("interp_packed_mla_flash{packed_kv_infix}"),
                "plow_interp_packed_mla_flash",
                Phase::Flash,
                if packed_nope {
                    &[
                        PACKED_PREFILL_MLA_FLASH_SEG_SYM,
                        PACKED_PREFILL_MLA_NOPE_SYM,
                    ]
                } else {
                    &[PACKED_PREFILL_MLA_FLASH_SEG_SYM]
                },
                Some(variant == Variant::Fp8Kv),
                &[],
            )?
        } else {
            None
        };
        // Token-batch body programs run their MLA family segments on the `_tb` twins, which
        // resolve slot-band rows through the shared descriptor. Loaded only when the blob has
        // bodies; absent objects leave the route refused by name at `check_packed_prefill_program`.
        let (k_packed_mla_norm_tb, k_packed_mla_flash_tb) = if packed_route && has_bodies {
            (
                load_packed_family(
                    &format!("interp_packed_mla_norm_tb{packed_kv_infix}"),
                    "plow_interp_packed_mla_norm",
                    Phase::Prefill,
                    &[PACKED_PREFILL_MLA_NORM_SEG_SYM, PACKED_PREFILL_BAND_SYM],
                    Some(variant == Variant::Fp8Kv),
                    &[],
                )?,
                load_packed_family(
                    &format!("interp_packed_mla_flash_tb{packed_kv_infix}"),
                    "plow_interp_packed_mla_flash",
                    Phase::Flash,
                    &[PACKED_PREFILL_MLA_FLASH_SEG_SYM, PACKED_PREFILL_BAND_SYM],
                    Some(variant == Variant::Fp8Kv),
                    &[],
                )?,
            )
        } else {
            (None, None)
        };
        if packed_route {
            let (needs_plain, needs_tb) = crate::exec::amd::packed::packed_mla_families_needed(
                blob.prefill_phase().map(|g| {
                    (
                        g.role.is_packed_sibling(),
                        g.role.is_token_batch_body(),
                        g.insts.iter().map(|d| d.op),
                    )
                }),
            );
            let suffix = sched_prefill.suffix();
            let missing: Vec<String> = [
                (
                    "interp_packed_mla_norm",
                    needs_plain,
                    k_packed_mla_norm.is_some(),
                ),
                (
                    "interp_packed_mla_flash",
                    needs_plain,
                    k_packed_mla_flash.is_some(),
                ),
                (
                    "interp_packed_mla_norm_tb",
                    needs_tb,
                    k_packed_mla_norm_tb.is_some(),
                ),
                (
                    "interp_packed_mla_flash_tb",
                    needs_tb,
                    k_packed_mla_flash_tb.is_some(),
                ),
            ]
            .into_iter()
            .filter(|&(_, needed, loaded)| needed && !loaded)
            .map(|(stem, _, _)| format!("{stem}{packed_kv_infix}{suffix}.elf"))
            .collect();
            if !missing.is_empty() {
                return Err(RuntimeError::Device(format!(
                    "packed-prefill family object(s) {missing:?} are missing from {}: this packet \
                     carries packed-prefill programs and the route is on (auto-selected from the \
                     packet unless PLOW_PACKED_PREFILL_ROUTE is set). Build them with \
                     PLOW_PACKED_PREFILL_CONSUMERS=1 (and PLOW_TOKEN_BATCH_TP_OBJECTS=1 for the \
                     _tb twins) in scripts/build_gfx942.sh, or set PLOW_PACKED_PREFILL_ROUTE=0 to \
                     serve every prefill isolated",
                    hsaco_dir.display()
                )));
            }
        }
        let kda_qpre_required = requires.as_ref().is_some_and(|requires| {
            requires
                .iter()
                .any(|requirement| requirement == "PLOW_KDA_CHUNK_QPRE=1")
        });
        let k_packed_kda = if packed_route || kda_family_route {
            let marker = if need_kda_chunk_prefill.is_some() {
                PACKED_PREFILL_KDA_CHUNK_SEG_SYM
            } else {
                PACKED_PREFILL_KDA_SEG_SYM
            };
            let mut markers = vec![KDA_FAMILY_SEG_SYM, marker];
            if kda_qpre_required {
                markers.push(KDA_CHUNK_QPRE_SYM);
            }
            load_packed_family(
                if crate::config::RuntimeConfig::get().amd.rider_kda {
                    "interp_packed_kda_rider"
                } else if crate::config::RuntimeConfig::get().amd.packed_kda_par {
                    "interp_packed_kda_par"
                } else {
                    "interp_packed_kda"
                },
                "plow_interp_packed_kda",
                Phase::Prefill,
                &markers,
                None,
                &packed_kda_ops,
            )?
        } else {
            None
        };
        drop(load_packed_family);
        let k_xr_attnres = if need_xr_attnres {
            const NAME: &str = "xreduce_attnres_gfx950.elf";
            const SYMBOL: &str = "plow_xreduce_attnres_gfx950";
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "fused XReduceTwoShot+AttnRes has no qualified object for {arch}"
                )));
            }
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                return Err(RuntimeError::Device(format!(
                    "fused XReduceTwoShot+AttnRes requires {NAME}"
                )));
            }
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!("code object {}: {e}", path.display()))
            })?;
            let syms = elf_symbol_names(&image);
            for marker in [XR_ATTNRES_SEG_SYM, XR_ATTNRES_RESOURCE_SYM] {
                if !syms.contains(&marker) {
                    return Err(RuntimeError::Device(format!(
                        "{NAME} lacks required ABI/resource marker `{marker}`"
                    )));
                }
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            let got = kernel.kernarg_size();
            if got != 8 && got != 264 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; raw XR+AttnRes ABI needs 8 (or 264 with implicit args)"
                )));
            }
            if kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: private segment is {} B; raw XR+AttnRes requires zero",
                    kernel.private_segment_size()
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let k_kda_decode_fused = if need_kda_decode_fused.is_some() {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "KdaDecodeFused opcode 125 requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "kda_decode_fused_gfx950.elf";
            const MARKER: &str = "plow_kda_decode_fused_256x16_2";
            const SYMBOL: &str = "plow_kda_decode_fused_256x16_v2";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "opcode 125 requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            if !syms.contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "standalone KDA object {} does not advertise required marker `{MARKER}`;                      refusing a missing, wrong, or stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = (std::mem::size_of::<KdaDecodeFusedArgs>() as u32 + 7) & !7;
            let got = kernel.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; fused KDA ABI needs {want}                      (or {} with COv5 implicit args). Rebuild the standalone object.",
                    want + IMPLICIT
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let k_kda_decode_wide = if need_kda_decode_wide {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "KdaDecodeFused v3 requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "kda_decode_wide_gfx950.elf";
            const MARKER: &str = "plow_kda_decode_wide_3";
            const SYMBOL: &str = "plow_kda_decode_wide_v3";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "op 125 v3 requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "standalone KDA object {} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = (std::mem::size_of::<KdaDecodeWideArgs>() as u32 + 7) & !7;
            let got = kernel.kernarg_size();
            if got != want && got != want + IMPLICIT {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; the v3 ABI needs {want} (or {})",
                    want + IMPLICIT
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let need_xr_native = blob
            .decode_phase()
            .flat_map(|p| p.insts.iter())
            .any(xr_native_inst);
        let k_xr_native = if need_xr_native {
            const NAME: &str = "xr_native_gfx950.elf";
            const MARKER: &str = "plow_xr_native_abi_1";
            const SYMBOL: &str = "plow_xr_native";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_AMD_XR_NATIVE requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            let want = std::mem::size_of::<XrNativeArgs>() as u32;
            let got = kernel.kernarg_size();
            if got < want || kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B (ABI needs {want}) or private memory is used"
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let (k_inproj, d_inproj) = if crate::config::RuntimeConfig::get().amd.lt_fuse
            || crate::config::RuntimeConfig::get().amd.dense_native
        {
            const NAME: &str = "glm_inproj_gfx950.elf";
            const MARKER: &str = "plow_glm_inproj_abi_4";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_AMD_LT_FUSE requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let mut ks = Vec::with_capacity(4);
            for sym in [
                "plow_glm_inproj_partial",
                "plow_glm_inproj_reduce",
                "plow_glm_inproj_partial_f8",
                "plow_glm_dense_glu_reduce",
            ] {
                let k = EngineDevice::get_function(&*be, &module, sym)
                    .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {sym}: {e}")))?;
                let want = std::mem::size_of::<InprojArgs>();
                if (k.kernarg_size() as usize) < want || k.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: {sym} kernarg segment is {} B (ABI needs {want}) or private memory is used",
                        k.kernarg_size()
                    )));
                }
                ks.push(k);
            }
            modules.push(module);
            (
                Some([ks[0], ks[1], ks[2], ks[3]]),
                Some(EngineDevice::alloc(&*be, LT_FUSE_SCRATCH)?),
            )
        } else {
            (None, None)
        };
        let (k_router_native, k_router_fused) = if crate::config::RuntimeConfig::get()
            .amd
            .router_native
        {
            const NAME: &str = "moe_aiter_adapter_gfx950.elf";
            const MARKER: &str = "plow_moe_router_abi_2";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_AMD_ROUTER_NATIVE requires {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} does not advertise `{MARKER}`; refusing a stale adapter",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let mut ks = Vec::with_capacity(2);
            for (sym, want) in [
                (
                    "plow_moe_router_gemm",
                    std::mem::size_of::<RouterGemmArgs>(),
                ),
                (
                    "plow_moe_router_topk",
                    std::mem::size_of::<RouterTopkArgs>(),
                ),
            ] {
                let k = EngineDevice::get_function(&*be, &module, sym)
                    .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {sym}: {e}")))?;
                if (k.kernarg_size() as usize) < want || k.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: {sym} kernarg segment is {} B (ABI needs {want}) or private memory is used",
                        k.kernarg_size()
                    )));
                }
                ks.push(k);
            }
            let fused = if crate::config::RuntimeConfig::get().amd.router_fused {
                const FUSED: &str = "plow_moe_router_fused_abi_1";
                if !elf_symbol_names(&image).contains(&FUSED) {
                    return Err(RuntimeError::Device(format!(
                        "PLOW_AMD_ROUTER_FUSED: {NAME} does not advertise `{FUSED}`"
                    )));
                }
                let k = EngineDevice::get_function(&*be, &module, "plow_moe_router_fused")
                    .map_err(|e| {
                        RuntimeError::Device(format!("{NAME}: plow_moe_router_fused: {e}"))
                    })?;
                let want = std::mem::size_of::<RouterFusedArgs>();
                if (k.kernarg_size() as usize) < want || k.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: plow_moe_router_fused kernarg segment is {} B (ABI needs {want}) or private memory is used",
                        k.kernarg_size()
                    )));
                }
                let ctr = EngineDevice::alloc(&*be, (ROUTER_FUSED_TILES * 4) as u64)?;
                EngineDevice::upload(&*be, &ctr, 0, &[0u8; ROUTER_FUSED_TILES * 4])?;
                Some((k, ctr))
            } else {
                None
            };
            modules.push(module);
            (Some([ks[0], ks[1]]), fused)
        } else {
            (None, None)
        };

        let need_hc_aiter = blob
            .progs
            .iter()
            .flat_map(|p| p.insts.iter())
            .any(hc_aiter_raw);
        let k_hc_aiter = if need_hc_aiter {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "PLOW_GLM_HC_AITER requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "mhc_aiter_gfx950.elf";
            const MARKER: &str = "plow_mhc_aiter_1";
            const SYMS: [(&str, u32); 3] = [
                ("_ZN5aiter37mhc_fused_post_pre_gemm_sqrsum_kernelIDF16bLi4ELi4ELi16ELi32ELi32ELb0ELb0ELb0ELb0EEEvPfS1_PT_S3_S3_S1_S1_S1_iiiii", 84),
                ("_ZN5aiter37mhc_fused_post_pre_gemm_sqrsum_kernelIDF16bLi4ELi4ELi32ELi32ELi32ELb0ELb0ELb0ELb0EEEvPfS1_PT_S3_S3_S1_S1_S1_iiiii", 84),
                ("_ZN5aiter31mhc_pre_big_fuse_rmsnorm_kernelIDF16bLi5ELi4ELi1ELi4096ELi1024ELi1024ELb0EEEvPfS1_PT_S1_S1_S1_S1_S3_S3_iiiifffffii", 116),
            ];
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_GLM_HC_AITER requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let mut ks = Vec::with_capacity(3);
            for (sym, want) in SYMS {
                let k = EngineDevice::get_function(&*be, &module, sym)
                    .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {sym}: {e}")))?;
                let got = k.kernarg_size();
                if got < want || k.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: {sym} kernarg segment is {got} B (ABI needs {want}) or private memory is used"
                    )));
                }
                ks.push(k);
            }
            modules.push(module);
            Some([ks[0], ks[1], ks[2]])
        } else {
            None
        };

        let need_hc_mix = blob
            .decode_phase()
            .flat_map(|p| p.insts.iter())
            .any(|i| hc_mix_raw(i) && !hc_aiter_raw(i));
        let k_hc_mix = if need_hc_mix {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "HcMixDecode requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "hc_mix_decode_gfx950.elf";
            const MARKER: &str = "plow_hc_mix_decode_1";
            const SYMBOL: &str = "plow_hc_mix_decode_r1";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_GLM_HC_MIX_RAW requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "standalone HC mix object {} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = std::mem::size_of::<HcMixArgs>() as u32;
            let got = kernel.kernarg_size();
            if (got != want && got != want + IMPLICIT) || kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B (ABI needs {want}) or private memory is used"
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let need_router = blob
            .decode_phase()
            .flat_map(|p| p.insts.iter())
            .any(router_raw);
        let k_router = if need_router {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "RouterDecode requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "router_decode_gfx950.elf";
            const MARKER: &str = "plow_router_decode_abi_3";
            const SYMBOL: &str = "plow_router_decode";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_GLM_ROUTER_RAW requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "standalone router object {} does not advertise `{MARKER}`",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            const IMPLICIT: u32 = 256;
            let want = std::mem::size_of::<RouterDecodeArgs>() as u32;
            let got = kernel.kernarg_size();
            if (got != want && got != want + IMPLICIT) || kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B (ABI needs {want}) or private memory is used"
                )));
            }
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let need_moe_w8a8_dec = blob
            .decode_phase()
            .flat_map(|p| p.insts.iter())
            .any(packet::dev::moe_w8a8_dec_marked);
        let k_moe_w8a8_dec = if need_moe_w8a8_dec {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "PLOW_MOE_W8A8_DEC requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "moe_w8a8_dec_gfx950.elf";
            const MARKER: &str = "plow_moe_w8a8_dec_abi_1";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_MOE_W8A8_DEC requires standalone object {}: {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} does not advertise `{MARKER}`; refusing a stale object",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            let mut ks = Vec::with_capacity(3);
            for (sym, want) in [
                (
                    "plow_moe_w8a8_dec_glu",
                    std::mem::size_of::<MoeFp8GluArgs>() as u32,
                ),
                (
                    "plow_moe_w8a8_dec_down",
                    std::mem::size_of::<MoeFp8DownArgs>() as u32,
                ),
                (
                    "plow_moe_w8a8_dec_pair",
                    std::mem::size_of::<MoeW8a8DecPairArgs>() as u32,
                ),
            ] {
                let k = EngineDevice::get_function(&*be, &module, sym)
                    .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {sym}: {e}")))?;
                let got = k.kernarg_size();
                if (got != want && got != want + 256) || k.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}/{sym}: kernarg segment is {got} B (ABI needs {want}) or private memory is used"
                    )));
                }
                ks.push(k);
            }
            modules.push(module);
            Some([ks[0], ks[1], ks[2]])
        } else {
            None
        };

        let (k_grouped_moe_glu, k_grouped_moe_down) = if need_grouped_moe {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "standalone grouped MXFP4 MoE requires gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "moe_decode_grouped_mxfp4_gfx950.elf";
            const MARKER: &str = "plow_moe_decode_grouped_mxfp4_abi_1";
            const GLU: &str = "plow_moe_decode_grouped_glu_mxfp4_gfx950";
            const DOWN: &str = "plow_moe_decode_grouped_down_mxfp4_gfx950";
            let path = hsaco_dir.join(NAME);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "grouped MoE segment requires {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            if !syms.contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} lacks required ABI/resource marker `{MARKER}`",
                    path.display()
                )));
            }
            let module = EngineDevice::module_load(&*be, &image)?;
            let glu = EngineDevice::get_function(&*be, &module, GLU)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {GLU}: {e}")))?;
            let down = EngineDevice::get_function(&*be, &module, DOWN)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {DOWN}: {e}")))?;
            const IMPLICIT: u32 = 256;
            for (kernel, want, role) in [
                (glu, std::mem::size_of::<GroupedMoeGluArgs>() as u32, "GLU"),
                (
                    down,
                    std::mem::size_of::<GroupedMoeDownArgs>() as u32,
                    "DOWN",
                ),
            ] {
                let got = kernel.kernarg_size();
                if got != want && got != want + IMPLICIT {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: {role} kernarg segment is {got} B; expected {want} (or {} with implicit args)",
                        want + IMPLICIT
                    )));
                }
                if kernel.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: {role} private segment is {} B; zero scratch is required",
                        kernel.private_segment_size()
                    )));
                }
            }
            modules.push(module);
            (Some(glu), Some(down))
        } else {
            (None, None)
        };

        let k_kda_chunk_intra_cached = if arch == "gfx950" {
            const NAME: &str = "kda_chunk_intra_cached_gfx950.elf";
            const SYMBOL: &str = "plow_kda_chunk_intra_cached_gfx950";
            const MARKERS: [&str; 6] = [
                "plow_kda_intra_cached_abi_1",
                "plow_kda_intra_cached_bt64_d128_1",
                "plow_kda_intra_cached_wave64_1",
                "plow_kda_intra_cached_no_spill_1",
                "plow_kda_intra_cached_static_lds_114688",
                "plow_kda_intra_cached_vgpr_le_96",
            ];
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                None
            } else {
                let load = (|| -> Result<(Module, HsaKernel)> {
                    let image = std::fs::read(&path).map_err(|e| {
                        RuntimeError::Device(format!("code object {}: {e}", path.display()))
                    })?;
                    let syms = elf_symbol_names(&image);
                    for marker in MARKERS {
                        if !syms.contains(&marker) {
                            return Err(RuntimeError::Device(format!(
                                "cached KDA-intra object {} lacks required ABI/resource marker `{marker}`",
                                path.display()
                            )));
                        }
                    }
                    let module = EngineDevice::module_load(&*be, &image)?;
                    let kernel =
                        EngineDevice::get_function(&*be, &module, SYMBOL).map_err(|e| {
                            RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}"))
                        })?;
                    let want = std::mem::size_of::<KdaChunkIntraCachedArgs>() as u32;
                    let got = kernel.kernarg_size();
                    let lds = HsaBackend::kernel_lds_bytes(&kernel);
                    let private = kernel.private_segment_size();
                    if got != want && got != want + 256 {
                        return Err(RuntimeError::Device(format!(
                            "{NAME}: kernarg segment is {got} B; cached KDA-intra ABI needs {want} (or {} with COv5 implicit args)",
                            want + 256
                        )));
                    }
                    if lds != 114_688 || private != 0 {
                        return Err(RuntimeError::Device(format!(
                            "{NAME}: resource gate failed: LDS={lds} (required 114688), private={private} (required 0)"
                        )));
                    }
                    Ok((module, kernel))
                })();
                match load {
                    Ok((module, kernel)) => {
                        tracing::info!(
                            object = %path.display(),
                            symbol = SYMBOL,
                            "cached KDA-intra object accepted"
                        );
                        modules.push(module);
                        Some(kernel)
                    }
                    Err(e) => {
                        tracing::warn!(%e, "cached KDA-intra object rejected — using interpreter fallback");
                        None
                    }
                }
            }
        } else {
            None
        };

        let k_kda_chunk_intra_wave_items = if need_kda_intra_wave_items {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "marked KDA-intra wave-item segments require gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "kda_chunk_intra_wave_items_gfx950.elf";
            const SYMBOL: &str = "plow_kda_chunk_intra_wave_items_gfx950";
            let path = hsaco_dir.join(NAME);
            let image = read_kda_intra_wave_items_object(&path)?;
            let syms = elf_symbol_names(&image);
            check_kda_intra_wave_items_symbols(&syms, &path)?;
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            let want = std::mem::size_of::<KdaChunkIntraCachedArgs>() as u32;
            let got = kernel.kernarg_size();
            let lds = HsaBackend::kernel_lds_bytes(&kernel);
            let private = kernel.private_segment_size();
            if got != want && got != want + 256 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; wave-item KDA-intra ABI needs {want} (or {} with COv5 implicit args)",
                    want + 256
                )));
            }
            if lds != 131_072 || private != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: resource gate failed: LDS={lds} (required 131072), private={private} (required 0)"
                )));
            }
            tracing::info!(
                object = %path.display(),
                symbol = SYMBOL,
                "KDA-intra wave-item object accepted"
            );
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let k_kda_chunk_carry_regstate = if need_kda_carry_regstate {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "marked KDA carry regstate segments require gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "kda_chunk_carry_regstate_gfx950.elf";
            const SYMBOL: &str = "plow_kda_chunk_carry_regstate_gfx950";
            let path = hsaco_dir.join(NAME);
            let image = read_kda_carry_regstate_object(&path)?;
            let syms = elf_symbol_names(&image);
            check_kda_carry_regstate_symbols(&syms, &path)?;
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            let want = std::mem::size_of::<KdaChunkCarryRegstateArgs>() as u32;
            let got = kernel.kernarg_size();
            let lds = HsaBackend::kernel_lds_bytes(&kernel);
            let private = kernel.private_segment_size();
            if got != want && got != want + 256 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; KDA carry regstate ABI needs {want} (or {} with COv5 implicit args)",
                    want + 256
                )));
            }
            if lds != KDA_CARRY_REGSTATE_LDS || private != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: resource gate failed: LDS={lds} (required {KDA_CARRY_REGSTATE_LDS}), private={private} (required 0)"
                )));
            }
            tracing::info!(
                object = %path.display(),
                symbol = SYMBOL,
                "KDA carry regstate object accepted"
            );
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let mut load_kda_lean = |name: &str,
                                 symbol: &str,
                                 what: &str,
                                 markers: &[&str],
                                 kernarg: u32,
                                 lds: u32|
         -> Result<HsaKernel> {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "marked {what} segments require gfx950, but this device is {arch}"
                )));
            }
            let path = hsaco_dir.join(name);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "marked {what} segments require {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            for marker in markers {
                if !syms.contains(marker) {
                    return Err(RuntimeError::Device(format!(
                        "{what} object {} lacks required ABI/resource marker `{marker}`",
                        path.display()
                    )));
                }
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, symbol)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}")))?;
            let got = kernel.kernarg_size();
            if got != kernarg && got != kernarg + 256 {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; {what} ABI needs {kernarg} (or {} with COv5 implicit args)",
                    kernarg + 256
                )));
            }
            let got_lds = HsaBackend::kernel_lds_bytes(&kernel);
            let private = kernel.private_segment_size();
            if got_lds != lds || private != 0 {
                return Err(RuntimeError::Device(format!(
                    "{name}: resource gate failed: LDS={got_lds} (required {lds}), private={private} (required 0)"
                )));
            }
            tracing::info!(object = %path.display(), symbol, "{what} object accepted");
            modules.push(module);
            Ok(kernel)
        };
        let k_gemm_group = if need_gemm_group {
            Some(load_kda_lean(
                "gemm_group_pf_gfx950.elf",
                "plow_gemm_group_pf_gfx950",
                "grouped prefill GEMM",
                &["plow_gemm_group_pf_abi_1"],
                std::mem::size_of::<GemmGroupArgs>() as u32,
                GEMM_GROUP_LDS,
            )?)
        } else {
            None
        };
        let k_kda_chunk_wu_lean = if need_kda_wu_lean {
            Some(load_kda_lean(
                "kda_chunk_wu_lean_gfx950.elf",
                "plow_kda_chunk_wu_lean_gfx950",
                "KDA Wu lean",
                &KDA_WU_LEAN_MARKERS,
                std::mem::size_of::<KdaChunkWuLeanArgs>() as u32,
                KDA_WU_LEAN_LDS,
            )?)
        } else {
            None
        };
        let (k_kda_chunk_wu_lean_keys, k_kda_chunk_carry_keyfeed) = if need_kda_carry_keyfeed {
            let wu = load_kda_lean(
                "kda_chunk_wu_lean_keys_gfx950.elf",
                "plow_kda_chunk_wu_lean_keys_gfx950",
                "KDA Wu lean keys",
                &KDA_WU_LEAN_MARKERS,
                std::mem::size_of::<KdaChunkWuLeanArgs>() as u32,
                KDA_WU_LEAN_LDS,
            )?;
            let carry = load_kda_lean(
                "kda_chunk_carry_regstate_keyfeed_gfx950.elf",
                "plow_kda_chunk_carry_regstate_keyfeed_gfx950",
                "KDA carry keyfeed",
                &KDA_CARRY_KEYFEED_MARKERS,
                std::mem::size_of::<KdaChunkCarryKeyfeedArgs>() as u32,
                KDA_CARRY_REGSTATE_LDS,
            )?;
            (Some(wu), Some(carry))
        } else {
            (None, None)
        };
        let kda_carry_split_max = crate::config::RuntimeConfig::get().amd.kda_carry_split;
        let kda_carry_multi = crate::config::RuntimeConfig::get().amd.kda_carry_multi;
        let k_kda_carry_multi = if k_kda_chunk_carry_keyfeed.is_some() && kda_carry_multi {
            Some(load_kda_lean(
                "kda_chunk_carry_multi_gfx950.elf",
                "plow_kda_chunk_carry_multi_gfx950",
                "KDA carry multi",
                &["plow_kda_carry_multi_abi_1"],
                std::mem::size_of::<KdaCarryMultiArgs>() as u32,
                KDA_CARRY_REGSTATE_LDS,
            )?)
        } else {
            None
        };
        let k_kda_carry_split = if k_kda_chunk_carry_keyfeed.is_some() && kda_carry_split_max >= 2 {
            let kernarg = std::mem::size_of::<KdaCarrySplitArgs>() as u32;
            let mut load = |symbol: &str, lds: u32| {
                load_kda_lean(
                    "kda_chunk_carry_split_gfx950.elf",
                    symbol,
                    "KDA carry split",
                    &["plow_kda_carry_split_abi_1"],
                    kernarg,
                    lds,
                )
            };
            Some([
                load(
                    "plow_kda_chunk_carry_split_seg_gfx950",
                    KDA_CARRY_REGSTATE_LDS,
                )?,
                load("plow_kda_chunk_carry_split_combine_gfx950", 1024)?,
                load("plow_kda_chunk_carry_split_fix_gfx950", 0)?,
            ])
        } else {
            None
        };
        let mut k_copy_pairs = None;
        if crate::config::RuntimeConfig::get().amd.snap_kernel && arch == "gfx950" {
            let path = hsaco_dir.join("copy_pairs_gfx950.elf");
            let loaded = (|| -> Result<(Module, HsaKernel)> {
                let image = std::fs::read(&path)
                    .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, "plow_copy_pairs_gfx950")?;
                Ok((module, kernel))
            })();
            match loaded {
                Ok((module, kernel)) => {
                    tracing::info!(object = %path.display(), "snapshot copy object accepted");
                    modules.push(module);
                    k_copy_pairs = Some(kernel);
                }
                Err(e) => tracing::warn!(%e, "snapshot copy object unavailable; DMA copies"),
            }
        }
        let k_kda_rider = if crate::config::RuntimeConfig::get().amd.rider_kda && arch == "gfx950" {
            const NAME: &str = "kda_rider_gfx950.elf";
            const MARKER: &str = "plow_kda_rider_1";
            const SYMBOL: &str = "plow_kda_rider_v1";
            let path = hsaco_dir.join(NAME);
            let loaded = (|| -> Result<(Module, HsaKernel)> {
                let image = std::fs::read(&path)
                    .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
                if !elf_symbol_names(&image).contains(&MARKER) {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: no `{MARKER}` marker"
                    )));
                }
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)?;
                let want = std::mem::size_of::<KdaRiderArgs>() as u32;
                let got = kernel.kernarg_size();
                if (got != want && got != want + 256) || kernel.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: kernarg {got} B (want {want} B) or private segment"
                    )));
                }
                Ok((module, kernel))
            })();
            match loaded {
                Ok((module, kernel)) => {
                    tracing::info!(object = %path.display(), "rider KDA object accepted");
                    modules.push(module);
                    Some(kernel)
                }
                // The rider family object skips one-row spans: without this chain nothing runs them.
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let mut k_kda_spans = KdaSpansKernels::default();
        let amd_cfg = &crate::config::RuntimeConfig::get().amd;
        if amd_cfg.packed_lean_kda_batch && arch == "gfx950" {
            let mut load_spans = |name: &str, symbol: &str, base: u32| -> Option<HsaKernel> {
                let path = hsaco_dir.join(name);
                let loaded = (|| -> Result<(Module, HsaKernel)> {
                    let image = std::fs::read(&path)
                        .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
                    check_packet_pairing_stamp(&image, blob_path, &path)?;
                    let module = EngineDevice::module_load(&*be, &image)?;
                    let kernel = EngineDevice::get_function(&*be, &module, symbol)?;
                    let got = kernel.kernarg_size();
                    let want = [base + 20, base + 24, base + 20 + 256, base + 24 + 256];
                    if !want.contains(&got) || kernel.private_segment_size() != 0 {
                        return Err(RuntimeError::Device(format!(
                            "{name}: kernarg {got} B (want {} B) or private segment",
                            base + 24
                        )));
                    }
                    Ok((module, kernel))
                })();
                match loaded {
                    Ok((module, kernel)) => {
                        tracing::info!(object = %path.display(), symbol, "all-spans lean KDA object accepted");
                        modules.push(module);
                        Some(kernel)
                    }
                    Err(e) => {
                        tracing::warn!(%e, "all-spans lean KDA object unavailable; per-span launches");
                        None
                    }
                }
            };
            if k_kda_chunk_intra_wave_items.is_some() {
                k_kda_spans.intra_wave_items = load_spans(
                    "kda_chunk_intra_wave_items_spans_gfx950.elf",
                    "plow_kda_chunk_intra_wave_items_spans_gfx950",
                    std::mem::size_of::<KdaChunkIntraCachedArgs>() as u32,
                );
            }
            if k_kda_chunk_wu_lean.is_some() {
                k_kda_spans.wu_lean = load_spans(
                    "kda_chunk_wu_lean_spans_gfx950.elf",
                    "plow_kda_chunk_wu_lean_spans_gfx950",
                    std::mem::size_of::<KdaChunkWuLeanArgs>() as u32,
                );
            }
            if k_kda_chunk_wu_lean_keys.is_some() {
                k_kda_spans.wu_lean_keys = load_spans(
                    "kda_chunk_wu_lean_keys_spans_gfx950.elf",
                    "plow_kda_chunk_wu_lean_keys_spans_gfx950",
                    std::mem::size_of::<KdaChunkWuLeanArgs>() as u32,
                );
                k_kda_spans.carry_keyfeed = load_spans(
                    "kda_chunk_carry_regstate_keyfeed_spans_gfx950.elf",
                    "plow_kda_chunk_carry_regstate_keyfeed_spans_gfx950",
                    std::mem::size_of::<KdaChunkCarryKeyfeedArgs>() as u32,
                );
            }
            if k_kda_chunk_carry_regstate.is_some() {
                k_kda_spans.carry_regstate = load_spans(
                    "kda_chunk_carry_regstate_spans_gfx950.elf",
                    "plow_kda_chunk_carry_regstate_spans_gfx950",
                    std::mem::size_of::<KdaChunkCarryRegstateArgs>() as u32,
                );
            }
        }

        let need_mla_pf_dense = crate::config::RuntimeConfig::get().amd.mla_pf_dense
            && blob.prefill_phase().any(|p| {
                p.insts
                    .iter()
                    .any(|d| amd_mla_pf_dense::eligible(d) || amd_mla_pf_dense::eligible_gather(d))
            });
        let need_mla_pf_gather = need_mla_pf_dense
            && blob
                .prefill_phase()
                .any(|p| p.insts.iter().any(amd_mla_pf_dense::eligible_gather));
        let mut k_mla_pf_gather = None;
        let k_mla_pf_dense = if need_mla_pf_dense {
            use amd_mla_pf_dense::{MARKER, OBJECT, SYMBOL};
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "PLOW_MLA_PF_DENSE=1 requires gfx950, but this device is {arch}"
                )));
            }
            let path = hsaco_dir.join(OBJECT);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "PLOW_MLA_PF_DENSE=1 requires {} (build with PLOW_MLA_PF_DENSE=1): {e}",
                    path.display()
                ))
            })?;
            if !elf_symbol_names(&image).contains(&MARKER) {
                return Err(RuntimeError::Device(format!(
                    "{} lacks required ABI marker `{MARKER}`",
                    path.display()
                )));
            }
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{OBJECT}: no symbol {SYMBOL}: {e}")))?;
            let want = std::mem::size_of::<amd_mla_pf_dense::Args>() as u32;
            let got = kernel.kernarg_size();
            if got != want && got != want + 256 {
                return Err(RuntimeError::Device(format!(
                    "{OBJECT}: kernarg segment is {got} B; dense MLA prefill ABI needs {want} (or {} with COv5 implicit args)",
                    want + 256
                )));
            }
            let lds = HsaBackend::kernel_lds_bytes(&kernel);
            let private = kernel.private_segment_size();
            if lds > amd_mla_pf_dense::LDS_MAX || private != 0 {
                return Err(RuntimeError::Device(format!(
                    "{OBJECT}: resource gate failed: LDS={lds} (max {}), private={private} (required 0)",
                    amd_mla_pf_dense::LDS_MAX
                )));
            }
            if need_mla_pf_gather {
                use amd_mla_pf_dense::{GATHER_MARKER, GATHER_SYMBOL};
                if !elf_symbol_names(&image).contains(&GATHER_MARKER) {
                    return Err(RuntimeError::Device(format!(
                        "{} lacks the sparse gather entry (`{GATHER_MARKER}`) this DSA packet needs",
                        path.display()
                    )));
                }
                let g = EngineDevice::get_function(&*be, &module, GATHER_SYMBOL).map_err(|e| {
                    RuntimeError::Device(format!("{OBJECT}: no symbol {GATHER_SYMBOL}: {e}"))
                })?;
                let want = std::mem::size_of::<amd_mla_pf_dense::GatherArgs>() as u32;
                let got = g.kernarg_size();
                if got != want && got != want + 256 {
                    return Err(RuntimeError::Device(format!(
                        "{OBJECT}: gather kernarg segment is {got} B; ABI needs {want}"
                    )));
                }
                if HsaBackend::kernel_lds_bytes(&g) > amd_mla_pf_dense::LDS_MAX
                    || g.private_segment_size() != 0
                {
                    return Err(RuntimeError::Device(format!(
                        "{OBJECT}: gather entry resource gate failed"
                    )));
                }
                k_mla_pf_gather = Some(g);
            }
            tracing::info!(object = %path.display(), lds, gather = need_mla_pf_gather, "dense MLA prefill object accepted");
            modules.push(module);
            Some(kernel)
        } else {
            None
        };

        let need_kda_key_factor = arch == "gfx950"
            && blob
                .prefill_phase()
                .any(|p| !kda_key_factor_segment_pairs(p).is_empty());
        let (k_kda_key_factor_wu, k_kda_key_factor_carry) = if need_kda_key_factor {
            const COMMON: [&str; 7] = [
                "plow_kda_key_factor_abi_1",
                "plow_kda_key_factor_pair_1",
                "plow_kda_key_factor_bt64_d128_v128_1",
                "plow_kda_key_factor_qpre_1",
                "plow_kda_key_factor_wave64_1",
                "plow_kda_key_factor_nospill_1",
                "plow_kda_key_factor_scratch_pair_bf16_1",
            ];
            let specs = [
                (
                    "kda_chunk_key_factor_wu_gfx950.elf",
                    "plow_kda_chunk_key_factor_wu_gfx950",
                    "plow_kda_key_factor_wu_1",
                    "plow_kda_key_factor_wu_vgpr_le_160",
                    std::mem::size_of::<KdaChunkKeyFactorWuArgs>() as u32,
                    0,
                ),
                (
                    "kda_chunk_key_factor_carry_gfx950.elf",
                    "plow_kda_chunk_key_factor_carry_gfx950",
                    "plow_kda_key_factor_carry_1",
                    "plow_kda_key_factor_carry_vgpr_le_160",
                    std::mem::size_of::<KdaChunkKeyFactorCarryArgs>() as u32,
                    14_336,
                ),
            ];
            let paths = specs.map(|spec| hsaco_dir.join(spec.0));
            match (paths[0].exists(), paths[1].exists()) {
                (false, false) => {
                    tracing::warn!(
                        "KDA key-factor segments have no paired objects — using interpreter fallback"
                    );
                    (None, None)
                }
                (a, b) if a != b => {
                    return Err(RuntimeError::Device(format!(
                        "KDA key-factor object pair is incomplete: {} exists={a}, {} exists={b}",
                        paths[0].display(),
                        paths[1].display()
                    )));
                }
                _ => {
                    let mut kernels = Vec::with_capacity(2);
                    for (spec, path) in specs.into_iter().zip(paths) {
                        let image = std::fs::read(&path).map_err(|e| {
                            RuntimeError::Device(format!("code object {}: {e}", path.display()))
                        })?;
                        let syms = elf_symbol_names(&image);
                        for marker in COMMON.into_iter().chain([spec.2, spec.3]) {
                            if !syms.contains(&marker) {
                                return Err(RuntimeError::Device(format!(
                                    "KDA key-factor object {} lacks required marker `{marker}`",
                                    path.display()
                                )));
                            }
                        }
                        check_packet_pairing_stamp(&image, blob_path, &path)?;
                        let module = EngineDevice::module_load(&*be, &image)?;
                        let kernel =
                            EngineDevice::get_function(&*be, &module, spec.1).map_err(|e| {
                                RuntimeError::Device(format!(
                                    "{}: no symbol {}: {e}",
                                    spec.0, spec.1
                                ))
                            })?;
                        let got = kernel.kernarg_size();
                        if got != spec.4 && got != spec.4 + 256 {
                            return Err(RuntimeError::Device(format!(
                                "{}: kernarg segment is {got} B; expected {} (or {} with COv5 implicit args)",
                                spec.0, spec.4, spec.4 + 256
                            )));
                        }
                        let lds = HsaBackend::kernel_lds_bytes(&kernel);
                        let private = kernel.private_segment_size();
                        if lds != spec.5 || private != 0 {
                            return Err(RuntimeError::Device(format!(
                                "{}: resource gate failed: LDS={lds} (required {}), private={private} (required 0)",
                                spec.0, spec.5
                            )));
                        }
                        modules.push(module);
                        kernels.push(kernel);
                    }
                    (Some(kernels[0]), Some(kernels[1]))
                }
            }
        } else {
            (None, None)
        };

        let (k_moe_stage1_mxfp4, k_moe_stage1_a4_quant, k_moe_stage1_a4_reuse) = if arch == "gfx950"
            && need_moe_stage1_lean
        {
            const NAME: &str = "moe_stage1_mxfp4_gfx950.elf";
            const SYMBOL: &str = "plow_moe1_mxfp4_bk256_gfx950";
            const MARKERS: [&str; 6] = [
                "plow_moe1_mxfp4_stage1_abi_1",
                "plow_moe1_mxfp4_stage1_bm64_bn256_bk256_1",
                "plow_moe1_mxfp4_stage1_wave64_1",
                "plow_moe1_mxfp4_stage1_no_spill_1",
                "plow_moe1_mxfp4_stage1_dynamic_lds_119808",
                "plow_moe1_mxfp4_stage1_vgpr_le_192",
            ];
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                (None, None, None)
            } else {
                if !prefill_moe_align_bm64 {
                    return Err(RuntimeError::Device(format!(
                        "lean MoE stage-1 object {} requires a producer advertising plow_moe_align_bm64_1",
                        path.display()
                    )));
                }
                let image = std::fs::read(&path).map_err(|e| {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                })?;
                let syms = elf_symbol_names(&image);
                for marker in MARKERS {
                    if !syms.contains(&marker) {
                        return Err(RuntimeError::Device(format!(
                            "lean MoE stage-1 object {} lacks required ABI/resource marker `{marker}`",
                            path.display()
                        )));
                    }
                }
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, SYMBOL).map_err(|e| {
                    RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}"))
                })?;
                let want = std::mem::size_of::<MoeStage1Mxfp4Args>() as u32;
                let got = kernel.kernarg_size();
                if got != want && got != want + 256 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: kernarg segment is {got} B; lean stage-1 ABI needs {want} (or {} with COv5 implicit args)",
                        want + 256
                    )));
                }
                if kernel.private_segment_size() != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: private segment is {} B; lean stage-1 requires zero",
                        kernel.private_segment_size()
                    )));
                }
                EngineDevice::set_max_dynamic_smem(&*be, kernel, 119_808)?;
                let reuse_markers = [
                    "plow_moe1_a4_reuse_abi_1",
                    "plow_moe1_a4_reuse_wave64_1",
                    "plow_moe1_a4_reuse_four_wave_1",
                    "plow_moe1_a4_reuse_a_only_lds_8192",
                    "plow_moe1_a4_reuse_register_b_1",
                ];
                let (quant, reuse) = if crate::config::RuntimeConfig::get().amd.moe_stage1_a4_reuse
                    && reuse_markers.iter().all(|m| syms.contains(m))
                {
                    let quant =
                        EngineDevice::get_function(&*be, &module, "plow_moe1_quant_sort_a4_gfx950")
                            .map_err(|e| {
                                RuntimeError::Device(format!(
                                    "{NAME}: no A4 quant/sort symbol: {e}"
                                ))
                            })?;
                    let reuse = EngineDevice::get_function(
                        &*be,
                        &module,
                        "plow_moe1_a4_reuse_16x16x128_gfx950",
                    )
                    .map_err(|e| {
                        RuntimeError::Device(format!("{NAME}: no A4 reuse symbol: {e}"))
                    })?;
                    let qwant = std::mem::size_of::<MoeStage1A4QuantArgs>() as u32;
                    let rwant = if syms.contains(&"plow_moe1_a4_token_gather_1") {
                        std::mem::size_of::<MoeStage1A4ReuseArgs>()
                    } else {
                        MOE_STAGE1_A4_SORTED_ARGS
                    };
                    if ![qwant, qwant + 256].contains(&quant.kernarg_size())
                        || ![rwant as u32, rwant as u32 + 256].contains(&reuse.kernarg_size())
                        || quant.private_segment_size() != 0
                        || reuse.private_segment_size() != 0
                    {
                        return Err(RuntimeError::Device(format!(
                            "{NAME}: A4 reuse resource/ABI gate failed (quant args={}, private={}; reuse args={}, private={})",
                            quant.kernarg_size(), quant.private_segment_size(),
                            reuse.kernarg_size(), reuse.private_segment_size()
                        )));
                    }
                    EngineDevice::set_max_dynamic_smem(&*be, reuse, 32_768)?;
                    (Some(quant), Some((reuse, rwant)))
                } else {
                    (None, None)
                };
                modules.push(module);
                (Some(kernel), quant, reuse)
            }
        } else {
            (None, None, None)
        };

        let k_moe_stage2_mxfp4 = if arch == "gfx950" && need_moe_stage2_lean {
            const NAME: &str = "moe_stage2_mxfp4_gfx950.elf";
            const SYMBOL: &str = "plow_moe2_mxfp4_16x16x128_gfx950";
            const MARKERS: [&str; 6] = [
                "plow_moe2_mxfp4_stage2_abi_3",
                "plow_moe2_mxfp4_stage2_layout_shuffled_1",
                "plow_moe2_mxfp4_stage2_no_spill_1",
                "plow_moe2_mxfp4_stage2_f32_scatter_1",
                "plow_moe2_mxfp4_stage2_dynamic_lds_4352",
                "plow_moe2_mxfp4_stage2_vgpr_le_100",
            ];
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                None
            } else {
                if !prefill_moe_align_bm64 {
                    return Err(RuntimeError::Device(format!(
                        "lean MoE object {} requires a prefill producer advertising plow_moe_align_bm64_1",
                        path.display()
                    )));
                }
                let image = std::fs::read(&path).map_err(|e| {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                })?;
                let syms = elf_symbol_names(&image);
                for marker in MARKERS {
                    if !syms.contains(&marker) {
                        return Err(RuntimeError::Device(format!(
                            "lean MoE object {} lacks required ABI/resource marker `{marker}`",
                            path.display()
                        )));
                    }
                }
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, SYMBOL).map_err(|e| {
                    RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}"))
                })?;
                let want = std::mem::size_of::<MoeStage2Mxfp4Args>() as u32;
                let got = kernel.kernarg_size();
                if got != want && got != want + 256 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: kernarg segment is {got} B; lean MoE ABI needs {want} (or {} with COv5 implicit args)",
                        want + 256
                    )));
                }
                EngineDevice::set_max_dynamic_smem(&*be, kernel, 4_352)?;
                modules.push(module);
                Some(kernel)
            }
        } else {
            None
        };

        let k_moe_combine = if arch == "gfx950" && need_moe_combine_lean {
            const NAME: &str = "moe_combine_gfx950.elf";
            const SYMBOL: &str = "plow_moe_combine_fixed_order_gfx950";
            const MARKERS: [&str; 5] = [
                "plow_moe_combine_fixed_order_abi_1",
                "plow_moe_combine_fixed_order_slots16_1",
                "plow_moe_combine_materialized_f32_1",
                "plow_moe_combine_wave64_1",
                "plow_moe_combine_no_spill_1",
            ];
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                None
            } else {
                let image = std::fs::read(&path).map_err(|e| {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                })?;
                let syms = elf_symbol_names(&image);
                for marker in MARKERS {
                    if !syms.contains(&marker) {
                        return Err(RuntimeError::Device(format!(
                            "lean MoE combine object {} lacks required ABI/resource marker `{marker}`",
                            path.display()
                        )));
                    }
                }
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, SYMBOL).map_err(|e| {
                    RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}"))
                })?;
                let want = std::mem::size_of::<MoeCombineArgs>() as u32;
                let got = kernel.kernarg_size();
                if got != want && got != want + 256 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: kernarg segment is {got} B; lean combine ABI needs {want} (or {} with COv5 implicit args)",
                        want + 256
                    )));
                }
                let lds = HsaBackend::kernel_lds_bytes(&kernel);
                let private = kernel.private_segment_size();
                if lds != 0 || private != 0 {
                    return Err(RuntimeError::Device(format!(
                        "{NAME}: resource gate failed: LDS={lds} (required 0), private={private} (required 0)"
                    )));
                }
                modules.push(module);
                Some(kernel)
            }
        } else {
            None
        };

        let k_moe_fp8_pf = if arch == "gfx950" && need_moe_fp8_pf {
            const NAME: &str = "moe_fp8_pf_gfx950.elf";
            const SYMBOLS: [(&str, usize); 5] = [
                (
                    "plow_moe_fp8_glu_pf_gfx950",
                    std::mem::size_of::<MoeFp8GluArgs>(),
                ),
                (
                    "plow_moe_fp8_down_pf_gfx950",
                    std::mem::size_of::<MoeFp8DownArgs>(),
                ),
                (
                    "plow_moe_w8a8_glu_pf_gfx950",
                    std::mem::size_of::<MoeFp8GluArgs>(),
                ),
                (
                    "plow_moe_w8a8_down_pf_gfx950",
                    std::mem::size_of::<MoeFp8DownArgs>(),
                ),
                (
                    "plow_moe_w8a8_down_acc_pf_gfx950",
                    std::mem::size_of::<MoeFp8DownArgs>(),
                ),
            ];
            let path = hsaco_dir.join(NAME);
            if !path.exists() {
                tracing::info!("fp8 MoE prefill segments stay on the interpreter: no {NAME}");
                None
            } else {
                let image = std::fs::read(&path).map_err(|e| {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                })?;
                if !elf_symbol_names(&image).contains(&"plow_moe_fp8_pf_abi_2") {
                    return Err(RuntimeError::Device(format!(
                        "{} lacks the plow_moe_fp8_pf_abi_2 marker",
                        path.display()
                    )));
                }
                let module = EngineDevice::module_load(&*be, &image)?;
                let mut ks = Vec::with_capacity(4);
                for (sym, want) in SYMBOLS {
                    let kernel = EngineDevice::get_function(&*be, &module, sym).map_err(|e| {
                        RuntimeError::Device(format!("{NAME}: no symbol {sym}: {e}"))
                    })?;
                    let got = kernel.kernarg_size();
                    let want = want as u32;
                    if got != want && got != want + 256 {
                        return Err(RuntimeError::Device(format!(
                            "{NAME}: {sym} kernarg segment is {got} B; ABI needs {want}"
                        )));
                    }
                    ks.push(kernel);
                }
                modules.push(module);
                Some([ks[0], ks[1], ks[2], ks[3], ks[4]])
            }
        } else {
            None
        };

        let k_attn_res_f32mix = if need_attn_res_f32mix {
            if arch != "gfx950" {
                return Err(RuntimeError::Device(format!(
                    "f32-mix AttnRes packets require gfx950, but this device is {arch}"
                )));
            }
            const NAME: &str = "attn_res_f32mix_gfx950.elf";
            const SYMBOL: &str = "plow_attn_res_f32mix_gfx950";
            let path = hsaco_dir.join(NAME);
            let image = read_attn_res_f32mix_object(&path)?;
            let syms = elf_symbol_names(&image);
            check_attn_res_f32mix_symbols(&syms, &path)?;
            check_packet_pairing_stamp(&image, blob_path, &path)?;
            let threads = elf_symbol_u32(&image, "plow_attn_res_f32mix_threads")
                .filter(|&n| n != 0 && n % 64 == 0 && n <= 1024)
                .ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "{NAME}: plow_attn_res_f32mix_threads is missing or not a wave64 workgroup"
                    ))
                })?;
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, SYMBOL)
                .map_err(|e| RuntimeError::Device(format!("{NAME}: no symbol {SYMBOL}: {e}")))?;
            let want = std::mem::size_of::<AttnResF32MixArgs>() as u32;
            let got = kernel.kernarg_size();
            if got != want && got != want + 256 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: kernarg segment is {got} B; f32-mix AttnRes ABI needs {want} (or {} with COv5 implicit args)",
                    want + 256
                )));
            }
            let private = kernel.private_segment_size();
            if private != 0 {
                return Err(RuntimeError::Device(format!(
                    "{NAME}: resource gate failed: private={private} (required 0)"
                )));
            }
            tracing::info!(
                object = %path.display(),
                symbol = SYMBOL,
                threads,
                "f32-mix AttnRes object accepted"
            );
            modules.push(module);
            Some((kernel, threads))
        } else {
            None
        };

        let (k_moe_ep_align, k_moe_ep_stage2, k_moe_ep_combine) = if need_moe_ep {
            let mut load_ep = |name: &str,
                               symbol: &str,
                               markers: &[&str],
                               want: u32,
                               dynamic_lds: u32|
             -> Result<HsaKernel> {
                let path = hsaco_dir.join(name);
                if !path.exists() {
                    return Err(RuntimeError::Device(format!(
                        "EP packet requires missing specialist object {}",
                        path.display()
                    )));
                }
                let image = std::fs::read(&path).map_err(|e| {
                    RuntimeError::Device(format!("code object {}: {e}", path.display()))
                })?;
                let syms = elf_symbol_names(&image);
                check_moe_ep_symbols(&syms, &path, markers)?;
                let module = EngineDevice::module_load(&*be, &image)?;
                let kernel = EngineDevice::get_function(&*be, &module, symbol).map_err(|e| {
                    RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}"))
                })?;
                if ![want, want + 256].contains(&kernel.kernarg_size())
                    || kernel.private_segment_size() != 0
                {
                    return Err(RuntimeError::Device(format!(
                        "{name}: EP ABI/resource gate failed (args={}, private={})",
                        kernel.kernarg_size(),
                        kernel.private_segment_size()
                    )));
                }
                if dynamic_lds != 0 {
                    EngineDevice::set_max_dynamic_smem(&*be, kernel, dynamic_lds)?;
                }
                modules.push(module);
                Ok(kernel)
            };
            let align = load_ep(
                "moe_ep_align_gfx950.elf",
                "plow_moe_ep_filter_align_gfx950",
                &[
                    "plow_moe_ep_filter_align_abi_1",
                    "plow_moe_ep_filter_align_wave64_1",
                    "plow_moe_ep_filter_align_stable_1",
                    "plow_moe_ep_filter_align_parallel_1",
                    "plow_moe_ep_filter_align_no_spill_1",
                ],
                std::mem::size_of::<MoeEpAlignArgs>() as u32,
                0,
            )?;
            let stage2 = load_ep(
                "moe_ep_stage2_gfx950.elf",
                "plow_moe2_ep_full_i_16x16x128_gfx950",
                &[
                    "plow_moe2_mxfp4_stage2_abi_3",
                    "plow_moe2_mxfp4_stage2_no_spill_1",
                    "plow_moe2_ep_full_i_3072",
                    "plow_moe2_ep_full_i_vgpr_le_128",
                ],
                std::mem::size_of::<MoeStage2Mxfp4Args>() as u32,
                4_352,
            )?;
            let combine = load_ep(
                "moe_ep_combine_gfx950.elf",
                "plow_moe_ep_combine_gfx950",
                &[
                    "plow_moe_ep_combine_abi_1",
                    "plow_moe_ep_combine_fixed_slot_1",
                    "plow_moe_ep_combine_wave64_1",
                    "plow_moe_ep_combine_no_spill_1",
                ],
                std::mem::size_of::<MoeEpCombineArgs>() as u32,
                0,
            )?;
            (Some(align), Some(stage2), Some(combine))
        } else {
            (None, None, None)
        };

        let mut load_mla_raw = |name: &str,
                                symbol: &str,
                                markers: &[&str],
                                kernarg: u32,
                                lds: u32|
         -> Result<Option<HsaKernel>> {
            if !need_mla_materialized {
                return Ok(None);
            }
            let path = hsaco_dir.join(name);
            let image = std::fs::read(&path).map_err(|e| {
                RuntimeError::Device(format!(
                    "materialized MLA requires code object {}: {e}",
                    path.display()
                ))
            })?;
            let syms = elf_symbol_names(&image);
            for marker in markers {
                if !syms.contains(marker) {
                    return Err(RuntimeError::Device(format!(
                        "materialized MLA object {} lacks required marker `{marker}`",
                        path.display()
                    )));
                }
            }
            let module = EngineDevice::module_load(&*be, &image)?;
            let kernel = EngineDevice::get_function(&*be, &module, symbol)
                .map_err(|e| RuntimeError::Device(format!("{name}: no symbol {symbol}: {e}")))?;
            let got = kernel.kernarg_size();
            if got != kernarg && got != kernarg + 256 {
                return Err(RuntimeError::Device(format!(
                    "{name}: kernarg segment is {got} B; expected {kernarg} (or {} with COv5 implicit args)",
                    kernarg + 256
                )));
            }
            let got_lds = HsaBackend::kernel_lds_bytes(&kernel);
            if got_lds != lds || kernel.private_segment_size() != 0 {
                return Err(RuntimeError::Device(format!(
                    "{name}: resource gate failed: LDS={got_lds} (required {lds}), private={} (required 0)",
                    kernel.private_segment_size()
                )));
            }
            modules.push(module);
            Ok(Some(kernel))
        };
        let k_mla_materialize_pack = load_mla_raw(
            "mla_materialize_pack_gfx950.elf",
            "plow_mla_materialize_pack_gfx950",
            &[
                "plow_mla_materialize_pack_abi_1",
                "plow_mla_materialize_pack_hd192_v128_1",
                "plow_mla_materialize_pack_nospill_1",
            ],
            std::mem::size_of::<MlaMaterializePackArgs>() as u32,
            0,
        )?;
        let k_mla_materialized_prefill = load_mla_raw(
            "mla_materialized_hd192_v128_gfx950.elf",
            "plow_mla_materialized_hd192_v128_gfx950",
            &[
                "plow_mla_materialized_opus_abi_1",
                "plow_mla_materialized_hd192_v128_1",
                "plow_mla_materialized_wave64_nospill_1",
            ],
            std::mem::size_of::<MlaMaterializedPrefillArgs>() as u32,
            149_760,
        )?;
        let sparse_mla = if use_sparse_mla {
            let candidates = blob
                .prefill_phase()
                .filter(|p| !p.role.is_packed_sibling() && p.t >= 2048)
                .flat_map(|p| {
                    p.insts
                        .iter()
                        .filter(|d| amd_sparse_mla::union_handle(d).is_some())
                        .map(move |d| (p.t, d.i[2]))
                });
            let (rows, ctx) = candidates.fold((0, 0), |(r, c), (rr, cc)| (r.max(rr), c.max(cc)));
            if rows == 0 || rows > 8192 || ctx < 2048 || ctx > 81920 {
                return Err(RuntimeError::Device(
                    "sparse AITER MLA requires eligible rows<=8192 and ctx<=81920".into(),
                ));
            }
            Some(amd_sparse_mla::SparseMla::load(
                &be,
                hsaco_dir,
                rows,
                ctx,
                variant == Variant::Fp8Kv,
                &mut modules,
            )?)
        } else {
            None
        };

        let mut index_shape: Option<(u32, u32)> = None;
        for p in &blob.progs {
            for d in p
                .insts
                .iter()
                .filter(|d| d.op == DevOp::IndexFp8Decode as u16)
            {
                if !p.role.is_decode_rung() {
                    return Err(RuntimeError::Device(
                        "FP8 indexer native opcode requires a decode rung".into(),
                    ));
                }
                match index_shape {
                    Some((rows, ctx)) if ctx == d.i[1] => index_shape = Some((rows.max(p.t), ctx)),
                    None => index_shape = Some((p.t, d.i[1])),
                    _ => {
                        return Err(RuntimeError::Device(
                            "FP8 indexer rungs have different cache strides".into(),
                        ))
                    }
                }
            }
        }
        let index_fp8 = index_shape
            .map(|(rows, ctx)| {
                amd_index_fp8::Indexer::load(&be, hsaco_dir, rows, ctx, &mut modules)
            })
            .transpose()?;
        let mut prefill_index_shape: Option<(u32, u32)> = None;
        for p in &blob.progs {
            for d in p
                .insts
                .iter()
                .filter(|d| d.op == DevOp::IndexFp8Prefill as u16)
            {
                if !p.role.is_prefill_bucket() {
                    return Err(RuntimeError::Device(
                        "FP8 prefill indexer requires an ordinary prefill bucket".into(),
                    ));
                }
                match prefill_index_shape {
                    Some((rows, ctx)) if ctx == d.i[1] => {
                        prefill_index_shape = Some((rows.max(p.t), ctx))
                    }
                    None => prefill_index_shape = Some((p.t, d.i[1])),
                    _ => {
                        return Err(RuntimeError::Device(
                            "FP8 prefill indexer has inconsistent cache strides".into(),
                        ))
                    }
                }
            }
        }
        let index_fp8_prefill = prefill_index_shape
            .map(|(rows, ctx)| {
                amd_index_fp8_prefill::Indexer::load(&be, hsaco_dir, rows, ctx, &mut modules)
            })
            .transpose()?;
        let mla_bf16_rows = blob
            .decode_phase()
            .filter_map(|p| {
                decode_segment_kinds(p)
                    .ok()
                    .filter(|kinds| kinds.contains(&DecodeSegmentKind::MlaBf16))
                    .map(|_| p.t)
            })
            .max();
        let mla_bf16 = mla_bf16_rows
            .map(|rows| {
                if crate::config::RuntimeConfig::get().amd.mla_ns_live {
                    return Err(RuntimeError::Device(
                        "BF16 MLA excludes PLOW_MLA_NS_LIVE".into(),
                    ));
                }
                amd_mla_bf16::PersistentMla::load(&be, hsaco_dir, rows, &mut modules)
            })
            .transpose()?;
        let sparse_mla_decode = match blob
            .decode_phase()
            .filter(|p| {
                decode_segment_kinds(p).is_ok_and(|kinds| {
                    kinds
                        .iter()
                        .any(|k| matches!(k, DecodeSegmentKind::SparseMlaDecode(_)))
                })
            })
            .map(|p| p.t)
            .max()
        {
            Some(rows) => {
                // The relayout reads the baked split count; live re-pointing would desync it.
                if crate::config::RuntimeConfig::get().amd.mla_ns_live {
                    return Err(RuntimeError::Device(
                        "native sparse MLA decode is incompatible with PLOW_MLA_NS_LIVE".into(),
                    ));
                }
                Some(amd_sparse_mla::SparseMlaDecode::load(
                    &be,
                    hsaco_dir,
                    rows,
                    &mut modules,
                )?)
            }
            None => None,
        };
        let gemm_lt = if use_gemm_lt && arch == "gfx950" {
            Some(amd_gemm_lt::GemmLt::load_gfx950(
                &be,
                &hsaco_dir,
                &mut modules,
            )?)
        } else if use_gemm_lt {
            Some(amd_gemm_lt::GemmLt::load(
                &be,
                &hsaco_dir,
                gemma_gemm_lt,
                &mut modules,
            )?)
        } else {
            None
        };
        let gemm_blk = if use_gemm_blk {
            Some(amd_gemm_blk::GemmBlk::load(&be, &hsaco_dir, &mut modules)?)
        } else {
            None
        };
        let gemma4_glu = if wants_gemma4_glu {
            amd_gemma4_glu::Gemma4Glu::load(
                &be,
                &hsaco_dir,
                blob.n_cu,
                wants_gemma4_glu_fp8,
                wants_gemma4_down,
                wants_gemma4_output,
                &mut modules,
            )?
        } else {
            None
        };
        let index_tp = if use_index_tp {
            Some(amd_index_tp::IndexTp::load(
                &be,
                &hsaco_dir,
                &mut modules,
                crate::config::RuntimeConfig::get().amd.dsa_select_threshold,
            )?)
        } else {
            None
        };
        let mut moe_aiter = if use_moe_aiter {
            let rows = blob
                .progs
                .iter()
                .filter(|p| has_moe_aiter(p))
                .map(|p| p.t)
                .max()
                .unwrap();
            // The expert TABLE length (i[3]), which is 257 under the shared-expert fold and 256
            // otherwise. Every native MoE instruction in the blob carries the same one — the
            // route validator refuses a program where prefill and decode disagree — so taking the
            // max is taking the only value there is, and the workspace is carved for it.
            let n_exp = blob
                .progs
                .iter()
                .flat_map(|p| &p.insts)
                .filter(|d| d.op == DevOp::MoeAiterFp8Pf as u16)
                .map(|d| d.i[3])
                .max()
                .unwrap();
            Some(amd_moe_aiter::MoeAiter::load(
                &be,
                &arch,
                hsaco_dir,
                rows.max(128),
                n_exp,
                // Flat decode (i[6] = 1); the gfx950 route runs its decode rungs sorted.
                blob.decode_phase().any(|p| {
                    p.insts
                        .iter()
                        .any(|d| d.op == DevOp::MoeAiterFp8Pf as u16 && d.i[6] == 1)
                }),
                use_resident_moe,
                crate::config::RuntimeConfig::get()
                    .amd
                    .moe_aiter_tile64
                    .unwrap_or_else(|| amd_moe_aiter::tile64_available(hsaco_dir)),
                &mut modules,
            )?)
        } else {
            None
        };
        if let Some(moe) = moe_aiter.as_mut() {
            moe.set_xcd_swizzle(crate::config::RuntimeConfig::get().amd.moe_aiter_xcd)?;
        }

        // --- tensors + weights ------------------------------------------------
        // Staging is one pinned slab, filled and pushed in `STAGE` chunks. The
        // source is an mmap of the checkpoint, and `upload` would pin it per
        // call — asking the kernel to lock tens of GiB of page-cache mappings.
        // Copying through a fixed pinned buffer keeps the locked set at 64 MiB.
        const STAGE: usize = 64 << 20;
        // `Arc`, because the prefetch pool madvises these mappings from other
        // threads and must be joined before they can be unmapped. Under TP the
        // caller passes ONE checkpoint for the whole group — see `shared_ckpt`.
        let ckpt = match (shared_ckpt, checkpoint) {
            (Some(c), _) => Some(c),
            (None, Some(dir)) => Some(Arc::new(crate::asset::checkpoint::Checkpoint::open(dir)?)),
            (None, None) => None,
        };
        // The fp8 weight TWINS live in their own checkpoint, not the bf16 one:
        // they are a separate quantisation artifact, and the packet names them
        // with an `fp8/` prefix that is stripped before lookup. Without this an
        // fp8 packet fails at the first weight with "MISSING WEIGHT", which
        // reads as a broken packet rather than a missing directory.
        let fp8_ckpt = match crate::config::RuntimeConfig::get().amd.fp8_dir.as_deref() {
            Some(d) => Some(crate::asset::checkpoint::Checkpoint::open(Path::new(d))?),
            None => None,
        };
        // `--amd-upload-slots 1` / `PLOW_UPLOAD_SLOTS=1` is the pre-pipeline
        // shape exactly: one slab, one copy, waited on before the next memcpy
        // starts. Kept so the pipelining can be A/B'd on one binary rather
        // than argued about.
        let slots = (crate::config::RuntimeConfig::get().amd.upload_slots as usize).max(1);
        let mut ring = be.upload_ring(slots, STAGE)?;
        // v7 blobs carry the RoPE tables as RECIPES, not bytes. Materialising
        // them is not optional: a reader that skips this leaves cos=sin=0 and
        // serves fluent-looking garbage with no error anywhere.
        let gen_by_tensor: std::collections::HashMap<u32, &packet::rope::GenTensor> =
            blob.gen.iter().map(|g| (g.tensor, g)).collect();

        // Must precede the tensor loop: it decides whether each full-layer KV
        // tensor gets an allocation or a view onto the pool's VA reservation.
        let config = crate::config::RuntimeConfig::get();
        let is_peer_slot = |name: &str| {
            matches!(
                (tp.is_some(), name),
                (true, "act.og_tp")
                    | (true, "act.dg_tp")
                    | (true, "act.ug_tp")
                    | (true, "act.h2_tp")
                    | (true, "act.xe_tp")
                    | (true, "act.rt_tp")
            )
        };
        let is_band_view = |name: &str| tp.is_some() && name.contains("@band");
        let flat_slab_bytes: u64 = blob
            .tensors
            .iter()
            .filter(|td| !is_peer_slot(&td.name) && !is_band_view(&td.name))
            .map(|td| slab_carve(td.bytes))
            .sum();
        let shared_requested = config.prefix_cache && config.amd.shared_prefix != Some(false);
        let shared_layout =
            if shared_requested && arch == "gfx942" && be.has_vmm() && !config.fusion {
                blob.tensors
                    .iter()
                    .find(|t| t.name == "in.pos")
                    .and_then(|t| u32::try_from(t.bytes / 4).ok())
                    .and_then(|context| {
                        shared_prefix::Layout::from_blob(&blob, max_decode_batch as usize, context)
                    })
            } else {
                None
            };
        if shared_requested && config.amd.shared_prefix == Some(true) && shared_layout.is_none() {
            return Err(RuntimeError::Rejected(
                "AMD shared prefixes require gfx942, ROCr VMM, no legacy fusion, and complete MLA cache writes with supported geometry on every rung".into()));
        }
        // The prefix cache asked for and not built is otherwise SILENT: `shared_layout` is None,
        // the engine falls back to slot-local KV, and the only symptom is a permanent 0% hit
        // rate that reads like a workload with no shared prefixes. Several unrelated packet
        // properties land here -- a pooled indexer (`index_kpool > 1`) and a DCP degree above 1
        // each make `Layout::from_blob` refuse -- so say so rather than leave it to be inferred.
        if shared_requested && shared_layout.is_none() {
            if arch == "gfx942" && be.has_vmm() && !config.fusion {
                tracing::warn!(
                    arch,
                    "shared prefix pool requested but not built; the prefix cache falls back to \
                     per-slot snapshots (see 'prefix snapshot route'). Layout::from_blob refused \
                     this packet: a pooled indexer (index_kpool > 1), a DCP degree above 1, or an \
                     unsupported cache geometry on some rung. Set --amd-shared-prefix=true to \
                     turn this into a load-time refusal."
                );
            } else {
                // Not a refusal of the packet: the pool is gfx942-only, needs ROCr VMM and no
                // legacy fusion. The per-slot snapshot route serves the prefix cache instead.
                tracing::info!(
                    arch,
                    has_vmm = be.has_vmm(),
                    fusion = config.fusion,
                    "shared prefix pool is gfx942-only (ROCr VMM, no legacy fusion); the prefix \
                     cache serves per-slot snapshots (see 'prefix snapshot route')"
                );
            }
        }
        let mut shared_prefix = shared_layout
            .map(|layout| {
                shared_prefix::SharedPrefix::new(
                    be.clone(),
                    layout,
                    config.prefix_cache_cap_bytes(be.vram_bytes()),
                    crate::memory::vmm::kv_pool_cap(),
                    config.vmm_cache_min_free_bytes(be.vram_bytes(), None),
                )
            })
            .transpose()?;
        let vmm = if shared_prefix.is_none() {
            let serve_kv = checkpoint
                .and_then(|c| crate::asset::serve::resolve(blob_path.parent()?, c).ok())
                .and_then(|s| s.manifest.kv);
            Self::vmm_bringup(
                &be,
                &blob,
                checkpoint,
                serve_kv.as_ref(),
                max_decode_batch as usize,
                flat_slab_bytes > be.vram_bytes(),
            )
        } else {
            None
        };
        let cache_va: Vec<_> = blob
            .tensors
            .iter()
            .enumerate()
            .map(|(id, tensor)| {
                shared_prefix
                    .as_ref()
                    .and_then(|v| v.tensor_va(id))
                    .or_else(|| {
                        let (layer, role) = kv_tensor_name(&tensor.name)?;
                        vmm.as_ref()?.tensor_va(layer, role)
                    })
            })
            .collect();

        let prof = LoadProf::default();
        let do_prefault = profile_faults();
        let depth = prefetch_depth();
        let prefetch = ckpt.as_ref().and_then(|c| {
            crate::asset::checkpoint::Prefetcher::start(
                Arc::clone(c),
                prefetch_threads(),
                depth,
                None,
            )
        });
        // The pool runs `depth` WEIGHT tensors ahead of the copy, over the same
        // list in the same order, so `pf` only ever moves forward and each
        // tensor is queued exactly once. Skipping the non-weights keeps the
        // depth denominated in reads rather than in table entries — most of this
        // blob's tensors are scratch that touches no checkpoint at all.
        let mut pf = 0usize;
        let prefetch_ahead = |cur: &mut usize, budget: usize| {
            let (Some(pool), Some(c)) = (prefetch.as_ref(), ckpt.as_ref()) else {
                return;
            };
            let mut n = 0;
            while *cur < blob.tensors.len() && n < budget {
                let td = &blob.tensors[*cur];
                *cur += 1;
                // `fp8/` weights live in the twin checkpoint, which is not the
                // one the pool holds, and they are a rounding error next to the
                // experts — so they are simply not prefetched.
                if !packet::names::is_checkpoint_weight(&td.name) || td.name.starts_with("fp8/") {
                    continue;
                }
                if let Some(s) =
                    weight_span(c, &td.name, shards.axis(&td.name), td.bytes, rank, n_gpu)
                {
                    pool.push(s);
                }
                n += 1;
            }
        };
        prefetch_ahead(&mut pf, depth);

        // RDNA carves checkpoint weights only; other architectures keep the mixed arena.
        //
        // Both passes below must agree, tensor for tensor, on which tensors are
        // carved and how much each consumes: the sizing pass decides how big the
        // slab is and the upload loop walks the cursor through it, so a filter
        // that disagreed in either direction would either overrun the end or
        // silently overlap two tensors. They are kept in step by sharing these
        // two closures rather than by two hand-copied conditions.
        //
        // The two arms that take a view instead of an allocation:
        //   * TP peer slots — storage owned by the `TpRank` peer region, which
        //     `XReduce` reads over XGMI. Carving these out of local VRAM would
        //     have every rank reduce slots its peers never wrote.
        //   * full-layer KV under VMM — the pool's VA reservation, mapped lazily
        //     at the per-sequence frontier.
        let is_peer_slot = |name: &str| {
            matches!(
                (tp.is_some(), name),
                (true, "act.og_tp")
                    | (true, "act.dg_tp")
                    | (true, "act.ug_tp")
                    | (true, "act.h2_tp")
                    | (true, "act.xe_tp")
                    | (true, "act.rt_tp")
                    | (true, "act.qa_tp")
                    | (true, "act.qr_tp")
                    | (true, "act.oat_rs_tp")
            )
        };
        // Rank-relative BAND VIEWS (`<base>@band<t>`, sequence-parallel seams): rows
        // `[rank*t/tp, (rank+1)*t/tp)` of an already-bound base, i.e. `base + rank * bytes`.
        // Storage belongs to the base, so they are views like the peer slots.
        let is_band_view = |name: &str| tp.is_some() && name.contains("@band");
        // Serve-start, never per request: the row-band cost is RESIDENT weights, so the knob
        // has to decide binding, not just dispatch. Off, the shard carves its own storage (the
        // ordinary path) and the full twin is skipped entirely.
        let rowband_on = config.rowband();
        let rb_twin = rowband_twin_ids(&blob.tensors, n_gpu);
        let twins = if rowband_on {
            column_twins(&blob.tensors, n_gpu)
        } else {
            vec![None; blob.tensors.len()]
        };
        let owned = |id: usize, name: &str| {
            !is_peer_slot(name)
                && !is_band_view(name)
                && cache_va[id].is_none()
                && twins[id].is_none()
                && (rowband_on || !rb_twin[id])
        };
        let weights_only = arch == "gfx1201";
        let layout = tensor_slab_layout(&blob.tensors, owned, weights_only);
        if weights_only {
            layout.check_capacity(be.vram_bytes(), vmm.as_ref().map_or(0, VmmKv::mapped_bytes))?;
            if let Some(available) = crate::memory::vmm::VmmOps::free_bytes(&*be) {
                layout.check_available(available)?;
            }
        }
        let slab_bytes = layout.bytes;
        let carve_at = layout.offsets;

        // ---- EVERY checkpoint weight is RESOLVED before a byte is uploaded
        //
        // Weight resolution used to happen only inside the upload loop, tensor by tensor, so
        // a name the checkpoint does not have — or a dtype the loader cannot bind — was
        // discovered when the cursor reached it. On GLM-5.3 that was ~200 GiB of DMA before
        // `MISSING WEIGHT` or a `slice_for` byte-count error, per rank, on four ranks. This
        // pass answers the same questions from the safetensors index alone: no page is
        // faulted, no payload is read, and the whole walk is a hash lookup per tensor.
        //
        // It must mirror the loop's resolution EXACTLY or it fails loads that work: same
        // `is_checkpoint_weight` gate, same `fp8/` -> `fp8_ckpt` routing, same two-spelling
        // lookup, and the same exemption for the derived `_res_score.weight` (in no
        // checkpoint by design — `fold_res_score`).
        preflight_weights(
            &blob,
            &shards,
            ckpt.as_deref(),
            fp8_ckpt.as_ref(),
            rank,
            n_gpu,
        )?;

        let t_slab = Instant::now();
        let weight_slab = if slab_bytes == 0 || !crate::asset::checkpoint::weight_slab_enabled() {
            WeightSlab::PerTensor
        } else {
            // Opt-in (`PLOW_WEIGHT_VMM=1`): the lazy-commit slab is unmeasured
            // on AMD hardware — see `weight_vmm_amd_enabled` for why the
            // default differs from CUDA's. Every failure falls through to the
            // flat allocation, which falls through to per-tensor.
            let vmm_slab = if crate::asset::checkpoint::weight_vmm_amd_enabled() {
                match crate::memory::vmm::VmmSlab::new(
                    Arc::clone(&be) as Arc<dyn VmmOps>,
                    slab_bytes,
                    crate::memory::vmm::WEIGHT_SLAB_CHUNK,
                ) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        tracing::warn!(
                            bytes = slab_bytes,
                            error = %e,
                            "vmm weight slab refused — falling back to flat allocation"
                        );
                        None
                    }
                }
            } else {
                None
            };
            match vmm_slab {
                Some(s) => WeightSlab::Vmm(s),
                None => match EngineDevice::alloc(&*be, slab_bytes) {
                    Ok(m) => WeightSlab::Flat(m),
                    // Not fatal: the per-tensor arm below still works and is only
                    // slower and hungrier. Better a fat load than a refused one.
                    Err(e) => {
                        tracing::warn!(
                            bytes = slab_bytes,
                            error = %e,
                            "single weight allocation refused — falling back to per-tensor alloc"
                        );
                        WeightSlab::PerTensor
                    }
                },
            }
        };
        LoadProf::add(&prof.alloc_ns, t_slab);
        let mut slab_off: u64 = 0;

        let t_tensors = Instant::now();
        let mut devp = Vec::with_capacity(blob.tensors.len());
        let mut names = Vec::with_capacity(blob.tensors.len());
        let (mut wbytes, mut nweights) = (0u64, 0usize);
        // Tensors that took a view into storage someone else owns (peer region
        // or VMM reservation) rather than a carve out of the slab — the exact
        // set the sizing pass filtered out.
        let mut n_view = 0usize;
        for (i, td) in blob.tensors.iter().enumerate() {
            // §7a: the two row-parallel partials live in the PEER region, not in
            // ordinary VRAM. `o_proj`/`down` write straight into them and the
            // peers' `XReduce` reads them over XGMI, so an ordinary local
            // allocation here would have every rank reduce three slots its peers
            // never wrote — a wrong token, with no fault and no message.
            //
            // A non-owning view: the storage belongs to the `TpRank`'s peer
            // allocation, which outlives the engine. `devgen` only declares
            // these two tensors when tp > 1.
            let peer_slot = match (tp, td.name.as_str()) {
                (Some(t), "act.og_tp") => Some(t.scratch_base),
                (Some(t), "act.dg_tp") => Some(t.scratch_base + t.slot_b),
                // Slot 2, the GATHER slot: a column-parallel partial the reduce out of
                // slot 0 folds in (`PARTIAL_SLOTS`) for K3's LatentMoE; Gemma-4 MoE's routed partial.
                (Some(t), "act.ug_tp") => Some(t.scratch_base + 2 * t.slot_b),
                // Slots 3/4/5: the sequence-parallel seams' band results (normed hidden,
                // latent xe, route table), all-gathered by op 26. K3 declares them only
                // under `PLOW_SEQ_PAR_SEAMS`; the group sizes the region to six slots then.
                (Some(t), "act.h2_tp") => Some(t.scratch_base + 3 * t.slot_b),
                (Some(t), "act.xe_tp") => Some(t.scratch_base + 4 * t.slot_b),
                (Some(t), "act.rt_tp") => Some(t.scratch_base + 5 * t.slot_b),
                // Slots 6/7/8: PLOW_GLM_ROWSPLIT_ATTN's two all-to-alls (op 160) — this rank's
                // un-gathered Q (qa/qr) and the row-split fold's output, before the all-to-all
                // back into `act.oat`. Requires the seq-par-seams region (9 slots total).
                (Some(t), "act.qa_tp") => Some(t.scratch_base + 6 * t.slot_b),
                (Some(t), "act.qr_tp") => Some(t.scratch_base + 7 * t.slot_b),
                (Some(t), "act.oat_rs_tp") => Some(t.scratch_base + 8 * t.slot_b),
                _ => None,
            };
            if let Some(base) = peer_slot {
                tracing::debug!(
                    name = %td.name, base = format_args!("{base:#x}"), bytes = td.bytes,
                    "bound into the peer region"
                );
                devp.push(DeviceMem::view(base, td.bytes.max(1)));
                names.push(td.name.clone());
                n_view += 1;
                continue;
            }
            // Row-band off: the full-width twin is declared by the packet but nothing may read
            // it, because the siblings that would are never dispatched. Bind one byte at
            // address 0 so a stray access faults instead of silently reading other weights.
            if !rowband_on && rb_twin[i] {
                devp.push(DeviceMem::view(0, 1));
                names.push(td.name.clone());
                n_view += 1;
                continue;
            }
            if is_band_view(&td.name) {
                let base_name = td.name.split("@band").next().unwrap_or_default();
                let base_ix = names.iter().position(|n| n == base_name).ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "band view {} names a base that is not bound before it",
                        td.name
                    ))
                })?;
                let rank = u64::from(tp.map_or(0, |t| t.rank));
                let base_mem: &DeviceMem = &devp[base_ix];
                let off = rank * td.bytes;
                if off + td.bytes > base_mem.len {
                    return Err(RuntimeError::Device(format!(
                        "band view {} at rank {rank} ends at {} B past its base {base_name} \
                         ({} B)",
                        td.name,
                        off + td.bytes,
                        base_mem.len
                    )));
                }
                devp.push(base_mem.subview(off, td.bytes.max(1))?);
                names.push(td.name.clone());
                n_view += 1;
                continue;
            }
            if let Some(twin) = twins[i].filter(|_| !matches!(weight_slab, WeightSlab::PerTensor)) {
                let at = carve_at[twin].ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "{}: its full twin is not carved from the slab",
                        td.name
                    ))
                })?;
                let rank = u64::from(tp.map_or(0, |t| t.rank));
                let off = at + rank * td.bytes;
                devp.push(match &weight_slab {
                    WeightSlab::Vmm(slab) => slab.view(off, td.bytes.max(1))?,
                    WeightSlab::Flat(slab) => slab.subview(off, td.bytes.max(1))?,
                    WeightSlab::PerTensor => unreachable!(),
                });
                names.push(td.name.clone());
                n_view += 1;
                continue;
            }
            // Full-layer KV under VMM: the base is the pool's VA reservation,
            // a non-owning view (the pool owns unmap/release). No allocation
            // and no memset — the VA is mapped lazily at each sequence's
            // frontier, and KV is always written before it is read.
            let vmm_va = cache_va[i];
            let mem = match (vmm_va, &weight_slab) {
                (Some(va), _) => {
                    n_view += 1;
                    DeviceMem::view(va, td.bytes.max(1))
                }
                // Carve from the VMM reservation, in blob order, waiting for
                // the mapper to commit through this tensor's padded end BEFORE
                // handing the view out — every write path (upload ring, shard
                // gather, memset tail) starts after the carve, so this one
                // wait point covers them all. The mapper outruns the upload,
                // so the wait is ~0 after the first chunk.
                (None, WeightSlab::Vmm(slab)) if carve_at[i].is_some() => {
                    let off = slab_off;
                    slab_off += slab_carve(td.bytes);
                    slab.wait_mapped(slab_off)?;
                    slab.view(off, td.bytes.max(1))?
                }
                // Carve from the one allocation, in blob order. The sizing pass
                // walked this same list with the same filter and the same
                // `slab_carve`, so the cursor cannot run past the end.
                (None, WeightSlab::Flat(slab)) if carve_at[i].is_some() => {
                    let m = slab.subview(slab_off, td.bytes.max(1))?;
                    slab_off += slab_carve(td.bytes);
                    m
                }
                (None, _) => {
                    let t = Instant::now();
                    let m = EngineDevice::alloc(&*be, td.bytes.max(1))?;
                    LoadProf::add(&prof.alloc_ns, t);
                    m
                }
            };
            let prof = &prof;
            // `scrub` — rewrite 0x80 (OCP e4m3 `-0`) to 0x00 inside the slab copy. Set for
            // every F8_E4M3 checkpoint payload (dense-FFN projections, fp8-twin weights…),
            // value-identical everywhere; the point is the CDNA3 maskless staging decode
            // (`mpf_fp8x4_to_bf16_h`, op_moe.h), whose contract is "no 0x80 can reach me".
            // The routed-expert packing loop applies the same rule on its own path.
            let push = |ring: &mut crate::device::hsa::HsaUploadRing,
                        src: &[u8],
                        scrub: bool|
             -> Result<()> {
                for (o, chunk) in src.chunks(STAGE).enumerate() {
                    let t = Instant::now();
                    let at = mem.base + (o * STAGE) as u64;
                    if scrub {
                        ring.push_scrub_fp8_neg0(at, chunk)?;
                    } else {
                        ring.push(at, chunk)?;
                    }
                    // Staging memcpy and DMA wait are no longer separable: the
                    // point of the ring is that they overlap. One `stage_ns`
                    // counter is the honest shape; `dma_ns` stays zero.
                    LoadProf::add(&prof.memcpy_ns, t);
                    prof.chunks.set(prof.chunks.get() + 1);
                }
                Ok(())
            };

            // The two MoE pointer tables are named like weights and are not
            // weights: `expert_weight_table`/`expert_scale_table` hold DEVICE
            // ADDRESSES the host computes after packing the experts, and no
            // checkpoint contains them. Left to the branch below they resolve to
            // `MISSING WEIGHT` and GLM cannot bind at all. They fall through to
            // the zeroing tail — a zero entry is the kernel's "not my expert" —
            // and `bind_packed_experts` fills them once the packing is done.
            //
            // Classified by EXCLUSION of the compiler's own namespaces (`packet::names`),
            // not by an allowlist of weight prefixes. The allowlist here was
            // `model.` | `fp8/` | `lm_head` — three of the four arms the five sites in the
            // tree each spelled differently — and it holds for every model shipped so far
            // only because their weights happen to be under `model.`. Kimi-K3's are not:
            // all 497 052 language-tower tensors are `language_model.model.…` and NONE
            // starts with `model.`, so an allowlist binds nothing, uploads nothing, and
            // decodes from zeroed weights without a word.
            let is_weight = packet::names::is_checkpoint_weight(&td.name);
            if is_weight {
                prefetch_ahead(&mut pf, 1);
                // `fp8/` routes to the twin checkpoint with the prefix
                // stripped; everything else to the base one.
                let is_fp8 = td.name.starts_with("fp8/");
                let src_ckpt = if is_fp8 {
                    fp8_ckpt.as_ref()
                } else {
                    ckpt.as_deref()
                };
                // KIMI-K3's ATTNRES SCORE WEIGHT IS DERIVED, NOT STORED. Resolved
                // before the ordinary lookup, which would otherwise report MISSING
                // WEIGHT for 186 tensors on a 93-layer model.
                //
                // NOT a `continue`: the loop tail pushes `devp`/`names` for EVERY
                // tensor, and skipping it would shift every later tensor's index
                // against the table the packet was compiled with.
                let folded = match src_ckpt {
                    Some(c) => fold_res_score(c, &td.name)
                        .or_else(|| kda_in_proj_cat(c, &td.name, rank, n_gpu))
                        .transpose()?,
                    None => None,
                };
                if let Some(folded) = folded {
                    if folded.len() as u64 != td.bytes {
                        return Err(RuntimeError::Device(format!(
                            "{}: folded score weight is {} B, blob declares {}",
                            td.name,
                            folded.len(),
                            td.bytes
                        )));
                    }
                    push(&mut ring, &folded, false)?;
                    wbytes += td.bytes;
                } else if let Some(c) = src_ckpt {
                    // BOTH spellings, because the twin checkpoints disagree
                    // with each other. `/home/lava/models/g31b-fp8w` KEEPS the
                    // `fp8/` prefix in its tensor names; the C reference strips
                    // it. Trying the packet's name first and the stripped form
                    // second costs one hash lookup and works with either
                    // convention, which is better than encoding a guess about
                    // which artifact someone hands us.
                    let stripped = td.name.strip_prefix("fp8/").unwrap_or(&td.name);
                    let (resolved, (src, shape)) = c
                        .tensor_ex(&td.name)
                        .map(|v| (td.name.as_str(), v))
                        .or_else(|| c.tensor_ex(stripped).map(|v| (stripped, v)))
                        .ok_or_else(|| {
                            RuntimeError::Device(format!(
                                "MISSING WEIGHT: {} (tried that name and the \
                                 `fp8/`-stripped form{})",
                                td.name,
                                if is_fp8 { " in PLOW_FP8_DIR" } else { "" }
                            ))
                        })?;
                    // THE DSA LIGHTNING INDEXER'S TWO PROJECTIONS: block-fp8 on
                    // disk, bf16 in the blob. Resolved before `slice_for` for the
                    // same reason the fold above is resolved before the ordinary
                    // lookup — handed an fp8 byte count against a bf16
                    // declaration, `slice_for` refuses a checkpoint that is
                    // perfectly bindable, and it refuses it 200 GiB in. See
                    // `asset::dsa_indexer`: a shim for two named tensors, not a
                    // dtype-coercion layer. `preflight_weights` has already taken
                    // this decision at t=0, so the `?` here cannot fire.
                    let upcast = match crate::asset::dsa_indexer::plan(c, stripped, td.bytes) {
                        Some(p) => {
                            let t = Instant::now();
                            let bf16 = p?.dequantise();
                            LoadProf::add(&prof.gather_ns, t);
                            bf16
                        }
                        None => None,
                    };
                    if let Some(bf16) = upcast {
                        if bf16.len() as u64 != td.bytes {
                            return Err(RuntimeError::Device(format!(
                                "{}: upcast produced {} B, blob declares {}",
                                td.name,
                                bf16.len(),
                                td.bytes
                            )));
                        }
                        // `scrub = false`, and it MATTERS. `is_fp8_e4m3(resolved)`
                        // is TRUE for the source name, and pushing dequantised
                        // BF16 through the 0x80 scrub would zero the high byte of
                        // every bf16 that happens to be a small negative — a
                        // silent corruption of the tensor that picks which KV rows
                        // attention sees, and one that still answers fluently.
                        push(&mut ring, &bf16, false)?;
                        wbytes += td.bytes;
                        nweights += 1;
                    } else {
                        // At n_gpu == 1 this borrows the whole mmap range and the
                        // size check inside is the old `SIZE MISMATCH`. Above 1 it
                        // is the rank's shard — classified by the CHECKPOINT name
                        // (`stripped`), so an fp8 twin shards exactly like its bf16
                        // counterpart instead of falling through as replicated.
                        if do_prefault {
                            if let Some(s) =
                                touched(c, stripped, shards.axis(stripped), td.bytes, rank, n_gpu)
                            {
                                prefault(s, &prof);
                            }
                        }
                        let t = Instant::now();
                        let slice = crate::asset::shard::slice_for_as(
                            stripped,
                            shards.axis(stripped),
                            src,
                            shape,
                            td.bytes,
                            rank,
                            n_gpu,
                        )?;
                        LoadProf::add(&prof.gather_ns, t);
                        match gemm_blk_bound.get(&(i as u16)) {
                            Some(amd_gemm_blk::Bound::Weight { n, k }) => push(
                                &mut ring,
                                &amd_gemm_blk::prepare_weight(&slice, *n, *k)?,
                                false,
                            )?,
                            Some(amd_gemm_blk::Bound::Scales) => {
                                push(&mut ring, &amd_gemm_blk::prepare_scales(&slice)?, false)?
                            }
                            None => push(
                                &mut ring,
                                &slice,
                                c.is_fp8_e4m3(resolved)
                                    && !native_ocp_weights.contains(&(i as u16)),
                            )?,
                        }
                        wbytes += td.bytes;
                        nweights += 1;
                    }
                } else if td.name.starts_with("fp8/") {
                    return Err(RuntimeError::Device(format!(
                        "packet declares fp8 weights ({}) but PLOW_FP8_DIR is not set",
                        td.name
                    )));
                }
            } else if let Some(r) = &td.init {
                push(&mut ring, &blob.init[r.clone()], false)?;
            } else if let Some(g) = gen_by_tensor.get(&(i as u32)) {
                if !g.amd_rope_bf16() {
                    let data = g.generate().ok_or_else(|| {
                        RuntimeError::Device(format!(
                            "devblob: gen recipe for `{}` has unknown kind {}",
                            td.name, g.kind
                        ))
                    })?;
                    if data.len() as u64 != td.bytes {
                        return Err(RuntimeError::Device(format!(
                            "devblob: gen recipe for `{}` produced {} B, decl says {}",
                            td.name,
                            data.len(),
                            td.bytes
                        )));
                    }
                    push(&mut ring, &data, false)?;
                }
            } else if vmm_va.is_none() && !kv_skips_zeroing(&td.name) {
                // A VMM window is (mostly) UNMAPPED VA — a memset would fault,
                // not merely waste time. The `kv.` clause below is the older
                // and independent reason to skip.
                //
                // Attention reads only [0, kvlen), every row of which is
                // written before it is read, so the KV cache needs no zeroing —
                // 11.5 GiB of memset skipped on this model. Other scratch stays
                // zeroed: cheap, and conservative where the argument is less
                // obviously airtight.
                let t = Instant::now();
                EngineDevice::memset_d8(&*be, mem.base, 0, td.bytes as usize)?;
                LoadProf::add(&prof.memset_ns, t);
            }
            devp.push(mem);
            names.push(td.name.clone());
        }
        // EVERY named tensor is bound only once its copy has retired. The ring
        // leaves copies in flight by design, so this is the line that makes
        // "uploaded" mean uploaded.
        ring.drain()?;
        // Slab tail join: the carve-site waits covered every tensor that was
        // carved, but writes AFTER this loop (`bind_packed_experts` fills the
        // expert pointer tables in place) need the WHOLE span committed —
        // VMM has no demand paging. ~0 in practice: the mapper finished while
        // the upload ran.
        if let WeightSlab::Vmm(slab) = &weight_slab {
            let t = Instant::now();
            slab.wait_mapped(slab_bytes)?;
            LoadProf::add(&prof.alloc_ns, t);
        }
        crate::exec::amd_rope::bind(
            &be,
            hsaco_dir,
            &blob.gen,
            &blob.tensors,
            &devp,
            &mut modules,
        )?;
        // The MoE half of the bind, and it has to be here: it needs the tensor
        // table (to find each layer's two pointer slots) and the staging ring
        // (which must outlive it — the C reference records that gathering a
        // row-parallel slice into a MALLOC'd buffer faults the SDMA engine,
        // because the copy does not pin its source).
        prof.report("named tensors", t_tensors.elapsed(), wbytes);
        if !matches!(weight_slab, WeightSlab::PerTensor) {
            // The sizing pass and the carve walked the same list with the same
            // filter, so the cursor must land exactly on the total: short wastes
            // the tail, long means two tensors were aliased onto the same bytes
            // and the weights are quietly wrong. The loop above cannot exit
            // early — an error returns from the function — so unlike `exec::gpu`
            // this needs no "did it finish" guard.
            debug_assert_eq!(
                slab_off, slab_bytes,
                "weight slab carve did not consume exactly the sized span"
            );
            // `carved` is what the pool would have been asked for per tensor;
            // the rounding it no longer pays is invisible from here (ROCr never
            // reports it), so the honest thing to log is the request, and the
            // saving is read off `MEMORY_AVAIL` by whoever is measuring.
            tracing::info!(
                slab_mib = slab_bytes / (1 << 20),
                carved = carve_at.iter().filter(|offset| offset.is_some()).count(),
                views = n_view,
                "weights carved from one allocation"
            );
        }
        let mut expert_bufs = Vec::new();
        if let Some(c) = ckpt.as_ref() {
            let eprof = LoadProf::default();
            let t_exp = Instant::now();
            let (bufs, bytes, resident_weights) = bind_packed_experts(
                &be,
                &blob,
                c,
                &devp,
                &names,
                &mut ring,
                rank,
                n_gpu,
                &eprof,
                do_prefault,
                // Workers populate their own spans; `prefetch_threads() == 0`
                // (the pool disabled) also turns that readahead off.
                prefetch.is_some(),
                &resident_tables,
            )?;
            if let Some(moe) = moe_aiter.as_mut() {
                moe.bind_resident(resident_weights);
            }
            eprof.report("packed experts", t_exp.elapsed(), bytes);
            expert_bufs = bufs;
            wbytes += bytes;
        }
        // Dense-FFN prefill tables. Must run AFTER the named-weight upload above
        // (it is those uploads that give the projections their device addresses)
        // and is a no-op on a decode-only blob, which declares no such table.
        let n_dense_tab = bind_dense_ffn_tables(&be, &blob, &devp, &names)?;
        if n_dense_tab > 0 {
            tracing::info!(
                tables = n_dense_tab,
                "dense-FFN prefill pointer tables bound (grouped-arm 1-expert path)"
            );
        }
        drop(ring);
        if ckpt.is_some() {
            let s = t_rank.elapsed().as_secs_f64();
            let gib = wbytes as f64 / (1u64 << 30) as f64;
            tracing::info!(
                rank,
                gib = format!("{gib:.2}").as_str(),
                tensors = nweights,
                secs = format!("{s:.1}").as_str(),
                gib_s = format!("{:.2}", if s > 0.0 { gib / s } else { 0.0 }).as_str(),
                "checkpoint weights uploaded"
            );
        } else {
            tracing::warn!(
                "NO CHECKPOINT — weights are uninitialised; timings are real, tokens are not"
            );
        }
        let mut tensor_bindings = TensorBindings::new(
            devp.iter()
                .map(TensorBinding::whole)
                .collect::<Result<Vec<_>>>()?,
        )?;
        if let Some(cache) = &mut shared_prefix {
            cache.bind(&devp.iter().map(|m| m.base).collect::<Vec<_>>());
        }
        let d_tens = EngineDevice::alloc(&*be, (devp.len() * 8).max(1) as u64)?;
        let table =
            tensor_bindings.upload(|bytes| EngineDevice::upload(&*be, &d_tens, 0, bytes))?;
        let kda_key_factor_half =
            if k_kda_key_factor_wu.is_some() && k_kda_key_factor_carry.is_some() {
                kda_key_factor_scratch_half_bytes(blob.prefill_phase())?
            } else {
                0
            };
        // PLOW_MOE_W8A8_DEC_FUSED: per-half GLU counters for the one-launch decode MoE pair.
        let d_moe_dec_pair_ctr = if k_moe_w8a8_dec.is_some()
            && crate::config::RuntimeConfig::get().amd.moe_w8a8_dec_fused
        {
            let tiles = moe_w8a8_dec_max_tiles(blob.decode_phase()) as u64;
            let bytes = 16 * tiles.max(1);
            let m = EngineDevice::alloc(&*be, bytes)?;
            EngineDevice::memset_d8(&*be, m.base, 0, bytes as usize)?;
            Some(m)
        } else {
            None
        };
        let d_kda_key_factor_scratch = if kda_key_factor_half != 0 {
            let bytes = kda_key_factor_half.checked_mul(2).ok_or_else(|| {
                RuntimeError::Device("KDA key-factor scratch pair size overflows".into())
            })?;
            tracing::info!(bytes, "allocating one reusable KDA key-factor scratch pair");
            Some(EngineDevice::alloc(&*be, bytes)?)
        } else {
            None
        };
        let kda_key_factor_scratch = d_kda_key_factor_scratch
            .as_ref()
            .map(|m| (m.base, kda_key_factor_half));
        let kda_keyfeed_half =
            if k_kda_chunk_wu_lean_keys.is_some() && k_kda_chunk_carry_keyfeed.is_some() {
                kda_keyfeed_scratch_half_bytes(blob.prefill_phase())?
            } else {
                0
            };
        let d_kda_keyfeed_scratch = if kda_keyfeed_half != 0 {
            let bytes = kda_keyfeed_half.checked_mul(2).ok_or_else(|| {
                RuntimeError::Device("KDA keyfeed scratch pair size overflows".into())
            })?;
            tracing::info!(bytes, "allocating one reusable KDA keyfeed scratch pair");
            Some(EngineDevice::alloc(&*be, bytes)?)
        } else {
            None
        };
        let kda_keyfeed_scratch = d_kda_keyfeed_scratch
            .as_ref()
            .map(|m| (m.base, kda_keyfeed_half));
        let d_kda_carry_split_scratch = if k_kda_carry_split.is_some() {
            let bytes = kda_carry_split_scratch_bytes(blob.prefill_phase(), kda_carry_split_max);
            tracing::info!(
                bytes,
                max_seg = kda_carry_split_max,
                "KDA carry split scratch"
            );
            Some(EngineDevice::alloc(&*be, bytes)?)
        } else {
            None
        };
        let kda_carry_split_scratch = d_kda_carry_split_scratch.as_ref().map_or(0, |m| m.base);
        let stage1_a4_gather = matches!(k_moe_stage1_a4_reuse,
            Some((_, n)) if n == std::mem::size_of::<MoeStage1A4ReuseArgs>());
        let (stage1_a4_payload, stage1_a4_scales) =
            if k_moe_stage1_a4_quant.is_some() && k_moe_stage1_a4_reuse.is_some() {
                moe_stage1_a4_scratch_bytes(blob.prefill_phase(), &blob.tensors, stage1_a4_gather)?
            } else {
                (0, 0)
            };
        let d_moe_stage1_a4_scratch = if stage1_a4_payload != 0 {
            let bytes = stage1_a4_payload
                .checked_add(stage1_a4_scales)
                .ok_or_else(|| {
                    RuntimeError::Device("lean MoE stage-1 scratch size overflows".into())
                })?;
            tracing::info!(bytes, "allocating reusable sorted A4 MoE stage-1 scratch");
            Some(EngineDevice::alloc(&*be, bytes)?)
        } else {
            None
        };
        let stage1_a4_scratch = d_moe_stage1_a4_scratch
            .as_ref()
            .map(|m| (m.base, m.base + stage1_a4_payload));

        let mla_fold = if use_mla_fold {
            // Row-band off: skip the siblings. Their full-width W_uv twin is bound at address 0
            // (see `rb_twin` above), and `MlaFold::load` converts every routed weight to FP32 at
            // load time — including one it will never dispatch. Reading that bind is the
            // near-null fault that made `PLOW_ROWBAND=0` unusable as a rollback.
            let progs = blob
                .prefill_phase()
                .filter(|p| rowband_on || !p.role.is_rowsplit_sibling());
            Some(amd_mla_fold::MlaFold::load(
                &be,
                hsaco_dir,
                progs,
                &blob.tensors,
                &devp,
                &mut modules,
            )?)
        } else {
            None
        };

        // OPTIONAL, because a BLOCK asset is not a model. A block takes
        // `act.x` in and gives `act.x` out — it has no embedding, no lm_head,
        // no argmax, and therefore none of `in.ids`/`in.pos`/`in.kvlen`/
        // `act.logits`. Requiring them refused the single most useful A/B
        // vehicle in the tree (one layer, one precision difference) for want of
        // tensors that layer has no reason to own.
        let find = |n: &str| names.iter().position(|x| x == n);
        let t_ids = find("in.ids");
        let t_pos = find("in.pos");
        let t_kvlen = find("in.kvlen");
        let t_pf_term = find("in.pf_term");
        let t_active = find("in.parked");
        let t_logits = find("act.logits");
        // The context bound is carried by in.pos, not by any prefill bucket.
        let packet_max_ctx = t_pos.map_or(0, |t| (blob.tensors[t].bytes / 4) as usize);
        let max_ctx = crate::config::RuntimeConfig::get()
            .rt_max_ctx
            .unwrap_or(packet_max_ctx)
            .min(packet_max_ctx);

        // --- per-program tables ---------------------------------------------
        let ctr_banks: u64 = if ctr_dbuf() { 2 } else { 1 };
        let mut progs = Vec::with_capacity(blob.progs.len());
        for (prog_ix, p) in blob.progs.iter().enumerate() {
            let seg_class = derive_segments(p)?;
            let small_mla_segment = segment::small_mla_segments(p, seg_class.len());
            let (small_mla_split_sites, small_mla_split_segments) =
                mla_prefill::split_sites(p, &blob.tensors)?;
            let decode_routes = if p.role.is_decode_rung() {
                decode_segment_routes(
                    p,
                    &blob.tensors,
                    &blob.init,
                    &devp,
                    d_moe_dec_pair_ctr.as_ref().map_or(0, |m| m.base),
                )?
            } else {
                vec![DecodeSegmentRoute::Interpreter; seg_class.len()]
            };
            let mut prefill_routes = if p.role.is_prefill_side() {
                moe_mxfp4_routes_with_scratch(
                    p,
                    &blob.tensors,
                    &devp,
                    stage1_a4_scratch,
                    tp.map(|b| (b.rank, b.n_gpu)),
                    stage1_a4_gather,
                )?
            } else {
                vec![PrefillSegmentRoute::Interpreter; seg_class.len()]
            };
            let mut union_skip = Vec::new();
            if p.role.is_prefill_side() {
                add_kda_key_factor_routes(p, &devp, &mut prefill_routes, kda_key_factor_scratch)?;
                if k_moe_fp8_pf.is_some() {
                    add_moe_fp8_pf_routes(p, &devp, &mut prefill_routes)?;
                } else if p.insts.iter().any(moe_fp8_acc_inst) {
                    return Err(RuntimeError::Device(
                        "packet fuses the MoE combine into the dedicated fp8 down \
                         (PLOW_MOE_FP8_PF_ACC), which needs moe_fp8_pf_gfx950.elf and \
                         PLOW_MOE_FP8_PF on; the interpreter has no such arm"
                            .into(),
                    ));
                }
                mla_materialized_routes(p, &devp, &mut prefill_routes)?;
                if use_sparse_mla {
                    let sparse = amd_sparse_mla::routes(p, &blob.tensors, seg_class.len())?;
                    let cfg = &crate::config::RuntimeConfig::get().amd;
                    union_skip = amd_sparse_mla::union_skip_table(
                        cfg.union_skip || cfg.mla_pf_row_split_native_lo,
                        p,
                        &sparse,
                    );
                    let skippable = union_skip.iter().flatten().count();
                    if skippable != 0 {
                        tracing::info!(
                            prog = prog_ix,
                            skippable,
                            "index union segments unread on the active sparse route"
                        );
                    }
                    for (seg, route) in sparse.into_iter().enumerate() {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "sparse MLA overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::SparseMla(route);
                        }
                    }
                }
                if use_mla_fold && (rowband_on || !p.role.is_rowsplit_sibling()) {
                    for (seg, route) in amd_mla_fold::routes(p, &blob.tensors, seg_class.len())?
                        .into_iter()
                        .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "native MLA fold overlaps another route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::MlaFold(route);
                        }
                    }
                }
                if gemma4_glu.is_some() {
                    let gemma4_glu_routes =
                        amd_gemma4_glu::routes(p, &blob.tensors, seg_class.len())?;
                    let route_count = gemma4_glu_routes.iter().flatten().count();
                    if route_count != 0 {
                        tracing::info!(
                            program = prog_ix,
                            rows = p.t,
                            segments = route_count,
                            "native Gemma-4 dense GEMM route enabled"
                        );
                    }
                    for (seg, route) in gemma4_glu_routes.into_iter().enumerate() {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "native Gemma-4 dense GEMM overlaps another route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::Gemma4Glu(route);
                        }
                    }
                }
                if use_gemm_lt {
                    for (seg, route) in amd_gemm_lt::routes(p, &blob.tensors, seg_class.len())?
                        .into_iter()
                        .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "hipBLASLt projection overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::GemmLt(route);
                        }
                    }
                }
                if use_gemm_blk {
                    for (seg, route) in
                        amd_gemm_blk::routes(p, &blob.tensors, seg_class.len(), blob.n_cu)?
                            .into_iter()
                            .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "block-scale FP8 projection overlaps another native route"
                                        .into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::GemmBlk(route);
                        }
                    }
                }
                if use_index_tp {
                    let span_aware = index_tp.as_ref().is_some_and(|k| k.span_aware());
                    for (seg, route) in amd_index_tp::routes(
                        p,
                        &blob.tensors,
                        seg_class.len(),
                        tp.unwrap(),
                        span_aware,
                    )?
                    .into_iter()
                    .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "TP indexer overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::IndexTp(route);
                        }
                    }
                }
                if index_fp8_prefill.is_some() {
                    for (seg, route) in
                        amd_index_fp8_prefill::routes(p, &blob.tensors, &devp, seg_class.len())?
                            .into_iter()
                            .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "FP8 prefill indexer overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::IndexFp8(route);
                        }
                    }
                }
                if use_moe_aiter {
                    for (seg, route) in amd_moe_aiter::routes(p, &blob.tensors, seg_class.len())?
                        .into_iter()
                        .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "AITER MoE overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::MoeAiter(route);
                        }
                    }
                }
                promote_kda_intra_wave_items_routes(p, &seg_class, &mut prefill_routes)?;
                promote_kda_carry_regstate_routes(p, &seg_class, &devp, &mut prefill_routes)?;
                promote_kda_wu_lean_routes(
                    p,
                    &seg_class,
                    &devp,
                    &mut prefill_routes,
                    kda_keyfeed_scratch,
                )?;
                promote_gemm_group_routes(p, seg_class.len(), &devp, &mut prefill_routes)?;
                promote_hc_aiter_routes(
                    p,
                    seg_class.len(),
                    &blob.tensors,
                    &blob.init,
                    &devp,
                    &mut prefill_routes,
                )?;
                if k_mla_pf_dense.is_some() {
                    let mut promoted = 0usize;
                    for (seg, route) in amd_mla_pf_dense::routes(p, &devp, seg_class.len())?
                        .into_iter()
                        .enumerate()
                    {
                        if let Some(route) = route {
                            if !matches!(prefill_routes[seg], PrefillSegmentRoute::Interpreter) {
                                return Err(RuntimeError::Device(
                                    "dense MLA prefill overlaps another native route".into(),
                                ));
                            }
                            prefill_routes[seg] = PrefillSegmentRoute::MlaPfDense(route);
                            promoted += 1;
                        }
                    }
                    tracing::info!(
                        prog = prog_ix,
                        promoted,
                        "dense MLA prefill segments routed"
                    );
                }
                for (seg, &class) in seg_class.iter().enumerate() {
                    let graph_phase = graph_phase_segments[prog_ix].contains(&seg);
                    if class == 19 || graph_phase {
                        if !matches!(
                            prefill_routes[seg],
                            PrefillSegmentRoute::Interpreter
                                | PrefillSegmentRoute::XReduceAttnRes { .. }
                        ) {
                            return Err(RuntimeError::Device(format!(
                                "XReduce wave-RS segment {seg} overlaps another specialist route"
                            )));
                        }
                        let dispatch = ProgramDispatch::classify(
                            p.l2_domains,
                            seg_class.len(),
                            p.gq_seg_ofs.len().saturating_sub(1),
                        );
                        if graph_phase && !prefill_segment_specialization_allowed(dispatch) {
                            return Err(RuntimeError::Device(format!(
                                "graph phase segment {seg} in program {prog_ix} has legacy L2-domain topology"
                            )));
                        }
                        prefill_routes[seg] = if graph_phase {
                            PrefillSegmentRoute::GraphPhaseXReduceWaveRs
                        } else {
                            PrefillSegmentRoute::XReduceWaveRs
                        };
                    }
                }
                let has_materialized = prefill_routes.iter().any(|r| {
                    matches!(
                        r,
                        PrefillSegmentRoute::MlaMaterializePack { .. }
                            | PrefillSegmentRoute::MlaMaterializedPrefill { .. }
                    )
                });
                let has_gemma4_glu = prefill_routes
                    .iter()
                    .any(|r| matches!(r, PrefillSegmentRoute::Gemma4Glu(_)));
                let has_ep = prefill_routes.iter().any(|r| {
                    matches!(
                        r,
                        PrefillSegmentRoute::MoeEpAlign(_)
                            | PrefillSegmentRoute::MoeStage1A4Reuse(_)
                            | PrefillSegmentRoute::MoeEpStage2(_)
                            | PrefillSegmentRoute::MoeEpCombine(_)
                    )
                }) && has_moe_prefill_ep(p);
                let dispatch = ProgramDispatch::classify(
                    p.l2_domains,
                    seg_class.len(),
                    p.gq_seg_ofs.len().saturating_sub(1),
                );
                if has_materialized && !prefill_segment_specialization_allowed(dispatch) {
                    return Err(RuntimeError::Device(format!(
                        "prefill program {prog_ix} (T={}) places materialized MLA raw opcodes in L2-domain windows; standalone objects require ordered wave segments",
                        p.t
                    )));
                }
                if (use_sparse_mla
                    || index_fp8_prefill.is_some()
                    || use_moe_aiter
                    || use_index_tp
                    || use_gemm_lt
                    || use_gemm_blk
                    || has_gemma4_glu
                    || use_mla_fold)
                    && !prefill_segment_specialization_allowed(dispatch)
                {
                    return Err(RuntimeError::Device(
                        "native prefill kernels require ordered segment dispatch".into(),
                    ));
                }
                if has_ep && !prefill_segment_specialization_allowed(dispatch) {
                    return Err(RuntimeError::Device(format!(
                        "prefill program {prog_ix} (T={}) places expert-parallel raw opcodes in L2-domain windows; standalone objects require ordered wave segments",
                        p.t
                    )));
                }
            }
            let packed_seg_family = derive_packed_segment_families(p)?;
            let packed_plain_segment = derive_packed_plain_segments(p)?;
            let raw_mla_v2_segment = derive_raw_mla_v2_segments(p)?;
            let packed_sparse_error = if (p.role.is_packed_sibling()
                || p.role.is_token_batch_body())
                && sparse_prefill_chain(p)
            {
                packed_sparse_refusal(
                    p,
                    &prefill_routes,
                    index_tp.as_ref().map(|k| k.span_aware()),
                    use_sparse_mla,
                )
            } else {
                None
            };
            let packed_mla_segmented = packed_family_segments_cover(p, &packed_seg_family, &[5, 6]);
            let packed_kda_segmented = packed_family_segments_cover(p, &packed_seg_family, &[7]);
            let kda_rider = (crate::config::RuntimeConfig::get().amd.rider_kda
                && packed_kda_segmented
                && p.role.is_packed_sibling())
            .then(|| {
                kda_rider_routes(p, &packed_seg_family, &devp).ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "PLOW_AMD_RIDER_KDA: packed program T={} has a KDA layer the rider chain \
                         cannot pair (conv3/prepare/carry)",
                        p.t
                    ))
                })
            })
            .transpose()?;
            let up = |bytes: &[u8]| -> Result<DeviceMem> {
                let m = EngineDevice::alloc(&*be, bytes.len().max(1) as u64)?;
                if !bytes.is_empty() {
                    EngineDevice::upload(&*be, &m, 0, bytes)?;
                }
                Ok(m)
            };
            let mut xreduce_attnres_args = Vec::new();
            for route in &mut prefill_routes {
                let PrefillSegmentRoute::XReduceAttnRes {
                    args, device_args, ..
                } = route
                else {
                    continue;
                };
                let bind = tp.ok_or_else(|| {
                    RuntimeError::Device(
                        "fused XReduceTwoShot+AttnRes requires a tensor-parallel binding".into(),
                    )
                })?;
                let status_id = args.status as u32;
                args.peer_scratch = bind.peer_table;
                args.xctr = bind.xctr;
                args.rank = bind.rank;
                args.nranks = bind.n_gpu;
                args.status = status_id.checked_sub(1).map_or(0, |id| {
                    bind.xctr + u64::from(id) * (CTR_STRIDE_U32 * 4) as u64
                });
                let mem = up(as_bytes(std::slice::from_ref(args)))?;
                *device_args = mem.base;
                xreduce_attnres_args.push(mem);
            }
            let d_inst = up(as_bytes(&p.insts))?;
            let xaudit_insts = xaudit_insts(&p.insts);
            let d_xaudit_inst = up(as_bytes(&xaudit_insts))?;
            let d_stream = up(as_bytes(&p.stream))?;
            let d_sofs = up(as_bytes(&p.stream_ofs))?;
            let d_slen = up(as_bytes(&p.stream_len))?;
            let d_waits = up(as_bytes(&p.waits))?;
            let d_succs = up(as_bytes(&p.succs))?;
            // Counters are allocated, never uploaded — they are re-armed per
            // dispatch group.
            //
            // TWO BANKS when `ctr_dbuf` is on, and then they ARE zeroed here:
            // the double-buffered `run` clears the STALE bank after enqueueing,
            // so the bank a dispatch actually reads was cleared one dispatch
            // ago and the very first dispatch has no such predecessor. Without
            // this memset it would run out of whatever the allocator handed
            // back. (The single-bank path still clears synchronously in
            // `rearm`, so its memset is redundant but harmless and costs one
            // memset at load.)
            let ctr_span = (p.n_counter as usize * CTR_STRIDE_U32 * 4).max(1) as u64;
            let d_ctr = EngineDevice::alloc(&*be, ctr_span * ctr_banks)?;
            EngineDevice::memset_d8(&*be, d_ctr.base, 0, (ctr_span * ctr_banks) as usize)?;
            // The VRAM price of the second bank, per program, so it is a number
            // in the log rather than an argument in a comment.
            tracing::debug!(
                prog = progs.len(),
                n_counter = p.n_counter,
                bank_kib = ctr_span / 1024,
                banks = ctr_banks,
                "counter banks"
            );
            // Per-(CU, segment) windows. DERIVED from the stream we just
            // uploaded, so it cannot disagree with it — the standing failure of
            // a precomputed window table (`PLOW_SEG_OFF` rewrote `stream[].seg`
            // and left `gq_seg_ofs` describing a stream that no longer existed,
            // which ran one segment and reported it as the whole prefill).
            // `n_seg` comes from `derive_segments`, which is `max(seg)+1` — the
            // same count `run_segmented` launches.
            let seg_ofs = static_seg_ofs(
                &p.stream,
                &p.stream_ofs,
                &p.stream_len,
                seg_class.len() as u32,
            )
            .map_err(RuntimeError::Device)?;
            let d_seg_ofs = up(as_bytes(&seg_ofs))?;

            let gq = if p.gq_stream.is_empty() {
                None
            } else {
                let n_seg = p.gq_seg_ofs.len().saturating_sub(1) as u32;
                // DOUBLE-BUFFERED TOO. The GQ cursor is re-armed in the same
                // breath as the counters and is just as much a dispatch's live
                // state, so banking one without the other would have dispatch
                // N+1 resume from dispatch N's cursor.
                let cur_span = (n_seg.max(1) as usize * CTR_STRIDE_U32 * 4) as u64;
                let d_cursor = EngineDevice::alloc(&*be, cur_span * ctr_banks)?;
                EngineDevice::memset_d8(&*be, d_cursor.base, 0, (cur_span * ctr_banks) as usize)?;
                Some(AmdGq {
                    d_stream: up(as_bytes(&p.gq_stream))?,
                    d_seg_ofs: up(as_bytes(&p.gq_seg_ofs))?,
                    d_cursor,
                    n_seg,
                    cur_span,
                })
            };
            progs.push(AmdProg {
                t: p.t,
                role: p.role,
                sparse_prefill: p.insts.iter().any(|d| {
                    d.op == DevOp::IndexTpPf as u16
                        || d.op == DevOp::FlashGatherPrefill as u16
                        || (d.op == DevOp::FlashMlaPrefillFp8 as u16 && sparse_fp8(d))
                }),
                packed_dense_error: check_packed_dense_program(&p.insts)
                    .err()
                    .map(|e| e.to_string()),
                packed_dense: p.insts.iter().any(|d| d.op == DevOp::FlashPrefill as u16),
                packed_needs_mla: p.insts.iter().any(|d| {
                    d.op == DevOp::RmsNorm as u16
                        || d.op == DevOp::HeadNormRope as u16
                        || d.op == DevOp::HeadNormRopeFp8 as u16
                        || d.op == DevOp::FlashMlaPrefill as u16
                        || d.op == DevOp::FlashMlaPrefillFp8 as u16
                }),
                packed_mla_compatible: if p.role.is_token_batch_body() {
                    token_batch_body_compatible(p, packed_sparse_error.is_none())
                } else {
                    packed_mla_compatible(p, packed_sparse_error.is_none())
                },
                packed_mla_segmented,
                packed_sparse_error,
                packed_needs_kda: p.insts.iter().any(|d| {
                    d.op == DevOp::KdaConv3 as u16
                        || d.op == DevOp::KdaStateStep as u16
                        || d.op == DevOp::KdaStateStepG as u16
                        || matches!(
                            DevOp::from_u16(d.op),
                            Some(
                                DevOp::KdaConv
                                    | DevOp::KdaChunkPrepare
                                    | DevOp::KdaChunkIntra
                                    | DevOp::KdaChunkWu
                                    | DevOp::KdaChunkCarry
                                    | DevOp::KdaConvStateStepG
                            )
                        )
                }),
                packed_kda_compatible: packed_kda_compatible(p),
                packed_terms: if p.role.is_packed_sibling() {
                    p.insts
                        .iter()
                        .find(|d| d.op == DevOp::RowGather as u16)
                        .map_or(0, |d| d.i[0])
                } else {
                    0
                },
                packed_kda_segmented,
                kda_rider,
                packed_recurrent_spans: crate::exec::amd::packed::recurrent_span_limit(
                    p.insts.iter().map(|d| d.op),
                ),
                token_batch_native_routes: if p.role.is_token_batch_body() {
                    token_batch_body_native_routes(p, &prefill_routes)
                } else {
                    Ok(())
                },
                decode_routes,
                prefill_routes,
                seg_ops: if crate::config::RuntimeConfig::get().amd.prefill_seg_timing {
                    segment_op_summary(p)
                } else {
                    Vec::new()
                },
                seg_geom_interp: Vec::new(),
                seg_geom_route: Vec::new(),
                union_skip,
                _xreduce_attnres_args: xreduce_attnres_args,
                trace_records: p.stream.len(),
                n_counter: p.n_counter,
                d_inst,
                n_xaudit_inst: xaudit_insts.len() as u32,
                d_xaudit_inst,
                d_stream,
                d_sofs,
                d_slen,
                d_waits,
                d_succs,
                d_ctr,
                d_seg_ofs,
                seg_class,
                small_mla_segment,
                small_mla_split_sites,
                small_mla_split_segments,
                packed_seg_family,
                packed_plain_segment,
                raw_mla_v2_segment,
                gq,
                l2_domains: p.l2_domains,
                // DERIVED, not carried in the blob. The emitter appends the two-level
                // maintenance scratch to the tail of the counter region, three u32 per
                // (packet, domain), so its base is implied by fields the header already has.
                // That keeps `PlowProgHeader` at 24 bytes and the blob format unchanged.
                //
                // Zero unless the program is L2-placed: without per-domain windows there is no
                // `nper`, the emitter allocates no scratch, and the interpreter reads 0 as
                // "no hierarchy".
                hier_base: program_hier_base(p),
                ctr_span,
                bank: CounterBankState::new(),
            });
        }
        // THE TWO LADDERS, derived from the program ROLES and ordered by WIDTH — never by
        // index (`docs/arch/19-packet-extensions.md`). On a table the emitter laid out this is
        // the old `[0, dec_lo)` / `[dec_lo, n_prog)` split, program for program.
        let ladder = |want: fn(ProgramRole) -> bool| {
            let mut ix: Vec<usize> = blob
                .progs
                .iter()
                .enumerate()
                .filter(|(_, p)| want(p.role))
                .map(|(i, _)| i)
                .collect();
            ix.sort_by_key(|&i| blob.progs[i].t);
            ix
        };
        let decode_ladder = ladder(|r| r.is_decode_rung() && !r.is_dense_exact_rung());
        let prefill_ladder = ladder(ProgramRole::is_prefill_bucket);
        let dense_exact_ladder = ladder(ProgramRole::is_dense_exact_rung);
        let rowsplit_sibling: Vec<Option<usize>> = blob
            .progs
            .iter()
            .map(|p| {
                blob.progs
                    .iter()
                    .position(|s| s.role == ProgramRole::RowSplitSibling { of_rows: p.t })
                    .filter(|_| p.role.is_prefill_bucket())
            })
            .collect();
        let rowband_sibling: Vec<bool> = blob
            .progs
            .iter()
            .map(|p| {
                p.role.is_rowsplit_sibling()
                    && !p.insts.iter().any(|d| d.op == DevOp::XAllToAllHeads as u16)
            })
            .collect();
        let a2a_sibling: Vec<bool> = blob
            .progs
            .iter()
            .map(|p| {
                p.role.is_rowsplit_sibling()
                    && p.insts
                        .iter()
                        .any(|d| d.op == DevOp::DsaPoolExpand as u16 && d.i[3] == 2)
            })
            .collect();
        let decode = *decode_ladder.last().ok_or_else(|| {
            RuntimeError::Device("devblob: no decode rung in the program table".into())
        })?;
        let widths = |l: &[usize]| l.iter().map(|&p| blob.progs[p].t).collect::<Vec<_>>();
        if !widths(&dense_exact_ladder)
            .iter()
            .all(|t| widths(&decode_ladder).contains(t))
        {
            return Err(RuntimeError::Device(format!(
                "dense-exact decode rungs {:?} are not widths of the decode ladder {:?}",
                widths(&dense_exact_ladder),
                widths(&decode_ladder)
            )));
        }
        log_gate_hier_status(
            &blob.progs,
            decode_objects != 0 && decode_objects_gate_hier == decode_objects,
        );
        if prefill_objects_gate_hier != 0 && prefill_objects_gate_hier != prefill_objects {
            return Err(RuntimeError::Device(format!(
                "mixed prefill gate protocols: {prefill_objects_gate_hier} of \
                 {prefill_objects} selected prefill/flash objects carry `{GATE_HIER_SYM}`"
            )));
        }
        let prefill_hier_armed =
            prefill_objects != 0 && prefill_objects_gate_hier == prefill_objects;
        let prefill_hier_firing = prefill_hier_armed
            && blob
                .progs
                .iter()
                .filter(|p| !p.role.is_decode_rung())
                .any(|p| {
                    p.l2_domains != 0
                        && p.gq_stream.iter().any(|e| {
                            let nper =
                                (e.flags & packet::dev::SE_NPER_MASK) >> packet::dev::SE_NPER_SHIFT;
                            nper > 1 && e.flags & (packet::dev::SE_FINE | SE_XCTR) == 0
                        })
                });
        tracing::info!(
            armed = prefill_hier_armed,
            firing = prefill_hier_firing,
            objects = prefill_objects,
            "prefill L2 hierarchical gate"
        );
        // Packet trace (`PLOW_TRACE_RAW=<path>`). Zeroed once at allocation so
        // an entry the run never reaches reads as a zero record rather than as
        // whatever the allocator handed back; every executed slot is rewritten
        // each step, so the buffer always holds the LAST step's timeline.
        let (d_trace, trace_bytes) = if crate::config::RuntimeConfig::get().amd.trace_raw.is_some()
        {
            // Sized for the WIDEST program, not the decode one. The pointer used to be handed
            // only to `decode` (see the kernarg builder), so a prefill dispatch got a null trace
            // and recorded nothing — prefill was untraceable BY CONSTRUCTION, which is why the
            // first prefill trace ever taken came back with 0 packets. K3's prefill buckets carry
            // 2942 stream entries against decode's 2459, so sizing by `decode` alone would have
            // overflowed the buffer the moment the pointer was handed over.
            let bytes =
                blob.progs.iter().map(|g| g.stream.len()).max().unwrap_or(0) * TRACE_REC_BYTES;
            let m = EngineDevice::alloc(&*be, bytes.max(1) as u64)?;
            EngineDevice::upload(&*be, &m, 0, &vec![0u8; bytes])?;
            (Some(m), bytes)
        } else {
            (None, 0)
        };
        let metadata_rows = t_kvlen.map_or(1, |t| (blob.tensors[t].bytes / 4).max(1) as usize);
        let batch = if t_kvlen.is_none() {
            1
        } else {
            max_decode_batch as usize
        };
        if metadata_rows != batch {
            return Err(RuntimeError::Rejected(format!(
                "in.kvlen has {metadata_rows} rows incompatible with decode capacity {batch}"
            )));
        }
        let dense_max_ctx = crate::config::RuntimeConfig::get()
            .amd
            .amd_decode_dense_max_ctx;
        let dense_exact_select = blob.progs[decode]
            .insts
            .iter()
            .find(|d| {
                (d.op == DevOp::FlashMlaDecodeFp8 as u16 && d.fj[1] != 0)
                    || d.op == DevOp::FlashGatherDecode as u16
            })
            .map_or(0, |d| d.i[6].max(dense_max_ctx.unwrap_or(0)));
        let dense_exact_ladder = if crate::config::RuntimeConfig::get()
            .amd
            .amd_decode_dense_exact
        {
            let refusal = if dense_exact_ladder.is_empty() || dense_exact_select == 0 {
                Some("the packet carries no dense-exact decode rungs (PLOW_GLM_DECODE_DENSE_EXACT=1)")
            } else if batch == 1 {
                Some("a batch-1 packet patches the KV row of the widest decode program only")
            } else {
                None
            };
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| match refusal {
                Some(why) => tracing::warn!("PLOW_AMD_DECODE_DENSE_EXACT stays off: {why}"),
                None => tracing::info!(
                    rungs = ?widths(&dense_exact_ladder),
                    select_width = dense_exact_select,
                    "PLOW_AMD_DECODE_DENSE_EXACT: dense-exact rungs serve steps where every row selects all keys"
                ),
            });
            if refusal.is_none() {
                dense_exact_ladder
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // KV slot geometry, for the per-slot prefill rebase. Only meaningful at
        // batch > 1; at batch 1 the list is empty and every rebase is a no-op,
        // so a single-sequence engine is byte-identical to before.
        // THE DECODE GEMV IS A COMPILE-TIME ROW BUCKET, CAPPED AT 16.
        // `runtime/amd/op_gemm.h`: `PLOW_GEMV_MAXM 16`, and `gemv_rows<MM>`
        // carries `float acc[MM]` and loops `m < MM` — it has NO outer loop
        // over M > MM. `scripts/build_gfx950.sh` clamps `PLOW_GEMV_MM` to 16
        // to satisfy the static assert, so a blob emitted at
        // PLOW_DECODE_BATCH=32 loads against an MM=16 object and every
        // sequence from 16 up gets a ZERO logit row and samples token 0 —
        // §4's bug shape, with no fault anywhere. `plowc` does not refuse it
        // (it wrote `gv_mm_max: 32` into build.json), so refuse it here, where
        // the packet finally meets the code objects.
        //
        // THIS IS THE CEILING, NOT THE PAIRING. It compares the blob against a
        // constant no object can exceed; it says nothing about the bucket the
        // object in `hsaco_dir` was actually compiled at, so a B=8 blob on an
        // MM=1 object passes it (8 <= 16) and produces one correct row out of
        // eight. `check_gemv_capacity` is the half that compares blob against
        // OBJECT, and it runs above in `load_one`. Both are needed: this one
        // still catches a blob no build can serve, and it does so before any
        // object is opened.
        // NO LONGER A HARD CEILING: a WALKING object (`plow_gemv_walk_1`,
        // PLOW_GEMV_WALK=1) serves any M in ceil(M/MM) row-block passes, so a
        // batch above the bucket cap is servable and `check_gemv_capacity` —
        // which sees the actual object — is the gate that refuses a NON-walking
        // object at need > cap, with the correct message. What remains here is
        // a sanity bound: XArgmaxFin's bounded fold caps sequences at 128
        // (PLOW_XAMAX_MAX_BATCH), and nothing above it has ever been emitted.
        if batch > packet::devbuild::XARGMAX_MAX_BATCH as usize {
            return Err(RuntimeError::Device(format!(
                "blob is compiled PLOW_DECODE_BATCH={batch}, past the XArgmaxFin fold's \
                 {}-sequence ceiling (PLOW_XAMAX_MAX_BATCH, runtime/amd/op_collective.h). \
                 Re-emit at PLOW_DECODE_BATCH <= {}.",
                packet::devbuild::XARGMAX_MAX_BATCH,
                packet::devbuild::XARGMAX_MAX_BATCH
            )));
        }

        // The CARRIED recurrent state, per slot. Unlike `kv_slot_stride` this is built at
        // EVERY batch (a batch-1 slot has one region spanning the whole tensor), because the
        // prefix snapshot below is not a batching feature.
        //
        // `blkres` is excluded for the same reason `begin_slot` excludes it: it is sized at the
        // widest PREFILL bucket rather than at `batch`, so `bytes / batch` is not its stride —
        // and it carries nothing across passes, so a snapshot has nothing to capture.
        let carried_slot: Vec<(usize, u64)> = blob
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| is_carried_state(&t.name) && !t.name.contains("blkres"))
            .map(|(i, t)| (i, t.bytes / batch as u64))
            .collect();

        let mut kda_conv_bank_pairs = Vec::new();
        for (alt_i, alt) in blob.tensors.iter().enumerate() {
            if !alt.name.contains(".conv_state_alt.") {
                continue;
            }
            if batch != 1 {
                return Err(RuntimeError::Device(format!(
                    "{} is a double-buffered KDA conv window, but the packet batch is {batch}; \
                     KdaConvStateStepG is B1-only",
                    alt.name
                )));
            }
            let base_name = alt.name.replacen(".conv_state_alt.", ".conv_state.", 1);
            let base_i = blob
                .tensors
                .iter()
                .position(|t| t.name == base_name)
                .ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "{} has no matching legacy KDA conv window {base_name}",
                        alt.name
                    ))
                })?;
            if devp[alt_i].len != devp[base_i].len {
                return Err(RuntimeError::Device(format!(
                    "KDA conv banks disagree: {} is {} bytes, {base_name} is {} bytes",
                    alt.name, devp[alt_i].len, devp[base_i].len
                )));
            }
            kda_conv_bank_pairs.push((devp[alt_i].base, devp[base_i].base, devp[alt_i].len));
        }
        if need_kda_conv_step_db.is_some() && kda_conv_bank_pairs.is_empty() {
            return Err(RuntimeError::Device(
                "KdaConvStateStepG packet has no alternate KDA conv-window tensors".into(),
            ));
        }

        let clear_ranges = if state_clear_device {
            state_clear_ranges(&devp, &carried_slot)?
        } else {
            Vec::new()
        };
        let n_state_clear = u32::try_from(clear_ranges.len())
            .map_err(|_| RuntimeError::Device("too many recurrent-state clear ranges".into()))?;
        let d_state_clear = if clear_ranges.is_empty() {
            None
        } else {
            let bytes = std::mem::size_of_val(clear_ranges.as_slice()) as u64;
            let d = EngineDevice::alloc(&*be, bytes)?;
            EngineDevice::upload(&*be, &d, 0, as_bytes(&clear_ranges))?;
            Some(d)
        };

        if !carried_slot.is_empty() {
            tracing::info!(
                tensors = carried_slot.len(),
                per_slot_mib = carried_slot.iter().map(|&(_, n)| n).sum::<u64>() / (1024 * 1024),
                "carried recurrent state (prefix-snapshot size per slot)"
            );
        }
        let prefix_regions = prefix::snapshot_regions(
            &blob.tensors,
            blob.progs.iter().flat_map(|p| &p.insts),
            batch,
            max_ctx,
        );
        // The serve engine refuses the prefix cache without this route or the shared pool, so
        // say which it is: an absent route otherwise reads like a workload with no shared
        // prefixes.
        let prefix_clone = prefix_regions.as_ref().and_then(|regions| {
            prefix::clone_spans(
                &blob.tensors,
                blob.progs.iter().flat_map(|p| &p.insts),
                regions,
                batch,
            )
        });
        match &prefix_regions {
            Some(regions) => tracing::info!(
                regions = regions.len(),
                cross_slot = prefix_clone.is_some(),
                per_slot_mib =
                    regions.iter().map(prefix::Region::bytes).sum::<u64>() / (1024 * 1024),
                shared_pool = shared_prefix.is_some(),
                "prefix snapshot route: per-slot snapshots of the carried state and \
                 sliding-window rows"
            ),
            None => tracing::warn!(
                shared_pool = shared_prefix.is_some(),
                "prefix snapshot route unavailable: a kv tensor is written by an op the region \
                 scan does not know, or a sliding-window cache has no decode flash to size it; \
                 without the shared pool the prefix cache is refused"
            ),
        }

        let mut kv_slot_stride: Vec<(usize, u64)> = Vec::new();
        if batch > 1 {
            // A KDA recurrent state is compiler-owned per-sequence state, so it
            // lives under `kv.` like the KV cache — but it is NOT shaped
            // `[batch][...]`. It is one `[heads, head_dim, head_dim]` f32 block
            // read-modify-written in place, with no token axis and no batch
            // axis (`devgen::kda::declare_kda_state`). Dividing its bytes by
            // `batch` below would hand slot 1 a pointer 1/batch of the way into
            // slot 0's state: no fault, no missing weight, just every sequence
            // corrupting every other one's recurrence.
            //
            // A blob emitted at `RowKind::Sequences` DOES have that axis
            // (`declare_kda_state(.., slots)`), and the carrier that tells the
            // kernel to use it is `PLOW_KDA_F_SEQ_ROWS` in the state step's
            // flags word. So the question is not "is there a recurrent state"
            // but "was this state emitted per-slot" — and only the blob can
            // answer it.
            //
            // CHECK THE CARRIER, NOT THE ENV. `batch` is itself derived from
            // `in.kvlen`, so it agrees with the emitter by construction and
            // cannot discriminate. The flag cannot be faked into being: it is
            // set only where the emitter also sized the state `slots` wide, so
            // its absence at batch > 1 means the state is one block and the
            // stride below would alias every sequence onto every other's — no
            // fault, no missing weight, just fluent wrong output.
            const KDA_F_SEQ_ROWS: u32 = 2;
            let unbatched = blob.decode_phase().find_map(|p| {
                p.insts
                    .iter()
                    .any(|d| {
                        (d.op == DevOp::KdaStateStep as u16 || d.op == DevOp::KdaStateStepG as u16)
                            && d.i[4] & KDA_F_SEQ_ROWS == 0
                    })
                    .then_some(p.t)
            });
            if let (Some(t), Some(rung)) = (
                blob.tensors
                    .iter()
                    .find(|t| t.name.starts_with("kv.") && t.name.contains("state")),
                unbatched,
            ) {
                return Err(RuntimeError::Device(format!(
                    "PLOW_DECODE_BATCH = {batch} with a recurrent-state tensor `{}` whose decode \
                     rung T={rung} does NOT carry PLOW_KDA_F_SEQ_ROWS. The state is one block with no \
                     slot axis, so the per-slot stride below would alias every sequence's state \
                     onto every other's. Re-emit with PLOW_DECODE_BATCH = {batch} so the emitter \
                     sizes the state per slot and sets the flag, or run at batch 1.",
                    t.name
                )));
            }
            // `kv.blkres` IS EXCLUDED, and leaving it in was an OUT-OF-BOUNDS GPU WRITE.
            //
            // It matches `kv.` but it is not a per-sequence cache. It is K3's snapshot ring,
            // `[t][nb_cap][hidden]` (`devgen::k3`, "kv.blkres"), sized at the LARGEST `t` in the
            // blob — which is the widest PREFILL bucket, not `batch`. Dividing its bytes by
            // `batch` therefore invents a stride that has nothing to do with its layout, and
            // rebasing slot `s` onto `s * bytes/batch` walks off the end:
            //
            //   T_max 8192, batch 16  ->  stride 512 rows;  slot 15 starts at row 7680,
            //   and a 1024-row prefill chunk then writes to row 8704 of an 8192-row tensor.
            //
            // MEASURED: `Memory access fault by GPU node-7` serving the B=16 packet at
            // concurrency 16 with 1038-token prompts (chunks [1024, 512]). It never fired at
            // B=4 because the stride is 2048 there and slot 3 tops out at row 7168.
            //
            // Nothing is lost by not rebasing it: prefill and decode ALTERNATE rather than
            // overlap, and layer 0 resets the ring at the head of every forward pass, so both
            // phases can use rows `[0, t)` as scratch. It carries nothing between passes —
            // which is the same property that lets `begin_slot` skip clearing it.
            kv_slot_stride = blob
                .tensors
                .iter()
                .enumerate()
                .filter(|(_, t)| t.name.starts_with("kv.") && !t.name.contains("blkres"))
                .map(|(i, t)| (i, t.bytes / batch as u64))
                .collect();
            tracing::info!(
                batch,
                kv_buffers = kv_slot_stride.len(),
                slot_bytes = kv_slot_stride.first().map(|&(_, s)| s).unwrap_or(0),
                "KV slot geometry for per-slot prefill"
            );
        }

        // --- pinned staging --------------------------------------------------
        let n_dec_inst = blob.progs[decode].insts.len();
        let mut h_inst = EngineDevice::host_alloc_pinned(
            &*be,
            (n_dec_inst * std::mem::size_of::<DevInst64>()).max(64),
        )?;
        if n_dec_inst > 0 {
            h_inst.as_mut_slice()[..n_dec_inst * std::mem::size_of::<DevInst64>()]
                .copy_from_slice(as_bytes(&blob.progs[decode].insts));
        }
        // Prefill stages ids AND pos for a whole chunk, so this must hold
        // 2 * max_bucket_T * 4 bytes. Sizing it at a fixed 64 KiB silently
        // truncated a T=8192 chunk's position array.
        let max_t = blob.progs.iter().map(|g| g.t as usize).max().unwrap_or(1);
        let h_scalar = EngineDevice::host_alloc_pinned(&*be, (max_t * 4 * 2).max(64 * 1024))?;
        let max_pf_inst = blob.progs[..decode]
            .iter()
            .map(|g| g.insts.len())
            .max()
            .unwrap_or(0);
        let h_pf_inst = EngineDevice::host_alloc_pinned(
            &*be,
            (max_pf_inst * std::mem::size_of::<DevInst64>()).max(64),
        )?;
        let max_pf_rows = blob
            .prefill_phase()
            .map(|g| g.t as usize)
            .max()
            .unwrap_or(0);
        let prefill_span_capacity = batch.max(1);
        let prefill_row_capacity = max_pf_rows.max(1);
        let span_bytes = prefill_span_capacity * std::mem::size_of::<PrefillSpan>();
        let parked_bytes = prefill_row_capacity * std::mem::size_of::<u32>();
        let d_prefill_spans = EngineDevice::alloc(&*be, span_bytes as u64)?;
        let d_prefill_parked = EngineDevice::alloc(&*be, parked_bytes as u64)?;
        let h_prefill_meta = EngineDevice::host_alloc_pinned(&*be, span_bytes + parked_bytes)?;
        let kv_span_bytes = prefill_span_capacity * std::mem::size_of::<KvSpan>();
        let d_kv_spans = EngineDevice::alloc(&*be, kv_span_bytes as u64)?;
        let h_kv_spans = EngineDevice::host_alloc_pinned(&*be, kv_span_bytes)?;
        let (d_token_batch, h_token_batch) = if has_bodies {
            let bytes = TOKEN_BATCH_HEADER_BYTES + (3 * prefill_row_capacity + batch.max(1)) * 4;
            (
                Some(EngineDevice::alloc(&*be, bytes as u64)?),
                Some(EngineDevice::host_alloc_pinned(&*be, bytes)?),
            )
        } else {
            (None, None)
        };
        let pf_src: Vec<Vec<DevInst64>> = blob.progs.iter().map(|g| g.insts.clone()).collect();
        let max_ctr = progs
            .iter()
            .map(|p| p.n_counter as usize * CTR_STRIDE_U32 * 4)
            .max()
            .unwrap_or(4)
            .max(
                progs
                    .iter()
                    .filter_map(|p| p.gq.as_ref())
                    .map(|g| g.n_seg.max(1) as usize * CTR_STRIDE_U32 * 4)
                    .max()
                    .unwrap_or(4),
            );
        let mut h_zero = EngineDevice::host_alloc_pinned(&*be, max_ctr.max(4))?;
        h_zero.as_mut_slice().fill(0);
        let h_xctr = tp
            .map(|t| {
                EngineDevice::host_alloc_pinned(
                    &*be,
                    (t.xstatus_id as usize + 1) * CTR_STRIDE_U32 * 4,
                )
            })
            .transpose()?;
        let d_token_ring = k_token_capture
            .map(|_| EngineDevice::alloc(&*be, (batch * DEFERRED_TOKEN_MAX_STEPS * 4) as u64))
            .transpose()?;

        let (kvrow, kvrow_i2) = if blob.kvrow.is_empty() {
            derive_kvrow(&blob.progs[decode], &names)
        } else {
            (blob.kvrow.clone(), Vec::new())
        };
        let kvrow_span = kvrow_span(&kvrow.iter().chain(&kvrow_i2).copied().collect::<Vec<_>>());

        // LIVE-`kv_len` MLA split policy. Opt-in: the baked count is the shipped
        // behaviour and a different split reassociates the merge, so this must be
        // asked for rather than inherited.
        //
        // EVERY decode rung, not just `decode`: with a batch ladder the mux
        // dispatches a narrower rung at low load, and patching only the widest
        // would leave the running program on its baked count.
        let mla_nsplit = crate::config::RuntimeConfig::get()
            .amd
            .mla_ns_live
            .then(|| {
                let mut baked = None;
                let mut rungs = Vec::new();
                for &p in &decode_ladder {
                    let (sites, b) = derive_mla_nsplit(&blob.progs[p].insts)?;
                    if *baked.get_or_insert(b) != b {
                        return None; // rungs disagree; leave every one of them alone
                    }
                    let (lo, hi) = crate::exec::kvrow::kvrow_span(&sites)?;
                    rungs.push(MlaNsplitProg {
                        prog: p,
                        sites: sites.iter().map(|&i| i as usize - lo).collect(),
                        lo,
                        image: blob.progs[p].insts[lo..=hi].to_vec(),
                    });
                }
                let baked = baked?;
                tracing::info!(
                    rungs = rungs.len(),
                    baked,
                    sites = rungs.iter().map(|r| r.sites.len()).sum::<usize>(),
                    "PLOW_MLA_NS_LIVE: MLA decode split count tracks the live kv_len"
                );
                Some(MlaNsplit {
                    progs: rungs,
                    baked,
                    cur: baked,
                })
            })
            .flatten();

        // EVERY slot's row 0 must be mapped before any batched decode runs.
        // At batch > 1 all B rows compute whether or not their slot is fed, and
        // an unfed row still writes K/V at its own `pos` — which is 0. Under
        // the flat allocation that wrote garbage into a block nobody read;
        // under VMM it would fault on unmapped VA.
        if let Some(v) = &vmm {
            for b in 0..batch {
                v.ensure_rows(b, 1)?;
            }
        }
        if let Some(v) = &shared_prefix {
            for b in 0..batch {
                v.ensure_rows(b, 1)?;
            }
        }

        tracing::info!(
            arch = %arch, n_cu = blob.n_cu, progs = progs.len(),
            variant = ?variant, prefill = ?sched_prefill, decode = ?sched_decode,
            n_kvrow = kvrow.len() + kvrow_i2.len(), max_ctx,
            vmm = vmm.is_some(),
            shared_prefix = shared_prefix.is_some(),
            "AMD engine ready"
        );
        // Every GPU job logs what the load left free. `PLOW_GLM_ROWBAND_ATTN` replicates attention
        // projections on every rank, so a packet carrying them must leave that much again plus
        // 8 GiB, or the KV pool would absorb the cost silently.
        let replicated = if rowband_on {
            rowband_replicated_bytes(&blob.tensors, n_gpu)
        } else {
            0
        };
        let free = VmmOps::free_bytes(&*be);
        tracing::info!(
            rank,
            free_gib = free.map(|f| f as f64 / (1u64 << 30) as f64),
            replicated_gib = replicated as f64 / (1u64 << 30) as f64,
            "device memory after load"
        );
        // KV ADMISSION BUDGET. The mux admitted on free SLOTS alone, so 20 concurrent 70k
        // sequences were dispatched onto a device that can back about 15 of them, and the
        // overcommit surfaced as an async queue fault (OUT_OF_RESOURCES / aperture violation)
        // rather than as backpressure. Measured on the faulting run: KV is 55,296 B per token
        // per rank (84.375 GiB of pools over max_ctx 81920 x batch 20), the load left 55.59
        // GiB free, and 20 x 70,000 rows wants 72.1 GiB.
        //
        // Declared bytes, not resident: the pools reserve VA for `max_ctx` and map physical at
        // each sequence's frontier, so this is exactly the cost of letting every admitted
        // sequence run to the context it reserved. `free` is what the driver reports after the
        // load, so weights, workspaces and the prefix cache are already subtracted.
        // Flat KV (no pool, no shared prefix: e.g. a DCP packet) is fully backed at load and
        // already absent from `free`, so charging it again would halve the seats for nothing.
        let flat_kv = vmm.is_none() && shared_prefix.is_none();
        let (kv_image, kv_image_key) = if flat_kv && tp.is_none() {
            let derived = (|| -> std::result::Result<_, String> {
                let mut m = match crate::memory::vmm::LiveKvLayout::manifest(&blob, &raw)
                    .map_err(|e| e.to_string())?
                {
                    Some(m) => m,
                    None => blob.with_packet_view(plow_asset::live_kv::emit)?,
                };
                blob.with_packet_view(|p| plow_asset::kv_image::canonical_order(p, &mut m))?;
                let key = blob
                    .with_packet_view(|p| plow_asset::kv_image::derive(p, &m, String::new()))?
                    .digest();
                Ok((m, key))
            })();
            match derived {
                Ok((m, key)) => (Some(m), Some(key)),
                Err(error) => {
                    tracing::debug!(%error, "amd: KV image unavailable");
                    (None, None)
                }
            }
        } else {
            (None, None)
        };
        let kv_image_has_drafter = blob
            .reserved_metadata(&raw, plow_asset::spec_draft::SECTION)?
            .is_some();
        let kv_admission = free.filter(|_| !flat_kv).and_then(|free| {
            let kv_bytes: u64 = blob
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("kv."))
                .map(|t| t.bytes)
                .sum();
            let rows = (max_ctx as u64).checked_mul(batch as u64)?;
            let per_token = kv_bytes.checked_div(rows).filter(|&b| b > 0)?;
            let budget =
                (free as f64 * crate::config::RuntimeConfig::get().kv_admit_headroom()) as u64;
            tracing::info!(
                rank,
                per_token,
                free_gib = free as f64 / (1u64 << 30) as f64,
                budget_gib = budget as f64 / (1u64 << 30) as f64,
                max_rows = budget / per_token,
                "KV admission budget"
            );
            let linear = crate::sched::admission::KvBudget::linear(per_token, budget);
            let exact = shared_prefix
                .as_ref()
                .and_then(|prefix| linear.with_block_groups(&prefix.admission_block_groups()));
            if let Some(exact) = exact {
                tracing::info!(
                    rank,
                    groups = exact.block_group_count,
                    "KV admission uses physical block geometry"
                );
                Some(exact)
            } else {
                Some(linear)
            }
        });
        if replicated > 0 {
            match free {
                Some(f) if f < replicated + (8 << 30) => {
                    return Err(RuntimeError::Device(format!(
                        "PLOW_GLM_ROWBAND_ATTN: rank {rank} has {} MiB free after load, needs the \
                         {} MiB of replicated projections plus 8 GiB",
                        f >> 20,
                        replicated >> 20
                    )))
                }
                Some(_) => {}
                None => tracing::warn!(
                    "PLOW_GLM_ROWBAND_ATTN: free device memory is unknown; load not checked"
                ),
            }
        }
        // P3 (coalesce the two decode scalar H2Ds into one) is only legal when
        // `in.kvlen` sits immediately after `in.pos` IN THE DEVICE LAYOUT, so
        // log the two bases: the answer is a property of this blob's slab, not
        // of the code.
        tracing::debug!(
            pos = t_pos.map(|t| format!("{:#x}+{}", devp[t].base, devp[t].len)),
            kvlen = t_kvlen.map(|t| format!("{:#x}+{}", devp[t].base, devp[t].len)),
            "decode scalar tensors"
        );

        let mixed_step = if crate::config::RuntimeConfig::get().fusion && tp.is_none() && batch > 1
        {
            match mixed_step::MixedAmdStep::load(
                &be,
                &blob,
                &devp,
                hsaco_dir,
                batch,
                mixed_step::StepRoute::Mixed,
            ) {
                Ok(mixed) => {
                    tracing::info!("runtime prefill/decode fusion enabled");
                    Some(mixed)
                }
                Err(error) => {
                    tracing::warn!(%error, "runtime fusion unavailable; using ordinary execution");
                    None
                }
            }
        } else {
            None
        };
        // UNIFIED TOKEN BATCH. Loaded on the same terms as fusion and never beside it: the two
        // are alternatives for the (gfx942, dense-GQA) pair. A refusal here is by capability
        // name and leaves the ordinary route in place; it never falls back to a token-batch
        // packet on an object without the arms, because AMD's dispatch `default:` writes
        // nothing and does not trap.
        let cfg = crate::config::RuntimeConfig::get();
        let mut token_batch_refusal = if cfg.fusion {
            Some("explicit fusion takes precedence".to_owned())
        } else if tp.is_some() {
            Some("token batching does not support tensor parallelism".to_owned())
        } else if batch <= 1 {
            Some("token batching requires multiple slots".to_owned())
        } else if arch != "gfx942" {
            Some(format!("token batching is not qualified for {arch}"))
        } else {
            None
        };
        let token_batch_step = if token_batch_refusal.is_none() {
            match mixed_step::MixedAmdStep::load(
                &be,
                &blob,
                &devp,
                hsaco_dir,
                batch,
                mixed_step::StepRoute::TokenBatch,
            ) {
                Ok(step) => Some(step),
                Err(error) => {
                    token_batch_refusal = Some(error.to_string());
                    None
                }
            }
        } else {
            None
        };
        // Loading an executor does not establish that the scheduler ever dispatched it.
        {
            let cap = token_batch::probe_token_batch(
                hsaco_dir,
                &arch,
                |p| std::fs::read(p),
                elf_symbol_u32,
            );
            token_batch::log_route(
                &cap,
                token_batch_step.is_some(),
                token_batch_refusal.as_deref(),
            );
        }
        let mut engine = AmdEngine {
            selected_routes: SelectedRouteManifest::new(
                plow_asset::decode_objects::image_sha256(&raw),
                tp.map_or(0, |tp| tp.rank),
            ),
            mixed_step,
            token_batch_step,
            be,
            arch,
            n_cu: blob.n_cu,
            progs,
            decode,
            decode_ladder,
            prefill_ladder,
            dense_exact_ladder,
            dense_exact_select,
            rowsplit_sibling,
            rowband_sibling,
            a2a_sibling,
            rowband_on,
            buckets: Default::default(),
            devp,
            _weight_slab: weight_slab,
            d_tens,
            tensor_names: names,
            _expert_bufs: expert_bufs,
            d_trace,
            trace_bytes,
            trace_write_bytes: Cell::new(0),
            k_prefill,
            k_decode,
            k_decode_mla,
            k_kda_decode_fused,
            k_kda_decode_wide,
            k_hc_mix,
            k_router,
            router_signal_seg: None,
            k_hc_aiter,
            k_xr_native,
            k_router_native,
            k_router_fused,
            k_inproj,
            d_inproj,
            k_moe_w8a8_dec,
            k_grouped_moe_glu,
            k_grouped_moe_down,
            k_kda_chunk_intra_cached,
            k_kda_chunk_intra_wave_items,
            k_kda_chunk_carry_regstate,
            k_kda_key_factor_wu,
            k_kda_key_factor_carry,
            _kda_key_factor_scratch: d_kda_key_factor_scratch,
            _moe_dec_pair_ctr: d_moe_dec_pair_ctr,
            k_kda_chunk_wu_lean,
            k_gemm_group,
            k_mla_pf_dense,
            k_mla_pf_gather,
            dsa_pf_dense_chunk: false,
            k_kda_chunk_wu_lean_keys,
            k_kda_chunk_carry_keyfeed,
            k_kda_spans,
            k_kda_rider,
            k_copy_pairs,
            copy_pieces: None,
            copy_flip: false,
            _kda_keyfeed_scratch: d_kda_keyfeed_scratch,
            k_kda_carry_split,
            k_kda_carry_multi,
            _kda_carry_split_scratch: d_kda_carry_split_scratch,
            kda_carry_split_scratch,
            kda_carry_split_max,
            k_moe_stage1_mxfp4,
            k_moe_stage1_a4_quant,
            k_moe_stage1_a4_reuse,
            _moe_stage1_a4_scratch: d_moe_stage1_a4_scratch,
            k_moe_stage2_mxfp4,
            k_moe_combine,
            k_moe_fp8_pf,
            k_attn_res_f32mix,
            k_moe_ep_align,
            k_moe_ep_stage2,
            k_moe_ep_combine,
            k_xreduce_wave_rs,
            k_mla_materialize_pack,
            k_mla_materialized_prefill,
            sparse_mla,
            sparse_mla_decode,
            mla_bf16,
            index_fp8,
            index_fp8_prefill,
            moe_aiter,
            index_tp,
            gemm_lt,
            gemm_blk,
            gemma4_glu,
            mla_fold,
            k_xaudit,
            k_state_clear,
            k_token_capture,
            d_token_ring,
            decode_tiers,
            k_flash,
            k_prefill_alt,
            k_flash_alt,
            k_mla_small,
            k_mla_split,
            k_mla_v2_sv_raw,
            k_packed_mla_norm,
            k_packed_mla_flash,
            k_packed_mla_norm_tb,
            k_packed_mla_flash_tb,
            k_packed_kda,
            k_xr_attnres,
            packed_prefill_dense: dense_prefill_object && (k_flash.is_none() || dense_flash_object),
            packed_prefill_prefill_abi,
            sched_prefill,
            sched_decode,
            _modules: modules,
            h_inst,
            h_scalar,
            h_zero,
            h_xctr,
            h_pf_inst,
            d_prefill_spans,
            d_prefill_parked,
            h_prefill_meta,
            d_kv_spans,
            h_kv_spans,
            packed_spans: Vec::new(),
            d_token_batch,
            h_token_batch,
            prefill_span_capacity,
            prefill_row_capacity,
            packed_prefill: None,
            d_state_clear,
            n_state_clear,
            pf_src,
            kvrow,
            kvrow_i2,
            kvrow_span,
            mla_nsplit,
            t_ids,
            t_pos,
            t_kvlen,
            t_pf_term,
            t_active,
            t_logits,
            max_ctx,
            kv_admission,
            weights_bound: ckpt.is_some(),
            batch,
            tens_table: table,
            tensor_bindings,
            kv_slot_stride,
            kv_slot: 0,
            band_rows_bound: std::collections::HashMap::new(),
            carried_slot,
            prefix_snap: (0..batch).map(|_| None).collect(),
            prefix_regions,
            prefix_clone,
            prefix_used: vec![0; batch],
            prefix_rows: vec![0; batch],
            prefix_tick: 0,
            kda_conv_bank_pairs,
            kda_conv_alt_stale: vec![false; batch],
            vmm,
            shared_prefix,
            kv_image,
            kv_image_key,
            kv_image_has_drafter,
            lm_detail: std::cell::RefCell::new(None),
            pf_stream: blob.progs.iter().map(|g| g.stream.clone()).collect(),
            tp,
            seg_enq_us: 0.0,
            seg_drain_us: 0.0,
            seg_launches: 0,
            lt_group: (None, Vec::new()),
            seg_window: crate::config::RuntimeConfig::get().amd.seg_window,
        };
        engine.selected_routes = engine.capture_selected_routes();
        engine.report_packed_prefill_route(hsaco_dir);
        engine.apply_seg_geom(&seg_geom_rules)?;
        Ok(engine)
    }

    /// Say once, at load, whether the packed-prefill route can actually fire.
    ///
    /// It has two silent doors and this closes both. `load_packed_family` returns `Ok(None)`
    /// for a family object that is simply absent from the hsaco directory, and
    /// `packable_prefill_span` then finds no capable rung and packs nothing — no error, no
    /// log, an unchanged number. That is exactly what `PLOW_PACKED_PREFILL_ROUTE=1` did on
    /// gfx942, where no build recipe emitted `interp_packed_mla_*` at all. The second door is
    /// the route being off on a blob that needs it: a dense packet packs on the ordinary
    /// span-aware objects, but an MLA one is refused by `check_packed_prefill_program`
    /// wherever the family objects are not loaded, so co-packing alone reads as a null.
    /// The packed route as resolved at load: the explicit knob, else the packet's own answer.
    pub(super) fn packed_prefill_route_armed(&self) -> bool {
        crate::config::RuntimeConfig::get()
            .amd
            .packed_prefill_route
            .unwrap_or_else(|| {
                self.progs
                    .iter()
                    .any(|p| p.role.is_packed_sibling() || p.role.is_token_batch_body())
            })
    }

    pub(super) fn report_packed_prefill_route(&self, hsaco_dir: &Path) {
        let cfg = crate::config::RuntimeConfig::get();
        let route = self.packed_prefill_route_armed();
        let route_auto = cfg.amd.packed_prefill_route.is_none();
        if !route {
            // No siblings, no explicit opt-in: an ordinary packet on the default mux.
            return;
        }
        let suffix = self.sched_prefill.suffix();
        let missing: Vec<String> = [
            ("interp_packed_mla_norm", self.k_packed_mla_norm.is_some()),
            ("interp_packed_mla_flash", self.k_packed_mla_flash.is_some()),
            ("interp_packed_kda", self.k_packed_kda.is_some()),
        ]
        .into_iter()
        .filter(|&(_, loaded)| !loaded)
        .map(|(stem, _)| format!("{stem}{suffix}.elf"))
        .collect();
        let mut capable: Vec<u32> = Vec::new();
        let mut refusal: Option<String> = None;
        for (prog, width) in self.prefill_rungs().collect::<Vec<_>>() {
            let sibling = packed_prefill_topology_index(prog, self.progs.len(), |candidate| {
                self.progs.get(candidate).map(|p| p.role)
            });
            match sibling {
                Some(candidate) => match self.check_packed_prefill_program(candidate) {
                    Ok(_) => capable.push(width),
                    Err(e) => {
                        refusal.get_or_insert_with(|| e.to_string());
                    }
                },
                None => {
                    refusal.get_or_insert_with(|| "no packed-prefill topology sibling".to_string());
                }
            }
        }
        if capable.is_empty() {
            tracing::warn!(
                route,
                route_auto,
                dense_consumers = self.packed_prefill_dense,
                packet_abi = self.packed_prefill_prefill_abi,
                hsaco = %hsaco_dir.display(),
                objects_missing = ?missing,
                reason = refusal
                    .as_deref()
                    .unwrap_or("this blob declares no prefill rung"),
                "packed prefill cannot fire on this blob — every prefill rung refuses"
            );
        } else {
            tracing::info!(
                route,
                route_auto,
                rungs = ?capable,
                dense_consumers = self.packed_prefill_dense,
                packet_abi = self.packed_prefill_prefill_abi,
                objects_missing = ?missing,
                "packed prefill armed"
            );
        }
    }
}
