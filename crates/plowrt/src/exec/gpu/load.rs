use super::*;

impl GpuEngine {
    /// Bring the model up on the device: blob + cubin + weights + decode
    /// tables. Slow (a 12B checkpoint is ~22 GiB of H2D) — called once at
    /// server startup, never on the request path.
    pub fn load(be: Arc<CudaBackend>, assets_dir: &Path, checkpoint_dir: &Path) -> Result<Self> {
        Self::load_rank(be, assets_dir, checkpoint_dir, None)
    }

    /// [`Self::load`] as one rank of a process rank group: a tensor-parallel packet binds this
    /// rank's weight shards and peer regions; any packet arms and audits each launch unit
    /// against the group.
    pub fn load_rank(
        be: Arc<CudaBackend>,
        assets_dir: &Path,
        checkpoint_dir: &Path,
        rank_bind: Option<rank::RankBind>,
    ) -> Result<Self> {
        Self::load_rank_inner(be, assets_dir, checkpoint_dir, rank_bind, None)
    }

    pub(crate) fn load_handoff_shared(
        be: Arc<CudaBackend>,
        assets_dir: &Path,
        checkpoint_dir: &Path,
        shared: handoff_causal::SharedCausalTensors,
    ) -> Result<Self> {
        Self::load_rank_inner(be, assets_dir, checkpoint_dir, None, Some(shared))
    }

    /// Hibernate the model to warm dormancy: unmap physical pages of weights, activations,
    /// and dynamic KV cache while keeping device virtual addresses, CUDA graphs,
    /// cuBLASLt algorithm profiles, and cubin modules resident in driver context.
    pub fn hibernate(&mut self) -> Result<u64> {
        if self.hibernated {
            return Ok(0);
        }
        self.be.stream_synchronize(&self.stream)?;
        let freed_bytes = self._weight_slab.hibernate()?;
        if let Some(vmm) = &mut self.vmm {
            vmm.evict_all();
        }
        self.pos.fill(0);
        self.vmm_attached.fill(0);
        self.resume_rows.fill(0);
        self.seq_tokens.iter_mut().for_each(|v| v.clear());
        self.vmm_active.fill(false);
        self.rewind_snapshots.iter_mut().for_each(|s| *s = None);
        self.kv_hw.fill(0);
        self.slot_generations
            .iter_mut()
            .for_each(|g| *g = g.wrapping_add(1));
        self.hibernated = true;
        Ok(freed_bytes)
    }

    /// Whether the engine is currently hibernated in warm dormancy.
    pub fn is_hibernated(&self) -> bool {
        self.hibernated
    }

    /// Awaken the model from warm dormancy: remap physical backing for weights and activations
    /// into the exact same reserved virtual address space, stream weights and init data from
    /// `checkpoint_dir`, and zero activation buffers. CUDA graphs, cuBLASLt algorithm profiles,
    /// and cubin modules remain fully valid without re-capture or re-profiling.
    pub fn awaken(&mut self, checkpoint_dir: &Path) -> Result<()> {
        if !self.hibernated {
            return Ok(());
        }
        self._weight_slab.awaken(WEIGHT_SLAB_CHUNK)?;
        let ckpt = Arc::new(Checkpoint::open(checkpoint_dir)?);
        let mut pipe = UploadPipe::new(&self.be, false)?;

        let depth = crate::asset::checkpoint::prefetch_depth();
        let pref_threads = crate::asset::checkpoint::prefetch_threads();
        let prefetch = crate::asset::checkpoint::Prefetcher::start(
            Arc::clone(&ckpt),
            pref_threads,
            depth,
            None,
        );
        let mut pf = 0usize;
        prefetch_tensor_spans(
            &mut pf,
            depth,
            &self.blob.tensors,
            &ckpt,
            prefetch.as_ref(),
            self.packed_prefill.as_ref(),
        );

        let gen_by_tensor: std::collections::HashMap<u32, &packet::rope::GenTensor> =
            self.blob.gen.iter().map(|g| (g.tensor, g)).collect();

        let tp_shards = match (self.blob.tp, self.rank_bind.as_ref()) {
            (Some(_), Some(r)) => {
                let decl = self.tp_declared_shards.clone().unwrap_or_default();
                Some((r.tp_rank, r.tp, decl))
            }
            _ => None,
        };

        let mut slab_wait_ms = 0f64;
        for (i, td) in self.blob.tensors.iter().enumerate() {
            let mem = &self.devp[i];
            if !self._weight_slab.contains(mem.base) {
                continue;
            }
            let kind = upload_single_tensor(
                td,
                i,
                mem.base,
                &ckpt,
                self.derived_weights.as_ref(),
                tp_shards.as_ref().map(|(r, n, decl)| (*r, *n, decl)),
                self.packed_prefill.as_ref(),
                &self.blob.init,
                gen_by_tensor.get(&(i as u32)).copied(),
                &mut pipe,
                |end| slab_commit_wait(&self._weight_slab, end, &mut slab_wait_ms),
                || {
                    prefetch_tensor_spans(
                        &mut pf,
                        1,
                        &self.blob.tensors,
                        &ckpt,
                        prefetch.as_ref(),
                        self.packed_prefill.as_ref(),
                    )
                },
            )?;
            if kind.is_none() {
                slab_commit_wait(&self._weight_slab, mem.base + td.bytes, &mut slab_wait_ms)?;
                self.be.memset_d8(mem.base, 0, td.bytes as usize)?;
            }
        }
        pipe.finish()?;
        if let WeightSlab::Vmm(slab) = &*self._weight_slab {
            slab.wait_mapped(slab.len())?;
        }
        self.be
            .memset_d8(self._ctr_block.base, 0, self.ctr_bytes + self.cursor_bytes)?;
        self.be.stream_synchronize(&self.stream)?;
        self.checkpoint_dir = checkpoint_dir.to_path_buf();
        self.hibernated = false;
        Ok(())
    }

    pub(super) fn load_rank_inner(
        be: Arc<CudaBackend>,
        assets_dir: &Path,
        checkpoint_dir: &Path,
        mut rank_bind: Option<rank::RankBind>,
        handoff_shared: Option<handoff_causal::SharedCausalTensors>,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        crate::knob_spec::check_assets(&assets_dir.join("model.pkt"))?;
        let serve = crate::asset::serve::resolve(assets_dir, checkpoint_dir)?;
        let load_prof = load_profile();
        let mut load_tim = load_prof.then(|| LoadTiming::new(t0));
        if load_prof {
            tracing::info!(
                start_ms = LoadTiming::epoch_ms(std::time::SystemTime::now()),
                "load stage enter GpuEngine::load"
            );
        }
        tracing::info!(
            assets = %assets_dir.display(),
            checkpoint = %checkpoint_dir.display(),
            device = %be.device_name(),
            "loading model onto GPU..."
        );

        // Every object's pairing check reads this one parse.
        let _build = crate::asset::packet_image::BuildInfo::in_dir(assets_dir)
            .ok()
            .flatten();
        // ---- blob ----
        let (pkt, image, mut blob) = {
            let run = || -> Result<_> {
                let pkt = DevBlob::find_in_dir(assets_dir)?.ok_or_else(|| {
                    RuntimeError::Device(format!("no PLOWDEV blob in {}", assets_dir.display()))
                })?;
                let image = crate::asset::packet_image::PacketImage::open(&pkt)?;
                image.blob.check_l2_dispatch(false)?;
                let blob = image.blob.clone();
                validate_moe_outer_scales(&blob)?;
                validate_grouped_nvfp4(&blob)?;
                validate_gated_flash_merge(&blob)?;
                validate_head_preparation(&blob)?;
                validate_relative_attention(&blob)?;
                validate_normalized_residual_mix(&blob)?;
                validate_residual_copies(&blob)?;
                validate_residual_message_controllers(&blob)?;
                if blob.progs.iter().flat_map(|p| &p.insts).any(|d| {
                    d.op == DevOp::IndexFp8Decode as u16 || d.op == DevOp::IndexFp8Prefill as u16
                }) {
                    return Err(RuntimeError::Device(
                        "native FP8 indexer requires the gfx950 AMD route".into(),
                    ));
                }
                if blob.progs.iter().flat_map(|p| &p.insts).any(|d| {
                    d.op == DevOp::MoeAiterFp8Pf as u16
                        || d.op == DevOp::IndexTpPf as u16
                        || d.op == DevOp::GemmLtPf as u16
                        || d.op == DevOp::GemmBlkPf as u16
                        || (d.op == DevOp::MlaMergeFold as u16 && d.i[5] != 0)
                }) {
                    return Err(RuntimeError::Device(
                        "native AITER MoE, TP indexer, hipBLASLt and block-scale FP8 projections are supported only on gfx942".into(),
                    ));
                }
                if blob.progs.iter().flat_map(|p| &p.insts).any(|d| {
                    (d.op == DevOp::IndexSelect as u16 && d.i[4] != 0)
                        || (matches!(
                            DevOp::from_u16(d.op),
                            Some(DevOp::FlashMlaDecodeFp8 | DevOp::FlashMlaPrefillFp8)
                        ) && d.fj[1] != 0)
                }) {
                    return Err(RuntimeError::Device(
                        "local DSA selection and sparse FP8 MLA are currently supported only by the AMD interpreter"
                            .into(),
                    ));
                }
                Ok((pkt, image, blob))
            };
            if let Some(tm) = load_tim.as_mut() {
                let (r, ms) = tm.phase("blob_find_read_parse", run);
                tm.blob_ms = ms;
                r?
            } else {
                run()?
            }
        };
        let raw = &image.raw;
        tracing::info!(
            blob = %pkt.display(),
            tensors = blob.tensors.len(),
            n_cu = blob.n_cu,
            programs = blob.progs.len(),
            "parsed PLOWDEV blob"
        );
        crate::asset::serve::check_packet_contract(&pkt, &blob, &raw)?;
        let tp_n = blob.tp.map_or(1, |t| t.n_gpu);
        let bind_tp = rank_bind.as_ref().map_or(1, |r| r.tp);
        if tp_n != bind_tp {
            return Err(RuntimeError::Rejected(format!(
                "packet is tensor-parallel degree {tp_n}, this engine's rank group is {bind_tp} \
                 wide (a TP packet is served by a rank group: PLOW_GROUP_DEVICES)"
            )));
        }
        let tp_kernarg = rank::TpKernarg::of(rank_bind.as_ref());
        let xr_partial_f32 = rank::validate_partial_f32(&blob)?;
        if let (Some(tp), Some(r)) = (blob.tp, rank_bind.as_ref()) {
            let layout = r.group().layout().expect("checked at bind");
            // Three partial slots, `slot_bytes` apart (devgen's slot_b). The stride is recovered
            // from the collectives' slot offsets; slot A's declared size must agree with it.
            let slot_a = blob.tensors.iter().find(|t| t.name == "act.og_tp");
            if slot_a.is_some_and(|t| t.bytes != tp.slot_bytes) {
                return Err(RuntimeError::Rejected(format!(
                    "TP partial slot stride {} B disagrees with act.og_tp's {} B",
                    tp.slot_bytes,
                    slot_a.map_or(0, |t| t.bytes)
                )));
            }
            if tp.slot_bytes == 0 || tp.slot_bytes > layout.partial_off(1)? {
                return Err(RuntimeError::Rejected(format!(
                    "TP partial slot {} B exceeds the group's {} B",
                    tp.slot_bytes,
                    layout.partial_off(1)?
                )));
            }
            let status = r.status_id() + 1;
            for d in blob.progs.iter_mut().flat_map(|p| p.insts.iter_mut()) {
                match DevOp::from_u16(d.op) {
                    Some(DevOp::XReduce | DevOp::XReduceTwoShot) => d.fj[2] = status,
                    Some(op) if packet::opclass::op_classes(op).contains(&"collective") => {
                        return Err(RuntimeError::Rejected(format!(
                            "collective {op:?} has no NVIDIA implementation"
                        )));
                    }
                    _ => {}
                }
            }
        }
        let tp_shards = match (blob.tp, rank_bind.as_ref()) {
            (Some(_), Some(r)) => Some((
                r.tp_rank,
                r.tp,
                crate::asset::shard::DeclaredShards::from_blob(&blob, &raw)?,
                blob.tp.map_or(0, |t| t.slot_bytes),
            )),
            _ => None,
        };
        let derived_weights = crate::asset::checkpoint::derived_weights(&blob, &raw)?;
        let missing = crate::asset::checkpoint::missing_weights(&blob, &raw, checkpoint_dir)?;
        if !missing.is_empty() {
            return Err(crate::asset::checkpoint::missing_weights_error(
                checkpoint_dir,
                &missing,
            ));
        }
        let mut live_kv_manifest = crate::memory::vmm::LiveKvLayout::manifest(&blob, &raw)?;
        let mut packed_prefill_metadata = blob
            .reserved_metadata(&raw, plow_asset::packed_prefill::SECTION)?
            .map(|bytes| {
                serde_json::from_slice::<plow_asset::packed_prefill::Manifest>(bytes)
                    .map_err(|e| RuntimeError::Rejected(format!("packed prefill metadata: {e}")))
            })
            .transpose()?;
        let kv_shared_tail_metadata = blob
            .reserved_metadata(&raw, plow_asset::kv_shared_tail::SECTION)?
            .map(|bytes| {
                serde_json::from_slice::<plow_asset::kv_shared_tail::Manifest>(bytes)
                    .map_err(|e| RuntimeError::Rejected(format!("kv-shared tail metadata: {e}")))
            })
            .transpose()?;
        let object_requirements_metadata = blob
            .reserved_metadata(&raw, plow_asset::object_requirements::SECTION)?
            .map(|bytes| {
                serde_json::from_slice::<plow_asset::object_requirements::Manifest>(bytes).map_err(
                    |e| RuntimeError::Rejected(format!("object requirements metadata: {e}")),
                )
            })
            .transpose()?;
        if object_requirements_metadata.is_none() {
            if let Some(family) = plow_asset::object_requirements::undeclared_reason(
                blob.progs.iter().flat_map(|p| p.insts.iter().map(|i| i.op)),
            ) {
                return Err(RuntimeError::Rejected(format!(
                    "packet runs {family} without an object_requirements section; re-emit it with the current compiler"
                )));
            }
        }
        let recurrent_state_metadata = blob
            .reserved_metadata(&raw, plow_asset::recurrent_state::SECTION)?
            .map(|bytes| {
                serde_json::from_slice::<plow_asset::recurrent_state::Manifest>(bytes)
                    .map_err(|e| RuntimeError::Rejected(format!("recurrent state metadata: {e}")))
            })
            .transpose()?;
        // A block drafter's KV layers are written by every target program but read by no target
        // attention, so the live-KV manifest does not describe them: serve such a packet on the
        // VMM prefix layout (serve.json lists them as full layers) at its emitted context.
        let spec_context = blob
            .reserved_metadata(&raw, plow_asset::spec_context::SECTION)?
            .map(|bytes| {
                let m = serde_json::from_slice::<plow_asset::spec_context::Manifest>(bytes)
                    .map_err(|e| RuntimeError::Rejected(format!("spec context: {e}")))?;
                m.validate(m.kv_layers.first().copied().unwrap_or(0))
                    .map_err(RuntimeError::Rejected)?;
                for l in &m.kv_layers {
                    for s in ["k", "v"] {
                        let name = format!("kv.{l}.{s}");
                        if !blob.tensors.iter().any(|t| t.name == name) {
                            return Err(RuntimeError::Rejected(format!(
                                "spec context: drafter KV layer {name} is not declared"
                            )));
                        }
                    }
                }
                Ok(m)
            })
            .transpose()?;
        let config = RuntimeConfig::get();
        if spec_context.is_some() && config.live_ctx_for(assets_dir).is_some() {
            return Err(RuntimeError::Rejected(
                "PLOW_LIVE_CTX cannot rebound a packet carrying drafter KV layers (spec.context.json)"
                    .into(),
            ));
        }
        let mut packet_max_ctx = blob
            .tensors
            .iter()
            .find(|t| t.name == "in.pos")
            .map(|t| (t.bytes / 4) as usize)
            .unwrap_or(0);
        if let Some(requested) = config.live_ctx_for(assets_dir) {
            let keyed_overlays = crate::tts::SpeechContract::load(assets_dir)?
                .is_some_and(|c| c.depth && c.slot_prefix_reuse);
            let has_unkeyed_overlay =
                !keyed_overlays && blob.tensors.iter().any(|t| t.name == "in.encoder_overlay");
            let vmm_kv = config.nv_vmm_live()
                || (config.nv_vmm_prefix() == Some(true) && !has_unkeyed_overlay);
            let gran = crate::memory::vmm::VmmOps::granularity(be.as_ref());
            let want = gran.ok().filter(|_| vmm_kv).map_or(requested, |gran| {
                crate::exec::ctx_bound::vmm_live_bound(
                    &blob,
                    live_kv_manifest.as_ref(),
                    requested,
                    gran,
                    u64::from(config.vmm_block_mib()) << 20,
                )
            });
            if want != requested {
                tracing::info!(
                    requested,
                    bound = want,
                    "PLOW_LIVE_CTX rounded up so live KV maps whole VMM granules"
                );
            }
            if want as usize > packet_max_ctx {
                if !config.nv_vmm_live() && config.nv_vmm_prefix() != Some(true) {
                    return Err(RuntimeError::Rejected(
                        "widening context via PLOW_LIVE_CTX requires PLOW_VMM_LIVE=1 or PLOW_VMM_PREFIX=1".into(),
                    ));
                }
                crate::exec::ctx_bound::widen(&mut blob, want, live_kv_manifest.as_ref())?;
                if let Some(m) = live_kv_manifest.as_mut() {
                    m.max_ctx = want;
                    for c in &mut m.caches {
                        if c.window == 0 {
                            c.stride = want;
                        }
                    }
                    m.programs = blob.with_packet_view(|p| {
                        p.programs
                            .iter()
                            .map(plow_asset::live_kv::program_digest)
                            .collect()
                    });
                }
                if let Some(pack) = packed_prefill_metadata.as_mut() {
                    blob.with_packet_view(|p| {
                        for (pi, g) in p.programs.iter().enumerate().take(p.prefill_count) {
                            if pi < pack.programs.len() {
                                pack.programs[pi] = plow_asset::live_kv::program_digest(g);
                            }
                        }
                    });
                }
                if let Some(m) = &live_kv_manifest {
                    let layout = crate::memory::vmm::LiveKvLayout::from_manifest(&blob, m)?;
                    let full_bytes = layout.geometry.full_tensor_bytes();
                    for pair in &layout.full_tensors {
                        for &t in pair {
                            if blob.tensors[t].bytes != full_bytes {
                                return Err(RuntimeError::Rejected(format!(
                                    "rewritten KV cache {} bytes {} disagree with manifest geometry {full_bytes}",
                                    blob.tensors[t].name, blob.tensors[t].bytes
                                )));
                            }
                        }
                    }
                }
                packet_max_ctx = want as usize;
            } else if (want as usize) < packet_max_ctx {
                crate::exec::ctx_bound::narrow(&mut blob, want)?;
                live_kv_manifest = blob.with_packet_view(plow_asset::live_kv::emit).ok();
                if let Some(pack) = packed_prefill_metadata.as_mut() {
                    blob.with_packet_view(|p| {
                        for (pi, g) in p.programs.iter().enumerate().take(p.prefill_count) {
                            if pi < pack.programs.len() {
                                pack.programs[pi] = plow_asset::live_kv::program_digest(g);
                            }
                        }
                    });
                }
                packet_max_ctx = want as usize;
            }
        }
        if let Some(rt_ctx) = config.rt_max_ctx {
            if rt_ctx > packet_max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "PLOW_RT_MAX_CTX {rt_ctx} exceeds packet compiled max_ctx {packet_max_ctx}; use PLOW_LIVE_CTX to widen"
                )));
            }
        }
        let mixed_packet = if blob
            .sections
            .iter()
            .any(|section| section.name == plow_asset::mixed_step::SECTION)
        {
            crate::exec::mixed_packet::load_from_devblob(
                &blob,
                &raw,
                plow_asset::mixed_step::PayloadKind::Cubin,
                |object, name| Ok(cubin::global_u32(object.bytes, name)),
            )?
        } else {
            None
        };
        if packed_prefill_metadata
            .as_ref()
            .is_none_or(|m| m.stage_rows.is_none())
            && blob.with_packet_view(plow_asset::packed_prefill::has_repeated_writers)
        {
            return Err(RuntimeError::Rejected(
                "repeated KV cache writers need a packed-prefill manifest that declares stage_rows"
                    .into(),
            ));
        }
        if let Some(pack) = &packed_prefill_metadata {
            let live = live_kv_manifest.as_ref().ok_or_else(|| {
                RuntimeError::Rejected("packed prefill requires compiled LIVE contract".into())
            })?;
            blob.with_packet_view(|p| pack.validate(p, live))
                .map_err(RuntimeError::Rejected)?;
        }
        let keyed_overlays = crate::tts::SpeechContract::load(assets_dir)?
            .is_some_and(|c| c.depth && c.slot_prefix_reuse);
        let prefix_layout = crate::memory::vmm::VmmOps::granularity(be.as_ref())
            .ok()
            .and_then(|granularity| {
                Self::select_vmm_prefix_layout(
                    &blob,
                    serve.manifest.kv.as_ref(),
                    config,
                    be.compute_capability(),
                    granularity,
                    live_kv_manifest
                        .as_ref()
                        .map_or(Some(false), |m| m.full_rows_interleaved()),
                    keyed_overlays,
                )
            });
        let prefix_requested = config.nv_prefix_requested(prefix_layout.is_some());
        let unified_packed =
            !config.fusion && prefix_layout.is_some() && packed_prefill_metadata.is_some();
        let packed_prefix = prefix_requested && unified_packed;
        if packed_prefix && (prefix_layout.is_none() || packed_prefill_metadata.is_none()) {
            return Err(RuntimeError::Rejected(
                "packed prefix reuse requires compiled packed-prefill metadata and a valid VMM layout"
                    .into(),
            ));
        }
        tracing::info!(
            requested = ?config.nv_vmm_prefix(),
            selected = prefix_layout.is_some(),
            mode = match (config.nv_vmm_prefix(), prefix_layout.is_some()) {
                (Some(true), _) => "explicit",
                (None, true) => "auto",
                _ => "off",
            },
            packed_prefix,
            "VMM prefix cache selection"
        );
        let packed_prefill = if prefix_requested && !packed_prefix {
            if packed_prefill_metadata.is_some() {
                // A packed launch writes several slots' KV rows at once, so every
                // row must be VMM-mapped before launch; only the unified token-batch
                // route (PLOW_FUSION=0) plans that admission from the packed metadata.
                tracing::info!(
                    fusion = config.fusion,
                    "packed prefill disabled: prefix reuse needs pre-launch KV admission, \
                     which only unified token batching provides"
                );
            }
            None
        } else {
            packed_prefill_metadata.clone()
        };
        let decode_objects = decode_object::parse(&blob, &raw)?;
        if let Some(requirements) = object_requirements_metadata.as_ref() {
            let ids: Vec<u32> = decode_objects
                .as_ref()
                .map(|d| d.objects.keys().copied().collect())
                .unwrap_or_default();
            requirements.validate(&ids).map_err(|e| {
                RuntimeError::Rejected(format!("object requirements metadata: {e}"))
            })?;
        }
        let prepared_contexts = decode_context::prepare(&blob, &raw, assets_dir)?;
        if blob
            .with_packet_view(plow_asset::splitk::validate)
            .map_err(RuntimeError::Rejected)?
            .is_some()
            && (decode_objects.is_none() || live_kv_manifest.is_none())
        {
            return Err(RuntimeError::Rejected(
                "splitK packets require compiled decode object and LIVE KV manifests".into(),
            ));
        }
        let segment_roles = segment_role_metadata(&blob, &raw)?;
        let nv_config = &RuntimeConfig::get().nv;
        let decode_roles = segment_roles
            .as_ref()
            .and_then(|r| r.program(blob.progs.len() - 1))
            .map(|p| p.roles.clone())
            .unwrap_or_default();
        let native_enabled = decode_roles.contains(&plow_asset::segment_roles::NATIVE_DECODE_TC);
        let cublaslt_enabled = decode_roles
            .iter()
            .copied()
            .any(plow_asset::segment_roles::is_projection);
        let prefill_cublaslt_enabled = segment_roles.as_ref().is_some_and(|roles| {
            roles.programs.iter().any(|program| {
                blob.progs
                    .get(program.index)
                    .is_some_and(|g| g.role.is_prefill_side())
                    && program.roles.contains(&plow_asset::segment_roles::CUBLASLT)
            })
        });
        let decode_packet_roles = decode_roles
            .iter()
            .any(|&role| {
                matches!(
                    role,
                    plow_asset::segment_roles::GEMV_CTA512
                        | plow_asset::segment_roles::FP8_M1
                        | plow_asset::segment_roles::MXFP4_MOE
                )
            })
            .then(|| decode_roles.clone())
            .unwrap_or_default();
        let moe_lt_decode_roles = segment_roles.as_ref().is_some_and(|roles| {
            roles.programs.iter().any(|program| {
                blob.progs
                    .get(program.index)
                    .is_some_and(|g| g.role.is_decode_rung())
                    && program
                        .roles
                        .contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT)
            })
        });
        if moe_lt_decode_roles && !decode_packet_roles.is_empty() {
            return Err(RuntimeError::Rejected(
                "MoE decode cuBLASLt segments cannot mix with other decode roles".into(),
            ));
        }
        // Decode programs declaring the generated decode role on isolated attention pairs
        // (`gen_decode.rs`): routed per rung from PLOW_GEN_DECODE_STEP rows.
        let gen_decode_declared = segment_roles.as_ref().is_some_and(|roles| {
            roles.programs.iter().any(|program| {
                blob.progs
                    .get(program.index)
                    .is_some_and(|g| g.role.is_decode_rung())
                    && program
                        .roles
                        .iter()
                        .any(|&role| gen_decode::is_generated_decode(role, &roles.objects))
            })
        });
        // Projection segments and the generated attention share one route table (merged below);
        // the MoE and packet-role decode paths do not.
        if gen_decode_declared && (moe_lt_decode_roles || !decode_packet_roles.is_empty()) {
            return Err(RuntimeError::Rejected(
                "generated decode segments cannot mix with other decode routes".into(),
            ));
        }
        // Rungs of at least this many rows route; the rest run their program as one launch.
        let moe_lt_decode_min = nv_config
            .moe_dec_lt_min_rows(moe_lt_decode_packet_min(&blob, segment_roles.as_ref()))
            .filter(|_| moe_lt_decode_roles);
        let kv_maps = kv_tensor_maps(&blob.tensors, &blob.gen, blob.decode_prog()?.t as usize)?;
        let recurrent = recurrent_state_from(
            recurrent_state_metadata.as_ref(),
            &blob.tensors,
            blob.decode_prog()?.t as usize,
        )?;
        let configured_multistep = crate::serve::policy::decode_k_capacity();
        // A ladder routing only its wide rungs keeps multistep: those rungs launch their captured
        // graphs from the quantum loop, as the MoE-routed rungs do.
        let cublaslt_every_rung = cublaslt_enabled
            && (blob.progs.len() - blob.decode_progs().len()..blob.progs.len()).all(|index| {
                segment_roles
                    .as_ref()
                    .is_some_and(|roles| roles.program(index).is_some())
            });
        let multistep_disabled_by_decode = decode_objects.is_some()
            || prepared_contexts.is_some()
            || !decode_packet_roles.is_empty()
            || cublaslt_every_rung
            || gen_decode_declared
            || recurrent.is_some();
        let effective_multistep = if multistep_disabled_by_decode {
            if configured_multistep > 1 {
                tracing::info!(
                    configured = configured_multistep,
                    "multistep disabled by incompatible decode mode"
                );
            }
            0
        } else {
            configured_multistep
        };
        if decode_packet_roles.contains(&plow_asset::segment_roles::FP8_M1) {
            plow_asset::fp8_m1_role::options(effective_multistep, cublaslt_enabled, false)
                .map_err(RuntimeError::Rejected)?;
        }
        if decode_objects.is_some() || prepared_contexts.is_some() {
            decode_object::check_options(
                segment_roles.as_ref().is_some_and(|roles| {
                    roles.programs.iter().any(|program| {
                        blob.progs
                            .get(program.index)
                            .is_some_and(|g| g.role.is_decode_rung())
                    })
                }),
                cublaslt_enabled,
                effective_multistep as usize,
                nv_config.cubin.is_some() || nv_config.kernel.is_some() || nv_config.smem.is_some(),
            )?;
        }
        let single_bound_decode = decode_objects.is_some() && blob.decode_progs().len() == 1;
        let mut select_decode_rungs = if cublaslt_enabled {
            if decode_objects.is_some() || prepared_contexts.is_some() {
                return Err(RuntimeError::Rejected(
                    "cuBLASLt decode cannot use decode objects or context variants".into(),
                ));
            }
            validate_cublaslt_ladder(&blob, segment_roles.as_ref().expect("library roles"))?
        } else if moe_lt_decode_roles {
            validate_moe_lt_ladder(&blob, segment_roles.as_ref().expect("MoE decode roles"))?
        } else if gen_decode_declared {
            validate_gen_decode_ladder(&blob, segment_roles.as_ref().expect("generated roles"))?
        } else {
            single_bound_decode || validate_decode_ladder(&blob)?
        };
        if let Some(state) = &recurrent {
            tracing::info!(
                buffers = state.tensors.len(),
                initstate = state.initstate.is_some(),
                prefill_updates_state = state.prefill_updates_state,
                "packet recurrent state declared"
            );
            if !state.tensors.is_empty()
                && !state.prefill_updates_state
                && !blob.prefill_progs().is_empty()
            {
                return Err(RuntimeError::Rejected(
                    "recurrent state currently requires decode-only prompt consumption: the packet's prefill programs do not advance it".into(),
                ));
            }
        }
        check_gdn_state_operands(&blob.prefill_progs(), recurrent.as_ref())?;
        validate_residual_conv(&blob, recurrent.as_ref())?;
        let cc = be.compute_capability();
        let unsupported_hd128_fp8_kv = cc != (8, 9)
            && blob.progs.iter().flat_map(|p| &p.insts).any(|inst| {
                (inst.op == DevOp::HeadNormRopeFp8 as u16 && inst.i[2] == 128)
                    || (matches!(
                        DevOp::from_u16(inst.op),
                        Some(DevOp::FlashPrefillFp8 | DevOp::FlashDecodeFp8)
                    ) && inst.i[6] == 128)
            });
        if unsupported_hd128_fp8_kv {
            return Err(RuntimeError::Device(
                "head dimension 128 with FP8 KV is not supported by the NVIDIA interpreter; \
                 use bf16 KV (weight-FP8 checkpoints remain supported)"
                    .into(),
            ));
        }
        if let Some(target) = blob.abi(&image.raw)?.and_then(|a| a.target) {
            match target.check_cuda(cc, be.device_name()) {
                Err(e) => return Err(RuntimeError::Rejected(format!("{}: {e}", pkt.display()))),
                Ok(Some(note)) => tracing::info!("{note}"),
                Ok(None) => {}
            }
        }
        let profile = interpreter_profile(cc).ok_or_else(|| {
            RuntimeError::Device(format!(
                "{} compute capability {}.{} has no persistent interpreter",
                be.device_name(),
                cc.0,
                cc.1
            ))
        })?;

        // ---- module ----
        // Selected BY CONTENT: each candidate's own ELF says which SM it targets
        // and which entry points it has, so a bundle whose decode/prefill files
        // are misnamed still serves, and a wrong-arch image is refused here with
        // a message instead of by the driver with an opaque code.
        let want_sm = cc.0 * 10 + cc.1;
        let (module, f, kname, smem, grid, dec_source, _image_len) = {
            let run = || -> Result<_> {
                let selected = if let Some(metadata) = &decode_objects {
                    let spec = &metadata.objects
                        [&metadata.programs.last().expect("validated coverage").object];
                    Some(decode_object::image(spec, assets_dir, &profile, want_sm)?)
                } else {
                    resolve_interp_image(assets_dir, &blob, &raw, &profile, want_sm, Role::Decode)?
                };
                let dec = selected.ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "no sm_{want_sm} decode interpreter object for {} in {} — expected a cubin \
                     carrying `{}` (embedded in the blob, or a file; {} is only the conventional \
                     name, the symbol table decides). Candidates found:\n{}",
                        be.device_name(),
                        assets_dir.display(),
                        profile.decode_symbol,
                        profile.decode_file,
                        describe_candidates(assets_dir),
                    ))
                })?;
                let image = dec.image;
                let image_len = image.len();
                let dec_source = dec.source.clone();
                let module = DecodeModule::load(&be, &image)?;
                check_kv_ring_mod_abi(
                    &be,
                    &module,
                    packet_needs_non_pow2_kv_ring(&blob),
                    &dec_source.to_string(),
                )?;
                // The regular programs run on this object, whatever was selected (a speech
                // object can be: its entry is a decode entry too).
                let layout = blob.speech_flag_layout(&raw)?;
                packet_exec::check_speech_flag_layout(
                    &be,
                    &module,
                    Path::new(&dec_source.to_string()),
                    layout.declared,
                    layout.regular,
                )?;
                check_norm_weight_offset(&be, &module, &blob)?;
                if be
                    .module_global_u32(&module, "plow_kv_layout")?
                    .unwrap_or(0)
                    != packet_kv_layout(&blob)
                {
                    return Err(RuntimeError::Rejected(
                        "decode interpreter KV layout differs from the packet's cache writers"
                            .into(),
                    ));
                }
                let kname = crate::config::RuntimeConfig::get()
                    .nv
                    .kernel
                    .clone()
                    .unwrap_or(dec.entry);
                let f = be.get_function(&module, &kname)?;
                Self::check_packet_pairing(&be, &module, assets_dir)?;
                let smem: u32 = match crate::config::RuntimeConfig::get().nv.smem {
                    Some(v) => v,
                    None => be
                        .module_global_u32(&module, "plow_arena_bytes")?
                        .unwrap_or(12352),
                };
                // Static + dynamic above 48 KiB needs the opt-in even when the dynamic part
                // alone is under it (wide GV_MM_MAX objects carry ~40 KiB of static smem).
                be.set_max_dynamic_smem(f, smem)?;
                let occ = be.occupancy_blocks_per_sm(f, BLOCK, smem as usize)?;
                let grid = decode_object::initial_grid(
                    decode_objects.as_ref(),
                    blob.n_cu,
                    be.sm_count(),
                    occ,
                )?;
                Ok((module, f, kname, smem, grid, dec_source, image_len, occ))
            };
            if let Some(tm) = load_tim.as_mut() {
                let (r, ms) = tm.phase("interp_module", run);
                tm.module_ms = ms;
                let (module, f, kname, smem, grid, dec_source, image_len, occ) = r?;
                tracing::info!(
                    profile = profile.tag,
                    source = %dec_source,
                    kernel = %kname,
                    grid,
                    smem,
                    occ_per_sm = occ,
                    cubin_bytes = image_len,
                    "interpreter module loaded"
                );
                (module, f, kname, smem, grid, dec_source, image_len)
            } else {
                let (module, f, kname, smem, grid, dec_source, image_len, occ) = run()?;
                tracing::info!(
                    profile = profile.tag,
                    source = %dec_source,
                    kernel = %kname,
                    grid,
                    smem,
                    occ_per_sm = occ,
                    cubin_bytes = image_len,
                    "interpreter module loaded"
                );
                (module, f, kname, smem, grid, dec_source, image_len)
            }
        };
        if let Some(limit) = RuntimeConfig::debug_max_inst() {
            if be.module_global_set_u32(&module, "plow_debug_max_inst", limit)? {
                tracing::warn!("SET plow_debug_max_inst = {}", limit);
            }
        }
        check_dsa_decode_batch_arm(
            dsa_decode_batch_required(blob.decode_phase()),
            be.module_global_u32(&module, "plow_dsa_decode_batch_arm")?,
        )?;
        let bound_objects = decode_objects
            .as_ref()
            .map(|metadata| {
                decode_object::bind(
                    metadata,
                    &blob,
                    assets_dir,
                    &be,
                    &module,
                    f,
                    &profile,
                    want_sm,
                    object_requirements_metadata.as_ref(),
                )
            })
            .transpose()?;
        let gemv_mm_cap = be.module_global_u32(&module, "plow_gemv_mm_cap")?;
        if let Some(requirements) = object_requirements_metadata.as_ref() {
            check_object_requirements(&be, &module, &requirements.decode, "decode interpreter")?;
            tracing::info!(
                prefill = requirements.prefill.len(),
                decode = requirements.decode.len(),
                objects = requirements.objects.len(),
                "packet object requirements hold on the decode interpreter"
            );
        }
        if gemv_mm_cap == Some(0) {
            return Err(RuntimeError::Device(
                "decode interpreter advertises GV_MM_MAX=0 — its GEMV row walk cannot make progress"
                    .into(),
            ));
        }
        if select_decode_rungs
            && blob.decode_progs()[0].t == 1
            && be.module_global_u32(&module, "plow_dyn_kvrow")? != Some(1)
        {
            select_decode_rungs = false;
        }
        if prepared_contexts.is_some()
            && be.module_global_u32(&module, "plow_dyn_kvrow")? != Some(1)
        {
            return Err(RuntimeError::Rejected(
                "context base requires dynamic KV ABI1".into(),
            ));
        }
        if (decode_objects.is_some() || prepared_contexts.is_some()) && !select_decode_rungs {
            return Err(RuntimeError::Rejected(
                "decode objects require qualified narrow dispatch".into(),
            ));
        }
        let decode_rungs = blob.decode_rungs();
        if decode_rungs.len() > 1 && !select_decode_rungs {
            tracing::warn!(
                ?decode_rungs,
                "decode ladder retains widest execution: narrower addressing is not qualified"
            );
        }
        if let Some(cap) = gemv_mm_cap {
            let widest = decode_rungs.last().copied().unwrap_or(1);
            tracing::info!(
                ?decode_rungs,
                gemv_mm_cap = cap,
                gemv_weight_passes = widest.div_ceil(cap),
                "NVIDIA decode capacity metadata"
            );
        } else if decode_rungs.len() > 1 {
            tracing::warn!(
                ?decode_rungs,
                "decode ladder uses a legacy NVIDIA object without GV_MM_MAX metadata"
            );
        }

        let prefill_image =
            resolve_interp_image(assets_dir, &blob, &raw, &profile, want_sm, Role::Prefill)?;
        if xr_partial_f32 {
            if want_sm != 120 {
                return Err(RuntimeError::Rejected(
                    "FP32 peer partials require sm_120a".into(),
                ));
            }
            if let Some(reason) = xr_capability_unavailable(
                &be,
                &module,
                prefill_image.as_ref(),
                assets_dir,
                &blob,
                &raw,
                want_sm,
                segment_roles.as_ref(),
                rank::PARTIAL_F32_MARKER,
            )? {
                return Err(RuntimeError::Rejected(format!(
                    "FP32 peer partials: {reason}"
                )));
            }
        }
        if let Some(bind) = rank_bind.as_mut().filter(|b| b.tp > 1 && !b.is_p2p()) {
            match xr_capability_unavailable(
                &be,
                &module,
                prefill_image.as_ref(),
                assets_dir,
                &blob,
                &raw,
                want_sm,
                segment_roles.as_ref(),
                rank::STAGED_MARKER,
            ) {
                Ok(None) => bind.enable_staging()?,
                reason => tracing::info!(
                    reason = ?reason,
                    "staged host collectives unavailable; using unstaged host bindings"
                ),
            }
        }
        let tp_partial_region = rank_bind.as_ref().map(rank::RankBind::partial_region);

        // ---- VMM allocation and prefix sharing ----
        let mut vmm = {
            let run = || {
                let config = RuntimeConfig::get();
                // Bidirectional encoder packets (`act.enc_out`, e.g. T5Gemma2 text encoder)
                // have no autoregressive decode KV cache; never force live-KV VMM onto them
                // when PLOW_VMM_LIVE=1 is set for the main serving backbone.
                let is_encoder = blob.tensors.iter().any(|t| t.name == "act.enc_out");
                let mut live = !is_encoder
                    && config.nv_live_kv_enabled(
                        packed_prefill.is_some(),
                        live_kv_manifest.as_ref().is_some_and(|manifest| {
                            manifest.caches.iter().any(|cache| cache.window == 0)
                        }),
                        prefix_requested,
                    );
                if live && !config.nv_vmm_live() {
                    let mappable = crate::memory::vmm::VmmOps::granularity(be.as_ref())
                        .is_ok_and(|gran| live_kv_mappable(&blob, live_kv_manifest.as_ref(), gran));
                    if mappable {
                        tracing::info!("live KV allocation enabled by packet metadata");
                    } else {
                        tracing::info!("live KV allocation off: cache head below one VMM granule");
                        live = false;
                    }
                }
                let configured_rings = config.nv_vmm_live_rings_for(assets_dir);
                let explicit_model_pinned = config.nv_vmm_live_rings_explicitly_pinned(assets_dir);
                let auto_scope_unsupported =
                    !live && prefix_layout.is_none() && !explicit_model_pinned;
                let rings = if auto_scope_unsupported {
                    if configured_rings == Some(true) {
                        tracing::info!("live rings scoped off: model lacks VMM prefix layout and live KV geometry");
                    }
                    false
                } else {
                    let (max_ctx, batch) = ring_geometry(
                        live_kv_manifest.as_ref(),
                        prefix_layout.as_ref().map(|layout| &layout.geo),
                    );
                    live_rings_for_capacity(
                        configured_rings,
                        live || prefix_layout.is_some(),
                        max_ctx,
                        batch,
                    )
                };
                if rings && configured_rings.is_none() {
                    let (max_ctx, batch) = ring_geometry(
                        live_kv_manifest.as_ref(),
                        prefix_layout.as_ref().map(|layout| &layout.geo),
                    );
                    tracing::info!(
                        max_ctx,
                        batch,
                        "live ring allocation enabled for capacity-tier KV"
                    );
                }
                let prefix_rings = !live && prefix_layout.is_some() && rings;
                if rings && !live && !prefix_rings {
                    return Err(RuntimeError::Rejected(
                        "live rings require PLOW_VMM_LIVE=1 or the VMM prefix layout".into(),
                    ));
                }
                if live && spec_context.is_some() {
                    return Err(RuntimeError::Rejected(
                        "live KV allocation does not describe drafter KV layers \
                         (spec.context.json): serve with the VMM prefix cache"
                            .into(),
                    ));
                }
                if live {
                    if prefix_requested {
                        return Err(RuntimeError::Rejected(
                            "live KV allocation requires prefix caching off".into(),
                        ));
                    }
                    Self::vmm_live_bringup(&be, &blob, rings, live_kv_manifest.as_ref()).map(Some)
                } else {
                    Self::vmm_bringup(
                        &be,
                        &blob,
                        prefix_layout,
                        prefix_rings,
                        recurrent.as_ref().map_or(&[][..], |r| r.tensors.as_slice()),
                        rank_bind.as_ref().is_some_and(|r| r.tp > 1),
                    )
                }
            };
            if let Some(tm) = load_tim.as_mut() {
                let (v, ms) = tm.phase("vmm_bringup", run);
                tm.vmm_ms = ms;
                v
            } else {
                run()
            }
        }?;

        // ---- weight slab ----
        // Where a tensor's storage comes from, decided once so the sizing pass
        // and the upload loop cannot disagree about it.
        let vmm_va_of = |id: usize| -> Option<u64> {
            let v = vmm.as_ref()?;
            if let Some(&(_, layer, tensor)) = v.tensor_tracks.iter().find(|&&(i, _, _)| i == id) {
                v.kv.as_ref()?.tensor_va(layer, tensor)
            } else {
                v.rings.as_ref().and_then(|rings| rings.tensor_va(id))
            }
        };
        let config = RuntimeConfig::get();
        if let Some(shared) = &handoff_shared {
            if rank_bind.is_some() {
                return Err(RuntimeError::Rejected(
                    "shared causal tensors do not support rank bindings".into(),
                ));
            }
            shared.validate(&be, &blob, |id, name| {
                vmm_va_of(id).is_none()
                    && !name.starts_with("kv.")
                    && !vmm.as_ref().is_some_and(|v| v.cache_tensors.contains(&id))
                    && !is_checkpoint_tensor(id, name, packed_prefill_metadata.as_ref())
                    && !blob.gen.iter().any(|g| g.tensor == id as u32)
            })?;
        }
        let slab_bytes: u64 = blob
            .tensors
            .iter()
            .enumerate()
            .filter(|(id, td)| {
                vmm_va_of(*id).is_none()
                    && !handoff_shared
                        .as_ref()
                        .is_some_and(|s| s.contains(&td.name))
            })
            .map(|(_, td)| carve_bytes(td.bytes))
            .sum();
        // Brought up BEFORE the checkpoint opens: the VMM reserve returns in
        // µs and its mapper then commits pages concurrently with the open,
        // the prefetch spawn, and the upload itself.
        let mk_slab = || -> WeightSlab {
            if slab_bytes == 0 || !crate::asset::checkpoint::weight_slab_enabled() {
                return WeightSlab::PerTensor;
            }
            if crate::asset::checkpoint::weight_vmm_enabled() {
                match crate::memory::vmm::VmmSlab::new(
                    Arc::clone(&be) as Arc<dyn crate::memory::vmm::VmmOps>,
                    slab_bytes,
                    WEIGHT_SLAB_CHUNK,
                ) {
                    Ok(s) => return WeightSlab::Vmm(s),
                    Err(e) => tracing::warn!(
                        bytes = slab_bytes,
                        error = %e,
                        "vmm weight slab refused — falling back to flat cuMemAlloc"
                    ),
                }
            }
            match be.alloc(0, slab_bytes) {
                Ok(m) => WeightSlab::Flat(m),
                Err(e) => {
                    tracing::warn!(
                        bytes = slab_bytes,
                        error = %e,
                        "single weight allocation refused — falling back to per-tensor alloc"
                    );
                    WeightSlab::PerTensor
                }
            }
        };
        let weight_slab = if let Some(tm) = load_tim.as_mut() {
            let (s, ms) = tm.phase("weight_slab", mk_slab);
            tm.slab_ms = ms;
            if matches!(s, WeightSlab::Flat(_)) {
                tm.note_alloc(slab_bytes, ms, false);
            }
            s
        } else {
            mk_slab()
        };

        // ---- weights ----
        let t_weights = std::time::Instant::now();
        let mut ckpt_sub = load_prof.then(crate::asset::checkpoint::CheckpointOpenTiming::default);
        let ckpt = {
            if let Some(tm) = load_tim.as_mut() {
                let (c, ms) = tm.phase("Checkpoint::open", || {
                    Checkpoint::open_with_timing(checkpoint_dir, ckpt_sub.as_mut())
                        .map(std::sync::Arc::new)
                });
                tm.ckpt_open_ms = ms;
                if let Some(sub) = ckpt_sub.as_ref() {
                    tm.ckpt_scan_ms = sub.scan_ms;
                    tm.ckpt_mmap_ms = sub.mmap_ms;
                    tm.ckpt_meta_ms = sub.meta_ms;
                    tm.ckpt_index_ms = sub.index_ms;
                }
                c?
            } else {
                Checkpoint::open(checkpoint_dir).map(std::sync::Arc::new)?
            }
        };
        if decode_packet_roles.contains(&plow_asset::segment_roles::FP8_M1) {
            validate_fp8_role_checkpoint(
                segment_roles.as_ref().expect("role metadata"),
                &blob,
                &ckpt,
            )?;
        }
        tracing::info!(
            checkpoint = %checkpoint_dir.display(),
            "checkpoint opened, starting weight upload to GPU..."
        );

        let mut pipe = {
            let run = || UploadPipe::new(&be, load_prof);
            if let Some(tm) = load_tim.as_mut() {
                let (p, ms) = tm.phase("UploadPipe::new", run);
                tm.pipe_setup_ms = ms;
                let p = p?;
                if let Some(pt) = p.timing.as_ref() {
                    tm.absorb_pipe_setup(pt);
                }
                p
            } else {
                run()?
            }
        };

        let depth = crate::asset::checkpoint::prefetch_depth();
        let pref_threads = crate::asset::checkpoint::prefetch_threads();
        let prefetch_stats =
            load_prof.then(|| std::sync::Arc::new(crate::asset::checkpoint::PrefetchStats::new()));
        let t_pref_wall = std::time::Instant::now();
        let sys_pref = std::time::SystemTime::now();
        let prefetch = {
            if let Some(tm) = load_tim.as_mut() {
                let stats = prefetch_stats.clone();
                let (p, ms) = tm.phase("Prefetcher::start", || {
                    crate::asset::checkpoint::Prefetcher::start(
                        std::sync::Arc::clone(&ckpt),
                        pref_threads,
                        depth,
                        stats,
                    )
                });
                tm.prefetch_spawn_ms = ms;
                p
            } else {
                crate::asset::checkpoint::Prefetcher::start(
                    std::sync::Arc::clone(&ckpt),
                    pref_threads,
                    depth,
                    None,
                )
            }
        };
        let mut pf = 0usize;
        prefetch_tensor_spans(
            &mut pf,
            depth,
            &blob.tensors,
            &ckpt,
            prefetch.as_ref(),
            packed_prefill_metadata.as_ref(),
        );

        let gen_by_tensor: std::collections::HashMap<u32, &packet::rope::GenTensor> =
            blob.gen.iter().map(|g| (g.tensor, g)).collect();

        // upload_all wall covers the tensor loop (exclusive phase).
        let t_upload = std::time::Instant::now();
        let sys_upload = std::time::SystemTime::now();
        let upload_t0_ms = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let mut slab_off: u64 = 0;
        let mut slab_wait_ms = 0f64;

        let mut devp: Vec<DeviceMem> = Vec::with_capacity(blob.tensors.len());
        let (mut t_ids, mut t_pos, mut t_kvlen, mut t_logits) = (None, None, None, None);
        let mut t_ple_emb: Option<usize> = None;
        let (mut wb, mut kvb, mut nw) = (0u64, 0u64, 0usize);
        let mut upload_all = || -> Result<()> {
            for (i, td) in blob.tensors.iter().enumerate() {
                let vmm_va = vmm_va_of(i);
                let packet_cache = vmm.as_ref().is_some_and(|v| v.cache_tensors.contains(&i));
                let shared = handoff_shared.as_ref().filter(|s| s.contains(&td.name));
                let t_alloc = (load_prof
                    && shared.is_none()
                    && vmm_va.is_none()
                    && matches!(weight_slab, WeightSlab::PerTensor))
                .then(std::time::Instant::now);
                let tensor_bytes = td.bytes;
                let mem = if let Some(s) = shared {
                    s.memory(&td.name)?.ok_or_else(|| {
                        RuntimeError::Rejected("missing shared tensor binding".into())
                    })?
                } else {
                    match (vmm_va, &weight_slab) {
                        (Some(va), _) => DeviceMem::view(va, td.bytes),
                        (None, WeightSlab::Vmm(slab)) => {
                            let m = DeviceMem::view(slab.base() + slab_off, tensor_bytes);
                            slab_off += carve_bytes(tensor_bytes);
                            m
                        }
                        (None, WeightSlab::Flat(slab)) => {
                            let m = slab.subview(slab_off, tensor_bytes)?;
                            slab_off += carve_bytes(tensor_bytes);
                            m
                        }
                        (None, WeightSlab::PerTensor) => be.alloc(0, tensor_bytes)?,
                    }
                };
                // Producers use the mirror only after every interpreter candidate passed the guard.
                let mem = match (&tp_shards, td.name.as_str()) {
                    (Some(_), "act.og_tp") => DeviceMem::view(tp_partial_region.unwrap(), td.bytes),
                    (Some((.., slot_b)), "act.dg_tp") => {
                        DeviceMem::view(tp_partial_region.unwrap() + slot_b, td.bytes)
                    }
                    (Some((.., slot_b)), "act.ug_tp") => {
                        DeviceMem::view(tp_partial_region.unwrap() + 2 * slot_b, td.bytes)
                    }
                    (Some(_), n) if n.ends_with("_tp") => {
                        return Err(RuntimeError::Rejected(format!(
                            "TP tensor `{n}` has no NVIDIA binding"
                        )));
                    }
                    _ => mem,
                };
                if let (Some(t), Some(tm)) = (t_alloc, load_tim.as_mut()) {
                    tm.note_alloc(td.bytes, t.elapsed().as_secs_f64() * 1e3, true);
                }
                match td.name.as_str() {
                    "in.ids" => t_ids = Some(i),
                    "in.pos" => t_pos = Some(i),
                    "in.kvlen" => t_kvlen = Some(i),
                    "in.ple_emb" => t_ple_emb = Some(i),
                    "act.logits" => t_logits = Some(i),
                    _ => {}
                }
                if td.name.starts_with("kv.") || packet_cache {
                    kvb += td.bytes;
                }
                if packet::names::is_host_filled_table(&td.name) {
                    return Err(RuntimeError::Device(format!(
                        "packet declares the host-filled expert pointer table `{}`, which \
                         this engine cannot fill (no `bind_packed_experts` on the CUDA \
                         path; only Gemma's fused `moe.ewt.`/`moe.est.` tables are wired). \
                         Leaving it zeroed would route every token to expert 0.",
                        td.name
                    )));
                }
                if shared.is_some_and(|s| !s.initialize(&td.name)) {
                    devp.push(mem);
                    continue;
                }
                let commit = |end, wait: &mut f64| -> Result<()> {
                    if shared.is_some() {
                        Ok(())
                    } else {
                        slab_commit_wait(&weight_slab, end, wait)
                    }
                };
                if !packet_cache {
                    let uploaded = upload_single_tensor(
                        td,
                        i,
                        mem.base,
                        &ckpt,
                        derived_weights.as_ref(),
                        tp_shards.as_ref().map(|(r, n, decl, _)| (*r, *n, decl)),
                        packed_prefill_metadata.as_ref(),
                        &blob.init,
                        gen_by_tensor.get(&(i as u32)).copied(),
                        &mut pipe,
                        |end| commit(end, &mut slab_wait_ms),
                        || {
                            prefetch_tensor_spans(
                                &mut pf,
                                1,
                                &blob.tensors,
                                &ckpt,
                                prefetch.as_ref(),
                                packed_prefill_metadata.as_ref(),
                            )
                        },
                    )?;
                    match uploaded {
                        Some(UploadedTensorKind::CheckpointWeight) => {
                            wb += td.bytes;
                            nw += 1;
                        }
                        Some(UploadedTensorKind::Init | UploadedTensorKind::Generated) => {}
                        None => {
                            if vmm_va.is_none() && !td.name.starts_with("kv.") {
                                commit(mem.base + td.bytes, &mut slab_wait_ms)?;
                                let t_ms = load_prof.then(std::time::Instant::now);
                                be.memset_d8(mem.base, 0, td.bytes as usize)?;
                                if let (Some(t), Some(tm)) = (t_ms, load_tim.as_mut()) {
                                    tm.memset_ms += t.elapsed().as_secs_f64() * 1e3;
                                }
                            }
                        }
                    }
                }
                devp.push(mem);
            }
            Ok(())
        };
        let enqueued = upload_all();
        drop(upload_all);
        if enqueued.is_ok() && !matches!(weight_slab, WeightSlab::PerTensor) {
            debug_assert_eq!(
                slab_off, slab_bytes,
                "weight slab carve did not consume exactly the sized span"
            );
        }
        if let Some(tm) = load_tim.as_mut() {
            tm.slab_wait_ms = slab_wait_ms;
            let ms = t_upload.elapsed().as_secs_f64() * 1e3;
            tm.upload_all_ms = ms;
            tm.n_tensors_uploaded = nw;
            tm.spans
                .push(("upload_all".into(), upload_t0_ms, tm.ms_since_t0()));
            tm.log_stage("upload_all", sys_upload, std::time::SystemTime::now(), ms);
        }

        let sys_fin = std::time::SystemTime::now();
        let fin_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let t_fin = std::time::Instant::now();
        // finish() runs even when the enqueue loop failed: it synchronizes the
        // pipe stream, and the error return below tears down the pinned
        // buffers and (VMM slab) unmaps device ranges that any still-in-flight
        // H2D would otherwise touch.
        let finished = pipe.finish();
        let uploaded = enqueued.and(finished);
        if let Some(tm) = load_tim.as_mut() {
            let finish_ms = t_fin.elapsed().as_secs_f64() * 1e3;
            tm.pipe_finish_ms = finish_ms;
            if let Some(pt) = pipe.take_timing() {
                tm.absorb_pipe_upload(&pt);
            }
            tm.spans
                .push(("pipe.finish".into(), fin_t0, tm.ms_since_t0()));
            tm.log_stage(
                "pipe.finish",
                sys_fin,
                std::time::SystemTime::now(),
                finish_ms,
            );
        }
        drop(pipe);
        uploaded?;
        // The slab tail (KV is never written at load) must be committed before
        // the engine serves — VMM has no demand paging, and the first prefill
        // writes KV rows. In practice the mapper (≈13 GiB/s) finished long
        // before the upload (≈6 GiB/s) did, so this join is ≈0.
        if let WeightSlab::Vmm(slab) = &weight_slab {
            let t_join = std::time::Instant::now();
            slab.wait_mapped(slab_bytes)?;
            for mem in &mut devp {
                if let Some(region) =
                    crate::memory::vmm::VmmOps::allocation_provenance(&*be, mem.base, mem.len)
                {
                    mem.bind_view_provenance(region);
                }
            }
            if let Some(tm) = load_tim.as_mut() {
                tm.slab_join_ms = t_join.elapsed().as_secs_f64() * 1e3;
            }
        }

        let had_prefetch = prefetch.is_some();
        let join_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let t_join = std::time::Instant::now();
        drop(prefetch);
        if let Some(tm) = load_tim.as_mut() {
            let join_ms = t_join.elapsed().as_secs_f64() * 1e3;
            tm.prefetch_join_ms = join_ms;
            tm.spans
                .push(("prefetch_join".into(), join_t0, tm.ms_since_t0()));
            tm.log_stage(
                "prefetch_join",
                sys_pref,
                std::time::SystemTime::now(),
                join_ms,
            );
            if had_prefetch {
                use std::sync::atomic::Ordering;
                let wall_ms = t_pref_wall.elapsed().as_secs_f64() * 1e3;
                let (ns, bytes) = prefetch_stats
                    .as_ref()
                    .map(|s| {
                        (
                            s.ns.load(Ordering::Relaxed),
                            s.bytes.load(Ordering::Relaxed),
                        )
                    })
                    .unwrap_or((0, 0));
                tm.prefetch_wall_ms = wall_ms;
                tm.prefetch_worker_ms = ns as f64 / 1e6;
                tm.prefetch_bytes = bytes;
                tm.prefetch_workers = pref_threads;
                tm.log_stage_bytes(
                    "Prefetcher populate (Disk→RAM wall)",
                    sys_pref,
                    std::time::SystemTime::now(),
                    wall_ms,
                    bytes,
                );
                tracing::info!(
                    stage = "Prefetcher populate (parallel worker time)",
                    elapsed_ms = format!("{:.3}", tm.prefetch_worker_ms).as_str(),
                    workers = pref_threads,
                    cumulative_ms = format!("{:.3}", tm.cum_ms()).as_str(),
                    "load stage"
                );
            }
        }
        let weight_elapsed = t_weights.elapsed();
        let weight_gib = wb as f64 / (1u64 << 30) as f64;
        let throughput = if weight_elapsed.as_secs_f64() > 0.0 {
            weight_gib / weight_elapsed.as_secs_f64()
        } else {
            0.0
        };
        tracing::info!(
            tensors = nw,
            weight_gib = format!("{weight_gib:.2}").as_str(),
            kv_gib = format!("{:.2}", kvb as f64 / (1u64 << 30) as f64).as_str(),
            elapsed_s = format!("{:.1}", weight_elapsed.as_secs_f64()).as_str(),
            throughput_gib_s = format!("{throughput:.2}").as_str(),
            "checkpoint weights uploaded to GPU"
        );
        let (t_ids, t_pos, t_kvlen, t_logits) = match (t_ids, t_pos, t_kvlen, t_logits) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => {
                return Err(RuntimeError::Device(
                    "blob is missing in.ids/in.pos/in.kvlen/act.logits".into(),
                ))
            }
        };

        // ---- Gemma-4 26B-A4B fused-MoE expert pointer tables ----
        // Port of the chat harness's name-driven fill (gemma4_sm120_chat.cu §MoE):
        // for each `moe.ewt.{l}` slot, resolve the two FUSED expert tensors by name
        // suffix, derive E and the per-expert byte strides from tensor sizes alone,
        // and upload the [E][2] {gate_up, down} base table the SM indexes
        // (orch::moe::build_fused_expert_table). fp8 packets additionally fill
        // `moe.est.{l}` with the per-row scale bases. Guarded on the `moe.ewt.`
        // prefix, so dense (12B/31B/Qwen) blobs are untouched. Suffix scans keep
        // the LAST match, mirroring the harness (an fp8 twin shadows a bf16 name).
        let t_moe = std::time::Instant::now();
        let moe_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let sys_moe = std::time::SystemTime::now();
        for i in 0..blob.tensors.len() {
            let Some(layer) = blob.tensors[i].name.strip_prefix("moe.ewt.") else {
                continue;
            };
            let layer = layer.to_string();
            let find = |suf: &str| blob.tensors.iter().rposition(|t| t.name.ends_with(suf));
            let suf_gu = format!("layers.{layer}.experts.gate_up_proj");
            let suf_dn = format!("layers.{layer}.experts.down_proj");
            let suf_gu_mlp = format!("layers.{layer}.mlp.experts.gate_up_proj");
            let suf_dn_mlp = format!("layers.{layer}.mlp.experts.down_proj");
            let (Some(gu), Some(dn)) = (
                find(&suf_gu).or_else(|| find(&suf_gu_mlp)),
                find(&suf_dn).or_else(|| find(&suf_dn_mlp)),
            ) else {
                return Err(RuntimeError::Device(format!(
                    "MoE: layer {layer} missing fused expert tensor(s)"
                )));
            };
            let e = blob.tensors[i].bytes / 16; // ewt = E*2 u64
            let has_shared =
                e > 1 && blob.tensors[gu].bytes % e != 0 && blob.tensors[gu].bytes % (e - 1) == 0;
            let e_routed = if has_shared { e - 1 } else { e };
            let mut table = crate::orch::moe::build_fused_expert_table(
                devp[gu].base,
                devp[dn].base,
                e_routed as u32,
                blob.tensors[gu].bytes / e_routed,
                blob.tensors[dn].bytes / e_routed,
            );
            if has_shared {
                let sgu_name = format!("moe.sgu.{layer}");
                let suf_sg = format!("layers.{layer}.mlp.shared_expert.gate_proj.weight");
                let suf_su = format!("layers.{layer}.mlp.shared_expert.up_proj.weight");
                let suf_sd = format!("layers.{layer}.mlp.shared_expert.down_proj.weight");
                let (Some(sgu), Some(sg), Some(su), Some(sd)) = (
                    blob.tensors.iter().position(|t| t.name == sgu_name),
                    find(&suf_sg),
                    find(&suf_su),
                    find(&suf_sd),
                ) else {
                    return Err(RuntimeError::Device(format!(
                        "MoE: layer {layer} missing shared expert tensor(s) for fused slot"
                    )));
                };
                let half = blob.tensors[sg].bytes;
                be.memcpy_dtod(devp[sgu].base, devp[sg].base, half)?;
                be.memcpy_dtod(devp[sgu].base + half, devp[su].base, blob.tensors[su].bytes)?;
                table.push(devp[sgu].base);
                table.push(devp[sd].base);
            }
            be.upload(&devp[i], 0, bytemuck::cast_slice(&table))?;
            if blob.tensors[gu].name.starts_with("fp8/") {
                let est_name = format!("moe.est.{layer}");
                let suf_gs = format!("layers.{layer}.experts.gate_up_proj_scale");
                let suf_ds = format!("layers.{layer}.experts.down_proj_scale");
                let suf_gs_q4 = format!("layers.{layer}.mlp.experts.gate_up_proj_scale_inv");
                let suf_ds_q4 = format!("layers.{layer}.mlp.experts.down_proj_scale_inv");
                let est = blob.tensors.iter().position(|t| t.name == est_name);
                let (Some(est), Some(gs), Some(ds)) = (
                    est,
                    find(&suf_gs).or_else(|| find(&suf_gs_q4)),
                    find(&suf_ds).or_else(|| find(&suf_ds_q4)),
                ) else {
                    return Err(RuntimeError::Device(format!(
                        "MoE fp8: layer {layer} missing expert scale tensor/table"
                    )));
                };
                let mut stable = crate::orch::moe::build_fused_expert_table(
                    devp[gs].base,
                    devp[ds].base,
                    e_routed as u32,
                    blob.tensors[gs].bytes / e_routed,
                    blob.tensors[ds].bytes / e_routed,
                );
                if has_shared {
                    // NULL scale pointer marks the fused BF16 shared expert slot!
                    stable.push(0);
                    stable.push(0);
                }
                be.upload(&devp[est], 0, bytemuck::cast_slice(&stable))?;
            }
        }
        if let Some(tm) = load_tim.as_mut() {
            let ms = t_moe.elapsed().as_secs_f64() * 1e3;
            tm.moe_ms = ms;
            tm.spans
                .push(("moe_tables".into(), moe_t0, tm.ms_since_t0()));
            tm.log_stage("moe_tables", sys_moe, std::time::SystemTime::now(), ms);
        }

        // ---- Cross-request prefill buffers ----
        // A validated packet manifest owns packet-declared tables; a packet without one does not
        // pack prefill.
        let t_decode = std::time::Instant::now();
        let decode_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let sys_decode = std::time::SystemTime::now();
        let pf_max_t_blob = blob
            .prefill_progs()
            .iter()
            .map(|g| g.t as usize)
            .max()
            .unwrap_or(0);
        let dbatch_blob = blob.decode_prog().map(|g| g.t as usize).unwrap_or(1);
        let pf_bufs = match &packed_prefill {
            Some(p) => Some((
                devp[p.slot as usize].subview(0, devp[p.slot as usize].len)?,
                devp[p.request as usize].subview(0, devp[p.request as usize].len)?,
            )),
            None => None,
        };
        let pf_req_attn = match &pf_bufs {
            Some((_, r)) => Some(be.alloc(0, r.len)?),
            None => None,
        };

        // ---- GEN_TMAP_BF16 re-encode (sm_90a TMA prefill GEMM) ----
        // The upload loop staged these tensors' 128-byte ZERO placeholders (a tensormap
        // is a function of the TARGET's device address, unknowable before the carve).
        // devp is complete here, so encode the real descriptor over the target and
        // overwrite the placeholder in place — before d_tens is built, so the handle
        // the packet carries in i[6]/i[7] resolves to finished bytes. A TMA-bearing
        // packet on a driver that cannot encode fails HERE, loudly, not on first prefill.
        for g in blob.gen.iter().filter(|g| {
            g.kind == packet::rope::GEN_TMAP_BF16 || g.kind == packet::rope::GEN_TMAP_E4M3
        }) {
            let (map, tgt) = (g.tensor as usize, g.aux as usize);
            if tgt >= devp.len() || map >= devp.len() {
                return Err(RuntimeError::Device(format!(
                    "GEN_TMAP tensor {} targets out-of-range handle {}",
                    g.tensor, g.aux
                )));
            }
            // TMA reads the descriptor by device address; SLAB_ALIGN carving makes this
            // unbreakable today — assert so a future carve change fails loud.
            assert!(
                devp[map].base % 128 == 0,
                "tensormap tensor not 128 B aligned"
            );
            // TMA zero-fills only outside the map's extent: an extent past the target buffer
            // reads whatever lies after it.
            let element = if g.kind == packet::rope::GEN_TMAP_E4M3 {
                1
            } else {
                2
            };
            if u64::from(g.ctx) * u64::from(g.hd) * element > devp[tgt].len {
                return Err(RuntimeError::Rejected(format!(
                    "GEN_TMAP tensor {}: a {} x {} map exceeds its {}-byte target",
                    g.tensor, g.ctx, g.hd, devp[tgt].len
                )));
            }
            let bytes = if g.kind == packet::rope::GEN_TMAP_E4M3 {
                be.encode_tmap_e4m3(devp[tgt].base, g.ctx, g.hd, g.scale)?
            } else {
                be.encode_tmap_bf16(devp[tgt].base, g.ctx, g.hd, g.scale)?
            };
            be.upload(&devp[map], 0, &bytes)?;
            tracing::debug!(
                map = %blob.tensors[map].name, target = %blob.tensors[tgt].name,
                rows = g.ctx, k = g.hd, box_rows = g.scale, "encoded tensormap"
            );
        }

        let mut ptrs: Vec<u64> = devp.iter().map(|m| m.base).collect();
        for map in &kv_maps {
            map.encode_slot(&be, &ptrs, 0, &devp[map.tensor])?;
        }
        let pf_handles = pf_bufs.as_ref().map(|(s, r)| {
            let (h_slot, h_req) = if let Some(p) = &packed_prefill {
                (u32::from(p.slot), u32::from(p.request))
            } else {
                let h_slot = ptrs.len() as u32;
                ptrs.push(s.base);
                ptrs.push(r.base);
                (h_slot, h_slot + 1)
            };
            // These runtime-appended handles are patched into u16 wire slots
            // (`DevInst64::t`), which the compiler's pack-time assert cannot see.
            let h_req_attn = ptrs.len() as u32;
            assert!(
                h_req_attn < TENSOR_NONE16 as u32,
                "tensor table overflows u16 handles"
            );
            ptrs.push(pf_req_attn.as_ref().expect("allocated with pf_bufs").base);
            (h_slot, h_req, h_req_attn)
        });
        let d_tens = be.alloc(0, (ptrs.len() * 8) as u64)?;
        let base_bindings = || -> Result<Vec<TensorBinding>> {
            let mut slots = devp
                .iter()
                .map(TensorBinding::whole)
                .collect::<Result<Vec<_>>>()?;
            if packed_prefill.is_none() {
                if let Some((s, r)) = &pf_bufs {
                    slots.push(TensorBinding::whole(s)?);
                    slots.push(TensorBinding::whole(r)?);
                }
            }
            if let Some(r) = &pf_req_attn {
                slots.push(TensorBinding::whole(r)?);
            }
            Ok(slots)
        };
        let mut bindings = TensorBindings::new(base_bindings()?)?;
        bindings.check_pointers(&ptrs)?;
        bindings.upload(|bytes| be.upload(&d_tens, 0, bytes))?;
        let mut tensor_bindings = vec![bindings];

        // ---- decode program tables ----
        let g = blob.decode_prog()?;
        // Decode batch: the compiler emits the decode program with t == B
        // (PLOW_DECODE_BATCH). Cross-check against the [B]-sized in.kvlen.
        let batch = g.t as usize;
        if batch > 16
            && decode_roles.contains(&plow_asset::segment_roles::NATIVE_DECODE_TC)
            && be.module_global_u32(&module, "plow_decode_block_norm_abi")? != Some(1)
        {
            return Err(RuntimeError::Rejected(
                "native B32 decode requires rung-invariant block normalization".into(),
            ));
        }
        let kvlen_bytes = blob.tensors[t_kvlen].bytes;
        if (mixed_packet.is_none() && kvlen_bytes != (batch * 4) as u64)
            || kvlen_bytes < (batch * 4) as u64
        {
            return Err(RuntimeError::Device(format!(
                "in.kvlen is {} B but the decode program's batch is {batch} \
                 (want {} B) — blob/tensor mismatch",
                kvlen_bytes,
                batch * 4
            )));
        }
        if decode_packet_roles.contains(&plow_asset::segment_roles::FP8_M1) {
            plow_asset::fp8_m1_role::options(
                effective_multistep,
                false,
                be.module_global_u32(&module, "plow_packet_hash_lo")?
                    .is_some()
                    || be
                        .module_global_u32(&module, "plow_packet_hash_hi")?
                        .is_some(),
            )
            .map_err(RuntimeError::Rejected)?;
        }
        if !decode_packet_roles.is_empty()
            && (cublaslt_enabled
                || be.module_global_u32(&module, "plow_segment_gq_abi")? != Some(1)
                || be.module_global_u32(&module, "plow_dyn_kvrow")? != Some(1))
        {
            return Err(RuntimeError::Rejected(
                "native GEMV decode roles require a dynamic-row GQ interpreter".into(),
            ));
        }
        let widest_moe = decode_roles.contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT);
        let gen_segments = if gen_decode_declared
            && segment_roles
                .as_ref()
                .is_some_and(|roles| roles.program(blob.progs.len() - 1).is_some())
        {
            if be.module_global_u32(&module, "plow_cublaslt_decode_abi")? != Some(1) {
                return Err(RuntimeError::Rejected(
                    "generated decode segments require a paired GQ interpreter".into(),
                ));
            }
            gen_decode::decode_segments(
                g,
                &decode_roles,
                &segment_roles.as_ref().expect("declared").objects,
            )?
        } else {
            Vec::new()
        };
        let cublaslt_segments = if cublaslt_enabled {
            if be.module_global_u32(&module, "plow_cublaslt_decode_abi")? != Some(1) {
                return Err(RuntimeError::Rejected(
                    "cuBLASLt decode requires a paired GQ interpreter".into(),
                ));
            }
            cublaslt::decode_segments(g, &blob.tensors, &decode_roles)?
        } else {
            if decode_packet_roles.is_empty() && !widest_moe && gen_segments.is_empty() {
                g.check_coarse_single_segment()?;
            }
            Vec::new()
        };
        let moe_lt_segments = if widest_moe {
            moe_lt::decode_segments(g, &blob.tensors, &decode_roles)?
        } else {
            Vec::new()
        };
        let moe_lt_routed = widest_moe
            && moe_lt_decode_min.is_some_and(|min| packet::devbuild::program_rows(g.t) >= min);
        // Single segment normally; an L2-PLACED program (l2_domains != 0) carries one
        // window per domain and the placed interpreter picks its window by physical SM.
        let want_seg = if !decode_packet_roles.is_empty() {
            decode_packet_roles.len() + 1
        } else if !cublaslt_segments.is_empty() {
            cublaslt_segments.len() + 1
        } else if widest_moe {
            moe_lt_segments.len() + 1
        } else if !gen_segments.is_empty() {
            gen_segments.len() + 1
        } else if g.l2_domains != 0 {
            g.l2_domains as usize + 1
        } else {
            2
        };
        if g.gq_stream.is_empty() || g.gq_seg_ofs.len() != want_seg {
            return Err(RuntimeError::Device(format!(
                "decode program has no single-segment GQ appendix (n_seg bounds: {:?}) — \
                 recompile the packet with a GQ-capable plowc",
                g.gq_seg_ofs
            )));
        }
        g.check_gq_topological()?;

        let upload_pod = |bytes: &[u8]| -> Result<DeviceMem> {
            let mem = be.alloc(0, bytes.len().max(4) as u64)?;
            if !bytes.is_empty() {
                be.upload(&mem, 0, bytes)?;
            }
            Ok(mem)
        };
        // Dynamic B=1 KV row (plan stage 2): when the cubin advertises
        // `plow_dyn_kvrow`, arm the pos[t]-derived KV row on every B=1
        // KV-write site ONCE (i[6] = 1) — the decode instruction stream is
        // then immutable and `step_slots` never rewrites/re-uploads it.
        // Byte-identical rows: the dynamic formula reads in.pos[0], which the
        // step uploads with exactly the value the host used to patch i[3].
        // B>1 programs already carry i[6] = B from the compiler; old cubins
        // (no metadata symbol) keep the legacy per-token patch.
        let mut insts = g.insts.clone();
        let mut kvrow = blob.kvrow.clone();
        if batch == 1
            && !kvrow.is_empty()
            && be.module_global_u32(&module, "plow_dyn_kvrow")?.is_some()
        {
            for &ix in &kvrow {
                insts[ix as usize].i[6] = 1;
            }
            kvrow.clear();
            tracing::info!("decode: dynamic B=1 KV row — immutable instruction stream");
        }
        let objects_dir = crate::asset::serve::objects_dir(assets_dir);
        // Rung graphs run serially on the engine stream and share one Lt workspace.
        let cublaslt = if native_enabled {
            let object = &segment_roles.as_ref().expect("native roles").objects
                [&plow_asset::segment_roles::NATIVE_DECODE_TC];
            Some(cublaslt::ProjectionBackend::Native(
                native_decode::Native::load(
                    &be,
                    assets_dir,
                    object,
                    profile.tag,
                    &cublaslt_segments,
                )?,
            ))
        } else if cublaslt_enabled {
            Some(cublaslt::ProjectionBackend::Lt(
                crate::device::cuda::lt::Lt::load(&be, Some(assets_dir))?,
            ))
        } else {
            None
        };
        let fp8_block = match (
            &cublaslt,
            segment_roles.as_ref().and_then(|r| {
                r.objects
                    .get(&plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK)
            }),
        ) {
            (Some(cublaslt::ProjectionBackend::Lt(_)), Some(object)) => {
                fp8_block::Fp8Block::load(&be, assets_dir, object, profile.tag)?
            }
            (_, Some(_)) => {
                return Err(RuntimeError::Rejected(
                    "native FP8 block object requires cuBLASLt decode projections".into(),
                ))
            }
            _ => None,
        };
        let cublaslt_prefill = if prefill_cublaslt_enabled {
            let lt = match &cublaslt {
                Some(cublaslt::ProjectionBackend::Lt(lt)) => Arc::clone(lt),
                _ => crate::device::cuda::lt::Lt::load(&be, Some(assets_dir))?,
            };
            Some(cublaslt::ProjectionBackend::Lt(lt))
        } else {
            None
        };
        // The MoE decode route shares whichever Lt handle is already up.
        let moe_lt_decode_lt = if moe_lt_decode_min.is_some() {
            Some(match (&cublaslt, &cublaslt_prefill) {
                (Some(cublaslt::ProjectionBackend::Lt(lt)), _)
                | (_, Some(cublaslt::ProjectionBackend::Lt(lt))) => Arc::clone(lt),
                _ => crate::device::cuda::lt::Lt::load(&be, Some(assets_dir))?,
            })
        } else {
            None
        };
        // The compact terminal's lm_head borrows whichever Lt handle is up; it never loads one.
        let terminal_lt = match (&cublaslt, &cublaslt_prefill) {
            (Some(cublaslt::ProjectionBackend::Lt(lt)), _)
            | (_, Some(cublaslt::ProjectionBackend::Lt(lt))) => Some(Arc::clone(lt)),
            _ => None,
        };
        let moe_lt_dirs: Vec<&Path> = objects_dir
            .as_deref()
            .into_iter()
            .chain([assets_dir])
            .collect();
        let routed_decode = if moe_lt_decode_min.is_some()
            && nv_config.cubin.is_none()
            && nv_config.kernel.is_none()
        {
            moe_lt::RoutedDecode::load(
                &be,
                assets_dir,
                profile.decode_file.trim_end_matches(".cubin"),
                &module,
                grid,
            )?
        } else {
            None
        };
        // ONE MoE cuBLASLt glue + scratch for the decode and the prefill routes (`load_prefill`
        // takes this owner), sized for the wider of the two: a second scratch cost the 26B 133 MiB
        // of KV budget, one 15000-token slot at C16. Sound only because both launch on the
        // engine's single ordered `stream`, so a routed decode step and a routed prefill bucket
        // never overlap on the shared `xs`/`gu`/group tables.
        let mut moe_lt_decode: Option<Arc<moe_lt::MoeLt>> = None;
        let moe_lt_scratch = if moe_lt_decode_min.is_some() {
            prefill_moe_lt_capacity(&blob, segment_roles.as_ref())
        } else {
            0
        };
        let light_functions = if cublaslt_enabled {
            cublaslt::light_functions(
                &be,
                &module,
                profile.decode_file.trim_end_matches(".cubin"),
                smem,
            )?
        } else {
            None
        };
        let mut main_light = light_functions.as_ref().map_or_else(Vec::new, |f| {
            cublaslt::light_segments(g, &cublaslt_segments, f)
        });
        // A generated attention site is never a light attention route.
        main_light.retain(|(seg, _)| gen_segments.get(*seg).is_none_or(Option::is_none));
        let fp8_qkv = light_functions.as_ref().is_some_and(|f| f.abi >= 3);
        let main_fusions =
            cublaslt::qkv_fusions(g, &cublaslt_segments, &devp, &main_light, fp8_qkv);
        // Every routed rung's width, when the widest rung's Lt algorithms are pinned for all of
        // them (PLOW_LT_RUNG_ALGOS off).
        let lt_rows: Vec<u32> = if crate::config::RuntimeConfig::get().nv.lt_rung_algos {
            Vec::new()
        } else {
            let first = blob.progs.len() - blob.decode_progs().len();
            blob.decode_progs()
                .iter()
                .enumerate()
                .filter(|&(index, _)| {
                    segment_roles
                        .as_ref()
                        .and_then(|r| r.program(first + index))
                        .is_some_and(|p| {
                            p.roles
                                .iter()
                                .copied()
                                .any(plow_asset::segment_roles::is_projection)
                        })
                })
                .map(|(_, p)| packet::devbuild::program_rows(p.t))
                .collect()
        };
        // The widest routed rung's unaligned lm_head sizes the head scratch.
        let head_kernel = match (
            light_functions.as_ref().and_then(|f| f.head),
            cublaslt_segments
                .iter()
                .flatten()
                .filter(|s| s.n % 16 != 0)
                .map(|s| u64::from(s.m) * u64::from(s.n & !15) * 2)
                .max(),
        ) {
            (Some(function), Some(bytes)) => {
                let rows = u64::from(plow_asset::segment_roles::CUBLASLT_DECODE_MAX_ROWS);
                let amax = be.alloc(0, rows * 12)?;
                be.memset_d8(amax.base, 0, (rows * 12) as usize)?;
                Some(cublaslt::HeadKernel {
                    be: Arc::clone(&be),
                    function,
                    scratch: Arc::new(be.alloc(0, bytes)?),
                    amax: Some(Arc::new(amax)),
                })
            }
            _ => None,
        };
        let main_folds = match &cublaslt {
            Some(lt) => {
                cublaslt::argmax_folds(g, &cublaslt_segments, &devp, lt, head_kernel.as_ref())
            }
            None => Vec::new(),
        };
        let qkv_scratch = match main_fusions.iter().map(|f| f.n_total).max() {
            Some(n) => Some(Arc::new(be.alloc(
                0,
                u64::from(plow_asset::segment_roles::CUBLASLT_DECODE_MAX_ROWS) * u64::from(n) * 2,
            )?)),
            None => None,
        };
        if cublaslt_enabled && widest_moe && !moe_lt_routed {
            return Err(RuntimeError::Rejected(
                "cuBLASLt projections beside MoE decode segments need the MoE route".into(),
            ));
        }
        // The packet's generated flash-decode object, loaded ahead of the rungs that route to
        // it; `gen_decode_launch` carries the shared buffers when any rung may route.
        let gen_decode = segment_roles
            .as_ref()
            .and_then(|roles| {
                roles.objects.iter().find(|(&id, object)| {
                    plow_asset::segment_roles::is_generated(id)
                        && plow_asset::segment_roles::GeneratedAbi::parse(&object.abi)
                            .is_some_and(|abi| abi.decode())
                })
            })
            .map(|(id, object)| {
                gen_role::load_generated_decode(
                    &be,
                    assets_dir,
                    object,
                    profile.tag,
                    packet_kv_layout(&blob),
                    role_uses_non_pow2_kv_ring(&blob, segment_roles.as_ref(), *id),
                )
            })
            .transpose()?;
        let gen_decode_step = nv_config.gen_decode_step;
        let gen_decode_launch = match (&gen_decode, gen_decode_declared && gen_decode_step > 0) {
            (Some(object), true) => {
                let (mut rows, mut n_head, mut n_kv_head) = (0u32, 0u32, 0u32);
                for program in blob.decode_progs() {
                    for d in &program.insts {
                        if d.op == DevOp::FlashDecode as u16 && d.i[6] == object.head_dim {
                            rows = rows.max(d.i[0]);
                            n_head = n_head.max(d.i[1]);
                            n_kv_head = n_kv_head.max(d.i[2]);
                        }
                    }
                }
                (rows > 0 && n_head > 0 && n_kv_head > 0)
                    .then(|| gen_decode::GenDecodeLaunch::new(&be, object, rows, n_head, n_kv_head))
                    .transpose()?
                    .map(Arc::new)
            }
            _ => None,
        };
        // The decode object's GDN step kernel, for isolated decode QwenGdnStep segments.
        let gdn_step = be
            .get_function(&module, &format!("plow_{}_gdn_ride", profile.tag))
            .ok()
            .map(|function| {
                let per_sm = be
                    .occupancy_blocks_per_sm(function, BLOCK, GDN_RIDE_SMEM as usize)
                    .unwrap_or(1)
                    .max(1);
                gen_decode::GdnStepKernel {
                    function,
                    grid: per_sm * be.sm_count(),
                    block: BLOCK,
                    smem: GDN_RIDE_SMEM,
                }
            });
        let mut gen_segments = gen_segments;
        if gdn_step.is_some() && !gen_segments.is_empty() {
            gen_decode::mark_gdn_steps(g, &mut gen_segments);
        }
        let gen_routed_widest =
            gen_decode_launch.is_some() && !gen_segments.is_empty() && g.t >= gen_decode_step;
        // The Qwen chain's pointwise windows of a cuBLASLt-routed rung as `light_pf` launches
        // (`PLOW_GDN_LIGHT_DECODE`): the light grid must reach the rows (block-per-row bodies).
        let qwen_light_grid = crate::config::RuntimeConfig::get()
            .nv
            .gdn_light_occ
            .saturating_mul(blob.n_cu);
        let qwen_light_pf = light_functions
            .as_ref()
            .and_then(|f| f.prefill)
            .filter(|_| {
                crate::config::RuntimeConfig::get().nv.gdn_light_decode
                    && qwen_light_grid >= blob.decode_progs().iter().map(|g| g.t).max().unwrap_or(0)
            });
        let qwen_light_conv = light_functions.as_ref().is_some_and(|f| f.prefill_conv);
        let qwen_light_norm = light_functions.as_ref().and_then(|f| f.qwen_norm);
        let qwen_light_gdn = light_functions.as_ref().and_then(|f| f.qwen_gdn);
        let qwen_light_hc = light_functions.as_ref().and_then(|f| f.qwen4_hc);
        let qwen_light_qsa = light_functions.as_ref().and_then(|f| f.qsa_dec);
        let bf16_gemv1 = light_functions.as_ref().and_then(|f| f.bf16_gemv1);
        let light_quant = light_functions.as_ref().and_then(|f| f.quant);
        let light_quant_tensors = light_quant.map(|_| &devp[..]);
        let main_qwen_light = match qwen_light_pf {
            Some(_) if !cublaslt_segments.is_empty() => cublaslt::qwen_decode_light_segments(
                g,
                &main_folds,
                qwen_light_conv,
                light_quant_tensors,
                |seg| {
                    cublaslt_segments.get(seg).is_some_and(Option::is_some)
                        || gen_segments.get(seg).is_some_and(Option::is_some)
                        || moe_lt_segments.get(seg).is_some_and(Option::is_some)
                        || main_light.iter().any(|(s, _)| *s == seg)
                },
            ),
            _ => Vec::new(),
        };
        let ordered_waits = if cublaslt_enabled {
            Some(cublaslt::ordered_waits(
                g,
                &cublaslt_segments,
                &[
                    cublaslt::light_instructions(&main_light),
                    cublaslt::qwen_light_instructions(&main_qwen_light),
                    cublaslt::fold_instructions(&main_folds),
                    moe_lt::instructions(&moe_lt_segments),
                    if gen_routed_widest {
                        gen_decode::instructions(&gen_segments)
                    } else {
                        Vec::new()
                    },
                ]
                .concat(),
            )?)
        } else if moe_lt_routed {
            let none = vec![None; moe_lt_segments.len()];
            Some(cublaslt::ordered_waits_for(
                g,
                &none,
                &moe_lt::instructions(&moe_lt_segments),
            )?)
        } else if gen_routed_widest {
            let none = vec![None; gen_segments.len()];
            Some(cublaslt::ordered_waits_for(
                g,
                &none,
                &gen_decode::instructions(&gen_segments),
            )?)
        } else {
            None
        };
        let cublaslt_segments_ref = cublaslt_segments.clone();
        let projection_decode = if let Some(lt) = &cublaslt {
            cublaslt::library_routes(cublaslt::prepare_routes(
                lt,
                fp8_block.as_ref(),
                cublaslt_segments,
                &mut insts,
                &devp,
                None,
                crate::config::RuntimeConfig::get().nv.lt_pair,
                true,
                &main_fusions,
                qkv_scratch.as_deref(),
                head_kernel.as_ref(),
                &main_folds,
                &lt_rows,
            )?)
        } else {
            Vec::new()
        };
        let mut cublaslt_decode = if moe_lt_routed {
            let routes = moe_lt::decode_routes(
                &be,
                &mut moe_lt_decode,
                moe_lt_decode_lt
                    .as_ref()
                    .expect("routed only with the knob"),
                &moe_lt_dirs,
                profile.tag,
                &moe_lt_segments,
                moe_lt_scratch,
                &mut insts,
                &devp,
            )?;
            tracing::info!(
                rows = g.t,
                layers = routes.iter().flatten().count(),
                "MoE decode experts routed to cuBLASLt grouped matmuls"
            );
            cublaslt::merge_routes(projection_decode, routes)?
        } else if gen_routed_widest {
            let routes = gen_decode::routes(
                &be,
                gen_decode_launch.as_ref().expect("routed"),
                g,
                &gen_segments,
                &devp,
                gdn_step,
            )?;
            tracing::info!(
                rows = g.t,
                sites = gen_segments
                    .iter()
                    .flatten()
                    .filter(|s| matches!(s, gen_decode::GenSeg::Decode { .. }))
                    .count(),
                gdn_steps = gen_segments
                    .iter()
                    .flatten()
                    .filter(|s| matches!(s, gen_decode::GenSeg::Gdn(_)))
                    .count(),
                "decode attention routed to the generated flash-decode object"
            );
            cublaslt::merge_routes(projection_decode, routes)?
        } else {
            projection_decode
        };
        let routed_widest = routed_decode
            .as_ref()
            .filter(|routed| moe_lt_routed && routed.serves(&insts))
            .cloned();
        let d_inst = upload_pod(pod_bytes(&insts))?;
        let d_stream = upload_pod(pod_bytes(&g.stream))?;
        let d_sofs = upload_pod(pod_bytes(&g.stream_ofs))?;
        let d_slen = upload_pod(pod_bytes(&g.stream_len))?;
        let d_waits = upload_pod(pod_bytes(ordered_waits.as_deref().unwrap_or(&g.waits)))?;
        let d_succs = upload_pod(pod_bytes(&g.succs))?;
        let d_gq_stream = upload_pod(pod_bytes(&g.gq_stream))?;
        // Declared but unrouted MoE segments run as one launch over the merged window.
        let merged_window = [0u32, g.gq_stream.len() as u32];
        let d_gq_seg = upload_pod(pod_bytes(
            if (widest_moe && !moe_lt_routed)
                || (!gen_segments.is_empty() && !gen_routed_widest && !cublaslt_enabled)
            {
                &merged_window[..]
            } else {
                &g.gq_seg_ofs[..]
            },
        ))?;
        // The decode counter block and the GQ cursor share a lifecycle (both
        // re-zeroed before every launch), so they share one allocation: the
        // cursor sits at the counter block's tail and ONE memset re-arms both.
        let ctr_bytes = g.n_counter as usize * CTR_STRIDE as usize * 4;
        // One cursor line per GQ segment (see the prefill-bucket twin of this note):
        // an L2-placed blob's interpreter fetch-adds PLOW_CTR(gq_cursor, domain).
        let cursor_bytes = g.gq_seg_ofs.len().saturating_sub(1).max(1) * CTR_STRIDE as usize * 4;
        let (ctr_block, [d_ctr, d_gq_cursor]) = slab_carve(&be, [ctr_bytes.max(4), cursor_bytes])?;

        let kernarg = DevProgram {
            insts: d_inst.base,
            stream: d_stream.base,
            stream_ofs: d_sofs.base,
            stream_len: d_slen.base,
            waits: d_waits.base,
            succs: d_succs.base,
            counters: d_ctr.base,
            tensors: d_tens.base,
            trace: 0,
            cur_seg: 0,
            l2_domains: 0,
            // Hierarchy off: this engine never sets `l2_domains`, and the
            // two-level maintenance scratch is meaningless without it.
            hier_base: 0,
            n_seg: decode_packet_roles.len().max(1) as u32,
            gq_stream: d_gq_stream.base,
            gq_seg_ofs: d_gq_seg.base,
            gq_cursor: d_gq_cursor.base,
            xctr: tp_kernarg.xctr,
            peer_scratch: tp_kernarg.peer_scratch,
            rank: tp_kernarg.rank,
            n_gpu: tp_kernarg.n_gpu,
            seg_ofs: 0,
            prefill_spans: 0,
            prefill_parked: 0,
            n_prefill_spans: 0,
            n_prefill_rows: 0,
            token_batch: 0,
        };
        if let Some(functions) = &light_functions {
            cublaslt::add_light_routes(
                &mut cublaslt_decode,
                &be,
                functions,
                kernarg,
                g,
                &main_light,
                &main_fusions,
                qkv_scratch.as_ref(),
                &main_folds,
                &devp,
            );
        }
        if let Some(function) = qwen_light_pf {
            cublaslt::add_qwen_light_routes(
                &mut cublaslt_decode,
                &be,
                function,
                qwen_light_norm,
                qwen_light_gdn,
                qwen_light_hc,
                qwen_light_qsa,
                light_quant.map(|q| (q, &devp[..])),
                kernarg,
                g,
                &main_qwen_light,
                qwen_light_grid,
            );
            if let Some(moe) = &moe_lt_decode {
                let fused = moe_lt::replace_qwen4_route_align(
                    &mut cublaslt_decode,
                    moe,
                    g,
                    &main_qwen_light,
                    &devp,
                );
                if fused > 0 {
                    tracing::info!(
                        rows = g.t,
                        layers = fused,
                        "Qwen4 fused 1-CTA router+align active"
                    );
                }
            }
            tracing::info!(
                route = "qwen-light",
                rows = g.t,
                segments = main_qwen_light.len(),
                grid = qwen_light_grid,
                "Qwen decode pointwise windows as light launches"
            );
        }

        let stream = be.stream_create_high_priority()?;
        // An explicit --nv-smem speaks for every rung; an object without the symbol has one claim.
        let smem_narrow = match crate::config::RuntimeConfig::get().nv.smem {
            Some(_) => smem,
            None => be
                .module_global_u32(&module, "plow_arena_bytes_narrow")?
                .map_or(smem, |narrow| narrow.min(smem)),
        };
        // Rungs of 8 rows and up launch the `_gw` sibling object; from the object's wide-arm
        // threshold (plow_gw_min_rows, default GV_MM_MAX + 1) with its full claim (the wide-GEMV
        // ring). At 2/4 rows the two objects are within ~1% either way (Chatterbox's CFG pair is
        // 1% faster on the ordinary one).
        // Span mode needs every decode object to honour `in.rowslot`; load_gemv_wide refuses a
        // `_gw` sibling whose marker differs from this one.
        let row_slot_obj =
            decode_objects.is_none() && be.module_global_u32(&module, "plow_row_slot_1")?.is_some();
        // Otherwise speculative launches run the `_rs` twin (plain launches skip the slot map).
        let row_slot_twin = if row_slot_obj
            || decode_objects.is_some()
            || nv_config.cubin.is_some()
            || nv_config.kernel.is_some()
        {
            None
        } else {
            decode_object::load_row_slot_twin(
                &be,
                assets_dir,
                &dec_source,
                &kname,
                &module,
                grid,
                smem,
                smem_narrow,
                packet_needs_non_pow2_kv_ring(&blob),
            )?
        };
        let gemv_wide = match gemv_mm_cap {
            Some(_)
                if decode_objects.is_none()
                    && nv_config.cubin.is_none()
                    && nv_config.kernel.is_none() =>
            {
                decode_object::load_gemv_wide(
                    &be,
                    assets_dir,
                    profile.decode_file.trim_end_matches(".cubin"),
                    false,
                    &module,
                    grid,
                    packet_needs_non_pow2_kv_ring(&blob),
                )?
                .map(|(min_rows, object)| (min_rows as usize, object))
            }
            _ => None,
        };
        let gemv_wide64 = if gemv_wide.is_some() && blob.decode_progs().iter().any(|g| g.t == 64) {
            decode_object::load_gemv_wide(
                &be,
                assets_dir,
                profile.decode_file.trim_end_matches(".cubin"),
                true,
                &module,
                grid,
                packet_needs_non_pow2_kv_ring(&blob),
            )?
            .map(|(_, object)| object)
        } else {
            None
        };
        let wide_object = |rows: usize| {
            if rows == 64 {
                if let Some((_, full)) = &gemv_wide64 {
                    return Some(Arc::clone(full));
                }
            }
            gemv_wide
                .as_ref()
                .filter(|_| rows >= 8)
                .map(|(min_rows, (narrow, full))| {
                    Arc::clone(if rows >= *min_rows { full } else { narrow })
                })
        };
        let decode_rungs = if select_decode_rungs {
            blob.decode_progs()[..blob.decode_progs().len() - 1]
                .iter()
                .enumerate()
                .map(|(index, g)| {
                    let program = blob.progs.len() - blob.decode_progs().len() + index;
                    let rows = packet::devbuild::program_rows(g.t);
                    let lt_min = crate::config::RuntimeConfig::get().nv.decode_cublaslt_min_rows;
                    let projection_roles = if lt_min > 0 && rows < lt_min {
                        if segment_roles
                            .as_ref()
                            .and_then(|r| r.program(program))
                            .map(|p| &p.roles)
                            .is_some_and(|roles| {
                                roles.iter().copied().any(plow_asset::segment_roles::is_projection)
                            })
                        {
                            tracing::info!(
                                rows,
                                lt_min,
                                "decode rung kept native for speculative verify (below decode_cublaslt_min_rows)"
                            );
                        }
                        None
                    } else {
                        segment_roles
                            .as_ref()
                            .and_then(|r| r.program(program))
                            .map(|p| &p.roles)
                            .filter(|roles| {
                                roles.iter().copied().any(plow_asset::segment_roles::is_projection)
                            })
                    };
                    let mut rung = if let (Some(lt), Some(roles)) = (&cublaslt, projection_roles) {
                        let segments = cublaslt::decode_segments(g, &blob.tensors, roles)?;
                        let moe_segments =
                            if roles.contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT) {
                                if !moe_lt_decode_min
                                    .is_some_and(|min| packet::devbuild::program_rows(g.t) >= min)
                                {
                                    return Err(RuntimeError::Rejected(
                                        "cuBLASLt projections beside MoE decode segments need the MoE route"
                                            .into(),
                                    ));
                                }
                                moe_lt::decode_segments(g, &blob.tensors, roles)?
                            } else {
                                Vec::new()
                            };
                        // The rung's generated attention sites beside its projections.
                        let gen_rung = if gen_decode_declared {
                            let objects = &segment_roles.as_ref().expect("declared").objects;
                            let mut sites = gen_decode::decode_segments(g, roles, objects)?;
                            if gdn_step.is_some() && !sites.is_empty() {
                                gen_decode::mark_gdn_steps(g, &mut sites);
                            }
                            sites
                        } else {
                            Vec::new()
                        };
                        let gen_routed = gen_decode_launch.is_some()
                            && !gen_rung.is_empty()
                            && g.t >= gen_decode_step;
                        let mut light = light_functions
                            .as_ref()
                            .map_or_else(Vec::new, |f| cublaslt::light_segments(g, &segments, f));
                        light.retain(|(seg, _)| gen_rung.get(*seg).is_none_or(Option::is_none));
                        let folds = cublaslt::argmax_folds(g, &segments, &devp, lt, head_kernel.as_ref());
                        let qwen_light = match qwen_light_pf {
                            Some(_) => cublaslt::qwen_decode_light_segments(g, &folds, qwen_light_conv, light_quant_tensors, |seg| {
                                segments.get(seg).is_some_and(Option::is_some)
                                    || gen_rung.get(seg).is_some_and(Option::is_some)
                                    || moe_segments.get(seg).is_some_and(Option::is_some)
                                    || light.iter().any(|(s, _)| *s == seg)
                            }),
                            None => Vec::new(),
                        };
                        let waits = cublaslt::ordered_waits(
                            g,
                            &segments,
                            &[
                                cublaslt::light_instructions(&light),
                                cublaslt::qwen_light_instructions(&qwen_light),
                                cublaslt::fold_instructions(&folds),
                                moe_lt::instructions(&moe_segments),
                                if gen_routed {
                                    gen_decode::instructions(&gen_rung)
                                } else {
                                    Vec::new()
                                },
                            ]
                            .concat(),
                        )?;
                        let mut insts = g.insts.clone();
                        let fusions = if qkv_scratch.is_some() {
                            cublaslt::qkv_fusions(g, &segments, &devp, &light, fp8_qkv)
                        } else {
                            Vec::new()
                        };
                        let segments_ref = segments.clone();
                        let routes = cublaslt::prepare_routes(
                            lt,
                            fp8_block.as_ref(),
                            segments,
                            &mut insts,
                            &devp,
                            Some(&cublaslt_decode),
                            crate::config::RuntimeConfig::get().nv.lt_pair,
                            true,
                            &fusions,
                            qkv_scratch.as_deref(),
                            head_kernel.as_ref(),
                            &folds,
                            &[],
                        )?;
                        let moe_routes = if moe_segments.is_empty() {
                            Vec::new()
                        } else {
                            moe_lt::decode_routes(
                                &be,
                                &mut moe_lt_decode,
                                moe_lt_decode_lt.as_ref().expect("routed only with the knob"),
                                &moe_lt_dirs,
                                profile.tag,
                                &moe_segments,
                                moe_lt_scratch,
                                &mut insts,
                                &devp,
                            )?
                        };
                        let mut rung = DecodeRung::upload_with_insts(
                            &be,
                            g,
                            kernarg,
                            &insts,
                            &waits,
                            &g.gq_seg_ofs,
                        )?;
                        let mut routes =
                            cublaslt::merge_routes(cublaslt::library_routes(routes), moe_routes)?;
                        let gemv1_pdl = moe_lt_decode
                            .as_ref()
                            .and_then(|m| m.bf16_gemv1().map(|k| (k, m.pdl(), true)))
                            .or_else(|| bf16_gemv1.map(|k| (k, false, false)));
                        if let Some((gemv1, pdl, wide_grid)) = gemv1_pdl {
                            let n = cublaslt::replace_bf16_gemv1(
                                &mut routes,
                                &be,
                                gemv1,
                                pdl,
                                wide_grid,
                                &segments_ref,
                                g,
                            );
                            if n > 0 {
                                tracing::info!(rows = g.t, projections = n, pdl, "BF16 M=1 standalone GEMV active");
                            }
                        }
                        if let Some((skinny, intra_splitk, qkv_skinny, pdl)) = moe_lt_decode
                            .as_ref()
                            .and_then(|m| {
                                m.bf16_skinny_gemm()
                                    .map(|k| (k, m.bf16_intra_splitk(), m.bf16_qkv_skinny(), m.pdl()))
                            })
                        {
                            let n = cublaslt::replace_bf16_skinny(
                                &mut routes,
                                &be,
                                skinny,
                                intra_splitk,
                                qkv_skinny,
                                pdl,
                                &segments_ref,
                                g,
                            );
                            if n > 0 {
                                tracing::info!(rows = g.t, projections = n, pdl, "BF16 skinny GEMM active");
                            }
                        }
                        if gen_routed {
                            let gen_routes = gen_decode::routes(
                                &be,
                                gen_decode_launch.as_ref().expect("routed"),
                                g,
                                &gen_rung,
                                &devp,
                                gdn_step,
                            )?;
                            routes = cublaslt::merge_routes(routes, gen_routes)?;
                        }
                        // The interpreter windows run the rung's own object (the `_gw` arms); with
                        // the experts routed too, no grouped-arm body runs: the narrow arena.
                        let (function, smem) = if moe_segments.is_empty() {
                            wide_object(g.t as usize)
                                .map_or((f, smem), |object| (object.function, object.smem))
                        } else {
                            routed_decode
                                .as_ref()
                                .filter(|routed| routed.serves(&insts))
                                .map_or((f, smem_narrow), |routed| (routed.function, routed.smem))
                        };
                        if let Some(functions) = &light_functions {
                            cublaslt::add_light_routes(
                                &mut routes,
                                &be,
                                functions,
                                rung.kernarg,
                                g,
                                &light,
                                &fusions,
                                qkv_scratch.as_ref(),
                                &folds,
                                &devp,
                            );
                        }
                        if let Some(function) = qwen_light_pf {
                            cublaslt::add_qwen_light_routes(
                                &mut routes,
                                &be,
                                function,
                                qwen_light_norm,
                                qwen_light_gdn,
                                qwen_light_hc,
                                qwen_light_qsa,
                                light_quant.map(|q| (q, &devp[..])),
                                rung.kernarg,
                                g,
                                &qwen_light,
                                qwen_light_grid,
                            );
                            if let Some(moe) = &moe_lt_decode {
                                let fused = moe_lt::replace_qwen4_route_align(
                                    &mut routes,
                                    moe,
                                    g,
                                    &qwen_light,
                                    &devp,
                                );
                                if fused > 0 {
                                    tracing::info!(rows = g.t, layers = fused, "Qwen4 fused 1-CTA router+align active");
                                }
                                let hc_fused = moe_lt::replace_qwen4_hc_pre(
                                    &mut routes,
                                    moe,
                                    &segments_ref,
                                    g,
                                    &qwen_light,
                                    &devp,
                                );
                                if hc_fused > 0 {
                                    tracing::info!(rows = g.t, sites = hc_fused, "Qwen4 fused Tensor-Core HC active");
                                }
                                let (gdn_f, qsa_f) = moe_lt::replace_qwen4_gdn_qsa(
                                    &mut routes,
                                    moe,
                                    g,
                                    &qwen_light,
                                    &devp,
                                );
                                if gdn_f > 0 || qsa_f > 0 {
                                    tracing::info!(rows = g.t, gdn_layers = gdn_f, qsa_layers = qsa_f, "Qwen4 fused GDN+QSA prep active");
                                }
                                let hc_post = moe_lt::replace_qwen4_hc_post(
                                    &mut routes,
                                    moe,
                                    g,
                                    &qwen_light,
                                    &devp,
                                );
                                if hc_post > 0 {
                                    tracing::info!(rows = g.t, sites = hc_post, pdl = moe.pdl(), "Qwen4 standalone PDL HC post active");
                                }
                                let embed_exp = moe_lt::replace_qwen4_embed_expand(
                                    &mut routes,
                                    moe,
                                    g,
                                    &devp,
                                );
                                let ple_dec = moe_lt::replace_qwen4_ple_decode(
                                    &mut routes,
                                    moe,
                                    g,
                                    &qwen_light,
                                    &devp,
                                );
                                if embed_exp > 0 || ple_dec > 0 {
                                    let interp = routes.iter().filter(|r| r.is_none()).count();
                                    tracing::info!(rows = g.t, embed_sites = embed_exp, ple_sites = ple_dec, interp_segments = interp, counter_free = (interp == 0), pdl = moe.pdl(), "Qwen4 fused PDL embed+PLE decode active");
                                }
                            }
                            tracing::info!(
                                route = "qwen-light",
                                rows = g.t,
                                segments = qwen_light.len(),
                                grid = qwen_light_grid,
                                "Qwen decode pointwise windows as light launches"
                            );
                        }
                        // The generated attention's split width changes per step unless pinned:
                        // not captured then.
                        let gen_direct = gen_routed
                            && !gen_decode_launch.as_ref().is_some_and(|l| l.pinned());
                        rung.library = Some(if gen_direct {
                            cublaslt::CublasLtDecodeGraph::direct(
                                &be,
                                rung.kernarg,
                                function,
                                grid,
                                smem,
                                routes,
                            )
                        } else {
                            cublaslt::CublasLtDecodeGraph::capture(
                                &be,
                                &stream,
                                rung.kernarg,
                                function,
                                grid,
                                smem,
                                routes,
                            )?
                        });
                        rung
                    } else if let Some(roles) = segment_roles
                        .as_ref()
                        .and_then(|r| {
                            r.program(blob.progs.len() - blob.decode_progs().len() + index)
                        })
                        .map(|p| &p.roles)
                        .filter(|roles| {
                            roles.contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT)
                        })
                    {
                        let segments = moe_lt::decode_segments(g, &blob.tensors, roles)?;
                        let routed = moe_lt_decode_min
                            .is_some_and(|min| packet::devbuild::program_rows(g.t) >= min);
                        if routed {
                            let none = vec![None; segments.len()];
                            let waits = cublaslt::ordered_waits_for(
                                g,
                                &none,
                                &moe_lt::instructions(&segments),
                            )?;
                            let mut insts = g.insts.clone();
                            let routes = moe_lt::decode_routes(
                                &be,
                                &mut moe_lt_decode,
                                moe_lt_decode_lt.as_ref().expect("routed only with the knob"),
                                &moe_lt_dirs,
                                profile.tag,
                                &segments,
                                moe_lt_scratch,
                                &mut insts,
                                &devp,
                            )?;
                            tracing::info!(
                                rows = g.t,
                                layers = routes.iter().flatten().count(),
                                "MoE decode experts routed to cuBLASLt grouped matmuls"
                            );
                            let mut rung = DecodeRung::upload_with_insts(
                                &be,
                                g,
                                kernarg,
                                &insts,
                                &waits,
                                &g.gq_seg_ofs,
                            )?;
                            // No grouped-arm body runs on a routed rung: the narrow arena.
                            let (function, smem, used_routed) = routed_decode
                                .as_ref()
                                .filter(|routed| routed.serves(&insts))
                                .map_or((f, smem_narrow, false), |routed| {
                                    (routed.function, routed.smem, true)
                                });
                            let mut graph = cublaslt::CublasLtDecodeGraph::capture(
                                &be,
                                &stream,
                                rung.kernarg,
                                function,
                                grid,
                                smem,
                                routes,
                            )?;
                            // `MOE_DECODE_CUBLASLT` routes operate on row activations only (all
                            // KV writes/attention stay in the interpreter segments), so span-mode
                            // speculative verify can launch these rungs with the row-slot object.
                            if blob.tensors.iter().any(|t| t.name == "in.rowslot") {
                                if row_slot_obj && !used_routed {
                                    if let Err(e) = graph.mark_row_slot() {
                                        tracing::warn!(
                                            rows = g.t,
                                            error = %e,
                                            "row-slot graph refused; rung stays identity-only"
                                        );
                                    }
                                } else if row_slot_obj {
                                    if let Err(e) = graph.capture_row_slot(
                                        &stream,
                                        rung.kernarg,
                                        f,
                                        grid,
                                        smem_narrow,
                                    ) {
                                        tracing::warn!(
                                            rows = g.t,
                                            error = %e,
                                            "row-slot graph capture failed; rung stays identity-only"
                                        );
                                    }
                                } else if let Some((_, narrow)) = &row_slot_twin {
                                    if let Err(e) = graph.capture_row_slot(
                                        &stream,
                                        rung.kernarg,
                                        narrow.function,
                                        narrow.grid,
                                        narrow.smem,
                                    ) {
                                        tracing::warn!(
                                            rows = g.t,
                                            error = %e,
                                            "row-slot graph capture failed; rung stays identity-only"
                                        );
                                    }
                                }
                            }
                            rung.library = Some(graph);
                            rung
                        } else {
                            let merged = [0u32, g.gq_stream.len() as u32];
                            DecodeRung::upload_with_insts(
                                &be, g, kernarg, &g.insts, &g.waits, &merged,
                            )?
                        }
                    } else if let Some(roles) = segment_roles
                        .as_ref()
                        .filter(|_| gen_decode_declared)
                        .and_then(|r| r.program(program))
                        .map(|p| &p.roles)
                    {
                        let objects = &segment_roles.as_ref().expect("declared").objects;
                        let mut segments = gen_decode::decode_segments(g, roles, objects)?;
                        if gdn_step.is_some() && !segments.is_empty() {
                            gen_decode::mark_gdn_steps(g, &mut segments);
                        }
                        match &gen_decode_launch {
                            Some(launch) if g.t >= gen_decode_step && !segments.is_empty() => {
                                let none = vec![None; segments.len()];
                                let waits = cublaslt::ordered_waits_for(
                                    g,
                                    &none,
                                    &gen_decode::instructions(&segments),
                                )?;
                                let routes =
                                    gen_decode::routes(&be, launch, g, &segments, &devp, gdn_step)?;
                                let mut rung = DecodeRung::upload_with_insts(
                                    &be,
                                    g,
                                    kernarg,
                                    &g.insts,
                                    &waits,
                                    &g.gq_seg_ofs,
                                )?;
                                let (function, smem) = wide_object(g.t as usize)
                                    .map_or((f, smem), |object| (object.function, object.smem));
                                tracing::info!(
                                    rows = g.t,
                                    sites = segments
                                        .iter()
                                        .flatten()
                                        .filter(|s| matches!(s, gen_decode::GenSeg::Decode { .. }))
                                        .count(),
                                    gdn_steps = segments
                                        .iter()
                                        .flatten()
                                        .filter(|s| matches!(s, gen_decode::GenSeg::Gdn(_)))
                                        .count(),
                                    "decode attention routed to the generated flash-decode object"
                                );
                                rung.library = Some(if launch.pinned() {
                                    cublaslt::CublasLtDecodeGraph::capture(
                                        &be,
                                        &stream,
                                        rung.kernarg,
                                        function,
                                        grid,
                                        smem,
                                        routes,
                                    )?
                                } else {
                                    cublaslt::CublasLtDecodeGraph::direct(
                                        &be,
                                        rung.kernarg,
                                        function,
                                        grid,
                                        smem,
                                        routes,
                                    )
                                });
                                rung
                            }
                            _ => {
                                let merged = [0u32, g.gq_stream.len() as u32];
                                DecodeRung::upload_with_insts(
                                    &be, g, kernarg, &g.insts, &g.waits, &merged,
                                )?
                            }
                        }
                    } else {
                        DecodeRung::upload(&be, g, kernarg)?
                    };
                    rung.object = wide_object(rung.rows);
                    if let (Some(metadata), Some(objects)) = (&decode_objects, &bound_objects) {
                        rung.object = Some(Arc::clone(&objects[&metadata.programs[index].object]));
                        tracing::info!(
                            rows = g.t,
                            object = metadata.programs[index].object,
                            "decode program object selected at load"
                        );
                    }
                    Ok(rung)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        if let Some(moe) = &moe_lt_decode {
            if let Some(skinny) = moe.bf16_skinny_gemm() {
                let n = cublaslt::replace_bf16_skinny(
                    &mut cublaslt_decode,
                    &be,
                    skinny,
                    moe.bf16_intra_splitk(),
                    moe.bf16_qkv_skinny(),
                    moe.pdl(),
                    &cublaslt_segments_ref,
                    g,
                );
                if n > 0 {
                    tracing::info!(
                        rows = g.t,
                        projections = n,
                        pdl = moe.pdl(),
                        "BF16 skinny GEMM active"
                    );
                }
            }
            let hc_fused = moe_lt::replace_qwen4_hc_pre(
                &mut cublaslt_decode,
                moe,
                &cublaslt_segments_ref,
                g,
                &main_qwen_light,
                &devp,
            );
            if hc_fused > 0 {
                tracing::info!(
                    rows = g.t,
                    sites = hc_fused,
                    "Qwen4 fused Tensor-Core HC active"
                );
            }
            let (gdn_f, qsa_f) = moe_lt::replace_qwen4_gdn_qsa(
                &mut cublaslt_decode,
                moe,
                g,
                &main_qwen_light,
                &devp,
            );
            if gdn_f > 0 || qsa_f > 0 {
                tracing::info!(
                    rows = g.t,
                    gdn_layers = gdn_f,
                    qsa_layers = qsa_f,
                    "Qwen4 fused GDN+QSA prep active"
                );
            }
            let hc_post = moe_lt::replace_qwen4_hc_post(
                &mut cublaslt_decode,
                moe,
                g,
                &main_qwen_light,
                &devp,
            );
            if hc_post > 0 {
                tracing::info!(
                    rows = g.t,
                    sites = hc_post,
                    pdl = moe.pdl(),
                    "Qwen4 standalone PDL HC post active"
                );
            }
            let embed_exp = moe_lt::replace_qwen4_embed_expand(&mut cublaslt_decode, moe, g, &devp);
            let ple_dec = moe_lt::replace_qwen4_ple_decode(
                &mut cublaslt_decode,
                moe,
                g,
                &main_qwen_light,
                &devp,
            );
            if embed_exp > 0 || ple_dec > 0 {
                let interp = cublaslt_decode.iter().filter(|r| r.is_none()).count();
                tracing::info!(
                    rows = g.t,
                    embed_sites = embed_exp,
                    ple_sites = ple_dec,
                    interp_segments = interp,
                    counter_free = (interp == 0),
                    pdl = moe.pdl(),
                    "Qwen4 fused PDL embed+PLE decode active"
                );
            }
        }
        let decode_contexts = prepared_contexts
            .map(|contexts| contexts.materialize(&be, kernarg, assets_dir))
            .transpose()?;
        if !decode_rungs.is_empty() {
            tracing::info!(
                rungs = decode_rungs.len() + 1,
                "packet decode rung selection enabled"
            );
        }

        let mut nv_nsplit = None;
        if config.nv_ns_live() {
            if decode_contexts.is_some() {
                tracing::warn!(
                    "PLOW_NV_NS_LIVE ignored: this packet carries a decode context table, whose band programs keep their baked split count"
                );
            } else {
                let full_kv: rustc_hash::FxHashSet<u16> = live_kv_manifest
                    .as_ref()
                    .map(|m| {
                        m.caches
                            .iter()
                            .filter(|c| c.window == 0)
                            .flat_map(|c| c.pair)
                            .collect()
                    })
                    .unwrap_or_default();
                if full_kv.is_empty() {
                    tracing::warn!(
                        "PLOW_NV_NS_LIVE ignored: no full-attention KV caches found in live manifest"
                    );
                } else {
                    let mut progs = Vec::new();
                    let mut baked = None;
                    if let Some((sites, b)) =
                        crate::exec::kvrow::derive_nv_nsplit(&insts, |h| full_kv.contains(&h))
                    {
                        baked = Some(b);
                        if let Some((lo, hi)) = crate::exec::kvrow::nv_split_span(&sites) {
                            progs.push(NvDenseNsplitProg {
                                d_inst: d_inst.base,
                                sites,
                                lo,
                                _hi: hi,
                                image: None,
                            });
                        }
                    }
                    for rung in decode_rungs.iter() {
                        let Some((sites, b)) =
                            crate::exec::kvrow::derive_nv_nsplit(&rung.host_insts, |h| {
                                full_kv.contains(&h)
                            })
                        else {
                            continue;
                        };
                        if baked != Some(b) {
                            continue;
                        }
                        let Some((lo, hi)) = crate::exec::kvrow::nv_split_span(&sites) else {
                            continue;
                        };
                        progs.push(NvDenseNsplitProg {
                            d_inst: rung.kernarg.insts,
                            sites,
                            lo,
                            _hi: hi,
                            image: Some(rung.host_insts[lo..=hi].to_vec()),
                        });
                    }
                    if let Some(baked) = baked {
                        if !progs.is_empty() {
                            let total_sites: usize = progs.iter().map(|p| p.sites.len()).sum();
                            tracing::info!(
                                rungs = progs.len(),
                                baked,
                                sites = total_sites,
                                "PLOW_NV_NS_LIVE: NV dense decode split count tracks the live kv_len"
                            );
                            nv_nsplit = Some(NvDenseNsplit {
                                progs,
                                baked,
                                cur: baked,
                            });
                        }
                    }
                }
            }
        }

        // kv-row patch range: the contiguous [lo..hi] instruction window the
        // per-step upload rewrites (harness `run_step`).
        let (mut lo, mut hi) = (g.insts.len().saturating_sub(1), 0usize);
        for &ix in &blob.kvrow {
            lo = lo.min(ix as usize);
            hi = hi.max(ix as usize);
        }

        // act.logits is [B][vocab] bf16; in.pos is [ctx] i32 (shared by the
        // prefill chunk positions and the B decode positions).
        let vocab = (blob.tensors[t_logits].bytes / 2) as usize / batch;
        let packet_max_ctx = (blob.tensors[t_pos].bytes / 4) as usize;
        let max_ctx = config
            .rt_max_ctx
            .unwrap_or(packet_max_ctx)
            .min(packet_max_ctx);

        // Per-slot stride of every batch-major KV or recurrent-state tensor (slot b of
        // tensor i lives at base + b*stride). B==1: strides never used.
        let kv_slots: Vec<(usize, u64)> = blob
            .tensors
            .iter()
            .enumerate()
            .filter(|(id, td)| {
                td.name.starts_with("kv.")
                    || recurrent
                        .as_ref()
                        .is_some_and(|r| r.tensors.iter().any(|&(t, _)| t == *id))
                    || vmm.as_ref().is_some_and(|v| v.cache_tensors.contains(id))
            })
            .map(|(i, td)| (i, td.bytes / batch as u64))
            .collect();

        // Stage 3: one immutable device tensor table PER SLOT, built at load
        // (index b-1 = slot b; slot 0 is `d_tens` itself). A per-slot prefill
        // launch selects its table through the kernarg instead of rewriting
        // and restoring the shared table around every chunk chain — the
        // tables never change after this point, and decode can never observe
        // a shifted table. A few KiB per slot.
        let mut d_tens_slots: Vec<DeviceMem> = Vec::new();
        let mut kv_tmap_slots: Vec<DeviceMem> = Vec::new();
        let mut packed_map_ptrs: Vec<Vec<u64>> = packed_prefill
            .as_ref()
            .map(|p| {
                p.maps
                    .iter()
                    .map(|m| vec![ptrs[m.original as usize]])
                    .collect()
            })
            .unwrap_or_default();
        if batch > 1 && (!kv_slots.is_empty() || !kv_maps.is_empty()) {
            let mut shifted = ptrs.clone();
            for b in 1..batch {
                let mut slots = base_bindings()?;
                for (i, binding) in
                    crate::exec::tensor_bindings::slot_bindings(&devp, &kv_slots, b)?
                {
                    shifted[i] = binding.address();
                    slots[i] = binding;
                }
                for map in &kv_maps {
                    let descriptor = be.alloc(0, 256)?;
                    for (id, base) in map.encode_slot(&be, &ptrs, b, &descriptor)? {
                        shifted[id] = base;
                        slots[id] = if id == map.tensor {
                            TensorBinding::whole(&descriptor)?
                        } else {
                            TensorBinding::capture(&devp[id], base, map.stride)?
                        };
                    }
                    kv_tmap_slots.push(descriptor);
                }
                if let Some(pack) = &packed_prefill {
                    for (m, table) in pack.maps.iter().zip(&mut packed_map_ptrs) {
                        table.push(shifted[m.original as usize]);
                    }
                }
                let mem = be.alloc(0, (shifted.len() * 8) as u64)?;
                let mut bindings = TensorBindings::new(slots)?;
                bindings.check_pointers(&shifted)?;
                bindings.upload(|bytes| be.upload(&mem, 0, bytes))?;
                tensor_bindings.push(bindings);
                d_tens_slots.push(mem);
            }
        }
        let d_tens_pf = if d_tens_slots.is_empty() {
            None
        } else {
            Some(be.alloc(0, (ptrs.len() * 8) as u64)?)
        };

        if let Some(pack) = &packed_prefill {
            for (m, table) in pack.maps.iter().zip(&packed_map_ptrs) {
                if table.len() != batch {
                    return Err(RuntimeError::Rejected(
                        "packed descriptor slot coverage".into(),
                    ));
                }
                be.upload(&devp[m.slots as usize], 0, bytemuck::cast_slice(table))?;
            }
            be.synchronize()?;
        }

        // Stop set from the checkpoint's generation_config (fallback config).
        // BOTH sources, matching the AMD and CPU engines. This read only
        // `read_eos_ids`, so a family whose turn actually ends at a token that
        // lives in `tokenizer_config.json` rather than in the eos list — K3
        // closes on `<|close|>` — ran past its own turn boundary on NVIDIA
        // while stopping correctly on the other two backends.
        let mut stop_ids = serve.manifest.stop_token_ids.clone();
        stop_ids.sort_unstable();
        stop_ids.dedup();
        if let Some(tm) = load_tim.as_mut() {
            let ms = t_decode.elapsed().as_secs_f64() * 1e3;
            tm.decode_tables_ms = ms;
            tm.spans
                .push(("decode_tables".into(), decode_t0, tm.ms_since_t0()));
            tm.log_stage(
                "decode_tables",
                sys_decode,
                std::time::SystemTime::now(),
                ms,
            );
        }

        // ---- prefill object + bucket programs (optional) ----
        let t_pf = std::time::Instant::now();
        let pf_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let sys_pf = std::time::SystemTime::now();
        // Load the `_pf` cubin and upload every non-decode (T!=1) program so a
        // prompt is consumed in chunks by the tiled-GEMM/flash-prefill buckets
        // instead of O(n) decode launches. Absent cubin, a segmented bucket, or
        // a missing GQ appendix disables prefill (mux falls back to decode-only
        // consumption) rather than failing the whole engine.
        // Same content-addressed resolution as decode: the `_pf` object is
        // identified by the prefill entry in its symbol table, so the pair being
        // swapped on disk no longer costs the prefill path (it used to load the
        // DECODE image here and fail on the missing `_pf` symbol).
        let (f_pf, smem_pf, module_pf, mut prefill, seg_pf, grid_pf) =
            if let Some(pf) = prefill_image {
                let pf_src = pf.source.clone();
                match Self::load_prefill(
                    &be,
                    pf,
                    &blob,
                    assets_dir,
                    d_tens.base,
                    &devp,
                    grid,
                    profile.tag,
                    segment_roles.as_ref(),
                    packed_prefill.as_ref(),
                    cublaslt_prefill.as_ref(),
                    moe_lt_decode.clone(),
                    light_functions
                        .as_ref()
                        .and_then(|f| f.prefill)
                        .or_else(|| {
                            // The light kit loads only for routed decode (cuBLASLt projection
                            // roles); the Qwen chain's prefill light launches need light_pf alone.
                            be.get_function(&module, &format!("plow_{}_light_pf", profile.tag))
                                .ok()
                                .filter(|_| crate::config::RuntimeConfig::get().nv.prefill_light)
                        }),
                    object_requirements_metadata.as_ref(),
                    tp_kernarg,
                ) {
                    Ok((f_pf, smem_pf, module_pf, buckets, seg_pf, grid_pf)) => {
                        tracing::info!(
                            pf_cubin = %pf_src,
                            buckets = buckets.len(),
                            smem_pf,
                            grid_pf,
                            segmented = seg_pf.is_some(),
                            "prefill object loaded"
                        );
                        (
                            Some(f_pf),
                            smem_pf,
                            Some(module_pf),
                            buckets,
                            seg_pf,
                            grid_pf,
                        )
                    }
                    // HARD ERROR, not a fallback. The cubin is PRESENT and failed to
                    // load — a broken deployment, not a configuration. Falling back
                    // to decode-only means consuming the prompt ONE TOKEN AT A TIME:
                    // measured >=707 s on a 127k prompt (PX-13) against ~32 s with
                    // the buckets, and the only symptom is that it is slow. The
                    // usual cause is an arena over the 101376 B opt-in cap
                    // (`PGM_STAGES=5`, `PGM_BN=256`), which is a build mistake the
                    // operator must see. A genuinely absent cubin still falls back,
                    // below — that path is documented and intentional.
                    Err(e) => {
                        return Err(RuntimeError::Device(format!(
                            "prefill object {} failed to load: {e}\n\
                         Refusing to start: falling back to decode-only prompt consumption \
                         would prefill one token at a time (measured >=707 s vs ~32 s on a \
                         127k prompt) with no symptom but slowness.\n\
                         Common cause: the object's shared-memory arena exceeds this device's \
                         opt-in cap — check `-Xptxas -v` against the 101376 B limit (e.g. \
                         PGM_STAGES=5 or PGM_BN=256 overflow it). Remove the prefill cubin \
                         to serve decode-only deliberately.",
                            pf_src
                        )));
                    }
                }
            } else {
                // Deliberate for decode-only bundles, but for a release asset it means prompts run one
                // token per launch (~20x slower) with no other symptom.
                tracing::warn!(
                    expected = profile.prefill_file,
                    "no prefill object for sm_{want_sm} — decode-only prompt consumption"
                );
                (None, SMEM_PF, None, Vec::new(), None, grid)
            };

        let routed = |b: &PrefillBucket| b.attention_gemm_segments.iter().any(Option::is_some);
        let attention_gemm = if prefill.iter().any(routed) {
            let sites = prefill
                .iter()
                .flat_map(|b| b.attention_gemm_segments.iter().flatten());
            let max_heads = sites.clone().map(|site| site.heads).max().unwrap_or(1);
            let max_head_dim = sites.clone().map(|site| site.head_dim).max().unwrap_or(8);
            let launches = sites.count();
            let max_rows = prefill
                .iter()
                .filter(|b| routed(b))
                .map(|b| b.t)
                .max()
                .unwrap_or(0);
            let scratch = attention_gemm::scratch_bytes(max_heads, max_ctx, max_rows);
            if config.nv.pf_attn_gemm.is_none()
                && !attention_route_fits_kv(&be, vmm.as_ref(), &blob, max_ctx, batch, scratch)
            {
                // Consumers of the unrouted sites keep the stream-order waits the route set up:
                // each site is alone in its segment, so the next launch still follows it.
                for bucket in &mut prefill {
                    bucket.attention_gemm_segments.clear();
                }
                None
            } else {
                let lt = match &cublaslt_prefill {
                    Some(cublaslt::ProjectionBackend::Lt(lt)) => Arc::clone(lt),
                    _ => crate::device::cuda::lt::Lt::load(&be, Some(assets_dir))?,
                };
                let object = attention_gemm::object(assets_dir).ok_or_else(|| {
                    RuntimeError::Rejected("PLOW_PF_ATTN_GEMM: softmax object vanished".into())
                })?;
                tracing::info!(
                    launches,
                    "PLOW_PF_ATTN_GEMM: FlashPrefill segments routed to cuBLASLt"
                );
                Some(attention_gemm::AttentionGemm::load(
                    &be,
                    lt,
                    &object,
                    max_heads,
                    max_head_dim,
                    max_ctx,
                    prefill
                        .iter()
                        .map(|b| b.attention_gemm_segments.iter().flatten().count())
                        .max()
                        .unwrap_or(0),
                    batch,
                    max_rows,
                )?)
            }
        } else {
            if config.nv.pf_attn_gemm == Some(true) {
                tracing::warn!("PLOW_PF_ATTN_GEMM: no full-attention prefill segment");
            }
            None
        };
        let lib_attention = match segment_roles.as_ref().and_then(|r| {
            r.objects
                .get(&plow_asset::segment_roles::LIBRARY_PREFILL_ATTENTION)
        }) {
            Some(object)
                if prefill
                    .iter()
                    .any(|b| b.lib_attention_segments.iter().any(Option::is_some)) =>
            {
                let sites = || {
                    prefill
                        .iter()
                        .flat_map(|b| b.lib_attention_segments.iter().flatten())
                };
                let max_kv_heads = sites().map(|site| site.kv_heads()).max().unwrap_or(1);
                // A BF16 cache is read in place: every routed site shares one geometry.
                let direct = match sites()
                    .map(|site| site.direct_geometry())
                    .collect::<std::collections::BTreeSet<_>>()
                {
                    g if g.len() == 1 => {
                        g.into_iter().next().flatten().map(|(kv_heads, kv_stride)| {
                            lib_attention::Direct {
                                kv_heads,
                                kv_stride,
                                slots: batch as u32,
                            }
                        })
                    }
                    _ => {
                        return Err(RuntimeError::Rejected(
                            "library attention: routed sites mix KV types or geometries".into(),
                        ))
                    }
                };
                // Every routed site reads `batch` slots of at least this many rows.
                let cache = lib_attention::Cache {
                    slots: batch as u32,
                    rows: sites().map(|site| site.rows()).min().unwrap_or(0),
                };
                Some(lib_attention::LibAttention::load(
                    &be,
                    assets_dir,
                    object,
                    max_kv_heads,
                    direct,
                    cache,
                )?)
            }
            Some(object) => {
                lib_attention::LibAttention::validate(&be, assets_dir, object)?;
                None
            }
            None => None,
        };

        let mut packet_roles: [Option<PacketRole>; plow_asset::segment_roles::MAX_ROLE as usize] =
            std::array::from_fn(|_| None);
        for (&id, object) in segment_roles.iter().flat_map(|r| &r.objects) {
            // The library routes load their own objects (`lib_attention`, `fp8_block`).
            if matches!(
                id,
                plow_asset::segment_roles::NATIVE_DECODE_TC
                    | plow_asset::segment_roles::LIBRARY_PREFILL_ATTENTION
                    | plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK
            ) {
                continue;
            }
            if id == plow_asset::segment_roles::FP8_M1 {
                packet_roles[plow_asset::segment_roles::FP8_M1 as usize - 1] = Some(
                    load_fp8_m1_role(&be, assets_dir, object, profile.tag, grid)?,
                );
                continue;
            }
            if !matches!(
                id,
                plow_asset::segment_roles::GEMV_CTA512 | plow_asset::segment_roles::MXFP4_MOE
            ) && prefill.is_empty()
            {
                return Err(RuntimeError::Rejected(
                    "prefill packet roles require a prefill object".into(),
                ));
            }
            if plow_asset::segment_roles::is_generated(id) {
                // The decode family was loaded ahead of the decode rungs (`gen_decode`).
                if plow_asset::segment_roles::GeneratedAbi::parse(&object.abi)
                    .is_some_and(|abi| abi.decode())
                {
                    continue;
                }
                packet_roles[id as usize - 1] = Some(load_generated_role(
                    &be,
                    assets_dir,
                    object,
                    profile.tag,
                    blob.n_cu,
                    packed_prefill.as_ref(),
                    packet_kv_layout(&blob),
                    role_uses_non_pow2_kv_ring(&blob, segment_roles.as_ref(), id),
                )?);
                continue;
            }
            if matches!(
                id,
                plow_asset::segment_roles::PREFILL_ATTENTION
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                    | plow_asset::segment_roles::GEMV_CTA512
                    | plow_asset::segment_roles::W8A16_PREFILL_M1
                    | plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4
                    | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
            ) && profile.tag != "sm90a"
            {
                return Err(RuntimeError::Rejected("packet role requires SM90".into()));
            }
            let (marker, block, entry, arena) = match id {
                plow_asset::segment_roles::FP8_PREFILL_GEMM => (
                    "plow_fp8_gemm_tma128_abi",
                    "plow_block_pfgemm",
                    "_Z19interp_sm90a_pfgemm11PlowProgram",
                    "plow_arena_bytes_pfgemm",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION => (
                    "plow_attention_sm90_hd256_abi",
                    "plow_block_pffa",
                    "_Z17interp_sm90a_pffa11PlowProgram",
                    "plow_arena_bytes_pffa",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32 => (
                    "plow_attention_sm90_hd512_wg32_abi",
                    "plow_block_pfattn_hd512",
                    "plow_sm90a_pfattn_hd512",
                    "plow_arena_bytes_pfattn_hd512",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64 => (
                    "plow_attention_sm90_hd512_px4_bq64_abi",
                    "plow_block_pfattn_hd512_px4_bq64",
                    "plow_sm90a_pfattn_hd512_px4_bq64",
                    "plow_arena_bytes_pfattn_hd512_px4_bq64",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64 => (
                    "plow_attention_sm90_hd256_bkv64_abi",
                    "plow_block_pfattn_hd256_bkv64",
                    "plow_sm90a_pfattn_hd256_bkv64",
                    "plow_arena_bytes_pfattn_hd256_bkv64",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32 => (
                    "plow_attention_sm90_hd256_bkv32_abi",
                    "plow_block_pfattn_hd256_bkv32",
                    "plow_sm90a_pfattn_hd256_bkv32",
                    "plow_arena_bytes_pfattn_hd256_bkv32",
                ),
                plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32 => (
                    "plow_attention_sm90_hd256_gqa2_bkv32_abi",
                    "plow_block_pfattn_hd256_gqa2_bkv32",
                    "plow_sm90a_pfattn_hd256_gqa2_bkv32",
                    "plow_arena_bytes_pfattn_hd256_gqa2_bkv32",
                ),
                plow_asset::segment_roles::GEMV_CTA512 => (
                    "plow_gemv_sm90_cta512_abi",
                    "plow_block_gemv512",
                    "_Z20interp_sm90a_gemv51211PlowProgram",
                    "plow_arena_bytes_gemv512",
                ),
                plow_asset::segment_roles::MXFP4_MOE => (
                    "plow_mxfp4_moe_sm90_abi",
                    "plow_block_mxfp4_moe",
                    "plow_sm90a_mxfp4_moe",
                    "plow_arena_bytes_mxfp4_moe",
                ),
                plow_asset::segment_roles::W8A16_PREFILL_M1 => (
                    "plow_w8a16_prefill_m1_abi",
                    "plow_block_pfgemm_w8a16_m1",
                    "plow_sm90a_pfgemm_w8a16_m1",
                    "plow_arena_bytes_pfgemm_w8a16_m1",
                ),
                plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4 => (
                    "plow_pfgemm_glu_gemma4_abi",
                    "plow_block_pfgemm_glu_gemma4",
                    "plow_sm90a_pfgemm_glu_gemma4",
                    "plow_arena_bytes_pfgemm_glu_gemma4",
                ),
                plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4 => (
                    "plow_pfgemm_glu_w8a8_gemma4_abi",
                    "plow_block_pfgemm_glu_w8a8_gemma4",
                    "plow_sm90a_pfgemm_glu_w8a8_gemma4",
                    "plow_arena_bytes_pfgemm_glu_w8a8_gemma4",
                ),
                _ => {
                    return Err(RuntimeError::Rejected(
                        "unsupported packet object role".into(),
                    ));
                }
            };
            let path = assets_dir.join(&object.file);
            let image = std::fs::read(&path)
                .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))?;
            if matches!(
                id,
                plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                    | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                    | plow_asset::segment_roles::W8A16_PREFILL_M1
                    | plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4
                    | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
            ) && object.sha256.as_deref()
                != Some(plow_asset::decode_objects::image_sha256(&image).as_str())
            {
                return Err(RuntimeError::Rejected(
                    "packet role object hash mismatch".into(),
                ));
            }
            if id == plow_asset::segment_roles::MXFP4_MOE
                && object.sha256.as_deref()
                    != Some(plow_asset::decode_objects::image_sha256(&image).as_str())
            {
                return Err(RuntimeError::Rejected(
                    "MXFP4 MoE role object hash mismatch".into(),
                ));
            }
            if let Some(pack) = &packed_prefill {
                pack.validate_object(|name| cubin::global_u32(&image, name))
                    .map_err(RuntimeError::Rejected)?;
            }
            let module = DecodeModule::load(&be, &image)?;
            check_kv_ring_mod_abi(
                &be,
                &module,
                role_uses_non_pow2_kv_ring(&blob, segment_roles.as_ref(), id),
                &object.file,
            )?;
            let capability = be.module_global_u32(&module, marker)?;
            let block = be.module_global_u32(&module, block)?;
            match id {
                plow_asset::segment_roles::FP8_PREFILL_GEMM => {
                    check_fp8_gemm_role(capability, block)?
                }
                plow_asset::segment_roles::PREFILL_ATTENTION => {
                    check_attention_role(profile.tag, capability, block)?
                }
                plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32
                | plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64 => {
                    check_attention_hd512_role(
                        profile.tag,
                        object,
                        capability,
                        block,
                        [
                            be.module_global_u32(&module, "plow_attention_head_dim")?,
                            be.module_global_u32(&module, "plow_attention_query_tile")?,
                            be.module_global_u32(&module, "plow_attention_kv_tile")?,
                            be.module_global_u32(&module, "plow_attention_warps")?,
                        ],
                    )?
                }
                plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV64
                | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_BKV32
                | plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32 => {
                    check_attention_hd256_role(
                        profile.tag,
                        object,
                        capability,
                        if id == plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32 {
                            2
                        } else {
                            1
                        },
                        block,
                        [
                            be.module_global_u32(&module, "plow_attention_head_dim")?,
                            be.module_global_u32(&module, "plow_attention_query_tile")?,
                            be.module_global_u32(&module, "plow_attention_kv_tile")?,
                            be.module_global_u32(&module, "plow_attention_warps")?,
                        ],
                    )?
                }
                plow_asset::segment_roles::GEMV_CTA512 => {
                    if capability != Some(1) || block != Some(512) {
                        return Err(RuntimeError::Rejected("incompatible GEMV512 role".into()));
                    }
                }
                plow_asset::segment_roles::MXFP4_MOE => {
                    if capability != Some(1) || block != Some(BLOCK) {
                        return Err(RuntimeError::Rejected("incompatible MXFP4 MoE role".into()));
                    }
                }
                plow_asset::segment_roles::W8A16_PREFILL_M1 => {
                    if capability != Some(1)
                        || block != Some(BLOCK)
                        || be.module_global_u32(&module, "plow_w8a16_prefill_m1_max_rows")?
                            != Some(1)
                        || be.module_global_u32(&module, "plow_w8a16_prefill_m1_k_multiple")?
                            != Some(16)
                    {
                        return Err(RuntimeError::Rejected(
                            "incompatible native SM90 W8A16 prefill GEMM role".into(),
                        ));
                    }
                }
                plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4 => {
                    let gemm = object.gemm_or_legacy(id).expect("GLU role shape");
                    let globals = [
                        ("plow_pfgemm_glu_gemma4_min_rows", gemm.rows[0]),
                        (
                            "plow_pfgemm_glu_gemma4_max_rows",
                            gemm.rows[gemm.rows.len() - 1],
                        ),
                        ("plow_pfgemm_glu_gemma4_n", gemm.n),
                        ("plow_pfgemm_glu_gemma4_k", gemm.k),
                        ("plow_pfgemm_glu_gemma4_stages", gemm.stages),
                        ("plow_pfgemm_glu_gemma4_bm", gemm.bm),
                        ("plow_pfgemm_glu_gemma4_bn", gemm.bn),
                        ("plow_pfgemm_glu_gemma4_bk", gemm.bk),
                    ];
                    if capability != Some(1) || block != Some(gemm.block) {
                        return Err(RuntimeError::Rejected(
                            "incompatible Gemma-4 BF16 GemmGlu role".into(),
                        ));
                    }
                    for (name, value) in globals {
                        if be.module_global_u32(&module, name)? != Some(value) {
                            return Err(RuntimeError::Rejected(
                                "incompatible Gemma-4 BF16 GemmGlu role".into(),
                            ));
                        }
                    }
                }
                plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4 => {
                    let gemm = object.gemm_or_legacy(id).expect("GLU role shape");
                    let globals = [
                        ("plow_pfgemm_glu_w8a8_gemma4_min_rows", Some(gemm.rows[0])),
                        (
                            "plow_pfgemm_glu_w8a8_gemma4_max_rows",
                            Some(gemm.rows[gemm.rows.len() - 1]),
                        ),
                        ("plow_pfgemm_glu_w8a8_gemma4_n", Some(gemm.n)),
                        ("plow_pfgemm_glu_w8a8_gemma4_k", Some(gemm.k)),
                        ("plow_pfgemm_glu_w8a8_gemma4_stages", Some(gemm.stages)),
                        ("plow_pfgemm_glu_w8a8_gemma4_bm", Some(gemm.bm)),
                        ("plow_pfgemm_glu_w8a8_gemma4_bn", Some(gemm.bn)),
                        ("plow_pfgemm_glu_w8a8_gemma4_bk", Some(gemm.bk)),
                        ("plow_pfgemm_glu_w8a8_gemma4_tile_band", gemm.tile_band),
                        (
                            "plow_pfgemm_glu_w8a8_gemma4_direct_entry",
                            gemm.direct_entry,
                        ),
                    ];
                    if capability != Some(2) || block != Some(gemm.block) {
                        return Err(RuntimeError::Rejected(
                            "incompatible Gemma-4 W8A8 GemmGlu role".into(),
                        ));
                    }
                    for (name, value) in globals {
                        if value.is_none() || be.module_global_u32(&module, name)? != value {
                            return Err(RuntimeError::Rejected(
                                "incompatible Gemma-4 W8A8 GemmGlu role".into(),
                            ));
                        }
                    }
                }
                _ => unreachable!("object role validated above"),
            }
            let block = block.expect("validated role block");
            let function = be.get_function(&module, entry)?;
            let smem = be
                .module_global_u32(&module, arena)?
                .filter(|&bytes| bytes > 0)
                .ok_or_else(|| RuntimeError::Rejected("packet role lacks arena metadata".into()))?;
            if matches!(
                id,
                plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4
                    | plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4
            ) && object
                .gemm_or_legacy(id)
                .is_none_or(|gemm| smem != gemm.arena_bytes)
            {
                return Err(RuntimeError::Rejected(
                    "Gemma-4 GemmGlu role arena differs from its shape".into(),
                ));
            }
            let attention_shape = object.attention_shape_or_legacy(id);
            if id == plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32
                && attention_shape
                    .as_ref()
                    .is_none_or(|s| smem != s.arena_bytes)
            {
                return Err(RuntimeError::Rejected(
                    "paired-GQA2 HD256 role arena differs from its shape".into(),
                ));
            }
            if let (plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32, Some(shape)) =
                (id, &attention_shape)
            {
                for (name, value) in [
                    ("plow_attention_packed_only", 1),
                    ("plow_attention_n_head", shape.n_head),
                    ("plow_attention_n_kv_head", shape.n_kv_head),
                    ("plow_attention_window", shape.window),
                    ("plow_attention_nsplit", 1),
                    ("plow_attention_direct_entry", 1),
                ] {
                    if be.module_global_u32(&module, name)? != Some(value) {
                        return Err(RuntimeError::Rejected(
                            "paired-GQA2 HD256 role has incompatible fixed geometry".into(),
                        ));
                    }
                }
            }
            if id == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64 {
                let Some(shape) = attention_shape
                    .as_ref()
                    .filter(|s| smem == s.arena_bytes && s.window == 0)
                else {
                    return Err(RuntimeError::Rejected(
                        "HD512 px4 BQ64 role has incompatible fixed geometry".into(),
                    ));
                };
                for (name, value) in [
                    ("plow_attention_packed_only", 1),
                    ("plow_attention_n_head", shape.n_head),
                    ("plow_attention_n_kv_head", shape.n_kv_head),
                    ("plow_attention_global", 1),
                    ("plow_attention_nsplit", 1),
                    ("plow_attention_direct_entry", 1),
                    ("plow_attention_score_swizzle", 1),
                    ("plow_attention_tma_desc", 1),
                ] {
                    if be.module_global_u32(&module, name)? != Some(value) {
                        return Err(RuntimeError::Rejected(
                            "HD512 px4 BQ64 role has incompatible fixed geometry".into(),
                        ));
                    }
                }
            }
            be.set_max_dynamic_smem(function, smem)?;
            let direct_hd512 = if id == plow_asset::segment_roles::PREFILL_ATTENTION_HD512_PX4_BQ64
            {
                let direct = be.get_function(&module, "plow_sm90a_pfattn_hd512_px4_bq64_direct")?;
                be.set_max_dynamic_smem(direct, smem)?;
                let direct_capacity =
                    be.occupancy_blocks_per_sm(direct, block, smem as usize)? * be.sm_count();
                if direct_capacity != blob.n_cu {
                    return Err(RuntimeError::Rejected(
                        "HD512 px4 direct role occupancy must equal packet grid".into(),
                    ));
                }
                Some(direct)
            } else {
                None
            };
            let direct_hd256_gqa2 =
                if id == plow_asset::segment_roles::PREFILL_ATTENTION_HD256_GQA2_BKV32 {
                    let direct =
                        be.get_function(&module, "plow_sm90a_pfattn_hd256_gqa2_bkv32_direct")?;
                    be.set_max_dynamic_smem(direct, smem)?;
                    let direct_capacity =
                        be.occupancy_blocks_per_sm(direct, block, smem as usize)? * be.sm_count();
                    if direct_capacity != blob.n_cu {
                        return Err(RuntimeError::Rejected(
                            "paired-GQA2 HD256 direct role occupancy must equal packet grid".into(),
                        ));
                    }
                    Some(direct)
                } else {
                    None
                };
            let direct_w8a8_glu = if id == plow_asset::segment_roles::W8A8_PREFILL_GEMM_GLU_GEMMA4 {
                let direct =
                    be.get_function(&module, "plow_sm90a_pfgemm_glu_w8a8_gemma4_direct")?;
                be.set_max_dynamic_smem(direct, smem)?;
                let direct_capacity =
                    be.occupancy_blocks_per_sm(direct, block, smem as usize)? * be.sm_count();
                if direct_capacity != blob.n_cu {
                    return Err(RuntimeError::Rejected(
                        "Gemma-4 W8A8 GLU direct role occupancy must equal packet grid".into(),
                    ));
                }
                Some(direct)
            } else {
                None
            };
            if id == plow_asset::segment_roles::GEMV_CTA512 && smem != 65536 {
                return Err(RuntimeError::Rejected(
                    "GEMV512 role requires the full 64 KiB arena".into(),
                ));
            }
            let capacity =
                be.occupancy_blocks_per_sm(function, block, smem as usize)? * be.sm_count();
            let role_grid = if id == plow_asset::segment_roles::MXFP4_MOE {
                let multiplier = be
                    .module_global_u32(&module, "plow_mxfp4_moe_ctas_per_sm")?
                    .filter(|&value| value == 4)
                    .ok_or_else(|| {
                        RuntimeError::Rejected("MXFP4 MoE role lacks CTA capability".into())
                    })?;
                grid.checked_mul(multiplier)
                    .ok_or_else(|| RuntimeError::Rejected("MXFP4 MoE role grid overflows".into()))?
            } else if id == plow_asset::segment_roles::GEMV_CTA512
                || plow_asset::segment_roles::is_projection(id)
            {
                grid
            } else {
                blob.n_cu
            };
            if (id == plow_asset::segment_roles::GEMV_CTA512 && capacity < grid)
                || (id == plow_asset::segment_roles::MXFP4_MOE && capacity < role_grid)
                || (!matches!(
                    id,
                    plow_asset::segment_roles::GEMV_CTA512
                        | plow_asset::segment_roles::MXFP4_MOE
                        | plow_asset::segment_roles::W8A16_PREFILL_M1
                ) && capacity != role_grid)
                || (id == plow_asset::segment_roles::W8A16_PREFILL_M1 && capacity < role_grid)
            {
                return Err(RuntimeError::Rejected(
                    "packet role occupancy must equal packet grid".into(),
                ));
            }
            packet_roles[id as usize - 1] = Some(PacketRole {
                function,
                direct_gen: None,
                direct_gen_scratch: None,
                media_span: false,
                direct_hd512,
                direct_hd256_gqa2,
                direct_w8a8_glu,
                grid: role_grid,
                smem,
                block,
                _module: module,
            });
        }

        let gdn_geom = prefill
            .iter()
            .flat_map(|p| p.qwen_segments.iter().flatten())
            .next()
            .map(|inst| (inst.i[1], inst.i[2]));
        let qwen_prefill = if let Some((hk, hv)) = gdn_geom {
            Some(
                crate::device::cuda::qwen_gdn::NativeGdn::load_with_geometry(
                    be.clone(),
                    assets_dir,
                    hk,
                    hv,
                )?,
            )
        } else {
            None
        };

        let recurrent_initstate = recurrent.as_ref().and_then(|r| r.initstate);
        // The GDN chain packs when its packet declares the gathered initial-state scratch.
        let qwen_packs = qwen_prefill.is_some() && recurrent_initstate.is_some();
        if let (Some(gdn), Some((_, stride))) = (qwen_prefill.as_ref(), recurrent_initstate) {
            let expected = gdn.state_bytes();
            if stride != expected {
                return Err(RuntimeError::Rejected(format!(
                    "packed GDN prefill initstate slot stride {stride} differs from the GDN library's {expected}"
                )));
            }
        }
        let recurrent_initstate = recurrent_initstate.map(|(handle, _)| handle);
        if qwen_packs && batch > crate::device::cuda::qwen_gdn::MAX_SEQS {
            return Err(RuntimeError::Rejected(format!(
                "packed GDN prefill takes at most {} requests per launch; the ladder tops at {batch} slots",
                crate::device::cuda::qwen_gdn::MAX_SEQS
            )));
        }

        // ---- Cross-request prefill mode (finalized once the prefill object is up) ----
        // A validated manifest selects its packet-defined chain without a runtime knob.
        let pf_batch: Option<PfBatch> = match (pf_bufs, pf_handles) {
            (Some((d_slot, d_req)), Some((h_slot, _, h_req_attn)))
                if f_pf.is_some() && !prefill.is_empty() =>
            {
                if (vmm.as_ref().is_some_and(|v| v.prefix_kv().is_some()) && !packed_prefix)
                    || (recurrent.is_some() && !qwen_packs)
                    || prefill.iter().any(|b| {
                        b.seg_class.len() < 2
                            || (!qwen_packs && b.qwen_segments.iter().any(Option::is_some))
                    })
                {
                    return Err(RuntimeError::Rejected("packed requests require complete direct-KV segmented chains and a compatible prefix layout".into()));
                }
                Some(PfBatch {
                    d_slot,
                    d_req,
                    d_req_attn: pf_req_attn.expect("allocated with pf_bufs"),
                    h_slot,
                    h_req_attn,
                    at_sites: Vec::new(),
                    slot_buf: vec![0; pf_max_t_blob],
                    req_buf: Vec::with_capacity(1 + 4 * dbatch_blob),
                    req_attn_buf: Vec::with_capacity(1 + 4 * dbatch_blob),
                    kvlen_buf: vec![0],
                    stage_buf: Vec::new(),
                })
            }
            (Some(_), _) => {
                return Err(RuntimeError::Rejected(
                    "packed prefill manifest requires a loaded prefill object and buckets".into(),
                ));
            }
            _ => None,
        };
        if let Some(ks) = packed_prefill.as_ref().and_then(|p| p.kv_scratch) {
            if pf_batch.is_none() {
                return Err(RuntimeError::Rejected(
                    "kv_scratch prefill packet requires packed prefill (pf_batch)".into(),
                ));
            }
            for b in &prefill {
                for (seg, sites) in b.segment_sites.iter().enumerate() {
                    let has_sliding_fa = sites.iter().any(|&(pc, _)| {
                        let inst = &b.h_inst[pc];
                        inst.op == DevOp::FlashPrefillFp8 as u16
                            && inst.i[5] > 0
                            && inst.fj[1] < max_ctx as u32
                    });
                    if !has_sliding_fa {
                        continue;
                    }
                    if sites.len() != 1 {
                        return Err(RuntimeError::Rejected(format!(
                            "kv_scratch sliding attention bucket {} seg {seg} must be a single-site segment (got {} sites)",
                            b.t,
                            sites.len()
                        )));
                    }
                    if b.lib_attention_segments
                        .get(seg)
                        .is_some_and(Option::is_some)
                        || b.attention_gemm_segments
                            .get(seg)
                            .is_some_and(Option::is_some)
                    {
                        return Err(RuntimeError::Rejected(format!(
                            "kv_scratch sliding attention bucket {} seg {seg} cannot route via library/GEMM attention",
                            b.t
                        )));
                    }
                    let role = packet_role_index(&b.packet_segment_roles, seg)
                        .and_then(|idx| packet_roles[idx].as_ref());
                    let ok = role.is_some_and(|r| {
                        r.direct_gen_scratch.is_some()
                            && r.direct_gen
                                .is_some_and(|(_, hd, fp8, _)| fp8 && hd == ks.hd)
                    });
                    if !ok {
                        return Err(RuntimeError::Rejected(format!(
                            "kv_scratch sliding attention bucket {} seg {seg} requires generated FP8-KV scratch role (plow_kv_scratch_abi = 1)",
                            b.t
                        )));
                    }
                }
            }
        }
        if let Some(tm) = load_tim.as_mut() {
            let ms = t_pf.elapsed().as_secs_f64() * 1e3;
            tm.prefill_ms = ms;
            tm.spans
                .push(("prefill_load".into(), pf_t0, tm.ms_since_t0()));
            tm.log_stage("prefill_load", sys_pf, std::time::SystemTime::now(), ms);
        }

        tracing::info!(
            pkt = %pkt.display(),
            grid,
            weights_gib = wb as f64 / (1u64 << 30) as f64,
            kv_gib = kvb as f64 / (1u64 << 30) as f64,
            n_weights = nw,
            vocab,
            max_ctx,
            batch,
            prefill_buckets = prefill.len(),
            stop_ids = ?stop_ids,
            vmm_prefix = vmm.as_ref().is_some_and(|v| v.prefix_kv().is_some()),
            vmm_live = vmm.as_ref().is_some_and(|v| v.prefix_kv().is_none()),
            elapsed_s = t0.elapsed().as_secs_f32(),
            // Was a hardcoded "sm_120" from the sm120-only era. On a Hopper card it
            // printed sm_120 while running the sm90a object, which reads as a
            // wrong-profile bug during exactly the kind of bring-up that needs this
            // line to be trustworthy. Report the profile actually selected.
            interp = profile.tag,
            "GPU engine loaded (decode program)"
        );

        let t_final = std::time::Instant::now();
        let final_t0 = load_tim.as_ref().map(|t| t.ms_since_t0()).unwrap_or(0.0);
        let sys_final = std::time::SystemTime::now();

        let pf_max_t = prefill.last().map_or(0, |b| b.t as usize);

        // The engine's ordered device queue + pinned per-step staging + the
        // flag-gated (`--step-time` / PLOW_STEP_TIME=1) CUDA-event timing
        // (plan stage 1: async submission path).
        let stage = StepStage::new(&be, batch, recurrent.is_some())?;
        let h2d_ev = be.event_create(false)?;
        let timing = match crate::config::RuntimeConfig::get().nv.step_time {
            true => Some(StepTiming::new(&be)?),
            false => None,
        };
        let mixed_step = mixed_packet
            .map(|packet| {
                if recurrent.is_some() {
                    return Err(RuntimeError::Rejected(
                        "mixed dense step does not support recurrent state".into(),
                    ));
                }
                mixed_step::MixedCudaStep::load(&be, packet, &blob, &devp, d_tens.base, batch)
            })
            .transpose()?;

        // ---- device stochastic sampler (PLOW_DEV_SAMPLE=1; plan stage 4) ----
        // Loads a `plow_sample` cubin and allocates its per-slot param + [B][V]
        // scratch buffers. Absent flag/cubin → host sampling (unchanged).
        let sampler = Self::sampler_bringup(&be, assets_dir, batch, vocab).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "device sampler disabled — host sampling");
            None
        });
        // Stage 5: bounded device multi-step. Requires the KV write row to come
        // from device `pos` (no per-step host patch — the thing multi-step
        // removes). True for B>1 (the kernel uses n_batch_kv from pos[b], and
        // step_slots never patches i[3] there) and for B==1 only when the
        // dynamic-kvrow arm fired (the local `kvrow` was cleared above). A B==1
        // legacy cubin still host-patches i[3] each step, so multi-step is off.
        let dyn_kvrow = batch > 1 || kvrow.is_empty();
        let ple = if t_ple_emb.is_some() {
            let table = crate::text::qwen4_ple::Qwen4PleTable::load_from_dir(checkpoint_dir)?
                .ok_or_else(|| {
                    RuntimeError::Rejected(
                        "packet declares in.ple_emb but checkpoint has no ple_layer_ids".into(),
                    )
                })?;
            Some(crate::text::qwen4_ple::Qwen4PleState::new(
                std::sync::Arc::new(table),
                batch,
            ))
        } else {
            None
        };

        // The lookahead pipeline needs exactly what the K-step quantum needs, and replaces it.
        // PLE requires host-side N-gram gather for each generated token, so disable device multistep/pipeline.
        let pipeline = RuntimeConfig::get().nv.decode_pipeline != Some(false)
            && !multistep_disabled_by_decode
            && t_ple_emb.is_none();
        let multistep_k = if t_ple_emb.is_some() {
            0
        } else if pipeline {
            effective_multistep.max(2)
        } else {
            effective_multistep
        };
        let multistep =
            Self::multistep_bringup(&be, assets_dir, batch, dyn_kvrow, multistep_k, !pipeline)
                .unwrap_or_else(|e| {
                    tracing::warn!(error = %e, "multi-step disabled");
                    None
                });
        let pipe = match (&multistep, pipeline) {
            (Some(_), true) => {
                tracing::info!("lookahead decode pipeline enabled");
                Some(DecodePipe::new(&be, batch)?)
            }
            _ => None,
        };

        if let Some(tm) = load_tim.as_mut() {
            let ms = t_final.elapsed().as_secs_f64() * 1e3;
            tm.final_init_ms = ms;
            tm.spans
                .push(("final_init".into(), final_t0, tm.ms_since_t0()));
            tm.log_stage("final_init", sys_final, std::time::SystemTime::now(), ms);
            let total = t0.elapsed().as_secs_f64() * 1e3;
            tm.print_summary(total);
            tm.print_flame(total);
        }

        // Prefix cache: evict on real device pressure (`cuMemGetInfo`), not the static budget.
        // The floor is 2% of the device, at most half of what is free after load; a card the
        // rings nearly fill (26B: 5 GiB) keeps an eighth of it instead.
        let blocks = vmm.as_ref().and_then(|v| v.blocks.clone());
        let mut cache_floor = 0;
        let mut store_floor_band = None;
        let mut auto_nominal_slots = None;
        if let Ok((free, total)) = be.mem_info() {
            let config = crate::config::RuntimeConfig::get();
            let ring_charge = vmm
                .as_ref()
                .and_then(|v| v.rings.as_ref())
                .map(|r| r.slot_charge())
                .unwrap_or(0);
            let packet_batch = vmm
                .as_ref()
                .and_then(|v| v.rings.as_ref())
                .map(|r| r.slots() as u32)
                .unwrap_or(batch as u32);
            let budget = crate::memory::budget::GpuMemoryBudget::compute(
                crate::memory::budget::GpuMemoryBudgetParams {
                    total_bytes: total,
                    free_bytes: free,
                    packet_batch,
                    ring_slot_charge: ring_charge,
                    config,
                },
            );
            let prefix_reuse = vmm
                .as_ref()
                .and_then(|v| v.kv.as_ref())
                .is_some_and(|kv| kv.prefix_reuse());
            let host_cap_bytes = blocks.as_ref().map_or(0, |b| b.host_cap()).max(
                vmm.as_ref()
                    .and_then(|v| v.kv.as_ref())
                    .map_or(0, |kv| kv.stats().host_capacity_bytes),
            );
            let request_bytes = kv_row_charge(vmm.as_ref(), &blob, max_ctx, batch)
                .map(|(_, _, req)| req)
                .unwrap_or(ring_charge);
            auto_nominal_slots =
                budget.auto_nominal_slots(prefix_reuse, host_cap_bytes, request_bytes);
            if let Some(slots) = auto_nominal_slots {
                tracing::info!(
                    auto_nominal_slots = slots,
                    host_cap_mib = host_cap_bytes >> 20,
                    ring_mib = ring_charge >> 20,
                    request_mib = request_bytes >> 20,
                    usable_room_mib = budget.usable_room_bytes >> 20,
                    "vmm prefix: memory-derived nominal concurrency ceiling"
                );
            }

            if let Some(kv) = vmm
                .as_mut()
                .and_then(|v| v.kv.as_mut())
                .filter(|kv| kv.prefix_reuse())
            {
                if budget.floor_bytes > 0 {
                    kv.enable_pressure_eviction(budget.floor_bytes);
                    cache_floor = budget.floor_bytes;
                    let cache_cap = config.prefix_cache_cap_bytes(total);
                    tracing::info!(
                        floor_mib = budget.floor_bytes >> 20,
                        free_mib = free >> 20,
                        cache_cap_mib = cache_cap >> 20,
                        "vmm prefix cache: pressure eviction armed (static cap is the fallback)"
                    );
                    // The store may reserve what the pool could have grown to; pressure
                    // shrinks it below that when the rings grow.
                    if let (0, Some(bs)) = (cache_cap, blocks.as_ref()) {
                        bs.set_device_cap(budget.usable_room_bytes);
                        // Slot growth beyond the block pool creates blocks from free memory:
                        // the store stops a pool's worth above the floor so that does not
                        // trip the OOM path on every new slot.
                        bs.set_device_floor(budget.floor_bytes + (config.kv_pool_mib() << 20));
                        store_floor_band = Some(config.kv_pool_mib() << 20);
                    }
                }
            }

            // Parked ring units come out of the free memory the store grows into: bound idle
            // parked rings to the steady-state nominal slot budget so burst slots return their
            // physical memory to the prefix cache as soon as they drain.
            if let Some(rings) = vmm.as_mut().and_then(|v| v.rings.as_mut()) {
                let effective_park_slots = if config.decode_nominal_rung.is_none() {
                    budget
                        .ring_park_slots
                        .min(auto_nominal_slots.unwrap_or(u32::MAX))
                } else {
                    budget.ring_park_slots
                };
                let effective_park_bytes = effective_park_slots as u64 * rings.slot_charge();
                rings.set_park_cap(effective_park_bytes);
                tracing::info!(
                    park_slots = effective_park_slots,
                    slots = rings.slots(),
                    park_mib = effective_park_bytes >> 20,
                    store_cap_mib = budget.usable_room_bytes >> 20,
                    "vmm prefix: live ring park bounded by the block store"
                );
            }
        } else if let Some(rings) = vmm.as_mut().and_then(|v| v.rings.as_mut()) {
            let config = crate::config::RuntimeConfig::get();
            let max_park = config.decode_max_rung.unwrap_or(rings.slots() as u32) as u64;
            let park_slots = (rings.slots() as u64).min(max_park);
            rings.set_park_cap(park_slots * rings.slot_charge());
            tracing::info!(
                park_slots,
                slots = rings.slots(),
                park_mib = (park_slots * rings.slot_charge()) >> 20,
                "vmm prefix: live ring park unbounded (no pressure-sized block store)"
            );
        }
        if let Some(v) = vmm.as_ref() {
            prefix::trace_init(v);
        }
        let kv_admission = be.mem_info().ok().and_then(|(free, total)| {
            let (per_token, block_rows, request_bytes) =
                kv_row_charge(vmm.as_ref(), &blob, max_ctx, batch)?;
            let budget = crate::config::RuntimeConfig::get().kv_admit_budget(free, total);
            let reserve = free.saturating_sub(budget);
            tracing::info!(
                per_token,
                block_rows,
                request_mib = request_bytes >> 20,
                free_gib = free as f64 / (1u64 << 30) as f64,
                budget_gib = budget as f64 / (1u64 << 30) as f64,
                reserve_mib = reserve >> 20,
                max_rows = budget / per_token,
                "CUDA KV admission budget"
            );
            let linear = crate::sched::admission::KvBudget::linear(per_token, budget)
                .with_request_bytes(request_bytes);
            let budget = match block_rows {
                Some(block_rows) => linear
                    .with_block_groups(&[(block_rows, block_rows.saturating_mul(per_token))])
                    .unwrap_or(linear),
                None => linear,
            };
            Some((budget, reserve))
        });
        let (kv_admission, kv_admit_reserve) = match kv_admission {
            Some((budget, reserve)) => (Some(budget), reserve),
            None => (None, 0),
        };

        let spec = spec::SpecRt::load(
            &be,
            blob.tensors.iter().position(|t| t.name == "in.rowslot"),
            row_slot_obj || row_slot_twin.is_some(),
            batch,
            &blob.decode_progs(),
        )?;
        let mut kv_image = live_kv_manifest
            .clone()
            .or_else(|| blob.with_packet_view(plow_asset::live_kv::emit).ok());
        // Images pack caches in layer order whatever order the packet declares them in.
        if let Some(m) = kv_image.as_mut() {
            if blob
                .with_packet_view(|p| plow_asset::kv_image::canonical_order(p, m))
                .is_err()
            {
                kv_image = None;
            }
        }
        let kv_image_key = kv_image.as_ref().and_then(|m| {
            blob.with_packet_view(|p| plow_asset::kv_image::derive(p, m, String::new()))
                .ok()
                .map(|h| h.digest())
        });
        let resume_ring_slack = kv_image.clone().and_then(|m| {
            m.caches
                .iter()
                .filter(|c| c.window > 0)
                .map(|c| c.stride.saturating_sub(c.window))
                .min()
        });
        let blob = Arc::new(blob);
        let ple_stage = match &ple {
            Some(p) => Some(PleStage::new(
                &be,
                pf_max_t.max(batch) * p.table.embed_dim * 2,
            )?),
            None => None,
        };
        let pf_stage = PfStageRing::new(&be, (pf_max_t * 16 + 4096).max(65536))?;
        let mut engine = GpuEngine {
            be,
            f,
            grid,
            smem,
            smem_narrow,
            stream,
            module,
            f_pf,
            seg_pf,
            qwen_prefill,
            ple,
            t_ple_emb,
            ple_stage,
            mm_spans: false,
            encoder: false,
            packet_roles,
            cublaslt_decode,
            cublaslt_decode_graph: None,
            cublaslt_decode_capture: (!decode_packet_roles.is_empty()
                || cublaslt_enabled
                || moe_lt_routed)
                && !(gen_routed_widest && !gen_decode_launch.as_ref().is_some_and(|l| l.pinned())),
            moe_lt_decode: moe_lt_routed,
            routed_decode: routed_widest,
            _routed_object: routed_decode,
            gemv_wide: wide_object(blob.decode_progs().last().map_or(1, |g| g.t as usize)),
            gemv_wide_modules: [
                gemv_wide.as_ref().map(|(_, (_, full))| Arc::clone(full)),
                gemv_wide64.as_ref().map(|(_, full)| Arc::clone(full)),
            ],
            depth_gw: gemv_wide
                .as_ref()
                .map(|(min_rows, (_, full))| (*min_rows, Arc::clone(full))),
            decode_packet_roles,
            seg_graphs: std::collections::HashMap::new(),
            smem_pf,
            grid_pf,
            prefill,
            module_pf,
            sampler,
            multistep,
            pipe,
            h_inst: insts,
            decode_rungs,
            decode_contexts,
            kvrow,
            kvrow_lo: lo,
            kvrow_hi: hi,
            nv_nsplit,
            ctr_bytes,
            cursor_bytes,
            devp,
            handoff_shared,
            _weight_slab: Arc::new(weight_slab),
            d_inst,
            _ctr_block: ctr_block,
            d_ctr,
            _d_gq_cursor: d_gq_cursor,
            d_tens,
            d_tens_slots,
            d_tens_pf,
            _tensor_bindings: tensor_bindings,
            _kv_tmap_slots: kv_tmap_slots,
            _tables: vec![
                d_stream,
                d_sofs,
                d_slen,
                d_waits,
                d_succs,
                d_gq_stream,
                d_gq_seg,
            ],
            kernarg,
            t_ids,
            t_pos,
            t_kvlen,
            t_logits,
            recurrent,
            tensor_names: blob.tensors.iter().map(|t| t.name.clone()).collect(),
            vocab,
            max_ctx,
            batch,
            pos: vec![0; batch],
            vmm_attached: vec![0; batch],
            resume_rows: vec![0; batch],
            slot_prefixes: prefix::SlotPrefixes::new(batch),
            kv_image,
            kv_image_key,
            rewind_snapshots: (0..batch).map(|_| None).collect(),
            resume_ring_slack,
            vmm_active: vec![false; batch],
            packed_admission: vec![PackedAdmission::Pending; batch],
            kv_admission_epoch: 0,
            kv_pressure_events: 0,
            seq_tokens: vec![Vec::new(); batch],
            speech_identities: prefix::SpeechIdentities::new(vocab),
            speech_prefix: vec![None; batch],
            staged_speech_prefix: vec![None; batch],
            staged_prefix: vec![None; batch],
            prefix_attach_off: vec![false; batch],
            prefix_needs_row_keys: blob.tensors.iter().any(|t| t.name == "in.encoder_overlay"),
            publish_off: vec![false; batch],
            session_end: vec![false; batch],
            disconnected: vec![false; batch],
            dump_kv_geo: RuntimeConfig::get()
                .nv
                .nv_dump_kv
                .as_ref()
                .and(serve.manifest.kv.clone()),
            kv_geo: serve.manifest.kv.clone(),
            window_open: false,
            drain_before_unmap: false,
            deferred_attach: Vec::new(),
            window_event: None,
            step_events: None,
            stop_ids: std::sync::Arc::new(stop_ids),
            logits_raw: Vec::new(),
            stage,
            h2d_ev,
            pf_ids: vec![0i32; pf_max_t],
            pf_pos: vec![0i32; pf_max_t],
            pf_stage,
            logits_f32: Vec::new(),
            timing,
            vmm,
            pf_batch,
            prefill_turn: 0,
            packed_prefill,
            packed_terminal: None,
            terminal_lt,
            shared_tail: None,
            pf_seg_window: None,
            pf_seg_prefix: false,
            attention_gemm,
            lib_attention,
            lib_attention_routed: false,
            attention_requests: Vec::new(),
            recurrent_initstate,
            recurrent_packs: qwen_packs,
            qwen_pack: Vec::new(),
            mixed_step,
            row_decode: None,
            token_batch: None,
            riders: None,
            gen_decode,
            gen_decode_launch,
            state_copy: None,
            gdn_ride: None,
            pf_riders: 0,
            qwen_ride: 0,
            kv_admission,
            kv_admit_reserve,
            auto_nominal_slots,
            kv_budget_cap: None,
            solo_ring_retention: None,
            kv_row_zero_bytes: 0,
            cache_floor,
            store_floor_band,
            kv_row_bytes: blob
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("kv."))
                .map(|t| t.bytes)
                .sum::<u64>()
                .checked_div(batch as u64 * (blob.tensors[t_pos].bytes / 4))
                .unwrap_or(0),
            slot_generations: vec![0; batch],
            fish: None,
            talker_pdl: None,
            buckets: Default::default(),
            decode_extent: 0,
            prefill_family: crate::obs::bucket::Family::Prefill,
            pf_terminal_row: 0,
            spec,
            spec_draft: None,
            row_slot_twin,
            span_launch: false,
            tb_verdicts: Vec::new(),
            tb_launched: false,
            kv_hw: vec![0; batch],
            debug_min_rows: 0,
            debug_nsplit_kvlen: None,
            rank_bind,
            checkpoint_dir: checkpoint_dir.to_path_buf(),
            assets_dir: assets_dir.to_path_buf(),
            blob: Arc::clone(&blob),
            derived_weights,
            tp_declared_shards: tp_shards.as_ref().map(|(.., decl, _)| decl.clone()),
            hibernated: false,
        };
        engine.spec_upload_identity()?;
        engine.mm_spans = engine.handle_of("act.mm_span").is_some();
        engine.encoder = engine.handle_of("act.enc_out").is_some();
        engine.packed_terminal = packed_terminal::PackedTerminal::load(&engine)?;
        if blob.reserved_metadata(raw, "block.json")?.is_none()
            && blob.tp.is_none_or(|t| t.n_gpu <= 1)
        {
            let nv = &crate::config::RuntimeConfig::get().nv;
            let pdl_mod = if nv.depth_pdl || nv.talker_pdl {
                pdl_common::PdlModule::try_load(&engine.be, assets_dir)?
            } else {
                None
            };
            engine.fish = fish_depth::FishDepth::load_if_present(
                &mut engine,
                &blob,
                &raw,
                assets_dir,
                pdl_mod.as_ref(),
            )?;
            if engine.fish.is_some() {
                let kv_ilv = live_kv_manifest
                    .as_ref()
                    .is_some_and(|m| m.full_rows_interleaved() == Some(true));
                let talker_lt = engine.terminal_lt.clone().or_else(|| {
                    crate::device::cuda::lt::Lt::load(&engine.be, Some(assets_dir)).ok()
                });
                engine.talker_pdl = talker_pdl::TalkerPdl::try_load(
                    &engine.be,
                    &engine.devp,
                    &blob,
                    kv_ilv,
                    engine.batch,
                    pdl_mod.as_ref(),
                    talker_lt,
                    engine.fish_needs_backbone_logits(),
                )?;
            }
        } else if blob.reserved_metadata(raw, "block.json")?.is_none() {
            engine.fish =
                fish_depth::FishDepth::load_if_present(&mut engine, &blob, &raw, assets_dir, None)?;
        }
        if engine.handoff_shared.is_none() {
            engine.depth_calibrate()?;
        }
        engine.speech_identities = prefix::SpeechIdentities::new(engine.token_input_vocab());
        engine.shared_tail =
            shared_tail::SharedTail::load(&engine, &blob, kv_shared_tail_metadata.as_ref())?;
        engine.row_decode = row_decode::RowDecode::load(&engine, &blob, raw, assets_dir)?;
        if token_batch::CudaTokenBatch::eligible(&engine) {
            engine.riders = riders::Riders::load(&engine, &blob)?;
            engine.token_batch = token_batch::CudaTokenBatch::load(&engine);
            if engine.token_batch.is_none() {
                engine.riders = None;
            }
        }
        if engine.recurrent_initstate.is_some() {
            let profile = interpreter_profile(engine.be.compute_capability());
            engine.state_copy = profile.and_then(|p| {
                engine
                    .be
                    .get_function(&engine.module, &format!("plow_{}_state_copy", p.tag))
                    .ok()
            });
            engine.gdn_ride = profile.and_then(|p| {
                let f = engine
                    .be
                    .get_function(&engine.module, &format!("plow_{}_gdn_ride", p.tag))
                    .ok()?;
                let per_sm = engine
                    .be
                    .occupancy_blocks_per_sm(f, BLOCK, GDN_RIDE_SMEM as usize)
                    .unwrap_or(1)
                    .max(1);
                Some((f, per_sm * engine.be.sm_count()))
            });
            tracing::info!(
                route = "packed-gdn-state-copy",
                ready = engine.state_copy.is_some(),
                ride = engine.gdn_ride.is_some(),
                "packed GDN state gather/scatter and rider step kernels"
            );
        }
        tracing::info!(
            route = "unified-token-batch",
            backend = "cuda",
            ready = engine.token_batch_enabled(),
            fires = false,
            reason = if engine.token_batch_enabled() {
                "packed-prefill and compact-output capabilities loaded"
            } else {
                "unsupported device, model, object or execution mode; using ordinary execution"
            },
            "token-batch route status"
        );
        if engine.cublaslt_decode_capture {
            engine.capture_decode_graph()?;
        }
        if !engine.prefill.is_empty() && config.nv.pf_seg_graph && !config.nv.pf_seg_time {
            let tables: Vec<u64> = std::iter::once(engine.d_tens.base)
                .chain(engine.d_tens_pf.as_ref().map(|m| m.base))
                .collect();
            let t_warmup = std::time::Instant::now();
            // Routed buckets (attention-GEMM segments) are warmed too: the route only fires
            // for a slice >= pf_attn_gemm_min_rows, so a pack of short slices in a >= 1024-row
            // bucket takes the graph, and capturing it on first use cost 23 ms each on the
            // first C16 burst (12B 128/C16: buckets 1024 and 1088 inside the P99 wave).
            for bi in 0..engine.prefill.len() {
                if engine.packed_prefill.is_some() && engine.pf_batch.is_some() {
                    engine.ensure_batch_patch(bi)?;
                }
                if uses_segmented_prefill(
                    engine.seg_pf.is_some(),
                    false,
                    engine.prefill[bi].seg_class.len(),
                    &engine.prefill[bi].packet_segment_roles,
                ) {
                    for &tensors in &tables {
                        let mut arg = engine.prefill[bi].kernarg;
                        arg.tensors = tensors;
                        if let Err(e) = engine.warm_seg_graphs(bi, &arg) {
                            tracing::warn!(
                                error = %e,
                                bucket = bi,
                                "prefill seg graph warmup failed"
                            );
                            break;
                        }
                    }
                }
            }
            tracing::info!(
                buckets = engine.prefill.len(),
                tables = tables.len(),
                graphs = engine.seg_graphs.len(),
                elapsed_ms = t_warmup.elapsed().as_millis(),
                "prefill seg graphs warmed up"
            );
        }
        if config.nv.pf_seg_graph && config.nv.gdn_pf_graph && !config.nv.pf_seg_time {
            let t_warmup = std::time::Instant::now();
            match engine.warm_qwen_seg_graphs() {
                Ok(0) => {}
                Ok(pieces) => tracing::info!(
                    pieces,
                    elapsed_ms = t_warmup.elapsed().as_millis(),
                    "qwen chain graph pieces warmed up"
                ),
                Err(e) => tracing::warn!(error = %e, "qwen chain graph warmup failed"),
            }
        }
        // Prefix-cache admission maps every slot's first block column on the first request
        // (wider decode rungs write idle rows at position 0). Mapped here instead, after the
        // admission budget and store cap are sized as before, the planner's load measurement
        // includes it: 2 x Gemma-4-E4B (4 GiB each, 128 slots) was admitted on a measurement
        // without it and both engines ran out of device memory on first use.
        // Clamped to `decode_max_rung` since wider decode rungs never run past the max rung.
        if let Some(v) = engine.vmm.as_ref().filter(|v| v.prefix_kv().is_some()) {
            let max_slots = config.decode_max_rung.map_or(engine.vmm_active.len(), |r| {
                (r as usize).min(engine.vmm_active.len())
            });
            for b in 0..max_slots {
                v.ensure_rows(b, 1)?;
            }
        }
        engine.kv_row_zero_bytes = engine.kv_live_held();
        Ok(engine)
    }

    /// Refuse a specialised interpreter object paired with a different packet.
    ///
    /// The object stamps `plow_packet_hash_{lo,hi}` (interp_sm120.cu, next to
    /// `plow_arena_bytes`) ONLY when it was built from one packet's `build.json`
    /// — a general object, with every arm compiled, carries no stamp and pairs
    /// with anything, so every asset shipped today is unaffected.
    ///
    /// The expected value is read from `<assets>/build.json`, which `plowc`
    /// writes beside `model.pkt` from the very programs it serialized. No hashing
    /// happens here on purpose: recomputing it would be a second implementation of
    /// the rule and could disagree with the first, which is exactly the class of
    /// bug this check exists to end.
    ///
    /// FAILURE IS FATAL, not a warning. A stamped object is missing arms; running
    /// it against the wrong packet does not degrade, it traps mid-serve.
    pub(super) fn check_packet_pairing(
        be: &Arc<CudaBackend>,
        module: &Module,
        assets_dir: &Path,
    ) -> Result<()> {
        Self::check_packet_pairing_suffix(be, module, assets_dir, "")
    }

    pub(super) fn check_packet_pairing_suffix(
        be: &Arc<CudaBackend>,
        module: &Module,
        assets_dir: &Path,
        suffix: &str,
    ) -> Result<()> {
        let lo_name = format!("plow_packet_hash_lo{suffix}");
        let hi_name = format!("plow_packet_hash_hi{suffix}");
        let (lo, hi) = (
            be.module_global_u32(module, &lo_name)?,
            be.module_global_u32(module, &hi_name)?,
        );
        let (Some(lo), Some(hi)) = (lo, hi) else {
            // Unstamped ⇒ a general object. Nothing to check.
            return Ok(());
        };
        let stamped = ((hi as u64) << 32) | lo as u64;

        let mpath = assets_dir.join(crate::asset::packet_image::BUILD_FILE);
        let manifest = crate::asset::packet_image::BuildInfo::read(&mpath)?.ok_or_else(|| {
            RuntimeError::Io {
                path: mpath.clone(),
                source: std::io::ErrorKind::NotFound.into(),
            }
        })?;
        let want = manifest.pairing_hash().ok_or_else(|| {
            RuntimeError::Device(format!(
                "the interpreter object is SPECIALISED (packet hash \
                     0x{stamped:016x}) but {} has no `pairing.hash` — it was written \
                     by an older plowc. Rebuild the packet, or serve a general \
                     interpreter object (one built without -DPLOW_CONFIG).",
                mpath.display()
            ))
        })?;
        if want != stamped {
            // Name what differs, not just that something does: the arm set and the
            // rule-derived constants are the two things the hash covers.
            let arms = manifest.union_len();
            return Err(RuntimeError::Device(format!(
                "packet/interpreter MISMATCH: the loaded cubin was specialised for \
                 packet 0x{stamped:016x}, but the packet in {} is 0x{want:016x} \
                 ({arms} arms, tuning {}). A specialised object carries ONLY that \
                 packet's op arms, so running this pair would trap mid-serve on the \
                 first bucket needing a dropped arm. Rebuild the cubin from this \
                 packet's build.json (plowc --emit devblob+cubin), or serve a \
                 general object built without -DPLOW_CONFIG.",
                assets_dir.display(),
                manifest
                    .tuning
                    .as_ref()
                    .map(|t| t.to_string())
                    .unwrap_or_default(),
            ))
            .into());
        }
        tracing::info!(
            packet_hash = format!("0x{stamped:016x}"),
            "specialised interpreter paired"
        );
        Ok(())
    }

    /// Bring up the device sampler when `--dev-sample 1` / `PLOW_DEV_SAMPLE=1`
    /// and a `plow_sample` cubin is found (`--nv-cubin-sample` /
    /// `PLOW_NV_CUBIN_SAMPLE`, else `<assets>/sample_sm120.cubin`).
    /// Any missing piece returns `Ok(None)` (host sampling). The `[B][V]` f32
    /// scratch is the only sizeable allocation (~1 MiB per slot per 256k vocab).
    pub(super) fn sampler_bringup(
        be: &Arc<CudaBackend>,
        assets_dir: &Path,
        batch: usize,
        vocab: usize,
    ) -> Result<Option<Sampler>> {
        // DEFAULT ON (`PLOW_DEV_SAMPLE=0` opts out). Host sampling costs a
        // per-token round trip that dominates the step at batch: measured on
        // Gemma-4-12B/RTX 5090 at B=16, 83.6 ms of host gap against a 41.0 ms
        // kernel. Device sampling + `PLOW_MULTISTEP` together took that blob
        // 102.74 -> 185.60 tok/s (1.74x). Every failure path below already
        // degrades to host sampling, so defaulting on cannot break a bundle
        // that lacks the cubin. See perf-data/gemma4-12b-sm120-serving.md.
        let rt = crate::config::RuntimeConfig::get();
        let explicit = rt.nv_dev_sample();
        if explicit.as_deref() == Some("0") {
            return Ok(None);
        }
        let cubin = rt
            .nv_cubin_sample()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| assets_dir.join("sample_sm120.cubin"));
        if !cubin.is_file() {
            // Only a warning when the operator ASKED for it; on the default
            // path a bundle without the cubin is an ordinary host-sampling
            // deployment, not a misconfiguration.
            if explicit.is_some() {
                tracing::warn!(cubin = %cubin.display(), "PLOW_DEV_SAMPLE set but no sampler cubin");
            } else {
                tracing::debug!(cubin = %cubin.display(), "no sampler cubin — host sampling");
            }
            return Ok(None);
        }
        let image = std::fs::read(&cubin).map_err(|source| RuntimeError::Io {
            path: cubin.clone(),
            source,
        })?;
        let module = be.module_load(&image)?;
        let f = be.get_function(&module, "plow_sample")?;
        let threads = be
            .module_global_u32(&module, "plow_sample_threads")?
            .unwrap_or(256);
        let slab = (4 + SAMPLE_RNG_STEPS) * batch * 4;
        let params = be.host_alloc_pinned(slab)?;
        let d_params = be.alloc(0, slab as u64)?;
        let d_escratch = be.alloc(0, (batch * vocab * 4) as u64)?;
        let pen = match (
            be.get_function(&module, "plow_penalize"),
            be.get_function(&module, "plow_count"),
        ) {
            (Ok(f_pen), Ok(f_count)) => Some(PenSlab {
                f_pen,
                f_count,
                host: be.host_alloc_pinned(2 * batch * 4)?,
                dev: be.alloc(0, (2 * batch * 4) as u64)?,
                counts: None,
            }),
            _ => None,
        };
        let lp = match be.get_function(&module, "plow_logprob_stats") {
            Ok(f) => Some((f, be.alloc(0, (LOGPROB_STATS_MAX * 4) as u64)?)),
            Err(_) => None,
        };
        let lp_rows = match be.get_function(&module, "plow_logprob_stats_rows") {
            Ok(f) => Some(LpRows {
                f,
                req: be.host_alloc_pinned(batch * 3 * 4)?,
                d_req: be.alloc(0, (batch * 3 * 4) as u64)?,
                out: be.host_alloc_pinned(batch * LOGPROB_STATS_MAX * 4)?,
                d_out: be.alloc(0, (batch * LOGPROB_STATS_MAX * 4) as u64)?,
            }),
            Err(_) => None,
        };
        tracing::info!(cubin = %cubin.display(), penalty = pen.is_some(), "device sampler enabled (PLOW_DEV_SAMPLE=1)");
        Ok(Some(Sampler {
            f,
            _module: module,
            params,
            d_params,
            d_escratch,
            threads,
            batch,
            lp,
            lp_rows,
            pen,
        }))
    }

    /// Bring up bounded device multi-step (`--multistep K` /
    /// `PLOW_MULTISTEP=K`, K in [2,64];
    /// plan stage 5). Loads the `plow_advance` kernel from the sampler cubin
    /// and allocates the `[batch][K]` token ring + `[batch]` active-flag
    /// buffers. `Ok(None)` when the flag is unset, K is out of range, the
    /// cubin is absent, or the decode cubin is not dynamic-kvrow (multi-step
    /// needs device-owned pos).
    pub(super) fn multistep_bringup(
        be: &Arc<CudaBackend>,
        assets_dir: &Path,
        batch: usize,
        dyn_kvrow: bool,
        k: u32,
        k_step: bool,
    ) -> Result<Option<MultiStep>> {
        // DEFAULT ON at K=8 (`PLOW_MULTISTEP=0` or `=1` opts out). K=8 captures
        // nearly all of the win — measured 179.18 tok/s vs 185.60 at K=32, i.e.
        // the last 3.6% costs 4x the quantum. The quantum is also how far ahead
        // of the client the device runs, so a small K keeps streaming delivery
        // fine-grained and bounds work generated past a stop token; that is why
        // the default is not the throughput-optimal 32.
        //
        let rt = crate::config::RuntimeConfig::get();
        let k = k as usize;
        match k {
            0 | 1 => return Ok(None),
            2..=64 => {}
            _ => {
                tracing::warn!("PLOW_MULTISTEP out of range [2,64] — multi-step off");
                return Ok(None);
            }
        }
        if !dyn_kvrow {
            // Expected on a B=1 legacy cubin that host-patches the KV row, so
            // this is only noteworthy when the operator asked for multi-step.
            tracing::warn!(
                "PLOW_MULTISTEP ignored: decode cubin is not dynamic-kvrow (needs device pos)"
            );
            return Ok(None);
        }
        let cubin = rt
            .nv_cubin_sample()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| assets_dir.join("sample_sm120.cubin"));
        if !cubin.is_file() {
            tracing::debug!(cubin = %cubin.display(), "no sampler cubin — multi-step off");
            return Ok(None);
        }
        let image = std::fs::read(&cubin).map_err(|source| RuntimeError::Io {
            path: cubin.clone(),
            source,
        })?;
        let module = be.module_load(&image)?;
        let f_advance = be.get_function(&module, "plow_advance")?;
        let d_ring = be.alloc(0, (batch * k * 4) as u64)?;
        let ring_host = be.host_alloc_pinned(batch * k * 4)?;
        let d_fed = be.alloc(0, (batch * 4) as u64)?;
        let fed_host = be.host_alloc_pinned(batch * 4)?;
        if k_step {
            tracing::info!(
                quantum = k,
                "bounded device multi-step enabled (PLOW_MULTISTEP)"
            );
        }
        Ok(Some(MultiStep {
            f_advance,
            _module: module,
            quantum: k,
            k_step,
            d_ring,
            ring_host,
            d_fed,
            fed_host,
            step_done: [be.event_create(false)?, be.event_create(false)?],
        }))
    }
}
