use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
struct Arguments {
    tensors: [u64; 8],
    packed: u64,
    scales: u64,
}

struct Site {
    wide: KernelFn,
    quant: Option<KernelFn>,
    args: Arguments,
    consumer: usize,
    private: bool,
    residual: Option<(KernelFn, [u64; 5])>,
}

pub(in super::super) struct Adaptive {
    sites: HashMap<usize, Site>,
    private_handles: HashSet<usize>,
    access: std::cell::Cell<packet_rotary::ScratchAccess>,
    effects: Vec<Effects>,
    missing_after_full: HashSet<usize>,
    recovered: HashSet<usize>,
}

#[derive(Default)]
struct Effects {
    reads: HashSet<usize>,
    writes: HashSet<usize>,
}

fn recover_sequence(
    effects: &[Effects],
    programs: &[usize],
    missing: &HashSet<usize>,
    restored: &HashSet<usize>,
    capped: bool,
) -> Result<HashSet<usize>> {
    let mut restored = restored.clone();
    for &index in programs {
        let effect = &effects[index];
        if let Some(h) = effect
            .reads
            .iter()
            .find(|h| missing.contains(h) && !restored.contains(h))
        {
            return Err(RuntimeError::Rejected(format!(
                "program {index} needs elided adaptive scratch tensor {h}: rerun the uncapped prefix through its producer"
            )));
        }
        if !capped {
            restored.extend(&effect.writes);
        }
    }
    Ok(restored)
}

fn complete_store(d: &packet::dev::DevInst64, bytes: u64, promoted: bool) -> bool {
    use packet::dev::DevOp;
    let plain_rows = match DevOp::from_u16(d.op) {
        Some(DevOp::DenseGemmF32) => {
            d.i[3..] == [0, 0, 0, 0, 12] && d.t[3..] == [packet::dev::TENSOR_NONE16; 5]
        }
        Some(DevOp::LayerNormF32) => {
            matches!(
                d.i[2],
                0 | 1
                    | packet::dev::LAYER_NORM_F32_TREE3072
                    | packet::dev::LAYER_NORM_F32_WELFORD3072
            ) && d.i[3..] == [0; 5]
        }
        _ => false,
    };
    let row_write =
        plain_rows && u64::from(d.i[0]) * u64::from(d.i[1]) == bytes / 4 && bytes % 4 == 0;
    !d.t[1..].contains(&d.t[0])
        && (row_write
            || (d.op == DevOp::ScaledAddF32 as u16 && promoted && u64::from(d.i[0]) * 4 == bytes)
            || overwrites_private_tensor(d, bytes))
}

fn dead_after_projection<'a>(
    following: impl Iterator<Item = (usize, &'a packet::dev::DevInst64)>,
    q: usize,
    parts: usize,
    handles: [u16; 4],
    size: impl Fn(u16) -> u64,
    promoted_output: impl Fn(usize, u16) -> bool,
) -> bool {
    use packet::dev::DevOp;
    let mut pending = handles.map(Some);
    for (i, d) in following {
        if !packet::dev::explicit_image_tensor_access(d.op) {
            return false;
        }
        for h in &mut pending {
            let Some(id) = *h else {
                continue;
            };
            if !d.t.contains(&id) {
                continue;
            }
            if id == handles[3]
                && (q..=q + 2 * (parts - 1)).step_by(2).any(|r| r == i)
                && d.op == DevOp::DenseGemmF32 as u16
                && d.t[1] == id
                && d.t[0] != id
                && !d.t[2..].contains(&id)
            {
                continue;
            }
            if id == handles[3] && i <= q + 2 * (parts - 1) {
                return false;
            }
            if d.t[0] != id || !complete_store(d, size(id), promoted_output(i, id)) {
                return false;
            }
            *h = None;
        }
        if pending.iter().all(Option::is_none) {
            return true;
        }
    }
    true
}

impl Adaptive {
    pub(super) fn load(
        be: &CudaBackend,
        module: &Module,
        blob: &DevBlob,
        programs: &[Program],
        asset: &crate::exec::packet_runtime::PacketAsset,
        unaliased: Option<&[DeviceMem]>,
        shapes: &HashMap<usize, packet::dev::LayerMod3072>,
        groups: &[RowGroup],
    ) -> Result<Option<Self>> {
        let Some(tensors) = unaliased.filter(|_| !shapes.is_empty()) else {
            return Ok(None);
        };
        let kernel = |marker: &str, symbol: &str, version| -> Result<Option<KernelFn>> {
            if be.module_global_u32(module, marker)? == Some(version) {
                Ok(Some(be.get_function(module, symbol)?))
            } else {
                Ok(None)
            }
        };
        let first = (
            kernel("plow_edit_adaptive_wide_abi", "edit_adaptive_wide", 2)?,
            kernel("plow_edit_adaptive_quant_abi", "edit_adaptive_quant", 2)?,
        );
        let second = (
            kernel(
                "plow_edit_mlp_adaptive_wide_abi",
                "edit_mlp_adaptive_wide",
                1,
            )?,
            kernel(
                "plow_edit_mlp_adaptive_quant_abi",
                "edit_mlp_adaptive_quant",
                1,
            )?,
        );
        let residual_kernels =
            if be.module_global_u32(module, "plow_edit_residual_adaptive_abi")? == Some(1) {
                Some([
                    be.get_function(module, "edit_residual_adaptive_quant_wide")?,
                    be.get_function(module, "edit_residual_adaptive_quant")?,
                ])
            } else {
                None
            };
        let mut sites = HashMap::new();
        let mut private_handles = HashSet::new();
        let exposed: HashSet<_> = asset
            .pipelines()
            .iter()
            .flat_map(|p| p.tensors.values().map(|v| v.name.as_str()))
            .collect();
        for (index, group) in groups.iter().enumerate().step_by(2) {
            let mlp = index % 4 == 2;
            let (Some(wide), quant) = (if mlp { second } else { first }) else {
                continue;
            };
            let Some(stage) = group.first.checked_sub(if mlp { 1 } else { 2 }) else {
                continue;
            };
            let Some(shape) = shapes.get(&stage) else {
                continue;
            };
            if mlp != (blob.progs[stage].insts[0].i[2] == packet::dev::LAYER_NORM_F32_WELFORD3072) {
                continue;
            }
            let h = shape.handles;
            let pointers = h.map(|v| tensors[usize::from(v)].base);
            if (shape.rows, shape.rows_per_group, shape.epsilon) != (8192, 4096, 1e-6f32.to_bits())
                || pointers
                    .iter()
                    .enumerate()
                    .any(|(i, &p)| p % (if i == 3 { 4 } else { 16 }) != 0)
                || programs[group.first]
                    .linear
                    .as_ref()
                    .is_none_or(|lin| lin.x != pointers[7])
            {
                continue;
            }
            // The MLP is adjacent. QKV has one intervening text normalization which must
            // neither touch these tensors nor launch another row group.
            let scratch = [h[1], h[4], h[5], h[7]];
            let private = (mlp
                || (programs[stage + 1].layer_mod.is_some()
                    && blob.progs[stage + 1]
                        .insts
                        .iter()
                        .all(|d| !d.t.iter().any(|v| scratch.contains(v)))))
                && shape.handles.iter().zip(shape.elements()).all(|(&id, n)| {
                    !scratch.contains(&id)
                        || blob.tensors[usize::from(id)].bytes == u64::from(n) * 4
                })
                && scratch.iter().all(|&h| {
                    let t = &blob.tensors[usize::from(h)];
                    t.init.is_none() && !exposed.contains(t.name.as_str())
                })
                && dead_after_projection(
                    blob.progs
                        .iter()
                        .cycle()
                        .skip(stage + 1)
                        .take(blob.progs.len())
                        .enumerate()
                        .flat_map(|(offset, p)| {
                            p.insts.iter().map(move |d| (stage + 1 + offset, d))
                        }),
                    group.first,
                    if mlp { 1 } else { 3 },
                    scratch,
                    |h| blob.tensors[usize::from(h)].bytes,
                    |i, h| {
                        shapes
                            .get(&(i % blob.progs.len()))
                            .is_some_and(|s| s.handles[7] == h)
                    },
                );
            if private {
                private_handles.extend([h[1], h[4], h[5]].map(usize::from));
                if quant.is_some() {
                    private_handles.insert(usize::from(h[7]));
                }
            }
            let residual = residual_kernels.and_then(|kernels| {
                if !mlp || !private || quant.is_none() {
                    return None;
                }
                let previous = stage.checked_sub(1)?;
                let paired = &programs[previous];
                paired.gated_skip.as_ref()?;
                paired.unbiased_skip.as_ref()?;
                let [image, text] =
                    packet::dev::promoted_paired_skip_shape(&blob.progs[previous].insts)?;
                let [projection, _, gate, raw, skip, retained] = image.handles;
                if raw != h[0]
                    || (image.count, image.width, image.groups, image.rows_per_group)
                        != (8192 * 3072, 3072, 2, 4096)
                    || h.iter().any(|id| text.handles.contains(id))
                    || image
                        .handles
                        .iter()
                        .any(|&id| tensors[usize::from(id)].base % 16 != 0)
                    || [projection, gate, skip, retained]
                        .iter()
                        .any(|id| h.contains(id))
                {
                    return None;
                }
                // Keep the final value of every bank readable after replay. Elide only a raw
                // value that another validated residual stage fully replaces before its next read.
                let overwritten = !exposed.contains(blob.tensors[usize::from(raw)].name.as_str())
                    && next_scratch_program(
                        blob.progs[stage + 1..].iter().map(|p| p.insts.as_slice()),
                        stage,
                        &[raw],
                    )
                    .is_some_and(|(i, insts)| {
                        programs[i].unbiased_skip.is_some()
                            && programs[i].gated_skip.is_some()
                            && packet::dev::promoted_paired_skip_shape(insts).is_some_and(
                                |[image, _]| image.handles[3] == raw && image.count == 8192 * 3072,
                            )
                    });
                Some((
                    kernels[usize::from(overwritten)],
                    [projection, gate, skip, raw, retained].map(|id| tensors[usize::from(id)].base),
                ))
            });
            sites.insert(
                stage,
                Site {
                    wide,
                    quant,
                    args: Arguments {
                        tensors: pointers,
                        packed: group.input.base,
                        scales: group.scales.base,
                    },
                    consumer: group.first,
                    private,
                    residual,
                },
            );
        }
        let mut missing_after_full = HashSet::new();
        let effects = blob
            .progs
            .iter()
            .enumerate()
            .map(|(index, p)| {
                let mut effect = Effects::default();
                for d in &p.insts {
                    for h in d.t[1..].iter().copied().map(usize::from) {
                        if private_handles.contains(&h) && !effect.writes.contains(&h) {
                            effect.reads.insert(h);
                        }
                    }
                    let h = usize::from(d.t[0]);
                    if private_handles.contains(&h)
                        && complete_store(
                            d,
                            blob.tensors[h].bytes,
                            shapes.get(&index).is_some_and(|s| s.handles[7] == d.t[0]),
                        )
                    {
                        effect.writes.insert(h);
                    }
                }
                // Paired kernels can omit internal stores. A promoted wide stage materializes all
                // four output tensors on a partial sequence. Single-op row biases also store t0.
                if !sites.contains_key(&index)
                    && !(p.insts.len() == 1 && programs[index].row_bias.is_some())
                {
                    effect.writes.clear();
                }
                for h in &effect.writes {
                    missing_after_full.remove(h);
                }
                if sites.get(&index).is_some_and(|s| s.private) {
                    let h = shapes[&index].handles;
                    missing_after_full.extend([h[1], h[4], h[5]].map(usize::from));
                    if sites[&index].quant.is_some() {
                        missing_after_full.insert(usize::from(h[7]));
                    }
                }
                effect
            })
            .collect();
        Ok((!sites.is_empty()).then_some(Self {
            sites,
            private_handles,
            access: Default::default(),
            effects,
            missing_after_full,
            recovered: HashSet::new(),
        }))
    }

    pub(in super::super) fn prepare_sequence(
        &mut self,
        seq: &[usize],
        private: bool,
        capped: bool,
    ) -> Result<Option<HashSet<usize>>> {
        if self.access.get() == packet_rotary::ScratchAccess::Inspect
            || self.missing_after_full.is_empty()
        {
            return Ok(None);
        }
        if private && seq.len() == self.effects.len() && seq.iter().copied().eq(0..seq.len()) {
            self.recovered.clear();
            return Ok(None);
        }
        if self.access.get() != packet_rotary::ScratchAccess::Elided {
            return Ok(None);
        }
        recover_sequence(
            &self.effects,
            seq,
            &self.missing_after_full,
            &self.recovered,
            capped,
        )
        .map(Some)
    }

    pub(in super::super) fn finish_sequence(&mut self, recovered: HashSet<usize>) {
        self.recovered = recovered;
    }

    pub(super) fn observe(&self, h: usize) -> bool {
        if !self.private_handles.contains(&h) {
            return true;
        }
        let state = self.access.get().requested();
        self.access.set(state);
        state != packet_rotary::ScratchAccess::Elided
    }

    pub(in super::super) fn run_residual(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        stage: usize,
        prepared: &mut Option<usize>,
    ) -> Result<bool> {
        let Some((site, (kernel, mut residual))) = self
            .sites
            .get(&stage)
            .and_then(|site| site.residual.map(|residual| (site, residual)))
        else {
            return Ok(false);
        };
        if self.access.get() == packet_rotary::ScratchAccess::Inspect {
            return Ok(false);
        }
        let mut args = site.args;
        be.launch_kernel(
            kernel,
            8192,
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut args).cast(),
                std::ptr::from_mut(&mut residual).cast(),
            ],
            Some(stream),
        )?;
        self.access.set(packet_rotary::ScratchAccess::Elided);
        *prepared = Some(site.consumer);
        Ok(true)
    }

    pub(super) fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        stage: usize,
        complete: bool,
        prepared: &mut Option<usize>,
    ) -> Result<bool> {
        let Some(site) = self.sites.get(&stage) else {
            return Ok(false);
        };
        let private =
            complete && site.private && self.access.get() != packet_rotary::ScratchAccess::Inspect;
        let mut args = site.args;
        let mut materialize = u32::from(!private);
        let mut params = [
            std::ptr::from_mut(&mut args).cast(),
            std::ptr::from_mut(&mut materialize).cast(),
        ];
        if let Some(kernel) = site.quant.filter(|_| private) {
            be.launch_kernel(kernel, 8192, 256, 0, &mut params[..1], Some(stream))?;
            *prepared = Some(site.consumer);
        } else {
            be.launch_kernel(site.wide, 8192, 256, 0, &mut params, Some(stream))?;
        }
        if private {
            self.access.set(packet_rotary::ScratchAccess::Elided);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};

    #[test]
    fn partial_sequences_recover_only_materialized_adaptive_tensors() {
        let effects = [
            Effects {
                reads: HashSet::new(),
                writes: HashSet::from([17]),
            },
            Effects {
                reads: HashSet::from([17]),
                writes: HashSet::new(),
            },
            Effects {
                reads: HashSet::from([9]),
                writes: HashSet::new(),
            },
            Effects {
                reads: HashSet::from([23]),
                writes: HashSet::new(),
            },
        ];
        let missing = HashSet::from([17, 23]);
        let none = HashSet::new();
        assert!(recover_sequence(&effects, &[1], &missing, &none, false).is_err());
        assert!(recover_sequence(&effects, &[2], &missing, &none, false).is_ok());
        assert!(recover_sequence(&effects, &[1, 0], &missing, &none, false).is_err());
        assert!(recover_sequence(&effects, &[0, 1], &missing, &none, true).is_err());
        let recovered = recover_sequence(&effects, &[0], &missing, &none, false).unwrap();
        assert!(recover_sequence(&effects, &[1], &missing, &recovered, false).is_ok());
        assert!(recover_sequence(&effects, &[3], &missing, &recovered, false).is_err());
        assert!(recover_sequence(&effects, &[0, 1], &missing, &none, false).is_ok());
    }

    #[test]
    fn adaptive_elision_requires_exact_consumers_and_complete_overwrites() {
        let mut q = DevInst64 {
            op: DevOp::DenseGemmF32 as u16,
            t: [TENSOR_NONE16; 8],
            ..Default::default()
        };
        q.t[..3].copy_from_slice(&[7, 4, 6]);
        q.i[..3].copy_from_slice(&[2, 5, 5]);
        q.i[7] = 12;
        let private = [1, 2, 3, 4];
        let safe = |seq: &[(usize, DevInst64)]| {
            dead_after_projection(
                seq.iter().map(|(i, d)| (*i, d)),
                6,
                3,
                private,
                |_| 40,
                |i, h| i == 11 && h == 4,
            )
        };
        assert!(safe(&[(6, q), (8, q), (10, q)]));
        assert!(!safe(&[(6, q), (9, q)]));
        let mut rewrite = q;
        rewrite.t[..3].copy_from_slice(&[4, 7, 6]);
        assert!(safe(&[(6, q), (11, rewrite), (12, q)]));
        assert!(!safe(&[(6, q), (7, rewrite), (8, q)]));
        let mut affine = rewrite;
        affine.op = DevOp::ScaledAddF32 as u16;
        affine.i = [10, 3, 5, 2, 0, 0, 0, 0];
        assert!(safe(&[(6, q), (11, affine), (12, q)]));
        assert!(!safe(&[(6, q), (12, affine)]));
        affine.i[0] = 5;
        assert!(!safe(&[(6, q), (11, affine)]));
        let mut strided = rewrite;
        strided.i[3] = 32;
        assert!(!safe(&[(6, q), (11, strided)]));
        rewrite.i[0] = 1;
        assert!(!safe(&[(6, q), (11, rewrite)]));
        let mut alias = q;
        alias.t[2] = 4;
        assert!(!safe(&[(6, alias)]));
        let mut other = q;
        other.t[1] = 2;
        assert!(!safe(&[(6, other)]));
    }
}
