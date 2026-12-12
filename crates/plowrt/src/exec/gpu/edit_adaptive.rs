use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
struct Arguments {
    tensors: [u64; 8],
    packed: u64,
    scales: u64,
}

struct Site {
    args: Arguments,
    consumer: usize,
    private: bool,
}

pub(super) struct Adaptive {
    sites: HashMap<usize, Site>,
    wide: KernelFn,
    quant: Option<KernelFn>,
    private_handles: HashSet<usize>,
    access: std::cell::Cell<packet_rotary::ScratchAccess>,
}

fn dead_after_qkv<'a>(
    following: impl Iterator<Item = (usize, &'a packet::dev::DevInst64)>,
    q: usize,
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
                && [q, q + 2, q + 4].contains(&i)
                && d.op == DevOp::DenseGemmF32 as u16
                && d.t[1] == id
                && d.t[0] != id
                && !d.t[2..].contains(&id)
            {
                continue;
            }
            if id == handles[3] && i <= q + 4 {
                return false;
            }
            let bytes = size(id);
            let plain_rows = match DevOp::from_u16(d.op) {
                Some(DevOp::DenseGemmF32) => {
                    d.i[3..] == [0, 0, 0, 0, 12] && d.t[3..] == [packet::dev::TENSOR_NONE16; 5]
                }
                Some(DevOp::LayerNormF32) => {
                    matches!(d.i[2], 0 | 1 | packet::dev::LAYER_NORM_F32_TREE3072)
                        && d.i[3..] == [0; 5]
                }
                _ => false,
            };
            let row_write =
                plain_rows && u64::from(d.i[0]) * u64::from(d.i[1]) == bytes / 4 && bytes % 4 == 0;
            if d.t[0] != id
                || d.t[1..].contains(&id)
                || !(row_write
                    || (d.op == DevOp::ScaledAddF32 as u16
                        && promoted_output(i, id)
                        && u64::from(d.i[0]) * 4 == bytes)
                    || overwrites_private_tensor(d, bytes))
            {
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
        if be.module_global_u32(module, "plow_edit_adaptive_wide_abi")? != Some(2) {
            return Ok(None);
        }
        let wide = be.get_function(module, "edit_adaptive_wide")?;
        let quant = if be.module_global_u32(module, "plow_edit_adaptive_quant_abi")? == Some(2) {
            Some(be.get_function(module, "edit_adaptive_quant")?)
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
        for group in groups.iter().step_by(4) {
            let Some(stage) = group.first.checked_sub(2) else {
                continue;
            };
            let Some(shape) = shapes.get(&stage) else {
                continue;
            };
            let h = shape.handles;
            let pointers = h.map(|v| tensors[usize::from(v)].base);
            let one = blob.tensors[usize::from(h[3])]
                .init
                .clone()
                .and_then(|r| blob.init.get(r));
            if (shape.rows, shape.rows_per_group, shape.epsilon) != (8192, 4096, 1e-6f32.to_bits())
                || pointers
                    .iter()
                    .enumerate()
                    .any(|(i, &p)| p % (if i == 3 { 4 } else { 16 }) != 0)
                || one != Some(&1.0f32.to_le_bytes()[..])
                || programs[group.first]
                    .linear
                    .as_ref()
                    .is_none_or(|lin| lin.x != pointers[7])
            {
                continue;
            }
            // Only the intervening text LayerNorm may execute between writing the shared
            // row-group scratch and its QKV consumer. A prefix always produces wide outputs.
            let scratch = [h[1], h[4], h[5], h[7]];
            let private = programs[stage + 1].layer_mod.is_some()
                && blob.progs[stage + 1]
                    .insts
                    .iter()
                    .all(|d| !d.t.iter().any(|v| scratch.contains(v)))
                && scratch.iter().all(|&h| {
                    let t = &blob.tensors[usize::from(h)];
                    t.init.is_none() && !exposed.contains(t.name.as_str())
                })
                && dead_after_qkv(
                    blob.progs
                        .iter()
                        .enumerate()
                        .skip(stage + 1)
                        .flat_map(|(i, p)| p.insts.iter().map(move |d| (i, d))),
                    group.first,
                    scratch,
                    |h| blob.tensors[usize::from(h)].bytes,
                    |i, h| shapes.get(&i).is_some_and(|s| s.handles[7] == h),
                );
            if private {
                private_handles.extend([h[1], h[4], h[5]].map(usize::from));
                if quant.is_some() {
                    private_handles.insert(usize::from(h[7]));
                }
            }
            sites.insert(
                stage,
                Site {
                    args: Arguments {
                        tensors: pointers,
                        packed: group.input.base,
                        scales: group.scales.base,
                    },
                    consumer: group.first,
                    private,
                },
            );
        }
        Ok((!sites.is_empty()).then_some(Self {
            sites,
            wide,
            quant,
            private_handles,
            access: Default::default(),
        }))
    }

    pub(super) fn observe(&self, h: usize) -> bool {
        if !self.private_handles.contains(&h) {
            return true;
        }
        let state = self.access.get().requested();
        self.access.set(state);
        state != packet_rotary::ScratchAccess::Elided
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
        if let Some(kernel) = self.quant.filter(|_| private) {
            be.launch_kernel(kernel, 8192, 256, 0, &mut params[..1], Some(stream))?;
            *prepared = Some(site.consumer);
        } else {
            be.launch_kernel(self.wide, 8192, 256, 0, &mut params, Some(stream))?;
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
            dead_after_qkv(
                seq.iter().map(|(i, d)| (*i, d)),
                6,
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
