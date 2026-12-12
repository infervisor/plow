use super::*;

struct Site {
    pointers: [u64; 7],
    biased: u16,
    overwritten: bool,
    private_product: bool,
}

pub(super) struct MlpOutput {
    kernels: [KernelFn; 4],
    sites: HashMap<usize, Site>,
    observed: HashMap<usize, std::cell::Cell<bool>>,
}

impl MlpOutput {
    pub(super) fn load(
        be: &CudaBackend,
        module: &Module,
        asset: &crate::exec::packet_runtime::PacketAsset,
        groups: &[RowGroup],
        blob: &DevBlob,
        programs: &[Program],
        tensors: &[DeviceMem],
    ) -> Result<Option<Self>> {
        if be.module_global_u32(module, "plow_edit_mlp_output_abi")? != Some(1) {
            return Ok(None);
        }
        let mut sites = HashMap::new();
        let mut writers = HashSet::new();
        for down in groups.iter().skip(3).step_by(4) {
            let at = down.first;
            let Some(next) = programs.get(at + 1).filter(|p| p.gated_skip.is_some()) else {
                continue;
            };
            let Some(gate) = packet::dev::gated_skip_shape(&blob.progs[at + 1].insts) else {
                continue;
            };
            let [dense] = blob.progs[at].insts.as_slice() else {
                continue;
            };
            let biased = gate.handles[0];
            let [b, bias, g, product, skip, out] =
                gate.handles.map(|h| tensors[usize::from(h)].base);
            if down.dims != [8192, 3072, 12288]
                || (gate.count, gate.width, gate.groups, gate.rows_per_group)
                    != (8192 * 3072, 3072, 2, 4096)
                || dense.t[0] != biased
                || dense.t[1..].contains(&biased)
                || !programs[at].linear.as_ref().is_some_and(|l| l.y == b)
            {
                continue;
            }
            writers.insert((at, biased));
            sites.insert(
                at,
                Site {
                    pointers: [down.result.base, b, bias, g, product, skip, out],
                    biased,
                    overwritten: false,
                    private_product: next.private_intermediates,
                },
            );
        }
        if sites.is_empty() {
            return Ok(None);
        }
        let exposed: HashSet<_> = asset
            .pipelines()
            .iter()
            .flat_map(|p| p.tensors.values().map(|t| t.name.as_str()))
            .collect();
        let mut observed = HashMap::new();
        for (&at, site) in &mut sites {
            let h = usize::from(site.biased);
            site.overwritten = !exposed.contains(blob.tensors[h].name.as_str())
                && context::overwritten_before_use(
                    blob.progs[at + 2..].iter().map(|p| p.insts.as_slice()),
                    at + 1,
                    site.biased,
                    &writers,
                );
            if site.overwritten {
                observed.entry(h).or_insert_with(std::cell::Cell::default);
            }
        }
        let kernels = [
            be.get_function(module, "edit_mlp_output_private")?,
            be.get_function(module, "edit_mlp_output_biased")?,
            be.get_function(module, "edit_mlp_output_gated")?,
            be.get_function(module, "edit_mlp_output_wide")?,
        ];
        Ok(Some(Self {
            kernels,
            sites,
            observed,
        }))
    }

    pub(super) fn observe(&self, h: usize) {
        if let Some(seen) = self.observed.get(&h) {
            seen.set(true);
        }
    }

    pub(super) fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        at: usize,
        complete: bool,
    ) -> Result<bool> {
        let Some(site) = self.sites.get(&at) else {
            return Ok(false);
        };
        let keep_bias = !complete
            || !site.overwritten
            || self
                .observed
                .get(&usize::from(site.biased))
                .is_some_and(|v| v.get());
        let keep_product = !complete || !site.private_product;
        let mask = usize::from(keep_bias) | (usize::from(keep_product) << 1);
        let mut args = site.pointers;
        be.launch_kernel(
            self.kernels[mask],
            8192 * 3072 / (4 * 256),
            256,
            0,
            &mut [std::ptr::from_mut(&mut args).cast()],
            Some(stream),
        )?;
        Ok(true)
    }
}
