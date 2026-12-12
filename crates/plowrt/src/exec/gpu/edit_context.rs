use super::*;

struct Site {
    outputs: [usize; 2],
    overwritten: [bool; 2],
    codes: u64,
    scales: u64,
}

pub(super) struct Context {
    kernels: [KernelFn; 4],
    sites: HashMap<usize, Site>,
    observed: HashMap<usize, std::cell::Cell<bool>>,
}

pub(super) fn overwritten_before_use<'a>(
    following: impl Iterator<Item = &'a [packet::dev::DevInst64]>,
    consumer: usize,
    handle: u16,
    writers: &HashSet<(usize, u16)>,
) -> bool {
    let Some((at, next)) = next_scratch_access(following, consumer, &[handle]) else {
        return false;
    };
    next.t[0] == handle && !next.t[1..].contains(&handle) && writers.contains(&(at, handle))
}

impl Context {
    pub(super) fn load(
        be: &CudaBackend,
        module: &Module,
        asset: &crate::exec::packet_runtime::PacketAsset,
        groups: &[RowGroup],
        blob: &DevBlob,
        programs: &[Program],
        tensors: &[DeviceMem],
    ) -> Result<Option<Self>> {
        if be.module_global_u32(module, "plow_edit_context_quant_abi")? != Some(1) {
            return Ok(None);
        }
        let exposed: HashSet<_> = asset
            .pipelines()
            .iter()
            .flat_map(|p| p.tensors.values().map(|t| t.name.as_str()))
            .collect();
        let mut sites = HashMap::new();
        let mut writers = HashSet::new();
        for group in groups.iter().skip(1).step_by(4) {
            let Some(at) = group.first.checked_sub(4) else {
                continue;
            };
            let stage = &programs[at];
            let Some(split) = &stage.split_output else {
                continue;
            };
            let Some(join) = &stage.joined_inputs else {
                continue;
            };
            let Some(sdpa) = &stage.sdpa else { continue };
            let [attention] = blob.progs[at].insts.as_slice() else {
                continue;
            };
            let [copy] = blob.progs[at + 3].insts.as_slice() else {
                continue;
            };
            let [dense] = blob.progs[group.first].insts.as_slice() else {
                continue;
            };
            let joint = attention.t[0];
            let image = copy.t[0];
            if group.dims != [8192, 3072, 3072]
                || dense.t[1] != image
                || [joint, image].iter().any(|h| dense.t[2..].contains(h) || dense.t[0] == *h)
                || !sdpa.supports_edit_context(join, split)
                || !split
                    .matches_outputs(tensors[joint as usize].base, tensors[image as usize].base)
                || blob.tensors[joint as usize].bytes != 8406 * 3072 * 4
                || blob.tensors[image as usize].bytes != 8192 * 3072 * 4
            {
                continue;
            }
            writers.insert((at, joint));
            writers.insert((at + 3, image));
            sites.insert(
                at,
                Site {
                    outputs: [usize::from(joint), usize::from(image)],
                    overwritten: [false; 2],
                    codes: group.input.base,
                    scales: group.scales.base,
                },
            );
        }
        if sites.is_empty() {
            return Ok(None);
        }
        let mut observed = HashMap::new();
        for (&at, site) in &mut sites {
            for (slot, &h) in site.outputs.iter().enumerate() {
                site.overwritten[slot] = !exposed.contains(blob.tensors[h].name.as_str())
                    && overwritten_before_use(
                        blob.progs[at + 5..].iter().map(|p| p.insts.as_slice()),
                        at + 4,
                        h as u16,
                        &writers,
                    );
                if site.overwritten[slot] {
                    observed.entry(h).or_insert_with(std::cell::Cell::default);
                }
            }
        }
        let kernels = [
            be.get_function(module, "edit_context_quant_private")?,
            be.get_function(module, "edit_context_quant_joint")?,
            be.get_function(module, "edit_context_quant_image")?,
            be.get_function(module, "edit_context_quant_wide")?,
        ];
        Ok(Some(Self {
            kernels,
            sites,
            observed,
        }))
    }

    pub(super) fn observe(&self, handle: usize) {
        if let Some(seen) = self.observed.get(&handle) {
            seen.set(true);
        }
    }

    pub(super) fn packing(&self, at: usize, complete: bool) -> Option<SplitPacking> {
        let site = self.sites.get(&at)?;
        let preserve = |slot: usize| {
            !complete
                || !site.overwritten[slot]
                || self
                    .observed
                    .get(&site.outputs[slot])
                    .is_some_and(|v| v.get())
        };
        let mask = usize::from(preserve(0)) | (usize::from(preserve(1)) << 1);
        Some(SplitPacking::RowE4m3 {
            kernel: self.kernels[mask],
            codes: site.codes,
            scales: site.scales,
        })
    }
}

#[test]
fn private_context_requires_a_real_full_writer_before_any_other_access() {
    use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
    let mut write = DevInst64 {
        op: DevOp::CopyColsF32 as u16,
        t: [TENSOR_NONE16; 8],
        ..Default::default()
    };
    write.t[..2].copy_from_slice(&[7, 9]);
    let mut read = write;
    read.t[..2].copy_from_slice(&[9, 7]);
    let valid = HashSet::from([(12, 7)]);
    let test = |frame: &[DevInst64], writers: &HashSet<(usize, u16)>| {
        overwritten_before_use(frame.iter().map(std::slice::from_ref), 11, 7, writers)
    };
    assert!(test(&[write], &valid));
    assert!(!test(&[read, write], &valid));
    assert!(!test(&[], &valid));
    assert!(!test(&[write], &HashSet::from([(13, 7)])));
    let mut overlap = write;
    overlap.t[1] = 7;
    assert!(!test(&[overlap], &valid));
    let mut unknown = write;
    unknown.op = u16::MAX;
    assert!(!test(&[unknown, write], &HashSet::from([(13, 7)])));
}
