use super::*;

struct RowGroup {
    first: usize,
    dims: [u32; 3],
    width: u32,
    kernels: [KernelFn; 3],
    plan: Arc<Plan>,
    weights: DeviceMem,
    _weight_scales: DeviceMem,
    input: DeviceMem,
    scales: DeviceMem,
    result: DeviceMem,
}

pub(super) struct EditRows {
    routes: HashMap<usize, (usize, u32)>,
    groups: Vec<RowGroup>,
    gelu_quant: Option<KernelFn>,
    _module: Module,
}

fn quant(
    be: &CudaBackend,
    stream: &CudaStream,
    func: KernelFn,
    mut src: u64,
    mut dest: u64,
    mut scale: u64,
    rows: u32,
    mut width: u32,
) -> Result<()> {
    let mut args = [
        std::ptr::from_mut(&mut src).cast(),
        std::ptr::from_mut(&mut dest).cast(),
        std::ptr::from_mut(&mut scale).cast(),
        std::ptr::from_mut(&mut width).cast(),
    ];
    be.launch_kernel(func, rows, 256, width * 2, &mut args, Some(stream))
}

impl EditRows {
    pub(super) fn load(
        asset: Option<&crate::exec::packet_runtime::PacketAsset>,
        dir: &Path,
        be: &CudaBackend,
        stream: &CudaStream,
        lt: Option<&Arc<Lt>>,
        blob: &DevBlob,
        programs: &[Program],
    ) -> Result<Option<Self>> {
        let file = dir.join("edit_row_e4m3.cubin");
        let Some(pipeline) = asset.and_then(|a| {
            a.pipelines().iter().find(|p| {
                p.strings.get("image.precision").map(String::as_str)
                    == Some("edit-image-row-e4m3-v1")
            })
        }) else {
            return Ok(None);
        };
        let reject =
            || RuntimeError::Rejected("unsupported explicit Edit E4M3 trial packet".into());
        if be.compute_capability() != (9, 0) || programs.len() != 46 {
            return Err(reject());
        }
        let lt = lt.ok_or_else(reject)?;
        let image =
            std::fs::read(&file).map_err(|source| RuntimeError::Io { path: file, source })?;
        if pipeline.strings.get("image.precision.object_sha256")
            != Some(&plow_asset::decode_objects::image_sha256(&image))
        {
            return Err(RuntimeError::Rejected(
                "Edit E4M3 object digest differs from its packet".into(),
            ));
        }
        let module = be.module_load(&image)?;
        let gelu_quant = if pipeline
            .strings
            .get("image.precision.gelu")
            .map(String::as_str)
            == Some("row_scale")
        {
            if be.module_global_u32(&module, "plow_edit_row_gelu_abi")? != Some(1) {
                return Err(reject());
            }
            Some(be.get_function(&module, "gelu_quant_b16")?)
        } else {
            None
        };
        let kernels = [
            be.get_function(&module, "quant_f32")?,
            be.get_function(&module, "quant_b16")?,
            be.get_function(&module, "widen")?,
        ];
        let roles = plow_asset::packet_pipeline::EDIT_ROW_E4M3_PROJECTIONS;
        let groups_and_shapes = [
            (&roles[..3], 3072u32, 3072u32),
            (&roles[3..4], 3072, 3072),
            (&roles[4..5], 3072, 12288),
            (&roles[5..], 12288, 3072),
        ];
        let mut groups = Vec::new();
        let mut routes = HashMap::new();
        for (names, k, width) in groups_and_shapes {
            let m = 8192;
            let n = width * names.len() as u32;
            let weights = be.alloc(0, n as u64 * k as u64)?;
            let weight_scales = be.alloc(0, n as u64 * 4)?;
            let input = be.alloc(0, m as u64 * k as u64)?;
            let scales = be.alloc(0, m as u64 * 4)?;
            let result = be.alloc(0, m as u64 * n as u64 * 2)?;
            let mut indices = Vec::new();
            for (part, role) in names.iter().enumerate() {
                let ix = *pipeline.programs.get(*role).ok_or_else(reject)? as usize;
                let p = blob.progs.get(ix).ok_or_else(reject)?;
                let lin = programs
                    .get(ix)
                    .and_then(|p| p.linear.as_ref())
                    .ok_or_else(reject)?;
                if routes.contains_key(&ix) {
                    return Err(reject());
                }
                let dims =
                    projection_shape(&p.insts, |h| blob.tensors.get(h as usize).map(|t| t.bytes))?;
                if dims != (m, width, k) {
                    return Err(reject());
                }
                let off = width as u64 * part as u64;
                quant(
                    be,
                    stream,
                    kernels[1],
                    lin.w,
                    weights.base + off * k as u64,
                    weight_scales.base + 4 * off,
                    width,
                    k,
                )?;
                if let Some(&(last, x)) = indices.last() {
                    if ix != last + 2 || x != lin.x {
                        return Err(reject());
                    }
                }
                indices.push((ix, lin.x));
                routes.insert(ix, (groups.len(), part as u32));
            }
            let plan = lt.fp8_plan(m, n, k, weight_scales.base, scales.base, false, false)?;
            groups.push(RowGroup {
                first: indices[0].0,
                dims: [m, n, k],
                width,
                kernels,
                plan,
                weights,
                _weight_scales: weight_scales,
                input,
                scales,
                result,
            });
        }
        be.stream_synchronize(stream)?;
        Ok(Some(Self {
            routes,
            groups,
            gelu_quant,
            _module: module,
        }))
    }

    pub(super) fn run_mlp(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        seq: &[usize],
        pos: usize,
        programs: &[Program],
    ) -> Result<bool> {
        let Some(kernel) = self.gelu_quant else {
            return Ok(false);
        };
        let Some(&[u, mid, d]) = seq.get(pos..).and_then(|tail| tail.first_chunk::<3>()) else {
            return Ok(false);
        };
        let (up, down) = (&self.groups[2], &self.groups[3]);
        if u != up.first || d != down.first || u + 1 != mid || mid + 1 != d {
            return Ok(false);
        }
        let (Some(up_linear), Some(gelu), Some(down_linear)) = (
            &programs[u].linear,
            &programs[mid].bias_gelu,
            &programs[d].linear,
        ) else {
            return Ok(false);
        };
        let [mut activated, mut biased, mut bias] = gelu.pointers;
        if biased != up_linear.y
            || activated != down_linear.x
            || biased == activated
            || gelu.row_parameter * 4 != down.dims[2]
        {
            return Ok(false);
        }
        up.quantize(be, stream, up_linear.x, false)?;
        up.matmul(stream)?;
        let mut source = up.result.base;
        let mut quantized = down.input.base;
        let mut scales = down.scales.base;
        let mut width = down.dims[2];
        let mut args = [
            std::ptr::from_mut(&mut source).cast(),
            std::ptr::from_mut(&mut bias).cast(),
            std::ptr::from_mut(&mut biased).cast(),
            std::ptr::from_mut(&mut activated).cast(),
            std::ptr::from_mut(&mut quantized).cast(),
            std::ptr::from_mut(&mut scales).cast(),
            std::ptr::from_mut(&mut width).cast(),
        ];
        be.launch_kernel(
            kernel,
            down.dims[0],
            256,
            width * 2,
            &mut args,
            Some(stream),
        )?;
        down.matmul(stream)?;
        down.widen(be, stream, down_linear.y, 0)?;
        Ok(true)
    }

    pub(super) fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        seq: &[usize],
        pos: usize,
        linear: &Linear,
        packed: Option<u64>,
    ) -> Result<bool> {
        let Some(&(group, part)) = self.routes.get(&seq[pos]) else {
            return Ok(false);
        };
        let group = &self.groups[group];
        let first = (part as usize) * 2;
        let reused = part > 0
            && pos >= first
            && seq[pos - first..=pos]
                .iter()
                .copied()
                .eq(group.first..=seq[pos]);
        if !reused {
            group.quantize(be, stream, packed.unwrap_or(linear.x), packed.is_some())?;
            group.matmul(stream)?;
        }
        group.widen(be, stream, linear.y, part)?;
        Ok(true)
    }
}

impl RowGroup {
    fn quantize(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        src: u64,
        packed: bool,
    ) -> Result<()> {
        quant(
            be,
            stream,
            self.kernels[usize::from(packed)],
            src,
            self.input.base,
            self.scales.base,
            self.dims[0],
            self.dims[2],
        )
    }
    fn matmul(&self, stream: &CudaStream) -> Result<()> {
        self.plan
            .run(self.input.base, self.weights.base, self.result.base, stream)
    }
    fn widen(&self, be: &CudaBackend, stream: &CudaStream, target: u64, part: u32) -> Result<()> {
        let [m, n, _] = self.dims;
        let (mut src, mut dst, mut part, mut width, mut stride) =
            (self.result.base, target, part, self.width, n);
        let mut args = [
            std::ptr::from_mut(&mut src).cast(),
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut part).cast(),
            std::ptr::from_mut(&mut width).cast(),
            std::ptr::from_mut(&mut stride).cast(),
        ];
        be.launch_kernel(
            self.kernels[2],
            m * width / 1024,
            256,
            0,
            &mut args,
            Some(stream),
        )?;
        Ok(())
    }
}
