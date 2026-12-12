use super::*;

#[path = "edit_adaptive.rs"]
mod adaptive;
#[path = "edit_context.rs"]
mod context;
#[path = "edit_mlp_output.rs"]
mod mlp_output;

pub(super) enum ProjectionInput {
    Wide(u64),
    Bf16(u64),
    Prepared,
}

struct RowGroup {
    first: usize,
    dims: [u32; 3],
    width: u32,
    kernels: [KernelFn; 3],
    plan: Arc<Plan>,
    weights: DeviceMem,
    _weight_scales: DeviceMem,
    input: Arc<DeviceMem>,
    scales: Arc<DeviceMem>,
    result: Arc<DeviceMem>,
}

struct PrivateGelu {
    access: std::cell::Cell<packet_rotary::ScratchAccess>,
    kernel: KernelFn,
    temporaries: Vec<usize>,
}

struct ImageQkvJoins {
    access: std::cell::Cell<packet_rotary::ScratchAccess>,
    params: HashMap<usize, (KernelFn, [u64; 7])>,
    temporaries: HashSet<usize>,
}

impl ImageQkvJoins {
    fn new(
        kernels: [Option<KernelFn>; 3],
        rotations: &HashMap<usize, packet_rotary::Shape>,
        groups: &[RowGroup],
        blob: &DevBlob,
        programs: &[Program],
        tensors: &[DeviceMem],
        pipeline: &plow_asset::packet_pipeline::PacketPipeline,
    ) -> Option<Self> {
        let mut params = HashMap::new();
        let mut temporaries = HashSet::new();
        let mut allowed = HashMap::new();
        for group in groups.iter().step_by(4) {
            let first = group.first;
            let window = programs.get(first..=first.checked_add(22)?)?;
            let stages = &blob.progs[first..=first + 22];
            let compiled = packet::dev::compiled_qkv_norm128_shape(&stages[5].insts);
            let is_compiled = compiled.is_some();
            let norm = compiled.or_else(|| {
                window[5].qkv_norm.as_ref()?;
                packet::dev::qkv_norm128_shape(&stages[5].insts)
            })?;
            let [v, vb, q, qn, qg, qs, k, kn, kg, ks] = norm.handles;
            if (norm.heads, norm.head_rows, norm.epsilon) != (24, 8192 * 24, 1e-6f32.to_bits()) {
                return None;
            }
            let ptr = |h: u16| tensors[usize::from(h)].base;
            let bias = |i: usize, h: u16| {
                let b = window[i + 1].row_bias.as_ref()?;
                let lin = window[i].linear.as_ref()?;
                (b.rounded != is_compiled
                    && lin.y == b.value
                    && b.value == ptr(h)
                    && b.count == 8192 * 3072
                    && b.width == 3072)
                    .then_some(b.bias)
            };
            let qb = bias(0, q)?;
            let kb = bias(2, k)?;
            if window[4].linear.as_ref()?.y != ptr(v) {
                return None;
            }
            let mut scratch = vec![v, q, qn, qs, k, kn, ks];
            let mut sources = [0, 0, ptr(v)];
            let mut phases = [0; 2];
            let arithmetic = rotations.get(&(first + 6))?.arithmetic;
            let kernel = match arithmetic {
                packet_rotary::Arithmetic::Separate if is_compiled => return None,
                packet_rotary::Arithmetic::Separate => kernels[0]?,
                packet_rotary::Arithmetic::ComplexFma => kernels[if is_compiled { 2 } else { 1 }]?,
                packet_rotary::Arithmetic::RoundedProducts => return None,
            };
            for (n, input) in [qs, ks].into_iter().enumerate() {
                let rot = rotations.get(&(first + 6 + n))?;
                if rot.arithmetic != arithmetic {
                    return None;
                }
                window[6 + n].rotary.as_ref()?;
                if rot.io[1] != input || rot.heads != 24 || rot.pairs != 8192 * 24 * 64 {
                    return None;
                }
                phases[n] = rot.io[2];
                sources[n] = ptr(rot.io[0]);
                scratch.extend(rot.temporaries);
                scratch.push(rot.io[0]);
            }
            if phases[0] != phases[1]
                || !window[22]
                    .joined_inputs
                    .as_ref()?
                    .matches_image_qkv(sources)
            {
                return None;
            }
            let scratch_count = scratch.len();
            let scratch: HashSet<_> = scratch.into_iter().collect();
            if scratch.len() != scratch_count
                || [
                    vb,
                    qg,
                    kg,
                    phases[0],
                    stages[1].insts[0].t[2],
                    stages[3].insts[0].t[2],
                    stages[0].insts[0].t[1],
                ]
                .iter()
                .any(|h| scratch.contains(h))
            {
                return None;
            }
            let retained = [
                vb,
                qg,
                kg,
                phases[0],
                stages[1].insts[0].t[2],
                stages[3].insts[0].t[2],
            ];
            if is_compiled
                && (group.result.base % 8 != 0 || retained.iter().any(|&h| ptr(h) % 16 != 0))
            {
                return None;
            }
            if stages[8..22]
                .iter()
                .flat_map(|p| &p.insts)
                .any(|d| retained.contains(&d.t[0]))
            {
                return None;
            }
            // Every skipped result is produced inside the validated eight-program chain.
            // Only the three image halves of the subsequent joint assembly may read it.
            for offset in (0..8).chain([17, 19, 21]) {
                let allowed_here = if offset < 8 {
                    scratch.clone()
                } else {
                    HashSet::from([stages[offset].insts.first()?.t[1]])
                };
                allowed.insert(first + offset, allowed_here);
            }
            temporaries.extend(scratch.into_iter().map(usize::from));
            params.insert(
                first,
                (
                    kernel,
                    [
                        group.result.base,
                        qb,
                        kb,
                        ptr(vb),
                        ptr(qg),
                        ptr(kg),
                        ptr(phases[0]),
                    ],
                ),
            );
        }
        if temporaries.iter().any(|&h| {
            blob.tensors[h].init.is_some()
                || pipeline
                    .tensors
                    .values()
                    .any(|t| t.name == blob.tensors[h].name)
        }) {
            return None;
        }
        for (i, prog) in blob.progs.iter().enumerate() {
            if prog.insts.iter().any(|d| {
                !packet::dev::explicit_image_tensor_access(d.op)
                    || d.t.iter().any(|h| {
                        temporaries.contains(&usize::from(*h))
                            && !allowed.get(&i).is_some_and(|v| v.contains(h))
                    })
            }) {
                return None;
            }
        }
        Some(Self {
            params,
            temporaries,
            access: Default::default(),
        })
    }
}

pub(super) struct EditRows {
    context: Option<context::Context>,
    mlp_output: Option<mlp_output::MlpOutput>,
    pub(super) adaptive: Option<adaptive::Adaptive>,
    private: Option<PrivateGelu>,
    direct: Option<ImageQkvJoins>,
    routes: HashMap<usize, (usize, u32)>,
    groups: Vec<RowGroup>,
    gelu_quant: Option<KernelFn>,
    widen_bias: Option<KernelFn>,
    widen_bias_f32: Option<KernelFn>,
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
        unaliased: Option<&[DeviceMem]>,
        promoted: &HashMap<usize, packet::dev::LayerMod3072>,
        rotations: &HashMap<usize, packet_rotary::Shape>,
    ) -> Result<Option<Self>> {
        let file = dir.join("edit_row_e4m3.cubin");
        let Some(asset) = asset else {
            return Ok(None);
        };
        let Some(pipeline) = asset.pipelines().iter().find(|p| {
            p.strings.get("image.precision").map(String::as_str) == Some("edit-image-row-e4m3-v1")
        }) else {
            return Ok(None);
        };
        let reject =
            || RuntimeError::Rejected("unsupported explicit Edit E4M3 trial packet".into());
        let blocks = pipeline
            .parameters
            .get("image.precision.blocks")
            .copied()
            .unwrap_or(1) as usize;
        if be.compute_capability() != (9, 0)
            || !matches!(
                (blocks, pipeline.name.as_str(), programs.len()),
                (1, "image.block", 46) | (60, "image.denoiser", _)
            )
        {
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
        let widen_bias =
            if be.module_global_u32(&module, "plow_edit_row_widen_bias_abi")? == Some(1) {
                Some(be.get_function(&module, "widen_bias")?)
            } else {
                None
            };
        let widen_bias_f32 =
            if be.module_global_u32(&module, "plow_edit_row_widen_bias_f32_abi")? == Some(1) {
                Some(be.get_function(&module, "widen_bias_f32")?)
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
        let input = Arc::new(be.alloc(0, 8192 * 12288)?);
        let scales = Arc::new(be.alloc(0, 8192 * 4)?);
        let result = Arc::new(be.alloc(0, 8192 * 12288 * 2)?);
        let mut temporary_handles = Vec::new();
        let mut private_count = 0;
        let mut previous_projection = None;
        let mut weight_pointers = HashSet::new();
        for block in 0..blocks {
            for (names, k, width) in groups_and_shapes {
                let m = 8192;
                let n = width * names.len() as u32;
                let weights = be.alloc(0, n as u64 * k as u64)?;
                let weight_scales = be.alloc(0, n as u64 * 4)?;
                let mut indices = Vec::new();
                for (part, role) in names.iter().enumerate() {
                    let ix = *pipeline
                        .programs
                        .get(&plow_asset::packet_pipeline::edit_row_role(
                            role, block, blocks,
                        ))
                        .ok_or_else(reject)? as usize;
                    let p = blob.progs.get(ix).ok_or_else(reject)?;
                    let lin = programs
                        .get(ix)
                        .and_then(|p| p.linear.as_ref())
                        .ok_or_else(reject)?;
                    if previous_projection.is_some_and(|prev| ix <= prev)
                        || !weight_pointers.insert(lin.w)
                    {
                        return Err(reject());
                    }
                    previous_projection = Some(ix);
                    let dims = projection_shape(&p.insts, |h| {
                        blob.tensors.get(h as usize).map(|t| t.bytes)
                    })?;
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
                    input: input.clone(),
                    scales: scales.clone(),
                    result: result.clone(),
                });
            }
            let private_role = plow_asset::packet_pipeline::edit_row_role(
                plow_asset::packet_pipeline::EDIT_ROW_E4M3_PRIVATE_GELU,
                block,
                blocks,
            );
            if let Some(&stage) = pipeline.programs.get(&private_role) {
                private_count += 1;
                let stage = stage as usize;
                if gelu_quant.is_none()
                    || groups[block * 4 + 2].first + 1 != stage
                    || groups[block * 4 + 3].first != stage + 1
                {
                    return Err(reject());
                }
                let (h, count, width) =
                    packet::dev::bias_gelu_shape(&blob.progs[stage].insts).ok_or_else(reject)?;
                let temporary = [h[0], h[1]];
                if temporary[0] == temporary[1]
                    || temporary.iter().any(|&h| {
                        pipeline
                            .tensors
                            .values()
                            .any(|t| t.name == blob.tensors[h as usize].name)
                    })
                    || !packet::dev::gelu_dead_or_redefined(
                        temporary,
                        count / width,
                        width,
                        blob.progs[stage + 2..]
                            .iter()
                            .flat_map(|p| p.insts.iter().copied()),
                    )
                {
                    return Err(reject());
                }
                for handle in temporary {
                    if !temporary_handles.contains(&(handle as usize)) {
                        temporary_handles.push(handle as usize);
                    }
                }
            }
        }
        if private_count != 0 && private_count != blocks {
            return Err(reject());
        }
        let private = if temporary_handles.is_empty() {
            None
        } else {
            if !(0..programs.len())
                .all(|i| pipeline.programs.get(&format!("forward.{i}")).copied() == Some(i as u32))
            {
                return Err(reject());
            }
            Some(PrivateGelu {
                access: Default::default(),
                kernel: be.get_function(&module, "gelu_quant_private_b16")?,
                temporaries: temporary_handles,
            })
        };
        let direct = if let Some(tensors) = unaliased.filter(|_| private.is_some()) {
            let optional = |marker, symbol| -> Result<Option<KernelFn>> {
                if be.module_global_u32(&module, marker)? == Some(1) {
                    Ok(Some(be.get_function(&module, symbol)?))
                } else {
                    Ok(None)
                }
            };
            let kernels = [
                optional("plow_edit_image_qkv_join_abi", "edit_image_qkv_join")?,
                optional("plow_edit_image_qkv_fma_abi", "edit_image_qkv_fma")?,
                optional("plow_edit_image_qk_compiled_abi", "edit_image_qk_compiled")?,
            ];
            ImageQkvJoins::new(
                kernels, rotations, &groups, blob, programs, tensors, pipeline,
            )
        } else {
            None
        };
        let context = match unaliased {
            Some(tensors) => {
                context::Context::load(be, &module, asset, &groups, blob, programs, tensors)?
            }
            None => None,
        };
        let mlp_output = match unaliased {
            Some(tensors) => {
                mlp_output::MlpOutput::load(be, &module, asset, &groups, blob, programs, tensors)?
            }
            None => None,
        };
        be.stream_synchronize(stream)?;
        let adaptive = adaptive::Adaptive::load(
            be, &module, blob, programs, asset, unaliased, promoted, &groups,
        )?;
        Ok(Some(Self {
            context,
            mlp_output,
            adaptive,
            private,
            direct,
            routes,
            groups,
            gelu_quant,
            widen_bias,
            widen_bias_f32,
            _module: module,
        }))
    }

    pub(super) fn adaptive(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        stage: usize,
        private: bool,
        prepared: &mut Option<usize>,
    ) -> Result<bool> {
        match &self.adaptive {
            Some(a) => a.run(be, stream, stage, private, prepared),
            None => Ok(false),
        }
    }

    pub(super) fn context_packing(&self, at: usize, complete: bool) -> Option<SplitPacking> {
        self.context.as_ref()?.packing(at, complete)
    }

    pub(super) fn observe(&self, handle: usize) -> bool {
        if let Some(output) = &self.mlp_output {
            output.observe(handle);
        }
        if let Some(context) = &self.context {
            context.observe(handle);
        }
        if self.adaptive.as_ref().is_some_and(|a| !a.observe(handle)) {
            return false;
        }
        if let Some(direct) = self
            .direct
            .as_ref()
            .filter(|p| p.temporaries.contains(&handle))
        {
            let access = direct.access.get().requested();
            direct.access.set(access);
            if access == packet_rotary::ScratchAccess::Elided {
                return false;
            }
        }
        let Some(private) = &self.private else {
            return true;
        };
        if !private.temporaries.contains(&handle) {
            return true;
        }
        let access = private.access.get().requested();
        private.access.set(access);
        access != packet_rotary::ScratchAccess::Elided
    }

    pub(super) fn start_image_join(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        program: usize,
        input: &ProjectionInput,
    ) -> Result<Option<(KernelFn, [u64; 7])>> {
        let Some((direct, params)) = self
            .direct
            .as_ref()
            .and_then(|d| Some((d, d.params.get(&program)?)))
        else {
            return Ok(None);
        };
        if direct.access.get() == packet_rotary::ScratchAccess::Inspect {
            return Ok(None);
        }
        let group = &self.groups[self.routes[&program].0];
        group.project(be, stream, input)?;
        direct.access.set(packet_rotary::ScratchAccess::Elided);
        Ok(Some(*params))
    }

    pub(super) fn run_mlp(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        seq: &[usize],
        pos: usize,
        programs: &[Program],
        input: &ProjectionInput,
        complete_unobserved_forward: bool,
        allow_output_fusion: bool,
    ) -> Result<usize> {
        let Some(kernel) = self.gelu_quant else {
            return Ok(0);
        };
        let Some(&[u, mid, d]) = seq.get(pos..).and_then(|tail| tail.first_chunk::<3>()) else {
            return Ok(0);
        };
        let Some(&(g, 0)) = self.routes.get(&u) else {
            return Ok(0);
        };
        if g % 4 != 2 {
            return Ok(0);
        }
        let (up, down) = (&self.groups[g], &self.groups[g + 1]);
        if u != up.first || d != down.first || u + 1 != mid || mid + 1 != d {
            return Ok(0);
        }
        let (Some(up_linear), Some(gelu), Some(down_linear)) = (
            &programs[u].linear,
            &programs[mid].bias_gelu,
            &programs[d].linear,
        ) else {
            return Ok(0);
        };
        let [mut activated, mut biased, mut bias] = gelu.pointers;
        if biased != up_linear.y
            || activated != down_linear.x
            || biased == activated
            || gelu.row_parameter * 4 != down.dims[2]
        {
            return Ok(0);
        }
        let private = self.private.as_ref().filter(|p| {
            complete_unobserved_forward && p.access.get() != packet_rotary::ScratchAccess::Inspect
        });
        let kernel = private.map_or(kernel, |p| p.kernel);
        up.project(be, stream, input)?;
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
        let consumed = match self.mlp_output.as_ref() {
            Some(out)
                if allow_output_fusion
                    && seq.get(pos + 3) == Some(&(d + 1))
                    && out.run(be, stream, d, complete_unobserved_forward)? =>
            {
                4
            }
            _ => {
                down.widen(be, stream, down_linear.y, 0, None)?;
                3
            }
        };
        if let Some(private) = private {
            private.access.set(packet_rotary::ScratchAccess::Elided);
        }
        Ok(consumed)
    }

    pub(super) fn run(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        seq: &[usize],
        pos: usize,
        linear: &Linear,
        input: &ProjectionInput,
        next_bias: Option<&packet_pointwise::RowBias>,
    ) -> Result<usize> {
        let Some(&(group, part)) = self.routes.get(&seq[pos]) else {
            return Ok(0);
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
            group.project(be, stream, input)?;
        }
        let bias = next_bias
            .and_then(|b| {
                (if b.rounded {
                    self.widen_bias
                } else {
                    self.widen_bias_f32
                })
                .map(|k| (k, b))
            })
            .filter(|(_, b)| {
                b.value == linear.y
                    && b.width == group.width
                    && b.count == group.dims[0] * group.width
                    && (b.bias + u64::from(b.width) * 4 <= b.value
                        || b.value + u64::from(b.count) * 4 <= b.bias)
            })
            .map(|(kernel, b)| (kernel, b.bias));
        group.widen(be, stream, linear.y, part, bias)?;
        Ok(if bias.is_some() { 2 } else { 1 })
    }
}

impl RowGroup {
    fn project(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        input: &ProjectionInput,
    ) -> Result<()> {
        match *input {
            ProjectionInput::Wide(src) => self.quantize(be, stream, src, false)?,
            ProjectionInput::Bf16(src) => self.quantize(be, stream, src, true)?,
            ProjectionInput::Prepared => (),
        }
        self.matmul(stream)
    }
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
    fn widen(
        &self,
        be: &CudaBackend,
        stream: &CudaStream,
        target: u64,
        part: u32,
        bias: Option<(KernelFn, u64)>,
    ) -> Result<()> {
        let [m, n, _] = self.dims;
        let (mut src, mut dst, mut part, mut width, mut stride) =
            (self.result.base, target, part, self.width, n);
        let mut bias_ptr = bias.map_or(0, |(_, ptr)| ptr);
        let mut args = [
            std::ptr::from_mut(&mut src).cast(),
            std::ptr::from_mut(&mut dst).cast(),
            std::ptr::from_mut(&mut part).cast(),
            std::ptr::from_mut(&mut width).cast(),
            std::ptr::from_mut(&mut stride).cast(),
            std::ptr::from_mut(&mut bias_ptr).cast(),
        ];
        be.launch_kernel(
            bias.map_or(self.kernels[2], |(kernel, _)| kernel),
            m * width / 1024,
            256,
            0,
            &mut args[..if bias.is_some() { 6 } else { 5 }],
            Some(stream),
        )?;
        Ok(())
    }
}
