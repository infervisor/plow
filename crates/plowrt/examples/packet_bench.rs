//! Time one program role of a packet on the CUDA packet runtime (inputs left zeroed):
//! `packet_bench PACKET PIPELINE ROLE [ITERS] [--sweep[=CAPS]]`. With `--sweep` every instruction
//! cap 0..=n_inst (or 0..=CAPS) is timed in this process (JSON lines `{"cap":..,"op":..,"blocks":..,
//! "us":..}`, `op` the instruction cap - 1 adds): the marginal cost of instruction i is
//! us(cap = i + 1) - us(cap = i). With `--each` and ROLE a prefix, every program
//! of the role sequence `ROLE.<n>` is timed alone (JSON lines `{"role":..,"program":..,"us":..}`);
//! with `--seq` the whole sequence is timed as one CUDA graph.
//! `PB_IN=NAME=FILE,..` writes raw little-endian inputs (zero-padded) before timing.
//! `PB_PRE=ROLE,..` runs those programs once first (e.g. the encoder, so a CFM program sees real
//! key lengths instead of zeroed inputs).
//! `PB_STEP_FRAMES=N` fills every `stream.n.K` with N * `lengths.K.rows_per_frame` (a stateful
//! codec step of N frames per item instead of zero-length items). `--sweep` lines carry the op.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "tpu")]
    if std::env::args().nth(1).as_deref() == Some("--tpu") {
        return tpu_block();
    }
    #[cfg(feature = "cuda")]
    return cuda_bench();
    #[cfg(not(feature = "cuda"))]
    Err("packet_bench needs --features cuda, or --features tpu and --tpu".into())
}

// --bindings uses JSON maps of step input and requested result names to raw tensor paths.
// State stays on device across launches. The first launch warms the executable.
#[cfg(feature = "tpu")]
fn tpu_block() -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::asset::Checkpoint;
    use plowrt::device::pjrt::{ElemTy, PjrtDevice};
    use plowrt::exec::tpu::{ArgKind, TpuPrograms};
    use std::path::Path;
    let args: Vec<_> = std::env::args().skip(2).collect();
    let [lib, objects, checkpoint, name, input, output, iters, extra @ ..] = args.as_slice() else {
        return Err("usage: packet_bench --tpu LIB OBJECT_DIR CHECKPOINT PROGRAM INPUT OUTPUT ITERS [VALID_FRAMES|--bindings [--chain-hidden]] [--state-bindings JSON] [--resident-variant DIR]...".into());
    };
    let iters = iters.parse::<std::num::NonZeroU32>()?.get();
    let dev = PjrtDevice::open(Path::new(lib))?;
    let ckpt = Checkpoint::open(Path::new(checkpoint))?;
    let options = extra
        .iter()
        .position(|arg| arg == "--resident-variant")
        .unwrap_or(extra.len());
    let mut directories = vec![Path::new(objects)];
    for pair in extra[options..].chunks(2) {
        match pair {
            [flag, dir] if flag == "--resident-variant" => directories.push(Path::new(dir)),
            _ => return Err("expected --resident-variant DIR".into()),
        }
    }
    let (extra, state_map) = match &extra[..options] {
        [rest @ .., flag, path] if flag == "--state-bindings" => (rest, Some(path)),
        rest => (rest, None),
    };
    let loading = std::time::Instant::now();
    let mut set = TpuPrograms::load_variants(dev, 0, &directories, &ckpt)?;
    let load_ms = loading.elapsed().as_secs_f64() * 1000.0;
    let persistent_bytes = set.persistent_bytes();
    let sequence = name
        .split(',')
        .map(|n| {
            set.program(n)
                .ok_or_else(|| format!("unknown TPU program {n}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let id = sequence[0];
    let tensor_type = |name: &str| match name {
        "bf16" => Ok(ElemTy::Bf16),
        "f32" => Ok(ElemTy::F32),
        "s32" => Ok(ElemTy::S32),
        "u32" => Ok(ElemTy::U32),
        _ => Err(format!("unsupported input type {name}")),
    };
    if let Some(path) = state_map {
        let mut files: std::collections::BTreeMap<String, std::path::PathBuf> =
            serde_json::from_slice(&std::fs::read(path)?)?;
        let mut initialized = std::collections::HashSet::new();
        for &part in &sequence {
            let states: Vec<_> = set
                .signature(part)
                .args
                .iter()
                .filter(|arg| arg.kind == ArgKind::State)
                .cloned()
                .collect();
            for arg in states {
                if initialized.insert(arg.name.clone()) {
                    let path = files
                        .remove(&arg.name)
                        .ok_or_else(|| format!("missing state {}", arg.name))?;
                    set.write_state(
                        &arg.name,
                        tensor_type(&arg.dtype)?,
                        &arg.shape,
                        &std::fs::read(path)?,
                    )?;
                }
            }
        }
        if !files.is_empty() {
            return Err("unexpected TPU state bindings".into());
        }
    }
    let sig = set.signature(id);
    let step: Vec<_> = sig
        .args
        .iter()
        .filter(|a| a.kind == ArgKind::Step)
        .collect();
    let non_state: Vec<_> = sig
        .results
        .iter()
        .enumerate()
        .filter(|(i, _)| !sig.args.iter().any(|a| a.result == Some(*i)))
        .map(|(_, name)| name.as_str())
        .collect();
    let chain_bindings = extra == ["--bindings", "--chain-hidden"];
    let bindings = extra == ["--bindings"] || chain_bindings;
    if chain_bindings
        && (non_state != ["out.hidden"]
            || step.first().map(|a| a.name.as_str()) != Some("in.hidden"))
    {
        return Err("--chain-hidden requires a hidden-to-hidden block".into());
    }
    if !bindings && non_state != ["out.hidden"] {
        return Err("expected a hidden-row program".into());
    }
    let mut inputs = Vec::new();
    match (step.as_slice(), extra) {
        (params, _) if bindings => {
            let mut files: std::collections::BTreeMap<String, std::path::PathBuf> =
                serde_json::from_slice(&std::fs::read(input)?)?;
            for param in params {
                let path = files
                    .remove(&param.name)
                    .ok_or_else(|| format!("missing input {}", param.name))?;
                let ty = tensor_type(&param.dtype)?;
                inputs.push((
                    param.name.as_str(),
                    set.device()
                        .buffer_from_host(0, ty, &param.shape, &std::fs::read(path)?)?,
                ));
            }
            if !files.is_empty() {
                return Err("unexpected TPU step input bindings".into());
            }
        }
        ([hidden, scalars @ ..], []) if hidden.name == "in.hidden" && hidden.dtype == "bf16" => {
            let x = set.device().buffer_from_host(
                0,
                ElemTy::Bf16,
                &hidden.shape,
                &std::fs::read(input)?,
            )?;
            inputs.push(("in.hidden", x));
            for arg in scalars {
                if arg.dtype != "s32" || !(arg.shape.is_empty() || arg.shape == [sig.slots as i64])
                {
                    return Err("expected decoder scalar input".into());
                }
                let (name, value) = match arg.name.as_str() {
                    "in.pos" => (
                        "in.pos",
                        i32::try_from(sig.ctx.checked_sub(sig.rows).ok_or("short context")?)?,
                    ),
                    "in.audio_rows" => (
                        "in.audio_rows",
                        i32::try_from(
                            sig.args
                                .iter()
                                .find(|a| {
                                    a.name.starts_with("cross.k.") || a.name.contains(".cross.k.")
                                })
                                .ok_or("missing cross keys")?
                                .shape[0],
                        )?,
                    ),
                    _ => return Err("unknown decoder input".into()),
                };
                let values = vec![value; arg.shape.first().copied().unwrap_or(1) as usize];
                inputs.push((
                    name,
                    set.device().buffer_from_host(
                        0,
                        ElemTy::S32,
                        &arg.shape,
                        bytemuck::cast_slice(&values),
                    )?,
                ));
            }
        }
        ([mel, count], [n])
            if mel.name == "in.mel"
                && mel.dtype == "bf16"
                && count.name == "in.frames"
                && count.dtype == "s32" =>
        {
            let n = n.parse::<i32>()?;
            if mel.shape.len() != 2 || n < 1 || i64::from(n) > mel.shape[0] {
                return Err("valid frame count outside mel bucket".into());
            }
            inputs.push((
                "in.mel",
                set.device().buffer_from_host(
                    0,
                    ElemTy::Bf16,
                    &mel.shape,
                    &std::fs::read(input)?,
                )?,
            ));
            inputs.push((
                "in.frames",
                set.device()
                    .buffer_from_host(0, ElemTy::S32, &[], &n.to_ne_bytes())?,
            ));
        }
        _ => return Err("expected encoder block input, or mel input with VALID_FRAMES".into()),
    }
    for &part in &sequence[1..] {
        let next = set.signature(part);
        let results = next
            .results
            .iter()
            .enumerate()
            .filter(|(i, _)| !next.args.iter().any(|arg| arg.result == Some(*i)))
            .map(|(_, name)| name.as_str());
        if step.first().map(|arg| arg.name.as_str()) != Some("in.hidden")
            || non_state != ["out.hidden"]
            || !results.eq(["out.hidden"])
            || !next
                .args
                .iter()
                .filter(|arg| arg.kind == ArgKind::Step)
                .eq(step.iter().copied())
        {
            return Err(
                "a block sequence requires matching step inputs and a hidden output".into(),
            );
        }
    }
    let output_names: Vec<String> = non_state.into_iter().map(str::to_owned).collect();
    let inputs: Vec<_> = inputs
        .into_iter()
        .map(|(name, buf)| (name.to_owned(), buf))
        .collect();
    let step: Vec<_> = inputs
        .iter()
        .map(|(name, buf)| (name.as_str(), buf))
        .collect();
    let mut launch = |step: &[(&str, &plowrt::device::pjrt::Buf)]| -> plowrt::Result<_> {
        let (mut out, mut event) = set.launch(id, step)?;
        for &part in &sequence[1..] {
            let mut args = smallvec::SmallVec::<[(&str, &plowrt::device::pjrt::Buf); 4]>::new();
            args.push(("in.hidden", &out[0]));
            args.extend_from_slice(&step[1..]);
            let next = set.launch(part, &args)?;
            drop(args);
            (out, event) = next;
        }
        Ok((out, event))
    };
    let (warm, ready) = launch(&step)?;
    ready.wait()?;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let (_, event) = launch(&step)?;
        event.wait()?;
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    let mut timing = serde_json::json!({"program":name, "iters":iters, "us":us, "load_ms":load_ms, "persistent_bytes":persistent_bytes});
    if (!bindings || chain_bindings) && inputs[0].0 == "in.hidden" {
        let (mut hidden, ready) = launch(&step)?;
        ready.wait()?;
        let start = std::time::Instant::now();
        let mut last = None;
        for _ in 0..iters {
            let mut args = step.clone();
            args[0].1 = &hidden[0];
            let (next, done) = launch(&args)?;
            hidden = next;
            last = Some(done);
        }
        last.unwrap().wait()?;
        timing["chained_us"] = (start.elapsed().as_secs_f64() * 1e6 / f64::from(iters)).into();
    }
    if bindings {
        let requested: std::collections::BTreeMap<String, std::path::PathBuf> =
            serde_json::from_slice(&std::fs::read(output)?)?;
        for (name, path) in requested {
            let i = output_names
                .iter()
                .position(|n| *n == name)
                .ok_or_else(|| format!("unknown non-state result {name}"))?;
            std::fs::write(path, set.device().readback(&warm[i])?)?;
        }
    } else {
        std::fs::write(output, set.device().readback(&warm[0])?)?;
    }
    println!("{timing}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_bench() -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::gpu::packet_exec::CudaPacketRuntime;
    use plowrt::exec::packet_runtime::{PacketAsset, PacketRuntime};
    let args: Vec<String> = std::env::args().collect();
    let sweep = args
        .iter()
        .any(|a| a == "--sweep" || a.starts_with("--sweep="));
    let caps: Option<usize> = args
        .iter()
        .find_map(|a| a.strip_prefix("--sweep="))
        .map(str::parse)
        .transpose()?;
    let each = args.iter().any(|a| a == "--each");
    let pos: Vec<&String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .collect();
    if !(3..=4).contains(&pos.len()) {
        return Err(
            "usage: packet_bench PACKET PIPELINE ROLE [ITERS] [--sweep[=CAPS]|--each]".into(),
        );
    }
    let path = std::path::Path::new(pos[0]);
    let iters: usize = pos.get(3).map_or(Ok(50), |s| s.parse())?;
    let mut rt = CudaPacketRuntime::load(path, 0)?;
    let asset = PacketAsset::load(path)?;
    // PIPELINE is a pipeline name or its driver (`codec.v1`).
    let pipeline = asset
        .bind(pos[1], &rt)
        .or_else(|_| asset.bind_driver(pos[1], &rt))?;
    if let Ok(n) = std::env::var("PB_STEP_FRAMES") {
        let n: u32 = n.parse()?;
        for k in 0..pipeline.parameter("lengths.count")? {
            let rpf = pipeline.parameter(&format!("lengths.{k}.rows_per_frame"))? as u32;
            let t = pipeline.tensor(&format!("stream.n.{k}"))?;
            rt.write_tensor(t, bytemuck::cast_slice(&vec![n * rpf; t.bytes / 4]))?;
        }
    }
    // `PB_IN=NAME=FILE,..`: representative inputs (a sampler with zeroed controls skips its draw).
    if let Ok(list) = std::env::var("PB_IN") {
        for spec in list.split(',').filter(|s| !s.is_empty()) {
            let (name, file) = spec
                .split_once('=')
                .ok_or(format!("PB_IN {spec}: expected NAME=FILE"))?;
            let t = match pipeline.tensor(name) {
                Ok(t) => t,
                Err(_) => rt.tensor(name).ok_or(format!("no tensor {name}"))?,
            };
            let mut bytes = std::fs::read(file)?;
            if bytes.len() > t.bytes {
                return Err(format!(
                    "{file}: {} bytes exceed the tensor ({})",
                    bytes.len(),
                    t.bytes
                )
                .into());
            }
            bytes.resize(t.bytes, 0);
            rt.write_tensor(t, &bytes)?;
        }
    }
    if let Ok(pre) = std::env::var("PB_PRE") {
        for role in pre.split(',') {
            rt.run(pipeline.program(role)?)?;
        }
    }
    if each {
        for (n, program) in pipeline.program_sequence(pos[2])?.into_iter().enumerate() {
            for _ in 0..3 {
                rt.run(program)?;
            }
            let mut us: Vec<f64> = (0..iters)
                .map(|_| rt.run(program).map(|_| rt.last_run_us()))
                .collect::<Result<_, _>>()?;
            us.sort_by(f64::total_cmp);
            println!(
                "{{\"role\":\"{}.{n}\",\"program\":{program},\"us\":{:.2}}}",
                pos[2],
                us[iters / 2]
            );
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "--seq") {
        // The whole role sequence `ROLE.<n>` as one CUDA graph.
        let programs = pipeline.program_sequence(pos[2])?;
        for _ in 0..3 {
            rt.run_sequence(&programs)?;
        }
        let mut us: Vec<f64> = (0..iters)
            .map(|_| rt.run_sequence(&programs).map(|_| rt.last_run_us()))
            .collect::<Result<_, _>>()?;
        us.sort_by(f64::total_cmp);
        println!(
            "{{\"role\":\"{}\",\"programs\":{},\"us\":{:.2}}}",
            pos[2],
            programs.len(),
            us[iters / 2]
        );
        return Ok(());
    }
    let program = pipeline.program(pos[2])?;
    let mut time = |rt: &mut CudaPacketRuntime| -> Result<f64, Box<dyn std::error::Error>> {
        for _ in 0..3 {
            rt.run(program)?;
        }
        let mut us = Vec::with_capacity(iters);
        for _ in 0..iters {
            rt.run(program)?;
            us.push(rt.last_run_us());
        }
        us.sort_by(f64::total_cmp);
        Ok(us[iters / 2])
    };
    if sweep {
        let raw = std::fs::read(path)?;
        let insts =
            std::mem::take(&mut plowrt::asset::devblob::DevBlob::parse(&raw)?.progs[program].insts);
        for cap in 0..=caps.map_or(insts.len(), |c| c.min(insts.len())) {
            rt.set_debug_max_inst(cap as u32)?;
            let (op, blocks, i, j) =
                cap.checked_sub(1)
                    .map_or((String::new(), 0, [0; 8], [0; 3]), |k| {
                        let op = insts[k].op;
                        let name = packet::dev::DevOp::from_u16(op).map(|o| format!("{o:?}"));
                        (
                            name.unwrap_or_else(|| op.to_string()),
                            insts[k].blocks,
                            insts[k].i,
                            insts[k].fj,
                        )
                    });
            println!(
                "{{\"cap\":{cap},\"op\":\"{op}\",\"blocks\":{blocks},\"i\":{i:?},\"fj\":{j:?},\"us\":{:.2}}}",
                time(&mut rt)?
            );
        }
        rt.set_debug_max_inst(u32::MAX)?;
    }
    let us = time(&mut rt)?;
    println!("role={} program={program} median_us={us:.1}", pos[2]);
    Ok(())
}
