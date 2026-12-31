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
//! With `--segments` each global-queue segment of every role in the comma list ROLE is timed by its
//! own events (JSON lines `{"role":..,"segment":..,"kernel":..,"us":..}` after one
//! `{"role":..,"us":..}` for the whole program): library, direct-entry and interpreter launches.
//! `PB_STEP_FRAMES=N` fills every `stream.n.K` with N * `lengths.K.rows_per_frame` (a stateful
//! codec step of N frames per item instead of zero-length items). `--sweep` lines carry the op.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("packet_bench requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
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
    if let Ok(total_slots) = pipeline
        .parameter("voxcpm.max_slots")
        .or_else(|_| pipeline.parameter("stream.slots"))
    {
        let total = total_slots as u32;
        if total >= 2 {
            let scratch = total - 1;
            rt.configure_slot_caches(total, scratch)?;
            rt.ensure_slot_mapped(63u32.min(scratch.saturating_sub(1)), total)?;
        }
    }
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
    if args.iter().any(|a| a == "--segments") {
        for role in pos[2].split(',') {
            let program = pipeline.program(role)?;
            for _ in 0..iters {
                rt.run(program)?;
            }
            let whole = rt.last_run_us();
            println!("{{\"role\":\"{role}\",\"us\":{whole:.2}}}");
            for (n, (kernel, us)) in rt.time_segments(program, iters)?.into_iter().enumerate() {
                println!("{{\"role\":\"{role}\",\"segment\":{n},\"kernel\":\"{kernel}\",\"us\":{us:.2}}}");
            }
        }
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
