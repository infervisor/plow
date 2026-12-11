//! Run one program sequence of any packet on the CUDA packet runtime:
//! `packet_run PACKET PIPELINE ROLE [--stages N] [--iters K] [--in NAME=FILE]... [--out NAME=FILE]...`
//! NAME is a pipeline tensor role or a packet tensor name. Inputs are raw little-endian bytes,
//! zero-padded to the tensor; outputs are the whole tensor. Runs the first N programs of the
//! sequence `ROLE.0, ROLE.1, ...` K times and prints the median GPU time per program.
//! `--before ROLE2` runs the sequence `ROLE2.*` once first, with the `--before-in NAME=FILE`
//! inputs that follow it (e.g. a packet's cache-filling programs); repeat it for several runs.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("packet_run requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::packet_runtime::{load_packet_asset_on, PacketTensor};
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: packet_run PACKET PIPELINE ROLE [--stages N] [--iters K] [--in NAME=FILE]... [--out NAME=FILE]...".into());
    }
    let path = std::path::Path::new(&args[1]);
    if args[3] == "--prompt-fixture" {
        if args.len() != 7 {
            return Err("usage: packet_run PACKET PIPELINE --prompt-fixture DIRECTORY TOKENIZER VISION_ROWS".into());
        }
        return prompt_fixture(
            path,
            &args[2],
            std::path::Path::new(&args[4]),
            std::path::Path::new(&args[5]),
            std::path::Path::new(&args[6]),
        );
    }
    if args[3] == "--flow-fixture" {
        if args.len() < 5 {
            return Err("missing flow fixture directory".into());
        }
        let stages = match &args[5..] {
            [] => None,
            [flag, pos, neg, moments] if flag == "--edit-stages" => Some([pos.as_str(), neg.as_str(), moments.as_str()]),
            _ => return Err("usage: packet_run PACKET PIPELINE --flow-fixture DIRECTORY [--edit-stages POSITIVE NEGATIVE MOMENTS]".into()),
        };
        return flow_fixture(path, &args[2], std::path::Path::new(&args[4]), stages);
    }
    let (asset, mut loaded) = load_packet_asset_on(path, "cuda", 0)?;
    let pipeline = asset.bind(&args[2], loaded.runtime.as_ref())?;
    let rt = &mut loaded.runtime;
    let mut programs = pipeline.program_sequence(&args[3])?;
    let (mut iters, mut inputs, mut outputs) = (1usize, Vec::new(), Vec::new());
    let mut attention_padding = None;
    let mut before: Vec<(Vec<usize>, Vec<(PacketTensor, String)>)> = Vec::new();
    let mut it = args[4..].iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--attention-prefix-padding" => {
                let (rows, skip) = value
                    .split_once(',')
                    .ok_or("expected TOTAL_ROWS,SKIP_ROWS")?;
                attention_padding = Some((rows.parse::<u32>()?, skip.parse::<u32>()?));
            }
            "--stages" => programs.truncate(value.parse()?),
            "--iters" => iters = value.parse()?,
            "--before" => before.push((pipeline.program_sequence(value)?, Vec::new())),
            "--in" | "--out" | "--before-in" => {
                let (name, file) = value
                    .split_once('=')
                    .ok_or(format!("{flag} {value}: expected NAME=FILE"))?;
                let tensor: PacketTensor = match pipeline.tensor(name) {
                    Ok(t) => t,
                    Err(_) => rt.tensor(name).ok_or(format!("no tensor {name}"))?,
                };
                match flag.as_str() {
                    "--in" => inputs.push((tensor, file.to_string())),
                    "--before-in" => before
                        .last_mut()
                        .ok_or("--before-in before any --before")?
                        .1
                        .push((tensor, file.to_string())),
                    _ => outputs.push((tensor, file.to_string())),
                }
            }
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    let write = |rt: &mut Box<dyn plowrt::exec::packet_runtime::PacketRuntime>,
                 inputs: &[(PacketTensor, String)]|
     -> Result<(), Box<dyn std::error::Error>> {
        for (tensor, file) in inputs {
            let mut bytes = std::fs::read(file)?;
            if bytes.len() > tensor.bytes {
                return Err(format!(
                    "{file}: {} bytes exceed the tensor ({})",
                    bytes.len(),
                    tensor.bytes
                )
                .into());
            }
            bytes.resize(tensor.bytes, 0);
            rt.write_tensor(*tensor, &bytes)?;
        }
        Ok(())
    };
    for (sequence, inputs) in &before {
        write(rt, inputs)?;
        rt.run_sequence(sequence)?;
    }
    write(rt, &inputs)?;
    if let Some((rows, skip)) = attention_padding {
        rt.set_attention_prefix_padding(&programs, rows, skip)?;
    }
    let mut us = vec![Vec::with_capacity(iters); programs.len()];
    for _ in 0..iters {
        for (k, &program) in programs.iter().enumerate() {
            rt.run(program)?;
            us[k].push(rt.last_run_us());
        }
    }
    let mut total = 0.0;
    for (k, t) in us.iter_mut().enumerate() {
        t.sort_by(f64::total_cmp);
        total += t[t.len() / 2];
        println!(
            "stage {k} program {} median_us {:.1}",
            programs[k],
            t[t.len() / 2]
        );
    }
    println!("total_us {total:.1}");
    for (tensor, file) in &outputs {
        let mut bytes = vec![0u8; tensor.bytes];
        rt.read_tensor(*tensor, &mut bytes)?;
        std::fs::write(file, bytes)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn flow_fixture(
    path: &std::path::Path,
    pipeline: &str,
    dir: &std::path::Path,
    stages: Option<[&str; 3]>,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::{
        flow_match::{
            pack_reference_moments, packed_image_rotary, sample, vae_decoder_input, Conditioning,
            ExponentialShift,
        },
        packet_runtime::ForwardPacket,
    };
    #[derive(serde::Deserialize)]
    struct Case {
        steps: usize,
        target_rows: usize,
        text_rows: u32,
        grids: Vec<[u32; 2]>,
        axes: [u32; 3],
        theta: f32,
        latents_mean: Vec<f32>,
        latents_std: Vec<f32>,
        guidance: f32,
        scheduler: ExponentialShift,
    }
    let case: Case = serde_json::from_slice(&std::fs::read(dir.join("trajectory.json"))?)?;
    let read_file = |path: &std::path::Path| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        if !bytes.len().is_multiple_of(4) {
            return Err(format!("invalid f32 tensor {}", path.display()).into());
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
            .collect())
    };
    let read = |name: &str| read_file(&dir.join(format!("input.{name}.f32")));
    let mut latent = read("hidden_states")?;
    let rows = case
        .target_rows
        .checked_mul(64)
        .ok_or("target row count overflows")?;
    if rows > latent.len() {
        return Err("target rows exceed sample size".into());
    }
    let (target, reference) = latent.split_at_mut(rows);
    let (image_rotary, text_rotary) =
        packed_image_rotary(&case.grids, case.text_rows, case.axes, case.theta)?;
    if let Some([_, _, moments]) = stages {
        let [_, grid] = case.grids.as_slice() else {
            return Err("the edit fixture needs exactly one reference".into());
        };
        let packed = pack_reference_moments(
            &read_file(moments.as_ref())?,
            *grid,
            &case.latents_mean,
            &case.latents_std,
        )?;
        if packed.len() != reference.len() {
            return Err("invalid reference latent length".into());
        }
        reference.copy_from_slice(&packed);
    }
    let text = match stages {
        Some([pos, _, _]) => read_file(pos.as_ref())?,
        None => read("encoder_hidden_states")?,
    };
    let positive = Conditioning {
        embeddings: &text,
        rotary: &text_rotary,
    };
    let negative_text = (case.guidance > 1.0)
        .then(|| match stages {
            Some([_, neg, _]) => read_file(neg.as_ref()),
            None => read("negative_encoder_hidden_states"),
        })
        .transpose()?;
    let negative = negative_text.as_ref().map(|embeddings| Conditioning {
        embeddings,
        rotary: &text_rotary,
    });
    let sigmas = case.scheduler.sigmas(case.steps, case.target_rows)?;
    let mut packet = ForwardPacket::load(path, pipeline, "cuda")?;
    let start = std::time::Instant::now();
    sample(
        &mut packet,
        target,
        reference,
        &image_rotary,
        &positive,
        negative.as_ref(),
        case.guidance,
        &sigmas,
    )?;
    println!(
        "flow_sampling_ms {}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    std::fs::write(dir.join("native.latents.f32"), bytemuck::cast_slice(target))?;
    let raw = vae_decoder_input(target, case.grids[0], &case.latents_mean, &case.latents_std)?;
    std::fs::write(dir.join("native.vae_input.f32"), bytemuck::cast_slice(&raw))?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn prompt_fixture(
    path: &std::path::Path,
    pipeline: &str,
    dir: &std::path::Path,
    tokenizer: &std::path::Path,
    vision: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::{
        exec::packet_runtime::ForwardPacket,
        serve::mm::image_prompt::{ImagePrompt, VisionRows},
        text::tokenizer::HfTokenizer,
    };
    #[derive(serde::Deserialize)]
    struct Case {
        spec: ImagePrompt,
        prompt: String,
        grid: [usize; 2],
    }
    let case: Case = serde_json::from_slice(&std::fs::read(dir.join("prompt.json"))?)?;
    let pixels = std::fs::read(vision)?;
    if !pixels.len().is_multiple_of(4) {
        return Err("invalid vision embedding representation".into());
    }
    let rows: Vec<_> = pixels
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let tokenizer = HfTokenizer::from_file(tokenizer)?;
    let mut packet = ForwardPacket::load(path, pipeline, "cuda")?;
    let result = case.spec.encode(
        &mut packet,
        &tokenizer,
        &case.prompt,
        &[VisionRows {
            grid: case.grid,
            embeddings: &rows,
        }],
    )?;
    std::fs::write(
        dir.join("native.prompt_embeds.f32"),
        bytemuck::cast_slice(&result),
    )?;
    Ok(())
}
