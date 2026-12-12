//! Run one program sequence of any packet on the CUDA packet runtime:
//! `packet_run PACKET PIPELINE ROLE [--stages N] [--iters K] [--sequence] [--in NAME=FILE]... [--out NAME=FILE]...`
//! NAME is a pipeline tensor role or a packet tensor name. Inputs are raw little-endian bytes,
//! zero-padded to the tensor; outputs are the whole tensor. Runs the first N programs of the
//! sequence `ROLE.0, ROLE.1, ...` K times and prints the median GPU time per program.
//! `--sequence` runs those programs as one dispatch and reports the median total GPU time.
//! `--active-prefix-rows ROWS` exercises rectangular cached attention in a full-prefix sequence.
//! `--attention-prefix-padding TOTAL_ROWS,SKIP_ROWS[,SKIP_ROWS...]` exercises dense suffix variants.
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
        return Err("usage: packet_run PACKET PIPELINE ROLE [--stages N] [--iters K] [--sequence] [--in NAME=FILE]... [--out NAME=FILE]...".into());
    }
    let path = std::path::Path::new(&args[1]);
    if matches!(
        args[3].as_str(),
        "--flow-map-fixture" | "--cached-flow-fixture" | "--edit-pixel-fixture"
    ) {
        let repeats = match &args[4..] {
            [_directory] => 0,
            [_directory, flag, count] if flag == "--iters" => count.parse::<usize>()?,
            _ => return Err(
                "usage: packet_run BUNDLE image.denoiser (--flow-map-fixture | --cached-flow-fixture | --edit-pixel-fixture) DIRECTORY [--iters N]".into(),
            ),
        };
        let d = std::path::Path::new(&args[4]);
        #[derive(serde::Deserialize)]
        struct Fixture {
            prompt: String,
            steps: usize,
            negative_prompt: Option<String>,
            true_cfg_scale: Option<f32>,
        }
        let f: Fixture = serde_json::from_slice(&std::fs::read(d.join("prompt.json"))?)?;
        let bytes = std::fs::read(d.join("input.noise.f32"))?;
        let noise =
            bytemuck::try_cast_slice::<u8, f32>(&bytes).map_err(|_| "invalid packed noise")?;
        let start = std::time::Instant::now();
        if args[3] == "--edit-pixel-fixture" {
            use plowrt::serve::mm::image_edit::{EditModel, EditPackets};
            let model = EditModel::open(path)?;
            let images = fixture_reference_images(d, model.reference_count())?;
            let mut packets = EditPackets::default();
            image_fixture(d, start, noise, repeats, |latent| {
                model
                    .edit_references_with_packets(
                        Some(&mut packets),
                        &images,
                        &f.prompt,
                        f.negative_prompt.as_deref().unwrap_or(" "),
                        f.steps,
                        f.true_cfg_scale.unwrap_or(4.),
                        latent,
                    )
                    .map(Into::into)
            })?;
        } else if args[3] == "--cached-flow-fixture" {
            let model = plowrt::serve::mm::image_cached_flow::CachedFlowModel::open(path)?;
            let references = (1..=model.reference_count())
                .map(|index| {
                    image::open(fixture_reference_path(d, index)).map(|image| image.into_rgba8())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut packets = model.load_packets()?;
            image_fixture(d, start, noise, repeats, |latent| {
                model
                    .generate_references_from_noise(
                        &mut packets,
                        &references,
                        &f.prompt,
                        f.negative_prompt.as_deref(),
                        f.steps,
                        f.true_cfg_scale.unwrap_or(1.),
                        latent,
                    )
                    .map(Into::into)
            })?;
        } else {
            let model = plowrt::serve::mm::image_flow_map::FlowMapModel::open(path)?;
            let images = fixture_reference_images(d, model.bundle.references.len())?;
            let mut packets = model.load_packets()?;
            image_fixture(d, start, noise, repeats, |latent| {
                model
                    .generate_from_noise_with_references(
                        &mut packets,
                        &f.prompt,
                        f.steps,
                        latent,
                        &images,
                    )
                    .map(Into::into)
            })?;
        }
        return Ok(());
    }
    if args[3] == "--prompt-fixture" {
        if args.len() < 6 {
            return Err("usage: packet_run PACKET PIPELINE --prompt-fixture DIRECTORY TOKENIZER [VISION_ROWS [DEEPSTACK_ROWS...]]".into());
        }
        return prompt_fixture(
            path,
            &args[2],
            std::path::Path::new(&args[4]),
            std::path::Path::new(&args[5]),
            &args[6..],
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
    let mut attention_padding = Vec::new();
    let mut active_prefix = None;
    let mut sequence = false;
    let mut before: Vec<(Vec<usize>, Vec<(PacketTensor, String)>)> = Vec::new();
    let mut it = args[4..].iter();
    while let Some(flag) = it.next() {
        if flag == "--sequence" {
            sequence = true;
            continue;
        }
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--active-prefix-rows" => active_prefix = Some(value.parse::<u32>()?),
            "--attention-prefix-padding" => {
                let (rows, skips) = value
                    .split_once(',')
                    .ok_or("expected TOTAL_ROWS,SKIP_ROWS")?;
                let rows = rows.parse::<u32>()?;
                for skip in skips.split(',') {
                    attention_padding.push((rows, skip.parse::<u32>()?));
                }
            }
            "--program" => programs = vec![pipeline.program(value)?],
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
    if iters == 0 {
        return Err("iterations must be positive".into());
    }
    if active_prefix.is_some()
        && (!sequence
            || !attention_padding.is_empty()
            || args[3] != "forward_full_prefix"
            || programs != pipeline.program_sequence("forward_full_prefix")?)
    {
        return Err(
            "--active-prefix-rows requires the complete forward_full_prefix sequence".into(),
        );
    }
    if sequence {
        for padding in attention_padding
            .iter()
            .copied()
            .map(Some)
            .chain(attention_padding.is_empty().then_some(None))
        {
            write(rt, &inputs)?;
            if let Some((rows, skip)) = padding {
                rt.set_attention_prefix_padding(&programs, rows, skip)?;
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                if let Some(active) = active_prefix {
                    let capacity = pipeline
                        .optional_parameter("full_prefix_rows")
                        .ok_or("missing full_prefix_rows")?
                        .try_into()?;
                    if !rt.try_run_cached_prefix(&programs, capacity, active)? {
                        return Err("packet does not support compact prefix attention".into());
                    }
                } else {
                    rt.run_sequence(&programs)?;
                }
                times.push(rt.last_run_us());
            }
            times.sort_by(f64::total_cmp);
            println!("total_us {:.1}", times[times.len() / 2]);
        }
    } else {
        if attention_padding.len() > 1 {
            return Err("multiple padding variants require --sequence".into());
        }
        write(rt, &inputs)?;
        if let Some(&(rows, skip)) = attention_padding.first() {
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
    }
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
    feature_files: &[String],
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
        grid: Option<[usize; 2]>,
        #[serde(default)]
        grids: Vec<[usize; 2]>,
    }
    let case: Case = serde_json::from_slice(&std::fs::read(dir.join("prompt.json"))?)?;
    let mut features = Vec::new();
    for file in feature_files {
        let bytes = std::fs::read(file)?;
        if !bytes.len().is_multiple_of(4) {
            return Err("invalid vision embedding representation".into());
        }
        features.push(
            bytes
                .chunks_exact(4)
                .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>(),
        );
    }
    if case.grid.is_some() && !case.grids.is_empty() {
        return Err("prompt fixture declares both a grid and ordered grids".into());
    }
    let grids: Vec<_> = case.grid.into_iter().chain(case.grids).collect();
    if features.is_empty() != grids.is_empty() {
        return Err("prompt fixture reference and vision grid must be supplied together".into());
    }
    let mut offsets = vec![0usize];
    for &[height, width] in &grids {
        let end = height
            .checked_mul(width)
            .filter(|&n| n > 0)
            .and_then(|n| offsets.last()?.checked_add(n))
            .ok_or("invalid prompt fixture vision grid")?;
        offsets.push(end);
    }
    let mut slices = Vec::with_capacity(features.len());
    for feature in &features {
        let rows = *offsets.last().unwrap();
        if feature.is_empty() || !feature.len().is_multiple_of(rows) {
            return Err("vision features disagree with the ordered grids".into());
        }
        let width = feature.len() / rows;
        slices.push(
            offsets
                .windows(2)
                .map(|w| &feature[w[0] * width..w[1] * width])
                .collect::<Vec<_>>(),
        );
    }
    let visual: Vec<_> = grids
        .iter()
        .zip(slices.first().into_iter().flatten())
        .map(|(&grid, &embeddings)| VisionRows { grid, embeddings })
        .collect();
    let layers = slices.get(1..).unwrap_or_default();
    let tokenizer = HfTokenizer::from_file(tokenizer)?;
    let mut packet = ForwardPacket::load_streamed_cuda(path, pipeline)?;
    let result = case.spec.encode_with_deepstack(
        &mut packet,
        &tokenizer,
        &case.prompt,
        visual.as_slice(),
        layers,
    )?;
    std::fs::write(
        dir.join("native.prompt_embeds.f32"),
        bytemuck::cast_slice(&result),
    )?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn fixture_reference_path(directory: &std::path::Path, index: usize) -> std::path::PathBuf {
    if index == 1 {
        directory.join("reference.png")
    } else {
        directory.join(format!("reference-{index}.png"))
    }
}

#[cfg(feature = "cuda")]
fn fixture_reference_images(
    directory: &std::path::Path,
    count: usize,
) -> Result<Vec<plowrt::serve::mm::media::Rgb>, Box<dyn std::error::Error>> {
    (1..=count)
        .map(|index| {
            let input = image::open(fixture_reference_path(directory, index))?.into_rgb8();
            Ok(plowrt::serve::mm::media::Rgb {
                width: input.width(),
                height: input.height(),
                data: input.into_raw(),
            })
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn image_fixture(
    dir: &std::path::Path,
    start: std::time::Instant,
    noise: &[f32],
    repeats: usize,
    mut generate: impl FnMut(&mut [f32]) -> plowrt::Result<image::DynamicImage>,
) -> Result<(), Box<dyn std::error::Error>> {
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut latent = noise.to_vec();
    let first = std::time::Instant::now();
    let pixels = generate(&mut latent)?;
    let first_ms = first.elapsed().as_secs_f64() * 1000.;
    pixels.save(dir.join("native.png"))?;
    std::fs::write(
        dir.join("native.latents.f32"),
        bytemuck::cast_slice(&latent),
    )?;
    let expected_latent = (repeats != 0).then(|| bytemuck::cast_slice::<_, u8>(&latent).to_vec());
    let mut warm_ms = Vec::new();
    for _ in 0..repeats {
        latent.copy_from_slice(noise);
        let start = std::time::Instant::now();
        let repeat = generate(&mut latent)?;
        warm_ms.push(start.elapsed().as_secs_f64() * 1000.);
        if repeat.as_bytes() != pixels.as_bytes()
            || Some(bytemuck::cast_slice::<_, u8>(&latent)) != expected_latent.as_deref()
        {
            return Err(
                "warm image fixture diverges from the cold request at the same noise".into(),
            );
        }
    }
    println!(
        "{}",
        serde_json::json!({"load_ms":load_ms,"first_ms":first_ms,"warm_ms":warm_ms})
    );
    Ok(())
}
