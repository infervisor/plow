//! Compile a `scripts/tts/voxcpm2_prep.py` directory into `voxcpm2.pkt` and `audiovae.pkt`:
//!   tts_voxcpm2_compile PREP_DIR OUT_DIR [GPU] [N_CU]
//!
//! Expects `PREP_DIR/lm/` and `PREP_DIR/audiovae/`. Writes `OUT_DIR/voxcpm2.pkt`,
//! `OUT_DIR/audiovae.pkt`, and copies tokenizer files if present.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3 || args.len() > 5 {
        return Err("usage: tts_voxcpm2_compile PREP_DIR OUT_DIR [GPU] [N_CU]".into());
    }
    let prep_dir = std::path::Path::new(&args[1]);
    let out_dir = std::path::Path::new(&args[2]);
    let gpu = args.get(3).map(String::as_str).unwrap_or("sm_89");
    let n_cu: u32 = args
        .get(4)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(58);
    let target = packet::devbuild::gpu_fingerprint(gpu);
    std::fs::create_dir_all(out_dir)?;

    let vae_dir = prep_dir.join("audiovae");
    if vae_dir.exists() {
        let (model, section) = devgen::voxcpm_vae::lower_voxcpm_audiovae(&vae_dir, n_cu, target)?;
        let codec_dir = out_dir.join("codec");
        std::fs::create_dir_all(&codec_dir)?;
        let out_pkt = codec_dir.join("audiovae.pkt");
        devgen::write_sidecar_packet(&out_pkt, &model, &[section]);
        eprintln!(
            "wrote {} ({} tensors, {} programs)",
            out_pkt.display(),
            model.tensors.len(),
            model.progs.len()
        );
    }

    let lm_dir = prep_dir.join("lm");
    if lm_dir.exists() {
        let (model, section) = devgen::voxcpm::lower_voxcpm2(&lm_dir, n_cu, target)?;
        let out_pkt = out_dir.join("voxcpm2.pkt");
        devgen::write_sidecar_packet(&out_pkt, &model, &[section]);
        eprintln!(
            "wrote {} ({} tensors, {} programs)",
            out_pkt.display(),
            model.tensors.len(),
            model.progs.len()
        );
        for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"] {
            let src = lm_dir.join(fname);
            if src.exists() {
                std::fs::copy(&src, out_dir.join(fname))?;
            }
        }
    }
    Ok(())
}
