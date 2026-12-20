//! Legacy direct-devgen helper for `scripts/tts/voxcpm2_prep.py` directories.
//!
//! Canonical builds go through `plowc` with strict egglog whole-graph rewrite:
//!   PLOW_EMIT_REWRITE=1 PLOW_TTS_CODEC_DIR=<PREP_DIR/audiovae> \
//!     plowc --hf-dir <PREP_DIR/lm> --gpu l4 --arch sm_89 --n-cu 58 --emit devblob+cubin --out <OUT_DIR>
//!
//!   tts_voxcpm2_compile PREP_DIR OUT_DIR [GPU] [N_CU] [--fp8]
//!
//! Expects `PREP_DIR/lm/` and `PREP_DIR/audiovae/`. Writes `OUT_DIR/voxcpm2.pkt`,
//! `OUT_DIR/codec/audiovae.pkt`, and copies tokenizer files if present.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut fp8 = false;
    let mut pos = Vec::new();
    for a in std::env::args().skip(1) {
        if a == "--fp8" {
            fp8 = true;
        } else {
            pos.push(a);
        }
    }
    if pos.len() < 2 || pos.len() > 4 {
        return Err("usage: tts_voxcpm2_compile PREP_DIR OUT_DIR [GPU] [N_CU] [--fp8]".into());
    }
    let prep_dir = std::path::Path::new(&pos[0]);
    let out_dir = std::path::Path::new(&pos[1]);
    let gpu = pos.get(2).map(String::as_str).unwrap_or("sm_89");
    let n_cu: u32 = pos
        .get(3)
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
        let (model, section) =
            devgen::voxcpm::lower_voxcpm2_with_fp8(&lm_dir, n_cu, target, fp8)?;
        let out_pkt = out_dir.join("voxcpm2.pkt");
        devgen::write_sidecar_packet(&out_pkt, &model, &[section]);
        eprintln!(
            "wrote {} ({} tensors, {} programs, precision={})",
            out_pkt.display(),
            model.tensors.len(),
            model.progs.len(),
            if fp8 { "fp8" } else { "bf16" }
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
