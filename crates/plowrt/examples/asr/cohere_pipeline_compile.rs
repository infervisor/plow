use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(3..=4).contains(&args.len()) {
        return Err(
            "usage: asr_cohere_pipeline_compile CHECKPOINT_DIR OUTPUT_PACKET [N_CU]".into(),
        );
    }
    let ckpt = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    let n_cu: u32 = args.get(3).map_or(Ok(58), |s| s.parse())?;
    let summary = devgen::asr::encdec::compile_encdec_packet(ckpt, out, n_cu)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
