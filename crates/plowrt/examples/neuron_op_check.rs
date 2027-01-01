//! Run compiled Trainium ops (`plowc neuron-op --neuron-python ..`) on one NeuronCore and compare
//! them with a CPU reference:
//! `neuron_op_check PROGRAM.json.. [--iters N] [--hbm-gbps G]`, each with its `.neff` beside it.
//! Prints one JSON line per program: the worst error over its rounding bound, the median time of one
//! `nrt_execute`, the time each run adds to a queue of them, and that time's distance from the
//! roofline floor (Tensor Engine clocks, or HBM bytes at G GB/s from the core's own stack). Exits non-zero when a result is
//! outside the bound. `NEURON_RT_VISIBLE_CORES` picks the core.

use std::sync::Arc;
use std::time::Instant;

use hwspec::aws::isa::{Dtype, PARTITIONS};
use plow_asset::tile_program::{Inst, Io, Op, TileProgram};
use plowrt::device::neuron::{Nrt, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Queued runs per sample. The queue holds 8.
const REPEATS: u16 = 64;

fn main() -> Result<()> {
    let (mut programs, mut iters, mut gbps) = (Vec::new(), 200usize, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--iters" => iters = value()?.parse::<usize>()?.max(1),
            "--hbm-gbps" => gbps = Some(value()?.parse()?),
            _ => programs.push(std::path::PathBuf::from(arg)),
        }
    }
    if programs.is_empty() {
        return Err("usage: neuron_op_check PROGRAM.json.. [--iters N] [--hbm-gbps G]".into());
    }
    let nrt = Nrt::open()?;
    let mut failed = false;
    for path in &programs {
        let program: TileProgram = serde_json::from_slice(&std::fs::read(path)?)?;
        let neff = std::fs::read(path.with_extension("neff"))?;
        let report = run(&nrt, &program, &neff, iters, gbps)?;
        failed |= !report["ok"].as_bool().unwrap_or(false);
        println!("{report}");
    }
    if failed {
        return Err("a result is outside its rounding bound".into());
    }
    Ok(())
}

fn run(
    nrt: &Arc<Nrt>,
    program: &TileProgram,
    neff: &[u8],
    iters: usize,
    gbps: Option<f64>,
) -> Result<serde_json::Value> {
    let isa = hwspec::IsaLevel::from_arch_flag(&program.target)
        .and_then(|l| l.neuron())
        .ok_or("program target is not a NeuronCore")?;
    program.check(isa)?;
    let loaded = nrt.load(program.core, neff)?;

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut inputs, mut outputs, mut host) = (Vec::new(), Vec::new(), Vec::new());
    for t in &program.tensors {
        let device = Arc::new(nrt.alloc(t.home, &t.name, t.bytes() as usize)?);
        match t.io {
            Io::In => {
                let bytes = random(&mut rng, t.dtype, t.bytes())?;
                device.write(0, &bytes)?;
                host.push((t.name.as_str(), decode(t.dtype, &bytes)?));
                inputs.push((t.name.clone(), device));
            }
            Io::Out => outputs.push((format!("output_{}", outputs.len()), device)),
        }
    }
    let result: Arc<Tensor> = outputs.first().ok_or("no output")?.1.clone();
    let inputs = nrt.bind(inputs)?;
    let mut outputs = nrt.bind(outputs)?;

    let mut median = |times: u16| -> Result<f64> {
        let mut us = Vec::with_capacity(iters);
        for warm in 0..iters + 3 {
            let start = Instant::now();
            if times == 1 {
                loaded.execute(&inputs, &mut outputs)?;
            } else {
                let runs = (0..times)
                    .map(|_| loaded.submit(&inputs, &outputs))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                for run in runs {
                    run.wait()?;
                }
            }
            if warm >= 3 {
                us.push(start.elapsed().as_secs_f64() * 1e6);
            }
        }
        us.sort_by(f64::total_cmp);
        Ok(us[us.len() / 2])
    };
    let once = median(1)?;
    let per_run = (median(REPEATS)? - median(REPEATS / 2)?) / f64::from(REPEATS / 2);

    let mut raw = vec![0u8; result.bytes()];
    result.read(0, &mut raw)?;
    let got = decode(Dtype::Bf16, &raw)?;
    let input = |name: &str| host.iter().find(|(n, _)| *n == name).map(|(_, v)| &v[..]);
    let worst = match program.op {
        Op::Gemm => gemm_error(
            program,
            input("x").ok_or("no x")?,
            input("w").ok_or("no w")?,
            input("s"),
            &got,
        ),
    };

    let floor = program.floor(isa)?;
    let map = isa.hbm.ok_or("no HBM map for this target")?;
    let tensor_us = floor.tensor_clocks as f64 / f64::from(isa.tensor_mhz);
    let hbm_us = floor.hbm_us(gbps.unwrap_or(map.own.0), map.near.0);
    let floor_us = tensor_us.max(hbm_us);
    Ok(serde_json::json!({
        "program": program.name,
        "ok": worst <= 1.0,
        "error_over_bound": worst,
        "execute_us": once,
        "per_run_us": per_run,
        "floor_us": floor_us,
        "floor_engine": if tensor_us >= hbm_us { "tensor" } else { "hbm" },
        "percent_of_floor": 100.0 * floor_us / per_run,
    }))
}

/// Worst `|got - want|` over one BF16 rounding plus the accumulation bound; NaN counts as infinite.
/// Layouts are those of `devgen::neuron_gemm::lower`.
///
/// A standard matmul accumulates like FP32. A `double_row` one rounds against the largest of its 256
/// products per result: on trn2 the error is unbiased, at most 0.2 x 2^-9 of that product in RMS and
/// independent between instructions, so 2^-8 of their root sum square is ten standard deviations.
fn gemm_error(program: &TileProgram, x: &[f32], w: &[f32], s: Option<&[f32]>, got: &[f32]) -> f64 {
    let p = PARTITIONS as usize;
    let [blocks, _, k_blocks, _] = program.tensors[1].shape[..] else {
        return f64::INFINITY;
    };
    let (blocks, k_blocks) = (blocks as usize, k_blocks as usize);
    let rows = program.tensors[0].shape[2] as usize;
    let double_row = |i: &Inst| {
        matches!(
            i,
            Inst::Matmul {
                double_row: true,
                ..
            }
        )
    };
    let step = if program.insts.iter().any(double_row) {
        2
    } else {
        1
    };
    let mut worst = 0f64;
    for j in 0..blocks {
        let (mut sum, mut size) = (vec![0f64; p * rows], vec![0f64; p * rows]);
        let mut squares = vec![0f64; p * rows];
        for first in (0..k_blocks).step_by(step) {
            let mut largest = vec![0f64; p * rows];
            for (q, i) in (0..p).flat_map(|q| (first..first + step).map(move |i| (q, i))) {
                let wi = &w[((j * p + q) * k_blocks + i) * p..][..p];
                let xi = &x[(q * k_blocks + i) * rows..][..rows];
                for (m, &wv) in wi.iter().enumerate() {
                    let at = m * rows..(m + 1) * rows;
                    let (sum, size) = (&mut sum[at.clone()], &mut size[at.clone()]);
                    let largest = &mut largest[at];
                    for (n, &xv) in xi.iter().enumerate() {
                        let product = f64::from(wv) * f64::from(xv);
                        sum[n] += product;
                        size[n] += product.abs();
                        largest[n] = largest[n].max(product.abs());
                    }
                }
            }
            for (square, l) in squares.iter_mut().zip(&largest) {
                *square += l * l;
            }
        }
        for m in 0..p {
            let scale = s.map_or(1.0, |s| f64::from(s[m * blocks + j]));
            for n in 0..rows {
                let at = m * rows + n;
                let want = sum[at] * scale;
                let sum_error = if step == 2 {
                    squares[at].sqrt() * 2f64.powi(-8)
                } else {
                    size[at] * 2f64.powi(-18)
                };
                let bound = want.abs() * 2f64.powi(-8) + sum_error * scale.abs();
                let error = (f64::from(got[(m * blocks + j) * rows + n]) - want).abs() / bound;
                worst = if error.is_nan() {
                    f64::INFINITY
                } else {
                    worst.max(error)
                };
            }
        }
    }
    worst
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

fn random(rng: &mut Rng, dtype: Dtype, bytes: u64) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes as usize);
    while (out.len() as u64) < bytes {
        match dtype {
            // Every finite code: 0x00..=0x77 of both signs.
            Dtype::Fp8E4m3 => {
                let r = rng.next();
                out.push((r % 0x78) as u8 | ((r >> 32) as u8 & 0x80));
            }
            Dtype::Bf16 => out.extend(((rng.unit().to_bits() >> 16) as u16).to_le_bytes()),
            Dtype::Fp32 => out.extend(rng.unit().to_le_bytes()),
            _ => return Err(format!("no random {dtype:?}").into()),
        }
    }
    Ok(out)
}

fn decode(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::Fp8E4m3 => bytes.iter().map(|&b| e4m3(b)).collect(),
        Dtype::Bf16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        Dtype::Fp32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        _ => return Err(format!("no decode for {dtype:?}").into()),
    })
}

/// Finite `float8_e4m3` codes.
fn e4m3(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let magnitude = if exponent == 0 {
        mantissa * 2f32.powi(-9)
    } else {
        (8.0 + mantissa) * 2f32.powi(exponent - 10)
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}
