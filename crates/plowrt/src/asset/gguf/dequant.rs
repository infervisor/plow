//! GGUF block-quantized payloads to `f32`, following ggml's reference decoders
//! (`dequantize_row_*`) operation for operation so the values match llama.cpp's.

use std::sync::LazyLock;

use gguf_rs_lib::format::types::GGUFTensorType as T;

use super::f16_to_f32;
use super::iq_grids::{self, KSIGNS};
use crate::{Result, RuntimeError};

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub const SUPPORTED: &str = "F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, \
    Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS";

/// One codebook: `width` values per entry.
struct Grid {
    width: usize,
    values: Vec<i8>,
}

impl Grid {
    /// `hex` packs each entry element as an index into `map`: 2 bits for a 3-value map, a nibble
    /// for an 8-value one, low bits first.
    fn unpack(hex: &[u8], width: usize, map: &[i8]) -> Self {
        let (step, mask) = if map.len() > 4 { (4, 7) } else { (2, 3) };
        let digit = |c: u8| (c as char).to_digit(16).expect("codebook is hex") as u8;
        let values = hex
            .chunks_exact(2)
            .flat_map(|pair| {
                let byte = (digit(pair[0]) << 4) | digit(pair[1]);
                (0..8)
                    .step_by(step)
                    .map(move |shift| map[usize::from((byte >> shift) & mask)])
            })
            .collect();
        Self { width, values }
    }

    fn entry(&self, index: usize) -> &[i8] {
        &self.values[index * self.width..][..self.width]
    }
}

static IQ2_XXS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ2_XXS_HEX, 8, &[8, 25, 43]));
static IQ2_XS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ2_XS_HEX, 8, &[8, 25, 43]));
static IQ2_S: LazyLock<Grid> = LazyLock::new(|| Grid::unpack(iq_grids::IQ2_S_HEX, 8, &[8, 25, 43]));
static IQ3_XXS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ3_XXS_HEX, 4, &[4, 12, 20, 28, 36, 44, 52, 62]));
static IQ3_S: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ3_S_HEX, 4, &[1, 3, 5, 7, 9, 11, 13, 15]));
static IQ1_S: LazyLock<Grid> = LazyLock::new(|| Grid::unpack(iq_grids::IQ1_S_HEX, 8, &[-1, 0, 1]));
const IQ1_DELTA: f32 = 0.125;

/// `(weights, bytes)` per block, for the types [`dequantize`] decodes.
pub fn block(dtype: T) -> Option<(usize, usize)> {
    Some(match dtype {
        T::F32 => (1, 4),
        T::F16 | T::BF16 => (1, 2),
        T::Q4_0 | T::IQ4_NL => (32, 18),
        T::Q4_1 => (32, 20),
        T::Q5_0 => (32, 22),
        T::Q5_1 => (32, 24),
        T::Q8_0 => (32, 34),
        T::Q2_K => (256, 84),
        T::Q3_K => (256, 110),
        T::Q4_K => (256, 144),
        T::Q5_K => (256, 176),
        T::Q6_K => (256, 210),
        T::IQ4_XS => (256, 136),
        T::IQ2_XXS => (256, 66),
        T::IQ2_XS => (256, 74),
        T::IQ2_S => (256, 82),
        T::IQ3_XXS => (256, 98),
        T::IQ3_S => (256, 110),
        T::IQ1_S => (256, 50),
        T::IQ1_M => (256, 56),
        _ => return None,
    })
}

pub fn dequantize(dtype: T, src: &[u8], out: &mut [f32]) -> Result<()> {
    let (weights, bytes) = block(dtype).ok_or_else(|| {
        RuntimeError::Rejected(format!(
            "GGUF tensor type {dtype} is not supported (supported: {SUPPORTED})"
        ))
    })?;
    if out.len() % weights != 0 || src.len() != out.len() / weights * bytes {
        return Err(RuntimeError::Rejected(format!(
            "GGUF {dtype} payload of {} bytes does not hold {} weights",
            src.len(),
            out.len()
        )));
    }
    let decode: fn(&[u8], &mut [f32]) = match dtype {
        T::F32 => |b, y| y[0] = f32::from_le_bytes(b.try_into().unwrap()),
        T::F16 => |b, y| y[0] = half(b, 0),
        T::BF16 => |b, y| y[0] = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16),
        T::Q4_0 => q4_0,
        T::Q4_1 => q4_1,
        T::Q5_0 => q5_0,
        T::Q5_1 => q5_1,
        T::Q8_0 => q8_0,
        T::Q2_K => q2_k,
        T::Q3_K => q3_k,
        T::Q4_K => q4_k,
        T::Q5_K => q5_k,
        T::Q6_K => q6_k,
        T::IQ4_NL => iq4_nl,
        T::IQ4_XS => iq4_xs,
        T::IQ2_XXS => iq2_xxs,
        T::IQ2_XS => iq2_xs,
        T::IQ2_S => iq2_s,
        T::IQ3_XXS => iq3_xxs,
        T::IQ3_S => iq3_s,
        T::IQ1_S => iq1_s,
        T::IQ1_M => iq1_m,
        _ => unreachable!("block() admitted {dtype}"),
    };
    for (b, y) in src.chunks_exact(bytes).zip(out.chunks_exact_mut(weights)) {
        decode(b, y);
    }
    Ok(())
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn q4_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for (j, &q) in b[2..18].iter().enumerate() {
        y[j] = f32::from(i16::from(q & 0xf) - 8) * d;
        y[j + 16] = f32::from(i16::from(q >> 4) - 8) * d;
    }
}

fn q4_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (j, &q) in b[4..20].iter().enumerate() {
        y[j] = f32::from(q & 0xf) * d + m;
        y[j + 16] = f32::from(q >> 4) * d + m;
    }
}

fn high_bits(b: &[u8], j: usize) -> (u8, u8) {
    let qh = u32::from_le_bytes(b.try_into().unwrap());
    (
        (((qh >> j) << 4) & 0x10) as u8,
        ((qh >> (j + 12)) & 0x10) as u8,
    )
}

fn q5_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for (j, &q) in b[6..22].iter().enumerate() {
        let (h0, h1) = high_bits(&b[2..6], j);
        y[j] = f32::from(i16::from((q & 0xf) | h0) - 16) * d;
        y[j + 16] = f32::from(i16::from((q >> 4) | h1) - 16) * d;
    }
}

fn q5_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (j, &q) in b[8..24].iter().enumerate() {
        let (h0, h1) = high_bits(&b[4..8], j);
        y[j] = f32::from((q & 0xf) | h0) * d + m;
        y[j + 16] = f32::from((q >> 4) | h1) * d + m;
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for (y, &q) in y.iter_mut().zip(&b[2..34]) {
        *y = f32::from(q as i8) * d;
    }
}

fn q2_k(b: &[u8], y: &mut [f32]) {
    let (scales, qs) = (&b[..16], &b[16..80]);
    let (d, min) = (half(b, 80), half(b, 82));
    for (i, y) in y.chunks_exact_mut(16).enumerate() {
        let sc = scales[i];
        let (dl, ml) = (d * f32::from(sc & 0xf), min * f32::from(sc >> 4));
        let q = &qs[i / 8 * 32 + i % 2 * 16..][..16];
        let shift = i % 8 / 2 * 2;
        for (y, &q) in y.iter_mut().zip(q) {
            *y = dl * f32::from((q >> shift) & 3) - ml;
        }
    }
}

fn q3_k(b: &[u8], y: &mut [f32]) {
    const K1: u32 = 0x0303_0303;
    const K2: u32 = 0x0f0f_0f0f;
    let (hmask, qs, packed) = (&b[..32], &b[32..96], &b[96..108]);
    let d_all = half(b, 108);
    let word = |i: usize| u32::from_le_bytes(packed[4 * i..4 * i + 4].try_into().unwrap());
    let (a0, a1, tmp) = (word(0), word(1), word(2));
    let aux = [
        (a0 & K2) | ((tmp & K1) << 4),
        (a1 & K2) | (((tmp >> 2) & K1) << 4),
        ((a0 >> 4) & K2) | (((tmp >> 4) & K1) << 4),
        ((a1 >> 4) & K2) | (((tmp >> 6) & K1) << 4),
    ];
    for (i, y) in y.chunks_exact_mut(16).enumerate() {
        let scale = (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
        let dl = d_all * f32::from(i16::from(scale) - 32);
        let at = i % 2 * 16;
        let q = &qs[i / 8 * 32 + at..][..16];
        let shift = i % 8 / 2 * 2;
        let m = 1u8 << (i / 2);
        for (l, y) in y.iter_mut().enumerate() {
            let low = ((q[l] >> shift) & 3) as i8;
            let high = if hmask[at + l] & m != 0 { 0 } else { 4 };
            *y = dl * f32::from(low - high);
        }
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn q4_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (half(b, 0), half(b, 2));
    let (scales, qs) = (&b[4..16], &b[16..144]);
    for (i, y) in y.chunks_exact_mut(32).enumerate() {
        let (sc, m) = scale_min_k4(i, scales);
        let (dl, ml) = (d * f32::from(sc), min * f32::from(m));
        let q = &qs[i / 2 * 32..][..32];
        for (y, &q) in y.iter_mut().zip(q) {
            let nibble = if i % 2 == 0 { q & 0xf } else { q >> 4 };
            *y = dl * f32::from(nibble) - ml;
        }
    }
}

fn q5_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (half(b, 0), half(b, 2));
    let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
    for (i, y) in y.chunks_exact_mut(32).enumerate() {
        let (sc, m) = scale_min_k4(i, scales);
        let (dl, ml) = (d * f32::from(sc), min * f32::from(m));
        let q = &qs[i / 2 * 32..][..32];
        let bit = 1u8 << i;
        for (l, y) in y.iter_mut().enumerate() {
            let nibble = if i % 2 == 0 { q[l] & 0xf } else { q[l] >> 4 };
            let high = if qh[l] & bit != 0 { 16 } else { 0 };
            *y = dl * f32::from(nibble + high) - ml;
        }
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, scales) = (&b[..128], &b[128..192], &b[192..208]);
    let d = half(b, 208);
    for (n, y) in y.chunks_exact_mut(128).enumerate() {
        let (ql, qh, sc) = (&ql[64 * n..], &qh[32 * n..], &scales[8 * n..]);
        for l in 0..32 {
            let is = l / 16;
            let quads = [
                (ql[l] & 0xf) | ((qh[l] & 3) << 4),
                (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4),
                (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
                (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
            ];
            for (k, q) in quads.into_iter().enumerate() {
                let scale = f32::from(sc[is + 2 * k] as i8);
                y[l + 32 * k] = d * scale * f32::from(i16::from(q) - 32);
            }
        }
    }
}

fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    nonlinear(&b[2..18], d, y);
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let (scales_l, qs) = (&b[4..8], &b[8..136]);
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
            | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
        nonlinear(&qs[16 * ib..][..16], d * f32::from(i16::from(ls) - 32), y);
    }
}

fn nonlinear(qs: &[u8], dl: f32, y: &mut [f32]) {
    for (j, &q) in qs.iter().enumerate() {
        y[j] = dl * f32::from(IQ4NL[usize::from(q & 0xf)]);
        y[j + 16] = dl * f32::from(IQ4NL[usize::from(q >> 4)]);
    }
}

fn word(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn signed(value: i8, signs: u8, bit: usize) -> f32 {
    let value = f32::from(value);
    if (signs >> bit) & 1 != 0 {
        -value
    } else {
        value
    }
}

fn nibble_scales(d: f32, scales: u8) -> [f32; 2] {
    [
        d * (0.5 + f32::from(scales & 0xf)) * 0.25,
        d * (0.5 + f32::from(scales >> 4)) * 0.25,
    ]
}

fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let q = &b[2 + 8 * ib..][..8];
        let aux = u32::from_le_bytes(q[4..8].try_into().unwrap());
        let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2_XXS.entry(usize::from(q[l]));
            let signs = KSIGNS[((aux >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[8 * l + j] = db * signed(grid[j], signs, j);
            }
        }
    }
}

fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let db = nibble_scales(d, b[66 + ib]);
        for l in 0..4 {
            let q = word(b, 2 + 2 * (4 * ib + l));
            let grid = IQ2_XS.entry(usize::from(q & 511));
            let signs = KSIGNS[usize::from(q >> 9)];
            for j in 0..8 {
                y[8 * l + j] = db[l / 2] * signed(grid[j], signs, j);
            }
        }
    }
}

fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let db = nibble_scales(d, scales[ib]);
        for l in 0..4 {
            let high = usize::from((qh[ib] >> (2 * l)) & 3) << 8;
            let grid = IQ2_S.entry(usize::from(qs[4 * ib + l]) | high);
            for j in 0..8 {
                y[8 * l + j] = db[l / 2] * signed(grid[j], signs[4 * ib + l], j);
            }
        }
    }
}

fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..66];
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let aux = u32::from_le_bytes(b[66 + 4 * ib..][..4].try_into().unwrap());
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for k in 0..8 {
            let grid = IQ3_XXS.entry(usize::from(qs[8 * ib + k]));
            let signs = KSIGNS[((aux >> (7 * (k / 2))) & 127) as usize];
            for j in 0..4 {
                y[4 * k + j] = db * signed(grid[j], signs, 4 * (k % 2) + j);
            }
        }
    }
}

fn iq3_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let scale = (scales[ib / 2] >> (4 * (ib % 2))) & 0xf;
        let db = d * f32::from(1 + 2 * scale);
        for k in 0..8 {
            let high = usize::from((qh[ib] >> k) & 1) << 8;
            let grid = IQ3_S.entry(usize::from(qs[8 * ib + k]) | high);
            for j in 0..4 {
                y[4 * k + j] = db * signed(grid[j], signs[4 * ib + k / 2], 4 * (k % 2) + j);
            }
        }
    }
}

fn iq1_s(b: &[u8], y: &mut [f32]) {
    let d = half(b, 0);
    let qs = &b[2..34];
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let qh = word(b, 34 + 2 * ib);
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1_DELTA
        } else {
            IQ1_DELTA
        };
        for l in 0..4 {
            let high = usize::from((qh >> (3 * l)) & 7) << 8;
            let grid = IQ1_S.entry(usize::from(qs[4 * ib + l]) | high);
            for j in 0..8 {
                y[8 * l + j] = dl * (f32::from(grid[j]) + delta);
            }
        }
    }
}

fn iq1_m(b: &[u8], y: &mut [f32]) {
    let (qs, qh) = (&b[..32], &b[32..48]);
    let sc = |k: usize| word(b, 48 + 2 * k);
    // The block's f16 scale is spread over the top nibble of the four scale words.
    let d = f16_to_f32(
        (sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000),
    );
    for (ib, y) in y.chunks_exact_mut(32).enumerate() {
        let s = sc(ib / 2) >> (6 * (ib % 2));
        let dl = [
            d * f32::from(2 * (s & 7) + 1),
            d * f32::from(2 * ((s >> 3) & 7) + 1),
        ];
        for l in 0..4 {
            let nibble = qh[2 * ib + l / 2] >> (4 * (l % 2));
            let grid = IQ1_S.entry(usize::from(qs[4 * ib + l]) | (usize::from(nibble & 7) << 8));
            let delta = if nibble & 8 != 0 {
                -IQ1_DELTA
            } else {
                IQ1_DELTA
            };
            for j in 0..8 {
                y[8 * l + j] = dl[l / 2] * (f32::from(grid[j]) + delta);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(v: f32) -> [u8; 2] {
        let bits = v.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        (((bits >> 16) & 0x8000) as u16 | ((exp as u16) << 10) | ((bits >> 13) & 0x3ff) as u16)
            .to_le_bytes()
    }

    fn run(dtype: T, src: &[u8]) -> Vec<f32> {
        let (weights, bytes) = block(dtype).unwrap();
        let mut out = vec![0.0; src.len() / bytes * weights];
        dequantize(dtype, src, &mut out).unwrap();
        out
    }

    #[test]
    fn decoded_blocks_match_gguf_py_reference() {
        use sha2::{Digest, Sha256};

        // SHA-256 of three blocks decoded by gguf-py, in little-endian f32 order.
        for (dtype, expected) in [
            (
                T::F32,
                "8b12391a4a05bcd849e244f347a91ae7a26a0214d8c8f76771e4431c75da70f0",
            ),
            (
                T::F16,
                "f5b342c2ef4c38840e5359ce46748c9a52d2627cffe451d019ff15cf69c9987c",
            ),
            (
                T::BF16,
                "aef53c7ad51936484768b647ae622ee49c31a4c506654f0d01f98209e5ee23cd",
            ),
            (
                T::Q4_0,
                "068b38ed26a4f3c78eb841fd2133d44b473c5d24ff76cc68d9e7c1c598bffaff",
            ),
            (
                T::Q4_1,
                "7785dd801c8e1e839556c9646211085948724fbe12f314e7f353ddf8ba3907fd",
            ),
            (
                T::Q5_0,
                "64d578e9c019fa44a5a4f4c86e837af81d3a63d26e3b3ee9a3322219819402f5",
            ),
            (
                T::Q5_1,
                "e88a26ac963d3da3f47977c87bbf4fc8cc6dec5b77950093524bc2bce1d9b4f6",
            ),
            (
                T::Q8_0,
                "3c9db7fc3341ccfc914e9dd2c38fed738ab97b2e2804d7bd6af16634845fd6fb",
            ),
            (
                T::Q2_K,
                "35c28cedda4e8d1d4bd8c98150cfd8b6718fbc66a6dc10a95bf00b6f454d9291",
            ),
            (
                T::Q3_K,
                "0fa7201b1c9ed846b59755dde3c63fecae2134c677d6c686aeaeca5ab053c1b0",
            ),
            (
                T::Q4_K,
                "45caa2fdca4b6d679c2cbf932715c259a87616081ef724c57002e5ee46e0f476",
            ),
            (
                T::Q5_K,
                "d72a76cfc906945955702a2bc2cb7c5db09cd9467e7503460ae6904d1830e0d5",
            ),
            (
                T::Q6_K,
                "8f8d280119fd4594105cc40a9ceaea67406c672dffe2dca4000cfe3d686e88ec",
            ),
            (
                T::IQ1_S,
                "164c28667404905438aefc0f344b763b4dff583a017bfbe19f64774bb53e9b3a",
            ),
            (
                T::IQ1_M,
                "160480c2253837fcb183a04d2557abb7e3d52abe11bbcd477d014f828f056b9a",
            ),
            (
                T::IQ2_XXS,
                "46fc030cd42954fb2a6d7f71ce521251f629777c74a950d3ad111cead27a8c33",
            ),
            (
                T::IQ2_XS,
                "f52d4c24ddfabd0167519688496d365c570b5409743c9c307179fa14d664e100",
            ),
            (
                T::IQ2_S,
                "947e820c53c36f2df1c742a52418a73f21f5223675d74413334642d7ae6295cd",
            ),
            (
                T::IQ3_XXS,
                "b2a2b452cc938a0a95d8f55eeba922f305056630cccdb251f20f28f7387ec85f",
            ),
            (
                T::IQ3_S,
                "e24bb8e9e37f93e88782b16a4c2fce92a967ffb17fc3de773d016d36dae4697f",
            ),
            (
                T::IQ4_NL,
                "962a2bd92c5f43678013ce8f711b777882e59fbc02c659f90c347104c8399fcc",
            ),
            (
                T::IQ4_XS,
                "f4712a7ef5329916b827d3fc5f2449eb2cb4067c17a7f0f629d782888276418c",
            ),
        ] {
            let (weights, bytes) = block(dtype).unwrap();
            let mut src: Vec<u8> = (0..bytes * 3)
                .map(|i| ((i * 73 + 17 + (i / 7) * 31) & 0xf7) as u8)
                .collect();
            if dtype == T::IQ1_M {
                // Keep the split f16 scale finite.
                for block in src.chunks_exact_mut(bytes) {
                    block[bytes - 1] &= 0xbf;
                }
            }
            let mut out = vec![0.0; weights * 3];
            dequantize(dtype, &src, &mut out).unwrap();
            let decoded: Vec<_> = out.into_iter().flat_map(f32::to_le_bytes).collect();
            assert_eq!(
                format!("{:x}", Sha256::digest(decoded)),
                expected,
                "{dtype}"
            );
        }
    }

    #[test]
    fn legacy_blocks_split_nibbles_low_half_first() {
        let mut b = h(0.5).to_vec();
        b.extend((0..16).map(|j| j | ((15 - j) << 4)));
        let y = run(T::Q4_0, &b);
        assert_eq!(y[3], -2.5);
        assert_eq!(y[16 + 3], 2.0);

        let mut b = [h(0.5), h(-1.0)].concat();
        b.extend((0..16).map(|j| j | ((15 - j) << 4)));
        let y = run(T::Q4_1, &b);
        assert_eq!(y[3], 0.5);
        assert_eq!(y[16 + 3], 5.0);

        let mut b = h(2.0).to_vec();
        b.extend(0x0001_0002u32.to_le_bytes());
        b.extend([0x21u8; 16]);
        let y = run(T::Q5_0, &b);
        assert_eq!(y[0], -30.0);
        assert_eq!(y[1], 2.0);
        assert_eq!(y[16], 4.0);
        assert_eq!(y[17], -28.0);
    }

    #[test]
    fn k_blocks_apply_sub_block_scales_and_mins() {
        let mut b = vec![0u8; 84];
        b[0] = 0x21;
        b[1] = 0x03;
        b[16] = 0b11;
        b[16 + 16] = 0b10;
        b[80..82].copy_from_slice(&h(1.0));
        b[82..84].copy_from_slice(&h(0.5));
        let y = run(T::Q2_K, &b);
        assert_eq!(y[0], 2.0);
        assert_eq!(y[1], -1.0);
        assert_eq!(y[16], 6.0);

        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&h(1.0));
        b[2..4].copy_from_slice(&h(1.0));
        b[4] = 3;
        b[8] = 2;
        b[5] = 5;
        b[16] = 0xa7;
        let y = run(T::Q4_K, &b);
        assert_eq!(y[0], 19.0);
        assert_eq!(y[32], 50.0);

        let mut b = vec![0u8; 210];
        b[0] = 0x21;
        b[128] = 0b0100_0001;
        b[192] = 2;
        b[196] = 0xff;
        b[208..210].copy_from_slice(&h(1.0));
        let y = run(T::Q6_K, &b);
        assert_eq!(y[0], 2.0 * (17.0 - 32.0));
        assert_eq!(y[64], -(2.0 - 32.0));
    }

    #[test]
    fn codebooks_unpack_to_their_published_shapes() {
        for (grid, entries) in [
            (&IQ2_XXS, 256),
            (&IQ2_XS, 512),
            (&IQ2_S, 1024),
            (&IQ3_XXS, 256),
            (&IQ3_S, 512),
            (&IQ1_S, 2048),
        ] {
            assert_eq!(grid.values.len(), entries * grid.width);
        }
        assert_eq!(IQ2_XXS.entry(0), [8; 8]);
        assert_eq!(IQ2_XXS.entry(1), [43, 8, 8, 8, 8, 8, 8, 8]);
        assert_eq!(IQ3_XXS.entry(1), [20, 4, 4, 4]);
        assert_eq!(IQ1_S.entry(1), [1, -1, -1, -1, -1, -1, -1, -1]);
    }

    #[test]
    fn unsupported_types_and_short_payloads_are_refused() {
        let mut out = [0.0; 256];
        assert!(dequantize(T::TQ1_0, &[0; 54], &mut out).is_err());
        assert!(dequantize(T::Q4_K, &[0; 143], &mut out).is_err());
    }
}
