//! Shared compile-time speech tensor layout and scalar quantization helpers used by both ASR and TTS emitters.

/// Byte size of an Ada/Hopper per-row FP8 E4M3 weight matrix `[N, K]`: 16-byte aligned FP8 payload + `[N]` F32 scales.
#[inline]
pub(crate) fn ada_fp8_row_bytes(n: u32, k: u32) -> u64 {
    let q = (u64::from(n) * u64::from(k) + 15) & !15;
    q + u64::from(n) * 4
}

/// Byte size of an Ada/Hopper block-128 FP8 E4M3 activation tensor `[rows, cols]`: 16-byte aligned FP8 payload + `[rows, cols/128]` F32 scales.
#[inline]
pub(crate) fn ada_fp8_blk128_bytes(rows: u32, cols: u32) -> u64 {
    let q = (u64::from(rows) * u64::from(cols) + 15) & !15;
    q + u64::from(rows) * u64::from(cols / 128) * 4
}

/// Round-to-nearest-even F32 -> BF16 bit pattern (canonical quiet NaN on NaN inputs).
#[inline]
pub(crate) fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Round-to-nearest-even F32 -> E4M3FN byte clamped to `[-448.0, 448.0]`.
#[inline]
pub(crate) fn f32_to_e4m3fn(v: f32) -> u8 {
    let clamped = v.clamp(-448.0, 448.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits == 0 {
        return sign;
    }
    let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant = abs_bits & 0x7f_ffff;
    if exp < -6 {
        let q = (clamped.abs() * 512.0).round_ties_even() as u32;
        return if q >= 8 {
            sign | 0x08
        } else {
            sign | (q as u8)
        };
    }
    let e_biased = (exp + 7) as u32;
    let frac = mant >> 20;
    let rem = mant & 0xf_ffff;
    let round_up = rem > 0x8_0000 || (rem == 0x8_0000 && (frac & 1) != 0);
    let mut code = (e_biased << 3) | frac;
    if round_up {
        code += 1;
    }
    if code > 0x7e {
        code = 0x7e;
    }
    sign | (code as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_row_bytes_aligned() {
        assert_eq!(ada_fp8_row_bytes(2, 128), 2 * 128 + 8);
        assert_eq!(ada_fp8_blk128_bytes(4, 256), 4 * 256 + 4 * 2 * 4);
    }

    #[test]
    fn bf16_and_e4m3_rounding() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_e4m3fn(0.0), 0);
        assert_eq!(f32_to_e4m3fn(448.0), 0x7e);
        assert_eq!(f32_to_e4m3fn(-448.0), 0xfe);
    }
}
