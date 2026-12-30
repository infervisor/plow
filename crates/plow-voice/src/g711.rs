//! ITU-T G.711 expansion: one telephone byte to a 16-bit sample.

/// ITU-T G.711 μ-law expansion.
pub fn ulaw(byte: u8) -> i16 {
    let u = !byte;
    let magnitude = ((((u & 0x0f) as i32) << 3) + 0x84) << ((u >> 4) & 7);
    (if u & 0x80 != 0 {
        0x84 - magnitude
    } else {
        magnitude - 0x84
    }) as i16
}

/// ITU-T G.711 A-law expansion.
pub fn alaw(byte: u8) -> i16 {
    let a = byte ^ 0x55;
    let (exponent, mantissa) = ((a >> 4) & 7, (a & 0x0f) as i32);
    let magnitude = if exponent == 0 {
        (mantissa << 4) + 8
    } else {
        ((mantissa << 4) + 0x108) << (exponent - 1)
    };
    (if a & 0x80 != 0 { magnitude } else { -magnitude }) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g711_expands_known_codes() {
        assert_eq!(
            [ulaw(0xFF), ulaw(0x7F), ulaw(0x00), ulaw(0x80)],
            [0, 0, -32124, 32124]
        );
        assert_eq!(
            [alaw(0xD5), alaw(0x55), alaw(0xAA), alaw(0x2A)],
            [8, -8, 32256, -32256]
        );
        assert!((0..=255u8).all(|b| ulaw(b) == -ulaw(b ^ 0x80) || ulaw(b) == 0));
    }
}
