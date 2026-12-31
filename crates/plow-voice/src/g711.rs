//! ITU-T G.711 telephone audio.

/// G.711 μ-law using the 14-bit input convention of audioop.lin2ulaw.
pub fn encode_ulaw(sample: i16) -> u8 {
    let x = sample >> 2;
    let mag = x.unsigned_abs().min(8159) + 33;
    let segment = mag.ilog2() - 5;
    let code = if segment >= 8 {
        0x7f
    } else {
        ((segment as u8) << 4) | ((mag >> (segment + 1)) as u8 & 15)
    };
    code ^ if x < 0 { 0x7f } else { 0xff }
}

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
    fn ulaw_roundtrip() {
        assert_eq!(
            [0, -1, i16::MAX, i16::MIN].map(encode_ulaw),
            [255, 126, 128, 0]
        );
        for code in 0..=255 {
            assert_eq!(
                encode_ulaw(ulaw(code)),
                if code == 127 { 255 } else { code }
            );
        }
    }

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
