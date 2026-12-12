//! A CUDA fast path for the packet's adjacent-pair rotary program.
use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};

use crate::{Result, RuntimeError};

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum ScratchAccess {
    #[default]
    Unobserved,
    Inspect,
    Elided,
}

impl ScratchAccess {
    pub fn requested(self) -> Self {
        if self == Self::Unobserved {
            Self::Inspect
        } else {
            self
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arithmetic {
    Separate,
    RoundedProducts,
    ComplexFma,
}

pub(super) struct Shape {
    pub io: [u16; 3],
    pub temporaries: [u16; 8],
    pub pairs: u32,
    pub heads: u32,
    pub arithmetic: Arithmetic,
}

pub(super) fn validate_fma(
    insts: &[DevInst64],
    bytes: impl Fn(u16) -> Option<u64>,
) -> Result<Shape> {
    let invalid = || RuntimeError::Rejected("invalid complex-FMA rotary program".into());
    let s = packet::dev::edit_complex_rotary_shape(insts).ok_or_else(invalid)?;
    let pairs = s.pairs();
    let phase = s.rows * 64;
    let spans = [
        2 * pairs,
        2 * pairs,
        2 * phase,
        pairs,
        pairs,
        phase,
        phase,
        pairs,
        pairs,
        pairs,
        pairs,
    ];
    if !s
        .io
        .into_iter()
        .chain(s.temporaries)
        .zip(spans)
        .all(|(h, n)| bytes(h).is_some_and(|b| b >= u64::from(n) * 4))
    {
        return Err(invalid());
    }
    Ok(Shape {
        io: s.io,
        temporaries: s.temporaries,
        heads: 24,
        pairs,
        arithmetic: Arithmetic::ComplexFma,
    })
}

/// Verify the portable program before substituting the fused kernel. Both input operands and the
/// output remain widened FP32. The role specifies the precision of the four products.
pub(super) fn validate(
    insts: &[DevInst64],
    round_products: bool,
    bytes: impl Fn(u16) -> Option<u64>,
) -> Result<Shape> {
    let invalid = || RuntimeError::Rejected("invalid table-driven rotary program".into());
    let [real, imag, cos, sin, rc, is, rs, ic, sub, add, out_re, out_im] = insts else {
        return Err(invalid());
    };
    let [rows, heads, 64, ..] = rc.i else {
        return Err(invalid());
    };
    let pairs = rows
        .checked_mul(heads)
        .and_then(|x| x.checked_mul(64))
        .filter(|&n| n > 0 && n <= u32::MAX / 2)
        .ok_or_else(invalid)?;
    let table = rows * 64;
    let input = real.t[1];
    let phases = cos.t[1];
    let output = out_re.t[0];
    let copy = |d: &DevInst64, src, dst, n, in_stride, in_col, out_stride, out_col| {
        d.op == DevOp::CopyColsF32 as u16
            && d.t[0] == dst
            && d.t[1] == src
            && d.t[2..] == [TENSOR_NONE16; 6]
            && d.fj == [0; 3]
            && d.i == [1, n, 1, in_stride, in_col, out_stride, out_col, 0]
    };
    let binary = |d: &DevInst64, a, b, dst, spec| {
        d.op == DevOp::BinaryF32 as u16
            && d.t[..3] == [dst, a, b]
            && d.t[3..] == [TENSOR_NONE16; 5]
            && d.fj == [0; 3]
            && d.i == spec
    };
    let mul = [
        rows,
        heads,
        64,
        2,
        64,
        0,
        1,
        if round_products { 2 } else { 0 },
    ];
    if !copy(real, input, real.t[0], pairs, 2, 0, 1, 0)
        || !copy(imag, input, imag.t[0], pairs, 2, 1, 1, 0)
        || !copy(cos, phases, cos.t[0], table, 2, 0, 1, 0)
        || !copy(sin, phases, sin.t[0], table, 2, 1, 1, 0)
        || !binary(rc, real.t[0], cos.t[0], rc.t[0], mul)
        || !binary(is, imag.t[0], sin.t[0], is.t[0], mul)
        || !binary(rs, real.t[0], sin.t[0], rs.t[0], mul)
        || !binary(ic, imag.t[0], cos.t[0], ic.t[0], mul)
        || !binary(sub, rc.t[0], is.t[0], rc.t[0], [1, 1, pairs, 1, 0, 0, 1, 2])
        || !binary(add, rs.t[0], ic.t[0], rs.t[0], [1, 1, pairs, 0, 0, 0, 1, 2])
        || !copy(out_re, rc.t[0], output, pairs, 1, 0, 2, 0)
        || !copy(out_im, rs.t[0], output, pairs, 1, 0, 2, 1)
    {
        return Err(invalid());
    }
    let io = [output, input, phases];
    let temporaries = [real, imag, cos, sin, rc, is, rs, ic].map(|d| d.t[0]);
    let handles = [
        output, input, phases, real.t[0], imag.t[0], cos.t[0], sin.t[0], rc.t[0], is.t[0], rs.t[0],
        ic.t[0],
    ];
    let spans = [
        pairs * 2,
        pairs * 2,
        table * 2,
        pairs,
        pairs,
        table,
        table,
        pairs,
        pairs,
        pairs,
        pairs,
    ];
    for (index, (h, len)) in handles.into_iter().zip(spans).enumerate() {
        if h == TENSOR_NONE16
            || handles[..index].contains(&h)
            || bytes(h).is_none_or(|b| b < u64::from(len) * 4)
        {
            return Err(invalid());
        }
    }
    Ok(Shape {
        io,
        temporaries,
        pairs,
        heads,
        arithmetic: if round_products {
            Arithmetic::RoundedProducts
        } else {
            Arithmetic::Separate
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kind: DevOp, handles: &[u16], i: [u32; 8]) -> DevInst64 {
        let mut t = [TENSOR_NONE16; 8];
        t[..handles.len()].copy_from_slice(handles);
        DevInst64 {
            op: kind as u16,
            blocks: 1,
            fj: [0; 3],
            t,
            i,
        }
    }

    fn program(rows: u32, heads: u32) -> Vec<DevInst64> {
        let pairs = rows * heads * 64;
        let table = rows * 64;
        let split = |dst, src, n, offset| {
            op(
                DevOp::CopyColsF32,
                &[dst, src],
                [1, n, 1, 2, offset, 1, 0, 0],
            )
        };
        let product = |dst, a, b| {
            op(
                DevOp::BinaryF32,
                &[dst, a, b],
                [rows, heads, 64, 2, 64, 0, 1, 0],
            )
        };
        vec![
            split(3, 1, pairs, 0),
            split(4, 1, pairs, 1),
            split(5, 2, table, 0),
            split(6, 2, table, 1),
            product(7, 3, 5),
            product(8, 4, 6),
            product(9, 3, 6),
            product(10, 4, 5),
            op(DevOp::BinaryF32, &[7, 7, 8], [1, 1, pairs, 1, 0, 0, 1, 2]),
            op(DevOp::BinaryF32, &[9, 9, 10], [1, 1, pairs, 0, 0, 0, 1, 2]),
            op(DevOp::CopyColsF32, &[0, 7], [1, pairs, 1, 1, 0, 2, 0, 0]),
            op(DevOp::CopyColsF32, &[0, 9], [1, pairs, 1, 1, 0, 2, 1, 0]),
        ]
    }

    #[test]
    fn complex_fma_rotary_validates_every_observable_extent() {
        let shape = packet::dev::EditComplexRotary {
            io: [0, 1, 2],
            temporaries: [3, 4, 5, 6, 7, 8, 9, 10],
            rows: 3,
        };
        let insts = shape.instructions().unwrap();
        let pairs = shape.pairs() as u64;
        let phase = 3 * 64;
        let bytes = [
            2 * pairs,
            2 * pairs,
            2 * phase,
            pairs,
            pairs,
            phase,
            phase,
            pairs,
            pairs,
            pairs,
            pairs,
        ]
        .map(|n| 4 * n);
        assert!(validate_fma(&insts, |h| bytes.get(usize::from(h)).copied()).is_ok());
        for h in 0..bytes.len() {
            assert!(validate_fma(&insts, |v| Some(
                bytes[usize::from(v)] - u64::from(usize::from(v) == h)
            ))
            .is_err());
        }
        assert!(validate(&insts, false, |_| Some(u64::MAX)).is_err());
    }

    #[test]
    fn validates_rotary_shape_aliasing_precision_and_extents() {
        let insts = program(3, 5);
        let bytes = |handle| {
            Some(match handle {
                0 | 1 => 7680,
                2 => 1536,
                5 | 6 => 768,
                _ => 3840,
            })
        };
        let shape = validate(&insts, false, bytes).unwrap();
        assert_eq!((shape.pairs, shape.heads), (960, 5));
        assert_eq!(shape.io, [0, 1, 2]);
        for h in 0..=10 {
            assert!(validate(&insts, false, |i| bytes(i).map(|b| if i == h {
                b - 1
            } else {
                b
            }))
            .is_err());
        }
        let mut aliased = insts.clone();
        for d in &mut aliased {
            for t in &mut d.t {
                if *t == 4 {
                    *t = 3;
                }
            }
        }
        assert!(validate(&aliased, false, bytes).is_err());
        let mut rounded_product = insts.clone();
        rounded_product[4].i[7] = 2;
        assert!(validate(&rounded_product, false, bytes).is_err());
        assert!(validate(&rounded_product, true, bytes).is_err());
        for product in &mut rounded_product[4..8] {
            product.i[7] = 2;
        }
        assert!(
            validate(&rounded_product, true, bytes).unwrap().arithmetic
                == Arithmetic::RoundedProducts
        );
        assert!(validate(&rounded_product, false, bytes).is_err());
        let mut overflow = insts;
        overflow[4].i[0] = u32::MAX;
        assert!(validate(&overflow, false, bytes).is_err());
        assert!(ScratchAccess::Unobserved.requested() == ScratchAccess::Inspect);
        assert!(ScratchAccess::Elided.requested() == ScratchAccess::Elided);
    }
}
