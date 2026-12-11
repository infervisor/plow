//! Physical layout used by GGUF packet operands and their checkpoint entries.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PackedMatrix {
    pub ggml_type: u32,
    pub rows: u64,
    pub columns: u64,
}

pub fn block(ggml_type: u32) -> Option<(usize, usize)> {
    Some(match ggml_type {
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        10 => (256, 84),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        _ => return None,
    })
}

impl PackedMatrix {
    pub fn row_bytes(self) -> Option<u64> {
        let (elements, bytes) = block(self.ggml_type)?;
        if self.rows == 0 || self.columns == 0 || !self.columns.is_multiple_of(elements as u64) {
            return None;
        }
        (self.columns / elements as u64).checked_mul(bytes as u64)
    }

    pub fn bytes(self) -> Option<u64> {
        self.row_bytes()?.checked_mul(self.rows)
    }

    pub fn name(self, logical_name: &str) -> String {
        format!("{logical_name}.ggml{}", self.ggml_type)
    }
}

pub fn packed_type(name: &str) -> Option<u32> {
    let (_, suffix) = name.rsplit_once(".ggml")?;
    let ty = suffix.parse().ok()?;
    block(ty).map(|_| ty)
}

use super::iq_grids;
pub use super::iq_grids::KSIGNS;
use std::sync::LazyLock;
/// One codebook: `width` values per entry.
pub struct Grid {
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

    pub fn entry(&self, index: usize) -> &[i8] {
        &self.values[index * self.width..][..self.width]
    }
}

pub static IQ2_XXS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ2_XXS_HEX, 8, &[8, 25, 43]));
pub static IQ2_XS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ2_XS_HEX, 8, &[8, 25, 43]));
pub static IQ2_S: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ2_S_HEX, 8, &[8, 25, 43]));
pub static IQ3_XXS: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ3_XXS_HEX, 4, &[4, 12, 20, 28, 36, 44, 52, 62]));
pub static IQ3_S: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ3_S_HEX, 4, &[1, 3, 5, 7, 9, 11, 13, 15]));
pub static IQ1_S: LazyLock<Grid> =
    LazyLock::new(|| Grid::unpack(iq_grids::IQ1_S_HEX, 8, &[-1, 0, 1]));

pub fn codebook(ty: u32) -> Option<&'static [i8]> {
    let grid = match ty {
        16 => &IQ2_XXS,
        17 => &IQ2_XS,
        18 => &IQ3_XXS,
        19 | 29 => &IQ1_S,
        21 => &IQ3_S,
        22 => &IQ2_S,
        _ => return None,
    };
    Some(&grid.values)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
