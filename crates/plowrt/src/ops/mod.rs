pub mod linear;
pub mod norm;

#[cfg(feature = "numkong")]
pub(crate) fn simd_max(row: &[f32]) -> Option<(f32, usize)> {
    use numkong::ReduceMinMax;
    if row.len() < 256 {
        return None;
    }
    let (_, _, max, index) = f32::reduce_minmax(row, std::mem::size_of::<f32>())?;
    // MIN is also NumKong's initial lane value. Fall back when a real MIN
    // cannot be distinguished from an untouched lane (NaNs and -infinity).
    (max > f32::MIN).then_some((max, index))
}

pub(crate) fn max_f32(row: &[f32]) -> f32 {
    // On Apple Silicon the vectorized Rust fold beats tracking both extrema and indices.
    #[cfg(all(feature = "numkong", target_arch = "x86_64"))]
    if let Some((max, _)) = simd_max(row) {
        // Preserve the fold's signed-zero result.
        if max != 0.0 {
            return max;
        }
    }
    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}
