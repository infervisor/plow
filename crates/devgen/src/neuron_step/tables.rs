//! What the host writes before a run at each position, so the runtime needs no rope, mask or cache rule.

use plow_asset::step_plan::ModelShape;

use super::{Chip, BLOCK, CHUNK};
use crate::config::Cfg;

const P: usize = BLOCK as usize;
/// Added to a score the softmax must drop: `exp` of it is zero in FP32.
const MASKED: f32 = -1e9;
/// The same for the open block of a global layer, where the score is also multiplied.
const MASKED_OPEN: f32 = -200.0;
/// `ln(v_scale)` of a block that was never sealed.
pub(super) const EMPTY_BLOCK: f32 = -200.0;

/// Columns of `position`: cos and sin of sliding and of global layers, the ring's mask, which ring
/// block is open, and the open block's mask on global layers.
pub(super) fn position_columns(s: &ModelShape) -> u32 {
    4 + 2 * s.ring_blocks + 1
}

/// Angles per partition: pairs `(i, i + half)` of a head of `dim` rotate, the first `rotary / 2` of
/// them by `position / theta^(2i / dim)`.
fn angles(position: u32, theta: f64, dim: u32, rotary: u32) -> [f64; P] {
    std::array::from_fn(|i| match i < (rotary / 2) as usize {
        true => f64::from(position) / theta.powf((2 * i) as f64 / f64::from(dim)),
        false => 0.0,
    })
}

/// `position [128, columns]` of one core.
pub(super) fn position(cfg: &Cfg, chip: &Chip, core: u32, position: u32) -> Vec<f32> {
    let ring = chip.shape.ring_blocks as usize;
    let wide = position_columns(&chip.shape) as usize;
    let sliding = angles(position, cfg.theta_slide, cfg.hd_slide, cfg.hd_slide);
    let rotary = (f64::from(cfg.hd_full) * cfg.rope_frac_full).round() as u32;
    let global = angles(position, cfg.theta_full, cfg.hd_full, rotary);
    let (position, block) = (i64::from(position), i64::from(position / BLOCK));
    // A global row's open block is the same on all cores of a half: the first attends over it.
    let holds_open = chip.group_rank(core) == 0;
    let mut out = vec![0f32; P * wide];
    for (p, row) in out.chunks_exact_mut(wide).enumerate() {
        row[0] = sliding[p].cos() as f32;
        row[1] = sliding[p].sin() as f32;
        row[2] = global[p].cos() as f32;
        row[3] = global[p].sin() as f32;
        for b in 0..ring {
            // The newest block whose ring slot is `b`.
            let held = block - (block - b as i64).rem_euclid(ring as i64);
            let at = held * P as i64 + p as i64;
            let seen = at >= 0 && at < position && at > position - i64::from(cfg.window);
            row[4 + b] = if seen { 0.0 } else { MASKED };
            row[4 + ring + b] = f32::from(held == block);
        }
        let seen = (p as i64) < position % P as i64 && holds_open;
        row[4 + 2 * ring] = if seen { 0.0 } else { MASKED_OPEN };
    }
    out
}

/// `cache_row [rows, 4]`: where a token's sliding key, value and value scale and its global key and
/// value go, each in rows of its own tensor and relative to the layer's first.
pub(super) fn cache_row(s: &ModelShape, position: u32) -> [u32; 4] {
    let (within, block) = (position % BLOCK, position / BLOCK % s.ring_blocks);
    let ring = s.ring_blocks;
    [
        within,
        (within * 2 + 1) * ring + block,
        within * ring + block,
        within,
    ]
}

/// `seal_row [1, 4]` for block `block`: its ring slot, the slot after it, and the block and scale rows of
/// the global caches. A core that does not hold the block gets rows past the end, which are skipped.
pub(super) fn seal_row(chip: &Chip, core: u32, block: u32) -> [i32; 4] {
    let s = &chip.shape;
    let slot = block % s.ring_blocks;
    let own = block % chip.cores_per_half == chip.group_rank(core);
    let end = s.global_layers * BLOCK * s.global_blocks;
    let (data, scale) = match own {
        true => (block / chip.cores_per_half, block / chip.cores_per_half),
        false => (end, 3 * end),
    };
    [slot, (slot + 1) % s.ring_blocks, data, scale].map(|v| v as i32)
}

/// `rank [1, 2 + routed]`: the first of this core's rows among its half's exchanged query heads and
/// key tiles, then which of the routed experts it runs.
pub(super) fn rank(chip: &Chip, core: u32) -> Vec<i32> {
    let (group, routed) = (chip.group_rank(core), chip.shape.routed);
    let first = core % chip.cores_per_stack * routed;
    [group * chip.shape.heads, group]
        .into_iter()
        .chain((0..routed).map(|q| first + q))
        .map(|v| v as i32)
        .collect()
}

/// `core [128, cores + chunks]`, the same on every partition: one-hot of the core, then the first id of
/// each of its vocabulary chunks.
pub(super) fn core(chip: &Chip, core: u32) -> Vec<f32> {
    let chunks = chip.shape.vocab_chunks;
    let row: Vec<f32> = (0..chip.cores)
        .map(|c| f32::from(c == core))
        .chain((0..chunks).map(|k| ((core * chunks + k) * CHUNK) as f32))
        .collect();
    row.repeat(P)
}
