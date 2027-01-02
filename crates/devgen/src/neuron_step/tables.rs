//! What the host writes before a run, by position and slot, so the runtime needs no rope, mask or cache
//! rule. Each table is one file for the cores that share it, and the parts of an entry a row takes.

use plow_asset::neuron_packet::{At, Part, Table};
use plow_asset::step_plan::ModelShape;

use super::{Chip, BLOCK, CHUNK};
use crate::config::Cfg;

const P: usize = BLOCK as usize;
/// Added to a score the softmax must drop: `exp` of it is zero in FP32.
const MASKED: f32 = -1e9;
/// The same for a block of a global layer, where the score is also multiplied.
pub(super) const MASKED_BLOCK: f32 = -200.0;

/// Columns of `position` in the program: cos and sin of sliding and of global layers per row, each row's
/// ring mask, which of its ring blocks is open, and the open block's mask of this core's open rows.
pub(super) fn position_columns(chip: &Chip) -> u32 {
    let s = &chip.shape;
    chip.rows * (4 + 2 * s.ring_blocks) + s.open_rows
}

/// The same of one position in the file: the last two are the open block's mask and one that hides it.
fn entry_columns(s: &ModelShape) -> u32 {
    4 + 2 * s.ring_blocks + 2
}

/// Angles per partition: pairs `(i, i + half)` of a head of `dim` rotate, the first `rotary / 2` of
/// them by `position / theta^(2i / dim)`.
fn angles(position: u32, theta: f64, dim: u32, rotary: u32) -> [f64; P] {
    std::array::from_fn(|i| match i < (rotary / 2) as usize {
        true => f64::from(position) / theta.powf((2 * i) as f64 / f64::from(dim)),
        false => 0.0,
    })
}

/// The entry of `position`, `[128, entry_columns]`.
pub(super) fn position(cfg: &Cfg, s: &ModelShape, position: u32) -> Vec<f32> {
    let ring = s.ring_blocks as usize;
    let wide = entry_columns(s) as usize;
    let sliding = angles(position, cfg.theta_slide, cfg.hd_slide, cfg.hd_slide);
    let rotary = (f64::from(cfg.hd_full) * cfg.rope_frac_full).round() as u32;
    let global = angles(position, cfg.theta_full, cfg.hd_full, rotary);
    let (position, block) = (i64::from(position), i64::from(position / BLOCK));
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
        let seen = (p as i64) < position % P as i64;
        row[4 + 2 * ring] = if seen { 0.0 } else { MASKED_BLOCK };
        row[4 + 2 * ring + 1] = MASKED_BLOCK;
    }
    out
}

/// Where an entry of `position` goes in the program's tensor on a core with this group rank.
pub(super) fn position_table(chip: &Chip, group_rank: u32) -> Table {
    let (s, rows) = (&chip.shape, chip.rows);
    let (from_step, to_step) = (4 * entry_columns(s), 4 * position_columns(chip));
    // `n` columns from entry column `from`; the first row's go to column `to`, the next row's after them.
    let columns = |n: u32, from: u32, to: u32| Part {
        bytes: u64::from(4 * n),
        pieces: P as u64,
        from: u64::from(4 * from),
        from_step: u64::from(from_step),
        from_slot: 0,
        from_state: 0,
        to: u64::from(4 * to),
        to_step: u64::from(to_step),
        to_row: u64::from(4 * n),
        first_row: 0,
        rows,
    };
    let ring = s.ring_blocks;
    let mut parts: Vec<Part> = (0..4).map(|i| columns(1, i, i * rows)).collect();
    parts.extend([0, 1].map(|i| columns(ring, 4 + i * ring, (4 + i * ring) * rows)));
    // One core of a half attends over a row's open block: every fourth in a wide batch, the first
    // alone for one row.
    let hidden = u32::from(rows == 1 && group_rank != 0);
    parts.push(Part {
        first_row: first_open_row(chip, group_rank),
        rows: s.open_rows,
        ..columns(1, 4 + 2 * ring + hidden, (4 + 2 * ring) * rows)
    });
    Table {
        file: "position.bin".into(),
        every: 1,
        entry: u64::from(from_step) * P as u64,
        at: At::First,
        parts,
    }
}

fn first_open_row(chip: &Chip, group_rank: u32) -> u32 {
    match chip.rows {
        1 => 0,
        _ => group_rank * chip.shape.open_rows,
    }
}

/// Where sequence `slot` lies in the caches, in rows of each tensor and relative to its layer's first.
struct Place {
    open: u32,
    kv: u32,
    scale: u32,
    global_open: u32,
    global: u32,
}

/// A core keeps the open blocks it attends over first. Sliding caches lie in groups of rows that load
/// together.
fn place(chip: &Chip, group_rank: u32, slot: u32) -> Place {
    let s = &chip.shape;
    let (group, row) = (slot / s.group, slot % s.group);
    Place {
        open: group * BLOCK * s.group + row,
        kv: (group * BLOCK * s.group * 2 + 2 * row) * s.ring_blocks,
        scale: slot * s.ring_blocks,
        global_open: (slot + chip.rows - first_open_row(chip, group_rank)) % chip.rows,
        global: slot * s.global_blocks,
    }
}

/// Columns of `slot_row`: [`Place`], then the slot.
#[derive(Clone, Copy)]
pub(super) enum SlotColumn {
    Open,
    Kv,
    Scale,
    GlobalOpen,
    Global,
    Slot,
}
pub(super) const SLOT_COLUMNS: u32 = 6;

/// `slot_row [1, SLOT_COLUMNS]` of one slot.
pub(super) fn slot_row(chip: &Chip, group_rank: u32, slot: u32) -> [u32; SLOT_COLUMNS as usize] {
    let p = place(chip, group_rank, slot);
    [p.open, p.kv, p.scale, p.global_open, p.global, slot]
}

/// A row of `cache_row [rows, 4]`: where a token's sliding key, value and value scale and its global key
/// and value go.
pub(super) fn cache_row(chip: &Chip, group_rank: u32, slot: u32, position: u32) -> [u32; 4] {
    let (s, at) = (&chip.shape, place(chip, group_rank, slot));
    let (within, block) = (position % BLOCK, position / BLOCK % s.ring_blocks);
    let ring = s.ring_blocks;
    [
        within * s.group + at.open,
        (within * s.group * 2 + 1) * ring + at.kv + block,
        within * chip.rows * ring + at.scale + block,
        within * chip.rows + at.global_open,
    ]
}

pub(super) const SEAL_COLUMNS: u32 = 7;

/// `seal_row [1, SEAL_COLUMNS]` for block `block` of a slot: its open blocks, its place in the ring, its
/// scales there and those of the ring's next block, then the block and scale rows of the global caches. A
/// core that does not hold the block gets rows past the end, which are skipped.
pub(super) fn seal_row(chip: &Chip, group_rank: u32, slot: u32, block: u32) -> [u32; 7] {
    let (s, at) = (&chip.shape, place(chip, group_rank, slot));
    let ring = block % s.ring_blocks;
    let own = block % chip.cores_per_half == group_rank;
    let end = s.global_layers * BLOCK * chip.rows * s.global_blocks;
    let (data, scale) = match own {
        true => (
            at.global + block / chip.cores_per_half,
            at.global + block / chip.cores_per_half,
        ),
        false => (end, 3 * end),
    };
    [
        at.open,
        at.global_open,
        at.kv + ring,
        at.scale + ring,
        at.scale + (ring + 1) % s.ring_blocks,
        data,
        scale,
    ]
}

/// A table of `columns` integers per slot, and as many rows of them as the run has.
pub(super) fn by_slot(file: String, slots: u32, rows: u32, columns: u32, every: u32) -> Table {
    let bytes = u64::from(4 * columns);
    Table {
        file,
        every,
        entry: bytes * u64::from(slots),
        at: At::First,
        parts: vec![Part {
            bytes,
            pieces: 1,
            from: 0,
            from_step: 0,
            from_slot: bytes,
            from_state: 0,
            to: 0,
            to_step: 0,
            to_row: bytes,
            first_row: 0,
            rows,
        }],
    }
}

/// `keep [128, 2 x global_blocks]` for a sequence cut at block `cut`: per block of this core, what its
/// `ln(value scale)` is multiplied by, then what is added.
pub(super) fn keep(chip: &Chip, group_rank: u32, cut: u32) -> Vec<f32> {
    let kept = (0..chip.shape.global_blocks)
        .map(|b| b * chip.cores_per_half + group_rank < cut)
        .collect::<Vec<_>>();
    let row = kept
        .iter()
        .map(|k| f32::from(*k))
        .chain(
            kept.iter()
                .map(|kept| if *kept { 0.0 } else { MASKED_BLOCK }),
        );
    row.collect::<Vec<_>>().repeat(P)
}

pub(super) fn keep_table(chip: &Chip, group_rank: u32) -> Table {
    let bytes = u64::from(4 * 2 * chip.shape.global_blocks * BLOCK);
    Table::whole(format!("keep.g{group_rank}.bin"), BLOCK, bytes)
}

/// `rank`: this core's first column among its half's exchanged query heads and key tiles, its first open
/// row, and which of the routed experts it runs.
pub(super) fn rank(chip: &Chip, core: u32) -> Vec<i32> {
    let (group, routed) = (chip.group_rank(core), chip.shape.routed);
    let first = core % chip.cores_per_stack * routed;
    [
        group * chip.shape.heads * chip.rows,
        group * chip.rows,
        first_open_row(chip, group),
    ]
    .into_iter()
    .chain((0..routed).map(|q| first + q))
    .map(|v| v as i32)
    .collect()
}

/// `expert_select [128 experts, n x 128]`: tile `i` is one in the row of the core's expert `i`, so its
/// product with `[expert, row]` weights puts that expert's on every partition. FP8 codes.
pub(super) fn expert_select(chip: &Chip, core: u32) -> Vec<u8> {
    /// 1.0 in `float8_e4m3`.
    const ONE: u8 = 0x38;
    let n = chip.fixed_experts();
    let first = core % chip.cores_per_stack * n;
    let row = |e: u32| (0..n).flat_map(move |i| [if e == first + i { ONE } else { 0 }; P]);
    (0..BLOCK).flat_map(row).collect()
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
