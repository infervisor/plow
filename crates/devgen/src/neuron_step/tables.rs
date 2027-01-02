//! What the host writes before a run, by position and slot, so the runtime needs no rope, mask or cache
//! rule. Each table is one file for the cores that share it, and the parts of an entry a row takes.

use plow_asset::neuron_packet::{At, Part, Table};
use plow_asset::step_plan::ModelShape;

use super::{Chip, ExpertSlots, BLOCK, CHUNK};
use crate::config::Cfg;

const P: usize = BLOCK as usize;
/// Added to a score the softmax must drop: `exp` of it is zero in FP32.
pub(super) const MASKED: f32 = -1e9;
/// The same for a block of a global layer, where the score is also multiplied.
pub(super) const MASKED_BLOCK: f32 = -200.0;
/// A row behind those of any expert tensor, so it is not loaded. Exact in FP32.
pub(super) const PAST: u32 = 1 << 18;
/// The largest weight of the norm before the experts. No row behind it has a larger rms, and the experts' plan reads
/// a slot wrongly if the row's input scale, `2^ceil(log2(rms / 4.5))`, exceeds `2^11`: `LOWEST_SCALE` of
/// `runtime/aws/expert_pieces.py`.
pub(super) const LARGEST_EXPERT_GAIN: f32 = 4.5 * 2048.0;

/// Columns of `position` in the program: cos and sin of sliding and of global layers per row, each row's
/// ring mask, which of its ring blocks is open, the open block's mask of this core's open rows, and one for
/// each row that runs for a sequence.
pub(super) fn position_columns(chip: &Chip) -> u32 {
    let s = &chip.shape;
    chip.rows * (5 + 2 * s.ring_blocks) + s.open_rows
}

/// The same of one position in the file: after the ring's, the open block's mask, one that hides it, and
/// the one.
fn entry_columns(s: &ModelShape) -> u32 {
    4 + 2 * s.ring_blocks + 3
}

/// The entry of a row that runs for no sequence: it sees its own token alone.
pub(super) fn no_position(s: &ModelShape) -> Vec<f32> {
    let ring = s.ring_blocks as usize;
    let mut row = vec![0.0; entry_columns(s) as usize];
    row[4..4 + ring].fill(MASKED);
    row[4 + 2 * ring..][..2].fill(MASKED_BLOCK);
    row.repeat(P)
}

/// Angles per partition: pairs `(i, i + half)` of a head of `dim` rotate, the first `rotary / 2` of
/// them by `position / theta^(2i / dim)`.
pub(super) fn angles(position: u32, theta: f64, dim: u32, rotary: u32) -> [f64; P] {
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
        row[4 + 2 * ring + 2] = 1.0;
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
    parts.push(columns(
        1,
        4 + 2 * ring + 2,
        (4 + 2 * ring) * rows + s.open_rows,
    ));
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
pub(super) struct Place {
    pub(super) open: u32,
    pub(super) kv: u32,
    pub(super) scale: u32,
    pub(super) global_open: u32,
    pub(super) global: u32,
}

/// A core keeps first the open blocks it attends over when every slot is stepped. Sliding caches lie in
/// groups of slots, which then load together.
pub(super) fn place(chip: &Chip, group_rank: u32, slot: u32) -> Place {
    let (s, slots) = (&chip.shape, chip.slots);
    let (group, row) = (slot / s.slot_group, slot % s.slot_group);
    let open = group * BLOCK * s.slot_group + row;
    let first = match slots {
        1 => 0,
        _ => group_rank * slots / chip.cores_per_half,
    };
    Place {
        open,
        kv: open * 2 * s.ring_blocks,
        scale: slot * s.ring_blocks,
        global_open: (slot + slots - first) % slots,
        global: slot * s.global_blocks,
    }
}

/// Columns of `slot_row`: parts of [`Place`], then the slot.
#[derive(Clone, Copy)]
pub(super) enum SlotColumn {
    Open,
    GlobalOpen,
    Global,
    Slot,
}
pub(super) const SLOT_COLUMNS: u32 = 4;

/// `slot_row [1, SLOT_COLUMNS]` of one slot.
pub(super) fn slot_row(chip: &Chip, group_rank: u32, slot: u32) -> [u32; SLOT_COLUMNS as usize] {
    let p = place(chip, group_rank, slot);
    [p.open, p.global_open, p.global, slot]
}

/// Columns of `store_row`: a slot's place in its caches, then an entry's in each of the store's.
#[derive(Clone, Copy)]
pub(super) enum StoreColumn {
    Kv,
    Scale,
    Global,
    KeptKv,
    KeptScale,
    KeptGlobal,
    KeptGlobalScale,
}
pub(super) const STORE_COLUMNS: u32 = 7;

/// `store_row [1, STORE_COLUMNS]` of a slot and an entry. An entry is laid out as the caches of one slot.
pub(super) fn store_row(chip: &Chip, slot: u32, entry: u32) -> [u32; STORE_COLUMNS as usize] {
    let (s, p) = (&chip.shape, place(chip, 0, slot));
    let sliding = entry * s.sliding_layers * BLOCK * s.ring_blocks;
    let global = entry * s.global_layers * BLOCK * s.global_blocks;
    [
        p.kv,
        p.scale,
        p.global,
        2 * sliding,
        sliding,
        global,
        3 * global,
    ]
}

/// Columns of `cache_row`.
pub(super) const CACHE_COLUMNS: u32 = 6;

/// A row of `cache_row [rows, CACHE_COLUMNS]`: where a token's sliding key, value and value scale and its
/// global key and value go, where its id is, and where the next one goes. What a row that runs for no
/// sequence writes goes past the end.
pub(super) fn cache_row(
    chip: &Chip,
    group_rank: u32,
    slot: u32,
    position: Option<u32>,
) -> [u32; CACHE_COLUMNS as usize] {
    let (s, slots, at) = (&chip.shape, chip.slots, place(chip, group_rank, slot));
    let Some(position) = position else {
        let (sliding, global) = (s.sliding_layers * BLOCK, s.global_layers * BLOCK);
        let ring = sliding * slots * s.ring_blocks;
        return [sliding * slots, 2 * ring, ring, global * slots, slot, slots];
    };
    let (within, block) = (position % BLOCK, position / BLOCK % s.ring_blocks);
    let ring = s.ring_blocks;
    [
        within * s.slot_group + at.open,
        (within * s.slot_group * 2 + 1) * ring + at.kv + block,
        within * slots * ring + at.scale + block,
        within * slots + at.global_open,
        slot,
        slot,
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
    let end = s.global_layers * BLOCK * chip.slots * s.global_blocks;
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

/// Integers of `load_row`: a run of fewer rows than slots finds its caches by them.
pub(super) fn load_columns(chip: &Chip) -> u32 {
    2 * chip.rows + chip.shape.open_rows
}

/// `load_row [1, load_columns]` from the file of `slot_row`: each row's place in the sliding caches and its
/// slot, then the place of the open global block of each row this core attends over one for.
pub(super) fn load_row(chip: &Chip, group_rank: u32, file: String, every: u32) -> Table {
    let whole = by_slot(file, chip.slots, chip.rows, SLOT_COLUMNS, every);
    let n = chip.rows;
    let part = |column: SlotColumn, to: u32| Part {
        bytes: 4,
        from: u64::from(4 * column as u32),
        to: u64::from(4 * to),
        to_row: 4,
        ..whole.parts[0].clone()
    };
    let open = Part {
        first_row: first_open_row(chip, group_rank),
        rows: chip.shape.open_rows,
        ..part(SlotColumn::GlobalOpen, 2 * n)
    };
    Table {
        parts: vec![part(SlotColumn::Open, 0), part(SlotColumn::Slot, n), open],
        ..whole
    }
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

/// `slot_select [128, slots x 128]`: tile `i` is one in row `i`, so its product with `[slot, row]` weights
/// puts those of slot `i` on every partition. FP8 codes.
pub(super) fn slot_select(chip: &Chip) -> Vec<u8> {
    /// 1.0 in `float8_e4m3`.
    const ONE: u8 = 0x38;
    let slots = chip.shape.experts / chip.cores_per_stack;
    let row = |s: u32| (0..slots).flat_map(move |i| [if s == i { ONE } else { 0 }; P]);
    (0..BLOCK).flat_map(row).collect()
}

/// The tiles of `expert_numbers`, and columns of `expert_places` per slot.
pub(super) const NUMBER_TILES: u32 = 10;
pub(super) const PLACE_COLUMNS: u32 = 6;

/// Which slot of a pair the row `i` of its load of down goes to, and that row's place in the expert. The
/// load is `[128, 3]` rows: the first 128 of both slots, then the rest of slot 0 from partition 0 on and of
/// slot 1 from the middle on.
fn down_row(rest: u32, i: u32) -> (u32, Option<u32>) {
    let (p, column, middle) = (i / 3, i % 3, BLOCK / 2);
    let second = p / middle;
    match column {
        2 => (
            second,
            Some(p % middle).filter(|r| *r < rest).map(|r| BLOCK + r),
        ),
        slot => (slot, Some(p)),
    }
}

/// `expert_numbers [128 experts, NUMBER_TILES x 128]`, stationary against `[expert, 1]` flags or
/// `[expert, pairs]` one-hots: how many chosen experts come before each, how many there are, then the
/// number of each expert, where column `i` is a row of a load that goes to slot 0 or to slot 1: two tiles
/// for the load of gate and up, and two for each 128 rows of the load of down.
pub(super) fn expert_numbers(chip: &Chip) -> Vec<f32> {
    let rest = chip.shape.expert_hidden - BLOCK;
    let row = |e: u32| {
        let number = move |slot: u32, of: u32| if slot == of { e as f32 } else { 0.0 };
        let gate_up = (0..2).flat_map(move |j| (0..BLOCK).map(move |i| number(i % 2, j)));
        let down = (0..6).flat_map(move |t| {
            (0..BLOCK).map(move |i| number(down_row(rest, t / 2 * BLOCK + i).0, t % 2))
        });
        let before = (0..BLOCK).map(move |i| f32::from(e < i));
        before.chain([1.0; P]).chain(gate_up).chain(down)
    };
    (0..BLOCK).flat_map(row).collect()
}

/// How many of a core's experts come before the one in each slot.
fn slot_order(slots: ExpertSlots) -> Vec<u32> {
    // The ranks from `order.len()` to `all`, spread evenly between those of `order`.
    let spread = |order: Vec<u32>, all: u32| {
        let (held, spare) = (order.len() as u32, all - order.len() as u32);
        let mut out = vec![None; all as usize];
        for (rank, i) in (held..).zip((0..spare).rev()) {
            let at = f64::from(i * all) / f64::from(spare);
            out[at.round_ties_even() as usize] = Some(rank);
        }
        let mut held = order.into_iter();
        let of_slot = |o: Option<u32>| o.or_else(|| held.next()).expect("a rank per slot");
        out.into_iter().map(of_slot).collect()
    };
    let usual = (0..slots.usual).collect();
    spread(spread(usual, slots.limited), slots.all)
}

/// `expert_places [128, PLACE_COLUMNS x slots]`: the rank among the
/// chosen experts of each slot's; then for each row of a pair's load of gate and up, and of down, `[128,
/// pairs, 2]` and `[128, pairs, 3]`, the rank of its slot's; then the same rows' places in their expert.
pub(super) fn expert_places(chip: &Chip, core: u32, slots: ExpertSlots) -> Vec<f32> {
    let order = slot_order(slots);
    let (cores, rest) = (chip.cores_per_stack, chip.shape.expert_hidden - BLOCK);
    let rank = |slot: u32| (order[slot as usize] * cores + core % cores) as f32;
    let (slots, pairs) = (slots.all, slots.all / 2);
    let mut out = vec![];
    for p in 0..BLOCK {
        out.extend((0..slots).map(rank));
        // Entry `(p, column)` of an index is row `p + 128 x column` of its load.
        let gate_up = |column: u32| p + BLOCK * column;
        let down = |column: u32| down_row(rest, p + BLOCK * column);
        for pair in 0..pairs {
            out.extend((0..2).map(|c| rank(2 * pair + gate_up(c) % 2)));
        }
        for pair in 0..pairs {
            out.extend((0..3).map(|c| rank(2 * pair + down(c).0)));
        }
        for _ in 0..pairs {
            out.extend((0..2).map(|c| (gate_up(c) / 2) as f32));
        }
        for _ in 0..pairs {
            out.extend((0..3).map(|c| down(c).1.map_or(PAST as f32, |r| r as f32)));
        }
    }
    out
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
