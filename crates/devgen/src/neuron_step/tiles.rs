//! What a prefill's run reads besides weights: the host's tables by position, slot and state of each block, and
//! the constants of the ops that deal rows to experts.

use plow_asset::neuron_packet::{At, Part, Table, TileState};

use super::tables::{angles, place, MASKED};
use super::{Chip, BLOCK};
use crate::config::Cfg;

const P: usize = BLOCK as usize;
/// Rows of a piece.
const PIECE: u32 = 64;
/// Lanes of weight buffers that load ahead of the passes.
pub(super) const LANES: u32 = 6;
/// A product on 512 rows takes longer than its weights travel, so two buffers are enough. With wider ones a layer
/// that attends globally between two others does not fit SBUF.
pub(super) const LOADS: u32 = 2;
pub(super) const LOAD_TILES: u32 = 104;

/// Loads of `StepPlan::by_row`, one for each output of most matrices: a product on a core's own rows takes as long
/// as its weights.
pub(super) const ROW_LOADS: u32 = 4;
pub(super) const ROW_LOAD_TILES: u32 = 22;
/// Blocks that attend together, in order: each group reads the caches that the one before has written.
pub(super) const GROUP_TILES: u32 = 4;

/// How a run splits its work over the cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// Every matrix by its outputs, with `passes` of a core over pieces of its experts' rows.
    ByOutput { passes: u32 },
    /// `StepPlan::by_row`, with the turns of `Op::PlanTurns`.
    ByRow { singles: u32, pairs: u32 },
    /// `StepPlan::by_row`, with `passes` of a core over pieces of the rows of whole experts.
    Whole { passes: u32 },
}

/// A run of the prefill: `tiles` blocks of prompts, each of any slot of `chip`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    pub(crate) chip: Chip,
    pub(crate) tiles: u32,
    pub(crate) form: Form,
    /// Layers of a stage.
    pub(crate) layers: u32,
}

/// Columns of `tile_index`: where a block's sliding keys and values are read, and its new ones go, quantized and
/// not; the same of their scales, and the key scale that the ring hides next; the first query of the oldest ring
/// block; the unquantized and the quantized global block; the global scales; the slot of its next token; and one
/// that the program fills.
pub(super) const INDEX_COLUMNS: u32 = 12;

impl Run {
    pub(super) fn new(chip: Chip, tiles: u32) -> Result<Run, String> {
        // The rows that find no pass are refused, and their prompt starts over with one block a run of the widest
        // form: 78 always hold all of that. By row the turns hold every routing (`wide_pieces.holds`).
        let (form, layers) = match tiles {
            2 => (Form::ByOutput { passes: 64 }, 15),
            4 => (Form::ByOutput { passes: 78 }, 10),
            8 | 16 => {
                let (singles, pairs) = (4 * tiles, 32);
                (Form::ByRow { singles, pairs }, 6)
            }
            _ => return Err(format!("the prefill does not cover {tiles} blocks a run")),
        };
        if !matches!(form, Form::ByOutput { .. }) && !tiles.is_multiple_of(chip.cores) {
            return Err(format!("{tiles} blocks are not as many on every core"));
        }
        Ok(Run {
            chip,
            tiles,
            form,
            layers,
        })
    }

    pub(super) fn by_row(&self) -> bool {
        !matches!(self.form, Form::ByOutput { .. })
    }

    /// Passes of a core over whole experts.
    pub(super) fn whole(&self) -> Option<u32> {
        match self.form {
            Form::Whole { passes } => Some(passes),
            _ => None,
        }
    }

    /// Whether the rows of any one block find all their passes. A piece has the rows of one expert, and an expert
    /// gets another one for every `PIECE` rows more.
    pub(super) fn holds_any_block(&self) -> bool {
        let Form::ByOutput { passes } = self.form else {
            return true;
        };
        let (experts, chosen) = (self.chip.shape.experts, BLOCK * self.chip.shape.routed);
        let most = experts + chosen.saturating_sub(experts) / PIECE;
        self.chip.cores_per_stack * passes >= most
    }

    pub(super) fn rows(&self) -> u32 {
        self.tiles * BLOCK
    }

    /// Blocks that attend together.
    pub(super) fn group(&self) -> u32 {
        self.tiles.min(GROUP_TILES)
    }

    /// Rows that a core norms, routes and sums.
    pub(super) fn own_rows(&self) -> u32 {
        self.rows() / self.chip.cores
    }

    /// The first block that has these rows, and how many blocks do.
    pub(super) fn own_tile(&self, core: u32) -> u32 {
        match self.form {
            Form::ByOutput { .. } => core * self.own_rows() / BLOCK,
            Form::ByRow { .. } | Form::Whole { .. } => core,
        }
    }

    fn own_tiles(&self) -> u32 {
        self.own_rows().div_ceil(BLOCK)
    }

    /// A core's rows of one of its blocks.
    pub(super) fn block_rows(&self) -> u32 {
        self.own_rows().min(BLOCK)
    }

    /// Positions of `core`'s first row in its block.
    fn own_first(&self, core: u32) -> u32 {
        core * self.own_rows() % BLOCK
    }

    /// `query_at [1, 1]`: where a core of a half finds its own query heads among those of the half, which it has for
    /// every group.
    pub(super) fn query_at(&self, group_rank: u32) -> u32 {
        let s = &self.chip.shape;
        group_rank * s.heads * s.global_head * self.group() * BLOCK
    }

    fn part(&self, bytes: u32, pieces: u32, from_step: u32, to_step: u32, to_row: u32) -> Part {
        Part {
            bytes: u64::from(bytes),
            pieces: u64::from(pieces),
            from: 0,
            from_step: u64::from(from_step),
            from_slot: 0,
            from_state: 0,
            to: 0,
            to_step: u64::from(to_step),
            to_row: u64::from(to_row),
            first_row: 0,
            rows: self.tiles,
        }
    }

    /// `columns` values of every partition per block, one block's behind the other's.
    fn by_block(&self, file: String, every: u32, columns: u32, lines: u32) -> Table {
        let bytes = 4 * columns;
        let pieces = lines * BLOCK;
        Table {
            file,
            every,
            entry: u64::from(bytes * pieces),
            at: At::First,
            parts: vec![self.part(bytes, pieces, bytes, self.tiles * bytes, bytes)],
        }
    }

    /// The same for the blocks of `core` alone.
    fn by_own_block(&self, mut table: Table, core: u32) -> Table {
        let own = self.own_tiles();
        let of = table.parts.remove(0);
        let part = |i: u32| Part {
            to: u64::from(i) * of.bytes,
            to_step: u64::from(own) * of.bytes,
            to_row: 0,
            first_row: self.own_tile(core) + i * self.chip.cores,
            rows: 1,
            ..of
        };
        table.parts = (0..own).map(part).collect();
        table
    }

    /// `tile_rope [128, 4, rows]`: cos and sin of the sliding, then of the global layers. By row a core has its own.
    pub(super) fn rope(&self, core: u32) -> Table {
        let all = self.by_block("tile_rope.bin".into(), BLOCK, BLOCK, 4);
        match self.form {
            Form::ByOutput { .. } => all,
            Form::ByRow { .. } | Form::Whole { .. } => self.by_own_block(all, core),
        }
    }

    /// `tile_mask [128, tiles, group x ring]`.
    pub(super) fn mask(&self) -> Table {
        let columns = self.group() * self.chip.shape.ring_blocks;
        let file = format!("tile_mask.r{}.bin", self.group());
        self.by_block(file, BLOCK, columns, 1)
    }

    /// `tile_full [128, tiles]`.
    pub(super) fn full(&self, context: u32) -> Table {
        let mut table = self.by_block("tile_full.bin".into(), context, 1, 1);
        table.parts[0].from_state = table.entry;
        table.entry *= u64::from(TileState::COUNT);
        table
    }

    /// `tile_index [tiles, INDEX_COLUMNS]`.
    pub(super) fn index(&self, group_rank: u32) -> Table {
        let (bytes, slots) = (4 * INDEX_COLUMNS, self.chip.slots);
        let mut part = self.part(bytes, 1, 0, 0, bytes);
        part.from_slot = u64::from(bytes);
        part.from_state = u64::from(slots * bytes);
        Table {
            file: format!("tile_index.r{slots}.g{group_rank}.bin"),
            every: BLOCK,
            entry: u64::from(slots * bytes * TileState::COUNT),
            at: At::First,
            parts: vec![part],
        }
    }

    /// `tile_rows [own rows, 1]`, by the last position of the block these rows are of. By row `[128, own blocks]`.
    pub(super) fn valid(&self, core: u32) -> Table {
        let file = format!("tile_rows.r{}.p{}.bin", self.tiles, self.own_first(core));
        let mut table = self.by_block(file, 1, 1, 1);
        table.at = At::Last;
        match self.form {
            Form::ByRow { .. } | Form::Whole { .. } => self.by_own_block(table, core),
            Form::ByOutput { .. } => {
                let bytes = 4 * self.own_rows();
                let mut part = self.part(bytes, 1, 0, 0, 0);
                (part.first_row, part.rows) = (self.own_tile(core), 1);
                Table {
                    entry: u64::from(bytes),
                    parts: vec![part],
                    ..table
                }
            }
        }
    }

    /// `last_row` and `last_here`, `[1, tiles]` each.
    pub(super) fn last(&self, name: &str, core: u32) -> Table {
        let parts = (0..self.tiles).map(|tile| {
            let mut part = self.part(4, 1, 0, 0, 0);
            (part.from, part.to) = (u64::from(4 * tile), u64::from(4 * tile));
            (part.first_row, part.rows) = (tile, 1);
            part
        });
        Table {
            file: format!("{name}.r{}.c{core}.bin", self.tiles),
            every: 1,
            entry: u64::from(4 * self.tiles),
            at: At::Last,
            parts: parts.collect(),
        }
    }

    /// The entry of `tile_mask` for block `block`: which ring blocks it sees if all before it are cached, then
    /// for each `d` a -1 at the block `d` before it, which the run may hold itself.
    pub(super) fn mask_entry(&self, block: u32) -> Vec<f32> {
        let ring = self.chip.shape.ring_blocks;
        let (b, n) = (i64::from(block), i64::from(ring));
        let seen = (0..n).map(|slot| {
            let held = b - 1 - (b - 1 - slot).rem_euclid(n);
            match held >= 0 && held > b - n {
                true => 0.0,
                false => MASKED,
            }
        });
        let before = (1..self.group()).flat_map(|d| {
            let of = block.checked_sub(d).map(|b| b % ring);
            (0..ring).map(move |slot| if of == Some(slot) { -1.0 } else { 0.0 })
        });
        seen.chain(before).collect::<Vec<_>>().repeat(P)
    }

    /// The entry of `tile_index` for `block`, by state and slot. What an unused block writes goes past the end, and
    /// so does a global block of another core and the token of a prompt that goes on.
    pub(super) fn index_entry(&self, group_rank: u32, block: u32) -> Vec<u32> {
        let (chip, s) = (&self.chip, &self.chip.shape);
        let (ring, slots) = (s.ring_blocks, chip.slots);
        let (sliding, global) = (s.sliding_layers * BLOCK, s.global_layers * BLOCK);
        let of = |state: u32, slot: u32| {
            let at = place(chip, group_rank, slot);
            let used = state != TileState::Unused as u32;
            let full = is_full(state);
            let ends = state >= TileState::FullEnd as u32;
            let here = block % ring;
            let hidden = if full { (block + 1) % ring } else { here };
            let held = full && block % chip.cores_per_half == group_rank;
            let or_past = |used: bool, row: u32, end: u32| if used { row } else { end };
            let scales = sliding * slots * ring;
            [
                at.open,
                or_past(used, at.kv + here, 2 * scales),
                or_past(used, at.open, sliding * slots),
                at.scale,
                or_past(used, at.scale + here, scales),
                or_past(used, at.scale + hidden, scales),
                (block + 1) % ring * 2 * BLOCK,
                or_past(used, at.global_open, global * slots),
                or_past(
                    held,
                    at.global + block / chip.cores_per_half,
                    3 * global * slots * s.global_blocks,
                ),
                at.global,
                or_past(ends, slot, slots),
                0,
            ]
        };
        (0..TileState::COUNT)
            .flat_map(|state| (0..slots).flat_map(move |slot| of(state, slot)))
            .collect()
    }

    /// Which of `core`'s rows are not behind a last token at `within` of their block.
    pub(super) fn valid_entry(&self, first: u32, within: u32) -> Vec<f32> {
        (0..self.block_rows())
            .map(|r| f32::from(first + r <= within))
            .collect()
    }

    pub(super) fn own_firsts(&self) -> Vec<u32> {
        let mut firsts: Vec<u32> = (0..self.chip.cores).map(|c| self.own_first(c)).collect();
        firsts.sort_unstable();
        firsts.dedup();
        firsts
    }

    /// Per block the row of its last token on the core that has it, and whether `core` is that one.
    pub(super) fn last_entry(&self, core: u32, within: u32) -> (Vec<u32>, Vec<f32>) {
        let (own, cores) = (self.own_rows(), self.chip.cores);
        let place = |tile: u32| match self.form {
            Form::ByOutput { .. } => {
                let row = tile * BLOCK + within;
                (row % own, row / own)
            }
            Form::ByRow { .. } | Form::Whole { .. } => {
                (tile / cores * BLOCK + within, tile % cores)
            }
        };
        let places = (0..self.tiles).map(place);
        places.map(|(r, c)| (r, f32::from(c == core))).unzip()
    }

    /// Rows of a piece, and how many passes take the pieces of each kind.
    fn passes(&self) -> (u32, Vec<u32>) {
        match self.form {
            Form::ByOutput { passes } => (PIECE, vec![passes]),
            Form::ByRow { singles, pairs } => (BLOCK, vec![singles, 2 * pairs]),
            Form::Whole { .. } => (BLOCK, vec![]),
        }
    }

    pub(super) fn number_columns(&self) -> u32 {
        let (piece, passes) = self.passes();
        2 + self.rows() / piece + 3 * passes.iter().sum::<u32>() + BLOCK
    }

    /// `piece_numbers [128, number_columns]` of a core of a stack: which half of the experts is the core's; which
    /// partitions are the first half; the places of a piece's first row; the piece of every pass, by kind; the passes
    /// that always load; then columns counted from one, by slot and by pass.
    pub(super) fn piece_numbers(&self, half: u32) -> Vec<f32> {
        let (piece, passes) = self.passes();
        // The first lanes are one piece longer.
        let of_pass = |n: u32, i: u32| {
            let (lane, depth) = (i % LANES, i / LANES);
            lane * (n / LANES) + lane.min(n % LANES) + depth
        };
        let each = || passes.iter().flat_map(|&n| (0..n).map(move |i| (n, i)));
        let shared: Vec<u32> = (0..self.rows() / piece)
            .map(|k| k * piece)
            .chain(each().map(|(n, i)| of_pass(n, i)))
            .chain(each().map(|(_, i)| if i < LANES { 1_000_000 } else { 0 }))
            .chain((0..BLOCK).map(|i| i % piece + 1))
            .chain(1..=passes.iter().sum())
            .collect();
        let of = |p: u32| [half, u32::from(p < PIECE)];
        let row = |p| {
            of(p)
                .into_iter()
                .chain(shared.iter().copied())
                .map(|v| v as f32)
        };
        (0..BLOCK).flat_map(row).collect()
    }
}

/// An entry of `tile_rope`: 128 positions from `first`, per partition a frequency.
pub(super) fn rope_entry(cfg: &Cfg, first: u32) -> Vec<f32> {
    let rotary = (f64::from(cfg.hd_full) * cfg.rope_frac_full).round() as u32;
    let of: Vec<_> = (first..first + BLOCK)
        .map(|p| {
            let sliding = angles(p, cfg.theta_slide, cfg.hd_slide, cfg.hd_slide);
            (sliding, angles(p, cfg.theta_full, cfg.hd_full, rotary))
        })
        .collect();
    let mut out = Vec::with_capacity(4 * P * P);
    for p in 0..P {
        out.extend(of.iter().map(|(s, _)| s[p].cos() as f32));
        out.extend(of.iter().map(|(s, _)| s[p].sin() as f32));
        out.extend(of.iter().map(|(_, g)| g[p].cos() as f32));
        out.extend(of.iter().map(|(_, g)| g[p].sin() as f32));
    }
    out
}

/// `tile_full`: one for a block that the run completes, by state.
pub(super) fn full_entry() -> Vec<f32> {
    (0..TileState::COUNT)
        .flat_map(|state| [f32::from(is_full(state)); P])
        .collect()
}

fn is_full(state: u32) -> bool {
    state == TileState::Full as u32 || state == TileState::FullEnd as u32
}

/// `triangle [128, 2, 256]`: the earlier positions of a block, then the later ones and its own.
pub(super) fn triangle() -> Vec<f32> {
    let line = |p: usize, later: bool| (0..2 * P).map(move |j| f32::from((p <= j % P) == later));
    (0..P)
        .flat_map(|p| line(p, false).chain(line(p, true)))
        .collect()
}

pub(super) const MASK_TILES: u32 = 5;

/// `piece_masks [128, MASK_TILES x 128]`: earlier than, not later than, ones, counted partitions, the unit matrix.
pub(super) fn piece_masks() -> Vec<f32> {
    let tile = |p: usize, j: usize| {
        [
            usize::from(p < j),
            usize::from(p <= j),
            1,
            p + 1,
            usize::from(p == j),
        ]
    };
    let row =
        |p| (0..MASK_TILES as usize).flat_map(move |t| (0..P).map(move |j| tile(p, j)[t] as f32));
    (0..P).flat_map(row).collect()
}
