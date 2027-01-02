//! Runs whose cores each compute all hidden features of an expert: which HBM stacks hold which experts, and the
//! constants of the ops that deal rows to them (runtime/aws/whole_experts.py).

use plow_asset::neuron_weights::WholeExperts;
use serde::Deserialize;

use super::{Chip, BLOCK};

const P: usize = BLOCK as usize;
/// A row past the end of every tensor of a stack. In `whole_in`, whose rows are the longest, it lies below 4 GiB.
pub(super) const PAST: u32 = 1 << 17;
/// Blocks of a run.
pub(super) const TILES: u32 = 16;
/// Lanes of weight buffers that load ahead of the passes.
pub(super) const LANES: u32 = 2;
/// Columns of a layer in `whole_sides` and, in tiles of 128, in `whole_edges`.
pub(super) const SIDES: u32 = 6;
pub(super) const EDGE_TILES: u32 = 4;
/// Tiles of `whole_masks`.
pub(super) const MASK_TILES: u32 = 6;
/// The home stack and the second one of an expert with two copies.
const EDGES: usize = 12;

/// The prefill of 2,048 rows with whole experts: a file that somebody learned from recorded routings.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeSpec {
    /// What it was learned from. Another checkpoint or other texts cost speed and refused rows, not results.
    pub checkpoint: String,
    pub source: Option<String>,
    /// Passes of a core.
    pub passes: u32,
    /// Experts of a layer with a second copy.
    pub copies: u32,
    pub layers: Vec<Stacks>,
}

/// By expert of a layer: the stack where it is at home, and the one of its second copy or -1.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stacks {
    pub home: Vec<u32>,
    pub second: Vec<i32>,
}

/// Experts that a row chooses.
pub(super) fn choices_of(chip: &Chip) -> u32 {
    chip.shape.routed * chip.cores_per_stack
}

/// The two stacks of each edge, in the order of the first and then of the second.
fn edges(stacks: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..stacks).flat_map(move |g| (0..stacks).filter(move |h| *h != g).map(move |h| (g, h)))
}

impl WholeSpec {
    pub(super) fn assign(&self, chip: &Chip, layers: u32) -> Result<WholeExperts, String> {
        let (experts, stacks) = (chip.shape.experts, chip.stacks());
        if stacks as usize * (stacks as usize - 1) != EDGES || experts as usize != P {
            return Err(format!(
                "no whole experts for {experts} experts on {stacks} stacks"
            ));
        }
        if self.copies > experts || !self.copies.is_multiple_of(stacks) {
            return Err(format!("{} second copies on {stacks} stacks", self.copies));
        }
        let held = (experts + self.copies) / stacks;
        // A block that runs alone has at most one piece of each expert.
        if self.passes == 0
            || !self.passes.is_multiple_of(LANES)
            || self.passes > BLOCK
            || chip.cores_per_stack * self.passes < held
        {
            return Err(format!(
                "{} passes a core for {held} experts a stack",
                self.passes
            ));
        }
        if self.layers.len() != layers as usize {
            return Err(format!(
                "stacks for the experts of {} layers, not of {layers}",
                self.layers.len()
            ));
        }
        let homes = self.layers.iter().enumerate().map(|(l, of)| {
            let of = of.homes(experts, stacks, self.copies);
            of.map_err(|e| format!("whole experts of layer {l}: {e}"))
        });
        Ok(WholeExperts {
            held,
            homes: homes.collect::<Result<_, _>>()?,
        })
    }
}

impl Stacks {
    fn homes(
        &self,
        experts: u32,
        stacks: u32,
        copies: u32,
    ) -> Result<Vec<(u32, Option<u32>)>, String> {
        let (homes, seconds) = (self.home.len(), self.second.len());
        if [homes, seconds] != [experts as usize; 2] {
            return Err(format!(
                "{homes} homes and {seconds} second stacks for {experts} experts"
            ));
        }
        let (mut at_home, mut second) = (vec![0; stacks as usize], vec![0; stacks as usize]);
        let mut of = vec![];
        for (e, (&h, &s)) in self.home.iter().zip(&self.second).enumerate() {
            let s = if s == -1 { None } else { Some(s as u32) };
            if h >= stacks || s.is_some_and(|s| s >= stacks || s == h) {
                return Err(format!("expert {e} on the stacks {h} and {s:?}"));
            }
            at_home[h as usize] += 1;
            if let Some(s) = s {
                second[s as usize] += 1;
            }
            of.push((h, s));
        }
        let even = |n: &[u32], all: u32| n.iter().all(|n| *n == all / stacks);
        if !even(&at_home, experts) || !even(&second, copies) {
            return Err(format!(
                "{at_home:?} experts at home and {second:?} second copies, not {} and {} a stack",
                experts / stacks,
                copies / stacks
            ));
        }
        Ok(of)
    }
}

pub(super) fn number_columns(chip: &Chip, rows: u32, passes: u32) -> u32 {
    number_row(chip, 0, rows, passes).len() as u32
}

/// `whole_numbers [128, number_columns]` of a core, the same on all partitions.
pub(super) fn numbers(chip: &Chip, core: u32, rows: u32, passes: u32) -> Vec<f32> {
    number_row(chip, core, rows, passes).repeat(P)
}

/// Which one of its stack the core is, whether its stack is the second of its half, the first of its rows' choices
/// among those of the half, its part of the store; the place of every pass in its list, by lanes; the passes that
/// always load; then columns counted from one, by slot and by pass.
fn number_row(chip: &Chip, core: u32, rows: u32, passes: u32) -> Vec<f32> {
    let (of_stack, choices) = (core % chip.cores_per_stack, choices_of(chip));
    let depth = passes / LANES;
    // The store of a stack has the rows of its two cores from both halves of the chip.
    let part = 2 * rows / chip.cores * choices;
    [
        of_stack,
        chip.stack(core) % 2,
        core % chip.cores_per_half * choices,
        of_stack * part,
    ]
    .into_iter()
    .chain((0..passes).map(|i| i % LANES * depth + i / LANES))
    .chain((0..passes).map(|i| if i < LANES { 1_000_000 } else { 0 }))
    .chain(1..=BLOCK)
    .chain(1..=passes)
    .map(|v| v as f32)
    .collect()
}

/// `whole_masks [128, 6 x 128]`: the earlier columns, those and its own, all of them, all times the row counted from
/// one, its own, and what a piece moved along one edge does to the difference between the stacks of another.
pub(super) fn masks(stacks: u32) -> Vec<f32> {
    let edges: Vec<_> = edges(stacks).collect();
    let moved = |stack: u32, (g, h): (u32, u32)| f32::from(stack == h) - f32::from(stack == g);
    let between = |p: usize, j: usize| match (edges.get(p), edges.get(j)) {
        (Some(&p), Some(&(g, h))) => moved(g, p) - moved(h, p),
        _ => 0.0,
    };
    let row = |p: usize| {
        let of = move |f: fn(usize, usize) -> f32| (0..P).map(move |j| f(p, j));
        of(|p, j| f32::from(p < j))
            .chain(of(|p, j| f32::from(p <= j)))
            .chain(of(|_, _| 1.0))
            .chain(of(|p, _| (p + 1) as f32))
            .chain(of(|p, j| f32::from(p == j)))
            .chain((0..P).map(move |j| between(p, j)).collect::<Vec<_>>())
    };
    (0..P).flat_map(row).collect()
}

/// `whole_sides [128 experts, layers x 6]` of a stack: is the expert at home here, is its second copy, the one minus
/// the other; is its home in this half, is its second copy; and its place among those of the stack, counted from one.
pub(super) fn sides(whole: &WholeExperts, stack: u32) -> Vec<f32> {
    let place = |l: u32| {
        let mut place = vec![0; P];
        whole.on(l, stack).zip(1..).for_each(|(e, n)| place[e] = n);
        place
    };
    let layers = 0..whole.homes.len() as u32;
    let places: Vec<Vec<u32>> = layers.map(place).collect();
    let of = |(layer, place): (&Vec<(u32, Option<u32>)>, &Vec<u32>), e: usize| {
        let (home, second) = layer[e];
        let (here, there) = (home == stack, second == Some(stack));
        let in_half = |s: u32| f32::from(s / 2 == stack / 2);
        [
            f32::from(here),
            f32::from(there),
            f32::from(here) - f32::from(there),
            in_half(home),
            second.map_or(0.0, in_half),
            place[e] as f32,
        ]
    };
    let row = |e| (whole.homes.iter().zip(&places)).flat_map(move |l| of(l, e));
    (0..P).flat_map(row).collect()
}

/// `whole_edges [128, layers x 4 x 128]`: by expert its edge; by expert and edge, whether it is at home on the first
/// stack minus whether on the second; by expert the later ones of its edge and itself; and the first one by edge.
pub(super) fn edge_tiles(whole: &WholeExperts, stacks: u32) -> Vec<f32> {
    let edges: Vec<_> = edges(stacks).collect();
    let layers = whole.homes.iter().map(|homes| {
        let edge =
            |&(h, s): &(u32, Option<u32>)| s.and_then(|s| edges.iter().position(|e| *e == (h, s)));
        (homes, homes.iter().map(edge).collect::<Vec<_>>())
    });
    let layers: Vec<_> = layers.collect();
    let row = |p: usize| {
        let edges = &edges;
        layers.iter().flat_map(move |(homes, edge)| {
            let of = move |e: usize, k: usize| f32::from(edge[e] == Some(k));
            let apart = move |k: usize| {
                let (home, at) = (homes[p].0, edges.get(k));
                at.map_or(0.0, |(g, h)| f32::from(home == *g) - f32::from(home == *h))
            };
            let up_to =
                move |j: usize| f32::from(p <= j && edge[p].is_some() && edge[p] == edge[j]);
            (0..P)
                .map(move |k| of(p, k))
                .chain((0..P).map(apart))
                .chain((0..P).map(up_to))
                .chain((0..P).map(move |j| of(j, p)))
        })
    };
    (0..P).flat_map(row).collect()
}
