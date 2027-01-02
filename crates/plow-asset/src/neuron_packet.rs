//! Trainium packet (`packet.json`): the compiled programs of one chip, the HBM stack that holds each
//! tensor, and the bytes of it every core binds. The runtime places and binds from this alone.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use hwspec::aws::isa::{Dtype, HbmMap, NeuronIsa, PARTITIONS};
use serde::{Deserialize, Serialize};

use crate::tile_program::{dtype_name, Io};

pub const VERSION: u32 = 4;

/// The packet's file in a model bundle; every file it names is beside it.
pub const BUNDLE_PATH: &str = "neuron/packet.json";

/// No vocabulary is this large.
pub const NAN_ID: u32 = 1 << 30;

/// Of what a run that ends no prompt needs: it leaves the last stage out.
const ALWAYS: &str = "must come from a stage that every prefill run has";

/// Suffix neuronx-cc gives the input name of a tensor the program updates in place.
pub const IN_PLACE: &str = ".must_alias_input";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeuronPacket {
    pub version: u32,
    /// `IsaLevel::arch_flag()`.
    pub target: String,
    pub cores: u32,
    pub tensors: Vec<PlacedTensor>,
    pub programs: Vec<Program>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacedTensor {
    pub name: String,
    #[serde(with = "dtype_name")]
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// The core whose HBM stack holds it.
    pub home: u32,
    pub kind: Kind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Raw bytes of this file in the packet directory.
    Weight { file: String },
    /// Caches of a program's slots, kept between runs and zero at load.
    State,
    /// Caches that start from this file.
    StateFrom { file: String },
    /// Copies of sequences, for [`Role::Save`] and [`Role::Load`]. What is there before the first save does
    /// not matter.
    Copies,
    /// Handed from one stage of a program to the next. No run reads what an earlier one left.
    Scratch,
    /// The same, written by several cores at once, each of them rows of its own. Which ones follows from the routing
    /// of the run, so that nothing here can check it.
    Shared,
    /// Each slot's next token id. The host writes it when a sequence starts; a decode run updates it.
    NextToken,
    /// Token ids a run sampled, one per row, for the host. From [`NAN_ID`] on: the row's values were NaN.
    Sampled,
    /// UINT32 `[rows]` of a prefill run, for the host: how often a row of each tile found no place on one of
    /// its experts. Such a tile is wrong, and only it. A tile that has a run of the packet's widest prefill to
    /// itself always finds room, and if that one is [`Program::never_drops`], so does every tile in it.
    Dropped,
    /// Written by the host before a run, from the position and the slot of each of its rows, so the
    /// runtime needs no rope, mask or cache address rule.
    ByPosition(Table),
    /// INT32 `[rows, block]` of a prefill run, written by the host: the tokens of its tiles, zero where a
    /// tile has none.
    Tokens,
    /// FP32 `[partitions, rows, group]` of a prefill run, written by the host: `seen` at `[_, i, j]` if tile
    /// `j` of tile `i`'s group holds an earlier block of its prompt, else `hidden`. Without `group` all
    /// tiles are one.
    TilePairs {
        seen: f32,
        hidden: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group: Option<u32>,
    },
    /// FP32 `[rows, 4]` of a decode or a prefill run, written by the host: 1 / temperature (0: the most likely
    /// token), a uniform draw in [0, 1), top_p, and top_k. The program keeps at most `top_k` ids of a
    /// row, or all it holds when the row asks for more than that and for no top_p.
    Draw { top_k: u32 },
}

/// A row at `position` takes entry `position / every` of `file`, cut into `parts`. The last entry is for
/// position [`Program::last`]: a decode's row there, at the context, runs for no sequence, writes nothing
/// and changes no other row's result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    pub file: String,
    pub every: u32,
    /// Bytes of an entry.
    pub entry: u64,
    #[serde(default, skip_serializing_if = "At::is_first")]
    pub at: At,
    pub parts: Vec<Part>,
}

/// Which position of a tile picks its entry. The other rows have one position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum At {
    #[default]
    First,
    /// The last one with a token.
    Last,
}

impl At {
    fn is_first(&self) -> bool {
        *self == At::First
    }
}

/// What a tile of a prefill run holds of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TileState {
    /// Not in use: the run writes nothing for it.
    Unused,
    /// A whole block, and the prompt goes on.
    Full,
    /// A whole block that ends the prompt.
    FullEnd,
    /// Part of a block. It ends the prompt.
    Open,
}

impl TileState {
    pub const COUNT: u32 = 4;
}

/// Where a row of a run, or a tile of a prefill run, works: its positions in `slot` are
/// `first..=last`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub slot: u32,
    pub first: u32,
    pub last: u32,
    pub state: TileState,
}

impl Place {
    /// A row of any program but a prefill.
    pub fn row(slot: u32, position: u32) -> Self {
        Place {
            slot,
            first: position,
            last: position,
            state: TileState::Unused,
        }
    }
}

/// `pieces` of `bytes` each, copied for every row in `first_row..first_row + rows` of the run. All
/// offsets and steps are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub bytes: u64,
    pub pieces: u64,
    /// In the entry: the first piece of slot 0, between pieces, and between slots.
    pub from: u64,
    pub from_step: u64,
    pub from_slot: u64,
    /// And between the [`TileState`]s of a prefill's tile.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub from_state: u64,
    /// In the tensor: the first piece of the first row, between pieces, and between rows.
    pub to: u64,
    pub to_step: u64,
    pub to_row: u64,
    pub first_row: u32,
    pub rows: u32,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Kind {
    pub fn file(&self) -> Option<&str> {
        match self {
            Kind::Weight { file } | Kind::StateFrom { file } => Some(file),
            Kind::ByPosition(table) => Some(&table.file),
            Kind::State
            | Kind::Copies
            | Kind::Scratch
            | Kind::Shared
            | Kind::NextToken
            | Kind::Sampled
            | Kind::Dropped
            | Kind::Tokens
            | Kind::Draw { .. }
            | Kind::TilePairs { .. } => None,
        }
    }

    /// Holds sequences between runs.
    pub fn is_state(&self) -> bool {
        matches!(self, Kind::State | Kind::StateFrom { .. })
    }

    /// Each run has its own content, which the host writes before it or reads after it.
    pub fn is_per_run(&self) -> bool {
        self.is_host_written() || matches!(self, Kind::Sampled | Kind::Dropped)
    }

    pub fn is_host_written(&self) -> bool {
        matches!(
            self,
            Kind::ByPosition(_) | Kind::Tokens | Kind::TilePairs { .. } | Kind::Draw { .. }
        )
    }
}

/// A program works on caches of [`Program::slots`] sequences. All but `Decode` and `Prefill` run for one
/// sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Decode,
    /// Takes [`Program::rows`] tiles of `block` positions, each a block of some prompt. A run has a
    /// prompt's tiles in order, and after it the prompt's whole blocks are in their read-only form. The
    /// last stage samples for the tiles that end a prompt; a run without one may leave it out.
    Prefill {
        block: u32,
    },
    /// Rewrites a full KV block into its read-only form: after the decode of the last position of a
    /// `block`, before the slot's next run. Running it again on an untouched block changes nothing.
    Seal {
        block: u32,
    },
    /// Forgets a slot's positions from the run's position on, a multiple of `block`: 0 is a new
    /// sequence. Runs before the prefill that continues there.
    Truncate {
        block: u32,
    },
    /// Copies the whole blocks of a run's slot to one of `entries` places beside the caches. The run's
    /// position is the number of the place.
    Save {
        entries: u32,
    },
    /// And back. A prefill goes on behind the last of those blocks.
    Load {
        entries: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub role: Role,
    /// Sequences a run steps. If its caches hold no more, row `i` is slot `i`; else each row works for
    /// whatever slot the host gives it.
    pub rows: u32,
    /// Sequences its caches hold. Programs with equal `slots` share them.
    pub slots: u32,
    /// Positions its caches hold per slot.
    pub context: u32,
    /// Only of a decode: its result may be wrong.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<Limit>,
    /// Only of a prefill: whatever its tiles are, no row of them is [`Kind::Dropped`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub never_drops: bool,
    /// Run in order.
    pub stages: Vec<Stage>,
}

/// After its ids, `Sampled` of such a program holds one more value: what the run needed. Above `most` the
/// ids, and the cache rows the run wrote, are wrong. Running program `exact` at the same positions, from
/// the same input ids, puts both right.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limit {
    pub most: u32,
    /// Index in [`NeuronPacket::programs`] of a decode of as many rows on the same caches, without a
    /// limit. It is no rung of its own.
    pub exact: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// Executable in the packet directory. Every core loads the same one.
    pub neff: String,
    /// Only of a prefill: faster executables with the same bindings, ascending by reach.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub short: Vec<Short>,
    /// The cores exchange data and must all launch it.
    pub collective: bool,
    /// Bindings of each core, by core number.
    pub cores: Vec<Vec<Binding>>,
}

impl Stage {
    /// Every executable it may launch, the one that is always right first.
    pub fn neffs(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.neff.as_str()).chain(self.short.iter().map(|s| s.neff.as_str()))
    }
}

/// An executable that reads only the first `reach` positions of the caches: right for a run whose tiles
/// all end there or before.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Short {
    pub reach: u32,
    pub neff: String,
}

impl Program {
    /// The last position a row of it can have.
    pub fn last(&self) -> u32 {
        match self.role {
            Role::Save { entries } | Role::Load { entries } => entries.saturating_sub(1),
            _ => self.context,
        }
    }

    fn bindings(&self) -> impl Iterator<Item = &Binding> {
        self.stages.iter().flat_map(|s| s.cores.iter().flatten())
    }

    /// The tensors of a kind it binds, each once.
    pub fn uses(&self, tensors: &[PlacedTensor], kind: impl Fn(&Kind) -> bool) -> BTreeSet<u32> {
        let of_kind = |t: &u32| tensors.get(*t as usize).is_some_and(|t| kind(&t.kind));
        self.bindings().map(|b| b.tensor).filter(of_kind).collect()
    }
}

/// `bytes` of `tensor` from `offset`, bound to the executable's tensor `arg`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub arg: String,
    pub io: Io,
    pub tensor: u32,
    pub offset: u64,
    pub bytes: u64,
}

impl PlacedTensor {
    pub fn bytes(&self) -> Option<u64> {
        let size = crate::tile_program::bytes_of(self.dtype);
        self.shape.iter().try_fold(size, |n, d| n.checked_mul(*d))
    }
}

/// Runs of a program the device may hold at once. Host reads and writes are not ordered with queued runs, so
/// each has its own copy of the tensors the host touches every run.
pub const IN_FLIGHT: usize = 2;

impl Role {
    /// Copies of its per-run tensors. Every slot can need a seal in one step; a decode has one run per step in
    /// flight, and so has a prefill.
    pub fn copies(self, slots: u32) -> usize {
        match self {
            Role::Decode | Role::Prefill { .. } => IN_FLIGHT,
            _ => IN_FLIGHT.max(slots as usize),
        }
    }

    /// Its runs return a token per row.
    pub fn samples(self) -> bool {
        matches!(self, Role::Decode | Role::Prefill { .. })
    }
}

impl NeuronPacket {
    /// Every executable it may launch.
    pub fn neffs(&self) -> BTreeSet<&str> {
        let stages = self.programs.iter().flat_map(|p| &p.stages);
        stages.flat_map(Stage::neffs).collect()
    }

    /// The `top_k` of [`Kind::Draw`], if the packet can do more than pick the most likely token.
    pub fn draws(&self) -> Option<u32> {
        self.tensors.iter().find_map(|t| match t.kind {
            Kind::Draw { top_k } => Some(top_k),
            _ => None,
        })
    }

    /// Everything the runtime relies on: placement fits and is addressable, every binding is inside its
    /// tensor, and an in-place tensor is bound to the same bytes on both sides (libnrt does not check).
    pub fn check(&self, isa: &NeuronIsa) -> Result<(), String> {
        if self.version != VERSION {
            return Err(format!("neuron packet version {}", self.version));
        }
        let map = isa
            .hbm
            .ok_or_else(|| format!("no HBM map for {}", self.target))?;
        let mut names = HashSet::new();
        let mut stacks = BTreeMap::<u32, u64>::new();
        let mut copies = vec![1; self.tensors.len()];
        for p in &self.programs {
            for t in p.uses(&self.tensors, Kind::is_per_run) {
                copies[t as usize] = p.role.copies(p.slots) as u64;
            }
        }
        for (t, copies) in self.tensors.iter().zip(copies) {
            if !names.insert(t.name.as_str()) {
                return Err(format!("two tensors named {}", t.name));
            }
            if t.home >= self.cores {
                return Err(format!("{}: no core {}", t.name, t.home));
            }
            let bytes = t.bytes().filter(|b| *b > 0);
            let bytes = bytes.ok_or_else(|| format!("{}: shape {:?}", t.name, t.shape))?;
            if t.kind.file().is_some_and(|f| !plain_name(f)) {
                return Err(format!("{}: its file is not in the packet", t.name));
            }
            let used = stacks.entry(t.home / map.cores_per_stack).or_default();
            *used = used.saturating_add(bytes.saturating_mul(copies));
        }
        if let Some((stack, used)) = stacks.iter().find(|(_, b)| **b > map.stack_usable.0) {
            return Err(format!("HBM stack {stack} would hold {used} bytes"));
        }
        let mut roles = HashSet::new();
        let mut caches = BTreeMap::new();
        let mut per_run = HashSet::new();
        let mut blocks = BTreeMap::new();
        for p in &self.programs {
            let name = || format!("{:?} of {} rows, {} slots", p.role, p.rows, p.slots);
            self.check_program(p, &map)
                .map_err(|e| format!("{}: {e}", name()))?;
            if let Some(limit) = p.limit {
                let same = |e: &&Program| {
                    e.role == Role::Decode
                        && e.limit.is_none()
                        && (e.rows, e.slots, e.context) == (p.rows, p.slots, p.context)
                };
                let exact = self.programs.get(limit.exact as usize).filter(same);
                if p.role != Role::Decode || exact.is_none() {
                    return Err(format!("{}: no decode can stand in for it", name()));
                }
            }
            if p.never_drops && !matches!(p.role, Role::Prefill { .. }) {
                return Err(format!("{}: only a prefill can drop rows", name()));
            }
            if let Role::Prefill { block } = p.role {
                if *blocks.entry(p.slots).or_insert(block) != block {
                    return Err(format!("{}: another prefill takes other blocks", name()));
                }
            }
            if !roles.insert((p.role, p.rows, p.slots, p.limit.is_some())) {
                return Err(format!("{}: twice", name()));
            }
            if !p
                .uses(&self.tensors, Kind::is_per_run)
                .into_iter()
                .all(|t| per_run.insert(t))
            {
                return Err(format!("{}: shares a host tensor", name()));
            }
            if p.role.samples() {
                let top_k = self.draws();
                let same = |k: &Kind| matches!(k, Kind::Draw { top_k: k } if Some(*k) == top_k);
                if top_k.is_some() && p.uses(&self.tensors, same).is_empty() {
                    return Err(format!("{}: does not sample like the others", name()));
                }
                let kept = |k: &Kind| k.is_state() || matches!(k, Kind::NextToken);
                let held = (p.context, p.uses(&self.tensors, kept));
                if caches.entry(p.slots).or_insert_with(|| held.clone()) != &held {
                    return Err(format!("{}: caches differ from another rung's", name()));
                }
            }
        }
        for p in self.programs.iter().filter(|p| !p.role.samples()) {
            let keeps = p.uses(&self.tensors, Kind::is_state);
            let known = caches.get(&p.slots);
            if known.is_none_or(|(context, held)| *context != p.context || !keeps.is_subset(held)) {
                let (role, slots) = (p.role, p.slots);
                return Err(format!(
                    "{role:?} of {slots} slots: keeps caches that no decode has"
                ));
            }
        }
        Ok(())
    }

    fn check_program(&self, p: &Program, map: &HbmMap) -> Result<(), String> {
        let block = match p.role {
            Role::Decode => 1,
            Role::Prefill { block } | Role::Seal { block } | Role::Truncate { block } => block,
            Role::Save { entries } | Role::Load { entries } => entries.min(1),
        };
        let rows = match p.role {
            Role::Decode => p.slots,
            Role::Prefill { .. } => u32::MAX,
            _ => 1,
        };
        if p.rows == 0
            || p.rows > rows
            || block == 0
            || p.context == 0
            || !p.context.is_multiple_of(block)
        {
            return Err(format!("does not fit a context of {}", p.context));
        }
        for s in &p.stages {
            if s.cores.len() != self.cores as usize {
                return Err(format!("{}: {} cores bound", s.neff, s.cores.len()));
            }
            if let Some(neff) = s.neffs().find(|n| !plain_name(n)) {
                return Err(format!("{neff}: not in the packet"));
            }
            let reaches = || s.short.iter().map(|s| s.reach);
            let fits = |r: u32| r > 0 && r < p.context && r.is_multiple_of(block);
            let ordered = reaches().zip(reaches().skip(1)).all(|(a, b)| a < b);
            let prefill = matches!(p.role, Role::Prefill { .. });
            if !s.short.is_empty() && !(prefill && ordered && reaches().all(fits)) {
                return Err(format!("{}: its short forms cannot be chosen", s.neff));
            }
            for (core, bindings) in (0..).zip(&s.cores) {
                self.check_bindings(core, bindings, map)
                    .map_err(|e| format!("{} core {core}: {e}", s.neff))?;
            }
            // The cores of a stage run at once.
            let shared = |b: &Binding| {
                let t = self.tensors.get(b.tensor as usize);
                t.is_some_and(|t| t.kind == Kind::Shared)
            };
            let out = s.cores.iter().flatten();
            let out = out.filter(|b| b.io == Io::Out && !shared(b));
            let mut out: Vec<_> = out.map(|b| (b.tensor, b.offset, b.bytes)).collect();
            out.sort_unstable();
            if let Some(w) = out
                .windows(2)
                .find(|w| w[0].0 == w[1].0 && w[0].1 + w[0].2 > w[1].1)
            {
                let name = &self.tensors[w[0].0 as usize].name;
                return Err(format!(
                    "{}: two writes to the same bytes of {name}",
                    s.neff
                ));
            }
        }
        for core in 0..self.cores as usize {
            self.check_host_io(p, core)
                .map_err(|e| format!("core {core}: {e}"))?;
        }
        Ok(())
    }

    fn check_bindings(&self, core: u32, bindings: &[Binding], map: &HbmMap) -> Result<(), String> {
        let mut args = HashSet::new();
        for b in bindings {
            if !args.insert((b.arg.as_str(), b.io == Io::In)) {
                return Err(format!("{} is bound twice", b.arg));
            }
            let t = self.tensor(b)?;
            let end = b.offset.checked_add(b.bytes);
            if b.bytes == 0 || end.is_none_or(|end| t.bytes().is_none_or(|n| end > n)) {
                return Err(format!("{} is outside {}", b.arg, t.name));
            }
            if map.bandwidth(core, t.home).is_none() {
                return Err(format!(
                    "{} is on core {}'s HBM stack, which this core cannot address",
                    t.name, t.home
                ));
            }
            let read_only = t.kind.is_host_written() || matches!(t.kind, Kind::Weight { .. });
            if b.io == Io::Out && read_only {
                return Err(format!("{} would overwrite {}", b.arg, t.name));
            }
            let Some(name) = b.arg.strip_suffix(IN_PLACE) else {
                continue;
            };
            let same = |o: &&Binding| {
                o.io == Io::Out
                    && o.arg == name
                    && (o.tensor, o.offset, o.bytes) == (b.tensor, b.offset, b.bytes)
            };
            if b.io != Io::In || !bindings.iter().any(|o| same(&o)) {
                return Err(format!("{name} is not updated in place"));
            }
        }
        Ok(())
    }

    /// What the host writes before the run and reads after it.
    fn check_host_io(&self, p: &Program, core: usize) -> Result<(), String> {
        let (mut sampled, rows) = (0, u64::from(p.rows));
        let last = p.stages.len().saturating_sub(1);
        let stages = p.stages.iter().enumerate();
        for (stage, b) in stages.flat_map(|(i, s)| s.cores[core].iter().map(move |b| (i, b))) {
            let t = self.tensor(b)?;
            let values = match (&t.kind, p.role) {
                (Kind::ByPosition(table), _) => {
                    table
                        .check(p, t.bytes().unwrap_or(0))
                        .map_err(|e| format!("{}: {e}", t.name))?;
                    continue;
                }
                (Kind::Tokens, Role::Prefill { block }) => rows * u64::from(block),
                (Kind::TilePairs { group, .. }, Role::Prefill { .. }) => {
                    let group = group.unwrap_or(p.rows);
                    if group == 0 || !p.rows.is_multiple_of(group) {
                        return Err(format!("{}: {rows} tiles in groups of {group}", t.name));
                    }
                    u64::from(PARTITIONS) * rows.saturating_mul(group.into())
                }
                (Kind::Tokens | Kind::TilePairs { .. }, role) => {
                    return Err(format!("{}: {role:?} has no tiles", t.name));
                }
                (Kind::Draw { .. }, role) if role.samples() => rows * 4,
                (Kind::Draw { .. }, role) => return Err(format!("{role:?} takes draws")),
                (Kind::Sampled, _) => {
                    sampled += u32::from(b.io == Io::Out);
                    rows + u64::from(p.limit.is_some())
                }
                (Kind::Dropped, Role::Prefill { .. }) if stage < last => rows,
                (Kind::Dropped, _) => return Err(format!("{} {ALWAYS}", t.name)),
                (Kind::NextToken, _) => u64::from(p.slots),
                (Kind::Copies, Role::Save { .. } | Role::Load { .. }) => continue,
                (Kind::Copies, role) => {
                    return Err(format!("{}: {role:?} uses the copies", t.name))
                }
                (kind, Role::Prefill { .. })
                    if stage == last && b.io == Io::Out && kind.is_state() =>
                {
                    return Err(format!("{} {ALWAYS}", t.name));
                }
                _ => continue,
            };
            if t.bytes() != values.checked_mul(4) {
                return Err(format!("{} does not hold {values} values", t.name));
            }
        }
        let expect = u32::from(p.role.samples());
        if sampled != expect {
            return Err(format!("returns tokens in {sampled} tensors, not {expect}"));
        }
        Ok(())
    }

    fn tensor(&self, b: &Binding) -> Result<&PlacedTensor, String> {
        self.tensors
            .get(b.tensor as usize)
            .ok_or_else(|| format!("{}: no tensor {}", b.arg, b.tensor))
    }

    /// Bytes `core` binds in `stage` outside its own stack, where it reads at `HbmMap::near`.
    pub fn near_bytes(&self, isa: &NeuronIsa, stage: &Stage, core: u32) -> Option<u64> {
        let map = isa.hbm?;
        let bindings = stage.cores.get(core as usize)?;
        let near = bindings.iter().filter(|b| {
            self.tensor(b)
                .is_ok_and(|t| map.bandwidth(core, t.home) == Some(map.near))
        });
        Some(near.map(|b| b.bytes).sum())
    }
}

impl Table {
    /// Each entry is a whole tensor of `bytes`, for a program that runs one row.
    pub fn whole(file: String, every: u32, bytes: u64) -> Self {
        let part = Part {
            bytes,
            pieces: 1,
            from: 0,
            from_step: 0,
            from_slot: 0,
            from_state: 0,
            to: 0,
            to_step: 0,
            to_row: 0,
            first_row: 0,
            rows: 1,
        };
        Table {
            file,
            every,
            entry: bytes,
            at: At::First,
            parts: vec![part],
        }
    }

    /// Every read is inside an entry, and the rows of a run write each byte of the tensor once.
    fn check(&self, p: &Program, bytes: u64) -> Result<(), String> {
        if self.every == 0 || !p.last().is_multiple_of(self.every) {
            return Err(format!("every {} positions of {}", self.every, p.last()));
        }
        // The end of the last of `bytes`-sized ranges that `(step, count)` loops lay out from `at`.
        let end = |at: u64, loops: [(u64, u64); 3], bytes: u64| {
            loops
                .iter()
                .try_fold(at.checked_add(bytes)?, |end, (step, count)| {
                    end.checked_add(step.checked_mul(count.checked_sub(1)?)?)
                })
        };
        let states = match p.role {
            Role::Prefill { .. } => u64::from(TileState::COUNT),
            _ => 1,
        };
        let mut written = vec![false; bytes as usize];
        for part in &self.parts {
            let (rows, slots) = (u64::from(part.rows), u64::from(p.slots));
            let pieces = (part.from_step, part.pieces);
            let states = (part.from_state, states);
            let from = [pieces, (part.from_slot, slots), states];
            let from = end(part.from, from, part.bytes);
            let pieces = (part.to_step, part.pieces);
            let to = end(part.to, [pieces, (part.to_row, rows), (0, 1)], part.bytes);
            let fits = part.bytes > 0
                && from.is_some_and(|end| end <= self.entry)
                && to.is_some_and(|end| end <= bytes)
                && u64::from(part.first_row) + rows <= u64::from(p.rows);
            if !fits {
                return Err(format!("{part:?} is outside its entry, tensor or rows"));
            }
            for at in (0..rows).flat_map(|row| {
                (0..part.pieces).map(move |i| part.to + row * part.to_row + i * part.to_step)
            }) {
                let piece = &mut written[at as usize..][..part.bytes as usize];
                if piece.iter_mut().any(|b| std::mem::replace(b, true)) {
                    return Err(format!("byte {at} is written twice"));
                }
            }
        }
        match written.iter().position(|b| !b) {
            Some(at) => Err(format!("byte {at} is not written")),
            None => Ok(()),
        }
    }

    /// Bytes of its file, for a program whose rows have positions up to `last`.
    pub fn file_bytes(&self, last: u32) -> u64 {
        (u64::from(last / self.every) + 1) * self.entry
    }

    /// Write row `row` of a run, which works at `place`, into the tensor's bytes. `None` if the file
    /// does not reach the position.
    pub fn place(&self, file: &[u8], row: u32, place: &Place, tensor: &mut [u8]) -> Option<()> {
        let position = match self.at {
            At::First => place.first,
            At::Last => place.last,
        };
        let (slot, state) = (u64::from(place.slot), u64::from(place.state as u32));
        let at = u64::from(position / self.every) * self.entry;
        let entry = file.get(at as usize..(at + self.entry) as usize)?;
        for p in &self.parts {
            let Some(i) = row.checked_sub(p.first_row).filter(|i| *i < p.rows) else {
                continue;
            };
            let from = (p.from + slot * p.from_slot + state * p.from_state) as usize;
            let to = (p.to + u64::from(i) * p.to_row) as usize;
            match p.bytes {
                // Most pieces are one float: a copy of unknown length costs ten times as much.
                4 => p.copy(&entry[from..], &mut tensor[to..], |to, from| {
                    to[..4].copy_from_slice(&from[..4])
                }),
                n => p.copy(&entry[from..], &mut tensor[to..], |to, from| {
                    to[..n as usize].copy_from_slice(&from[..n as usize])
                }),
            }
        }
        Some(())
    }
}

impl Part {
    fn copy(&self, from: &[u8], to: &mut [u8], piece: impl Fn(&mut [u8], &[u8])) {
        for i in 0..self.pieces as usize {
            let (at, source) = (i * self.to_step as usize, i * self.from_step as usize);
            piece(&mut to[at..], &from[source..]);
        }
    }
}

/// A file of the packet's own directory.
pub(crate) fn plain_name(file: &str) -> bool {
    !file.is_empty() && !file.starts_with('.') && !file.contains(['/', '\\'])
}

#[cfg(test)]
mod tests {
    use super::*;
    use hwspec::aws::isa::NEURONCORE_V3;

    fn tensor(name: &str, home: u32, kind: Kind) -> PlacedTensor {
        PlacedTensor {
            name: name.into(),
            dtype: Dtype::Bf16,
            shape: vec![128, 64],
            home,
            kind,
        }
    }

    fn bind(arg: &str, io: Io, tensor: u32, offset: u64, bytes: u64) -> Binding {
        Binding {
            arg: arg.into(),
            io,
            tensor,
            offset,
            bytes,
        }
    }

    /// One weight per stack, read in halves by its two cores, and a cache on each core.
    fn packet() -> NeuronPacket {
        let weight = |s: u32| {
            let file = format!("w{s}.bin");
            tensor(&format!("w{s}"), 2 * s, Kind::Weight { file })
        };
        let cache = |c: u32| tensor(&format!("kv{c}"), c, Kind::State);
        let ids = |c: u32| PlacedTensor {
            dtype: Dtype::Int32,
            shape: vec![1],
            ..tensor(&format!("ids{c}"), c, Kind::Sampled)
        };
        let cores = (0..8).map(|c| {
            vec![
                bind("w", Io::In, c / 2, u64::from(c % 2) * 8192, 8192),
                bind("kv.must_alias_input", Io::In, 4 + c, 0, 16384),
                bind("kv", Io::Out, 4 + c, 0, 16384),
                bind("output_0", Io::Out, 12 + c, 0, 4),
            ]
        });
        NeuronPacket {
            version: VERSION,
            target: "trn2".into(),
            cores: 8,
            tensors: (0..4)
                .map(weight)
                .chain((0..8).map(cache))
                .chain((0..8).map(ids))
                .collect(),
            programs: vec![Program {
                role: Role::Decode,
                rows: 1,
                slots: 1,
                context: 4096,
                limit: None,
                never_drops: false,
                stages: vec![Stage {
                    neff: "decode_r1.neff".into(),
                    short: Vec::new(),
                    collective: true,
                    cores: cores.collect(),
                }],
            }],
        }
    }

    /// One piece per row: the row's whole entry.
    fn rows_of(bytes: u64, rows: u32) -> Table {
        Table {
            file: "pos.bin".into(),
            every: 1,
            entry: bytes,
            at: At::First,
            parts: vec![Part {
                bytes,
                pieces: 1,
                from: 0,
                from_step: 0,
                from_slot: 0,
                from_state: 0,
                to: 0,
                to_step: 0,
                to_row: bytes,
                first_row: 0,
                rows,
            }],
        }
    }

    fn refused(edit: impl FnOnce(&mut NeuronPacket)) -> String {
        let mut p = packet();
        edit(&mut p);
        p.check(&NEURONCORE_V3).unwrap_err()
    }

    #[test]
    fn a_local_packet_passes_and_survives_its_json() {
        let p = packet();
        p.check(&NEURONCORE_V3).unwrap();
        for core in 0..8 {
            assert_eq!(
                p.near_bytes(&NEURONCORE_V3, &p.programs[0].stages[0], core),
                Some(0)
            );
        }
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<NeuronPacket>(&text).unwrap(), p);
    }

    #[test]
    fn a_limited_decode_names_one_that_is_always_right() {
        // The limited program first, with a count after its id; the exact one samples into tensors of its own.
        let limited = |p: &mut NeuronPacket| {
            let mut exact = p.programs[0].clone();
            for core in 0..8 {
                let ids = &p.tensors[12 + core];
                let own = PlacedTensor {
                    name: format!("exact{core}"),
                    ..ids.clone()
                };
                exact.stages[0].cores[core][3].tensor = p.tensors.len() as u32;
                p.tensors.push(own);
                p.tensors[12 + core].shape = vec![2];
                p.programs[0].stages[0].cores[core][3].bytes = 8;
            }
            p.programs[0].limit = Some(Limit { most: 56, exact: 1 });
            p.programs.push(exact);
        };
        let mut p = packet();
        limited(&mut p);
        p.check(&NEURONCORE_V3).unwrap();
        let broken = |edit: fn(&mut NeuronPacket)| {
            refused(|p| {
                limited(p);
                edit(p);
            })
        };
        let none = "no decode can stand in";
        assert!(broken(|p| p.programs[0].limit.as_mut().unwrap().exact = 0).contains(none));
        assert!(broken(|p| p.programs[0].limit.as_mut().unwrap().exact = 2).contains(none));
        assert!(broken(|p| p.programs[1].context = 2048).contains(none));
        assert!(broken(|p| p.programs[0].limit = None).contains("does not hold 1 values"));
    }

    /// A step may run again on another program, and the next may be on another rung: each has to find the
    /// tokens where the one before left them.
    #[test]
    fn rungs_hand_their_tokens_on_in_the_same_tensors() {
        let two = |own: bool| {
            let mut p = packet();
            let next = |name: &str| PlacedTensor {
                dtype: Dtype::Int32,
                shape: vec![2],
                ..tensor(name, 0, Kind::NextToken)
            };
            let at = p.tensors.len() as u32;
            p.tensors.extend([next("next"), next("own")]);
            for c in 4..12 {
                p.tensors[c].shape = vec![128, 64];
            }
            p.programs[0].slots = 2;
            let mut wide = p.programs[0].clone();
            wide.rows = 2;
            for (c, core) in wide.stages[0].cores.iter_mut().enumerate() {
                core[3].tensor = p.tensors.len() as u32;
                core[3].bytes = 8;
                p.tensors.push(PlacedTensor {
                    name: format!("wide{c}"),
                    shape: vec![2],
                    ..p.tensors[12 + c].clone()
                });
            }
            p.programs[0].stages[0].cores[0].push(bind("next", Io::Out, at, 0, 8));
            let to = at + u32::from(own);
            wide.stages[0].cores[0].push(bind("next", Io::Out, to, 0, 8));
            p.programs.push(wide);
            p.check(&NEURONCORE_V3)
        };
        two(false).unwrap();
        assert!(two(true).unwrap_err().contains("caches differ"));
    }

    #[test]
    fn near_memory_is_counted_and_the_far_half_is_refused() {
        let mut p = packet();
        p.tensors[0].home = 2;
        p.check(&NEURONCORE_V3).unwrap();
        let near = |core| p.near_bytes(&NEURONCORE_V3, &p.programs[0].stages[0], core);
        assert_eq!(
            (near(0), near(1), near(2)),
            (Some(8192), Some(8192), Some(0))
        );
        assert!(refused(|p| p.tensors[0].home = 4).contains("cannot address"));
    }

    #[test]
    fn a_stack_cannot_be_overfilled() {
        // 20 GB on each of stacks 0 and 1 fits; the same two on stack 0 do not.
        let big = |p: &mut NeuronPacket, home: u32| {
            p.tensors[4].shape = vec![10_000_000_000];
            p.tensors[6].shape = vec![10_000_000_000];
            p.tensors[6].home = home;
        };
        let mut p = packet();
        big(&mut p, 2);
        p.check(&NEURONCORE_V3).unwrap();
        assert!(refused(|p| big(p, 1)).contains("stack 0"));
        // What a run returns is there once per run in flight: 15 GB fit once, not twice.
        let ids = |p: &mut NeuronPacket, kind: Kind| {
            p.tensors.push(PlacedTensor {
                shape: vec![7_500_000_000],
                ..tensor("more", 2, kind)
            });
            let more = p.tensors.len() as u32 - 1;
            let bound = bind("more", Io::In, more, 0, 16);
            p.programs[0].stages[0].cores[2].push(bound);
        };
        let mut p = packet();
        ids(&mut p, Kind::State);
        p.check(&NEURONCORE_V3).unwrap();
        assert!(refused(|p| ids(p, Kind::Sampled)).contains("stack 1"));
    }

    #[test]
    fn the_cores_of_a_stage_write_apart() {
        // Both cores of a stack may write one tensor, each its own half.
        let halves = |p: &mut NeuronPacket, second: u64| {
            for (core, offset) in [(0, 0), (1, second)] {
                for b in &mut p.programs[0].stages[0].cores[core][1..3] {
                    (b.tensor, b.offset, b.bytes) = (4, offset, 8192);
                }
            }
        };
        let mut p = packet();
        halves(&mut p, 8192);
        p.check(&NEURONCORE_V3).unwrap();
        assert!(refused(|p| halves(p, 8188)).contains("two writes to the same bytes of kv0"));
    }

    #[test]
    fn a_seal_keeps_the_caches_of_a_decode() {
        let seal = |p: &mut NeuronPacket| {
            let mut seal = p.programs[0].clone();
            seal.role = Role::Seal { block: 128 };
            for core in &mut seal.stages[0].cores {
                core.truncate(3);
            }
            p.programs.push(seal);
        };
        let mut p = packet();
        seal(&mut p);
        p.check(&NEURONCORE_V3).unwrap();
        let broken = |edit: fn(&mut NeuronPacket)| {
            refused(|p| {
                seal(p);
                edit(p);
            })
        };
        let other = broken(|p| {
            p.tensors.push(tensor("other", 0, Kind::State));
            let other = p.tensors.len() as u32 - 1;
            for b in &mut p.programs[1].stages[0].cores[0][1..3] {
                b.tensor = other;
            }
        });
        assert!(other.contains("keeps caches that no decode has"));
        assert!(broken(|p| p.programs[1].context = 2048).contains("keeps caches"));
        assert!(broken(|p| p.programs[1].slots = 2).contains("keeps caches"));
    }

    #[test]
    fn bad_bindings_are_refused() {
        let core0 = |p: &mut NeuronPacket, i: usize, edit: fn(&mut Binding)| {
            edit(&mut p.programs[0].stages[0].cores[0][i]);
        };
        assert!(refused(|p| core0(p, 0, |b| b.offset = 8193)).contains("outside w0"));
        assert!(refused(|p| core0(p, 0, |b| b.offset = u64::MAX)).contains("outside w0"));
        assert!(refused(|p| core0(p, 0, |b| b.tensor = 99)).contains("no tensor 99"));
        assert!(refused(|p| core0(p, 2, |b| b.tensor = 5)).contains("not updated in place"));
        assert!(refused(|p| core0(p, 2, |b| b.arg = "w".into())).contains("not updated in place"));
        assert!(refused(|p| core0(p, 0, |b| b.io = Io::Out)).contains("overwrite w0"));
        assert!(refused(|p| p.programs[0].stages[0].cores.truncate(7)).contains("7 cores bound"));
    }

    #[test]
    fn files_stay_in_the_packet() {
        for file in ["../w.bin", "/w.bin", "a/w.bin", ""] {
            let edit =
                |p: &mut NeuronPacket| p.tensors[0].kind = Kind::Weight { file: file.into() };
            assert!(refused(edit).contains("not in the packet"));
        }
        assert!(refused(|p| p.programs[0].stages[0].neff = "../d".into()).contains("not in the"));
    }

    #[test]
    fn a_table_writes_every_byte_of_its_tensor_once() {
        let check = |rows, slots, table: Table| {
            let mut p = packet();
            p.programs[0].rows = rows;
            p.programs[0].slots = slots;
            table.check(&p.programs[0], 64)
        };
        let with = |table: Table, edit: fn(&mut Table)| {
            let mut t = table;
            edit(&mut t);
            t
        };
        check(1, 1, rows_of(64, 1)).unwrap();
        check(4, 4, rows_of(16, 4)).unwrap();
        for (rows, table, why) in [
            (4, rows_of(16, 3), "byte 48 is not written"),
            (4, rows_of(16, 5), "outside"),
            (2, rows_of(16, 4), "outside"),
            (4, with(rows_of(16, 4), |t| t.every = 3), "every 3"),
            (4, with(rows_of(16, 4), |t| t.entry = 15), "outside"),
            (
                4,
                with(rows_of(16, 4), |t| t.parts[0].from_slot = 1),
                "outside",
            ),
            (
                4,
                with(rows_of(16, 4), |t| t.parts[0].to_row = 8),
                "byte 8 is written twice",
            ),
            (
                4,
                with(rows_of(16, 4), |t| t.parts[0].to = u64::MAX),
                "outside",
            ),
            (
                4,
                with(rows_of(16, 4), |t| t.parts[0].pieces = 0),
                "outside",
            ),
        ] {
            let e = check(rows, rows, table).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    /// Two rows interleaved by column, as a kernel that keeps one row per column takes them, and a
    /// value that depends on the slot.
    #[test]
    fn rows_land_where_their_parts_say() {
        let columns = Part {
            bytes: 1,
            pieces: 2,
            from: 0,
            from_step: 1,
            from_slot: 0,
            from_state: 0,
            to: 0,
            to_step: 2,
            to_row: 1,
            first_row: 0,
            rows: 2,
        };
        let slots = Part {
            pieces: 1,
            from: 2,
            from_slot: 1,
            to: 4,
            ..columns
        };
        let table = Table {
            file: "pos.bin".into(),
            every: 128,
            entry: 4,
            at: At::First,
            parts: vec![columns, slots],
        };
        let mut p = packet();
        (p.programs[0].rows, p.programs[0].slots) = (2, 2);
        table.check(&p.programs[0], 6).unwrap();
        let file = [1, 2, 3, 4, 11, 12, 13, 14];
        let mut out = [0; 6];
        table
            .place(&file, 0, &Place::row(0, 127), &mut out)
            .unwrap();
        table
            .place(&file, 1, &Place::row(1, 128), &mut out)
            .unwrap();
        assert_eq!(out, [1, 11, 2, 12, 3, 14]);
        assert_eq!(table.place(&file, 0, &Place::row(0, 256), &mut out), None);
    }

    #[test]
    fn a_tile_picks_its_entry_by_state_and_by_either_end() {
        let by_state = |at, every| Table {
            at,
            every,
            entry: 8,
            parts: vec![Part {
                from_state: 2,
                ..rows_of(2, 2).parts[0]
            }],
            ..rows_of(2, 2)
        };
        let mut p = packet();
        p.programs[0].role = Role::Prefill { block: 128 };
        (p.programs[0].rows, p.programs[0].slots) = (2, 4);
        let table = by_state(At::First, 128);
        table.check(&p.programs[0], 4).unwrap();
        // All four states must be in the entry.
        let short = Table {
            entry: 7,
            ..table.clone()
        };
        assert!(short
            .check(&p.programs[0], 4)
            .unwrap_err()
            .contains("outside"));

        let file: Vec<u8> = (0..16).collect();
        let tile = |first, last, state| Place {
            slot: 3,
            first,
            last,
            state,
        };
        let mut out = [0; 4];
        let end = tile(128, 130, TileState::Open);
        table.place(&file, 1, &end, &mut out).unwrap();
        assert_eq!(out, [0, 0, 14, 15]);
        let whole = tile(0, 127, TileState::Full);
        table.place(&file, 0, &whole, &mut out).unwrap();
        assert_eq!(out, [2, 3, 14, 15]);
        by_state(At::Last, 127)
            .place(&file, 0, &whole, &mut out)
            .unwrap();
        assert_eq!(out, [10, 11, 14, 15]);
    }

    #[test]
    fn a_prefill_binds_the_decode_caches_and_its_tiles() {
        let prefill = |p: &mut NeuronPacket| {
            let mut tiles = p.programs[0].clone();
            (tiles.role, tiles.rows) = (Role::Prefill { block: 128 }, 2);
            for (c, core) in (0..).zip(&mut tiles.stages[0].cores) {
                core[3].tensor = p.tensors.len() as u32;
                core[3].bytes = 8;
                p.tensors.push(PlacedTensor {
                    name: format!("first{c}"),
                    shape: vec![2],
                    ..p.tensors[12 + c as usize].clone()
                });
            }
            let host = |name: &str, dtype, n, kind| PlacedTensor {
                dtype,
                shape: vec![n],
                ..tensor(name, 0, kind)
            };
            let pairs = Kind::TilePairs {
                seen: 0.0,
                hidden: -1e9,
                group: None,
            };
            let sample = tiles.stages[0].cores.iter_mut().map(|c| vec![c.remove(3)]);
            let last = Stage {
                cores: sample.collect(),
                ..tiles.stages[0].clone()
            };
            tiles.stages.push(last);
            let tokens = p.tensors.len() as u32;
            p.tensors
                .push(host("tokens", Dtype::Int32, 256, Kind::Tokens));
            p.tensors.push(host("pairs", Dtype::Fp32, 512, pairs));
            for (c, core) in tiles.stages[0].cores[..2].iter_mut().enumerate() {
                core.push(bind("tok", Io::In, tokens, c as u64 * 512, 512));
                core.push(bind("pair", Io::In, tokens + 1, 0, 2048));
            }
            p.programs.push(tiles);
        };
        let mut p = packet();
        prefill(&mut p);
        p.check(&NEURONCORE_V3).unwrap();
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<NeuronPacket>(&text).unwrap(), p);
        // A wider one beside it has tensors of its own for the host, and blocks of the same size.
        let beside = |block: u32| {
            let mut p = p.clone();
            let mut wide = p.programs[1].clone();
            (wide.role, wide.rows) = (Role::Prefill { block }, 4);
            let cores = wide.stages.iter_mut().flat_map(|s| &mut s.cores);
            for b in cores.flatten() {
                let t = p.tensors[b.tensor as usize].clone();
                let values = match t.kind {
                    Kind::Sampled => 4,
                    Kind::Tokens => 4 * u64::from(block),
                    Kind::TilePairs { .. } => 128 * 16,
                    _ => continue,
                };
                let name = format!("wide.{}", t.name);
                let known = p.tensors.iter().position(|t| t.name == name);
                b.tensor = known.unwrap_or(p.tensors.len()) as u32;
                if known.is_none() {
                    let shape = vec![values];
                    p.tensors.push(PlacedTensor { name, shape, ..t });
                }
            }
            p.programs.push(wide);
            p.check(&NEURONCORE_V3)
        };
        beside(128).unwrap();
        assert!(beside(256).unwrap_err().contains("takes other blocks"));
        let refused = |edit: fn(&mut NeuronPacket)| {
            let mut p = packet();
            prefill(&mut p);
            edit(&mut p);
            p.check(&NEURONCORE_V3).unwrap_err()
        };
        assert!(refused(|p| p.programs[1].rows = 1).contains("tokens does not hold 128 values"));
        // 128 x 2^13 x 2^13 pairs are 2^33.
        assert!(refused(|p| {
            p.programs[1].rows = 1 << 13;
            for core in &mut p.programs[1].stages[0].cores {
                core.retain(|b| b.arg == "pair" || b.arg.starts_with("kv"));
            }
        })
        .contains("does not hold 8589934592 values"));

        let grouped = |of: u32, values| {
            let mut p = p.clone();
            let pairs = p.tensors.last_mut().expect("the tiles' pairs");
            let Kind::TilePairs { group, .. } = &mut pairs.kind else {
                panic!("{}", pairs.name);
            };
            *group = Some(of);
            pairs.shape = vec![values];
            let cores = p.programs[1].stages[0].cores.iter_mut().flatten();
            let bound = cores.filter(|b| b.arg == "pair");
            bound.for_each(|b| b.bytes = 4 * values);
            p.check(&NEURONCORE_V3)
        };
        grouped(2, 128 * 4).unwrap();
        grouped(1, 128 * 2).unwrap();
        assert!(grouped(1, 128 * 4)
            .unwrap_err()
            .contains("does not hold 256 values"));
        for of in [0, 3, 4] {
            let why = grouped(of, 128 * 4).unwrap_err();
            assert!(why.contains("2 tiles in groups of"), "{why}");
        }
        let sure = |program: usize| {
            let mut p = p.clone();
            p.programs[program].never_drops = true;
            p.check(&NEURONCORE_V3)
        };
        sure(1).unwrap();
        assert!(sure(0).unwrap_err().contains("only a prefill"));

        let short = |reaches: &[u32]| {
            let form = |reach: &u32| Short {
                reach: *reach,
                neff: format!("reach{reach}.neff"),
            };
            reaches.iter().map(form).collect::<Vec<_>>()
        };
        p.programs[1].stages[0].short = short(&[1024, 2048]);
        p.check(&NEURONCORE_V3).unwrap();
        for (program, reaches) in [
            (0, &[1024][..]),
            (1, &[2048, 1024]),
            (1, &[1000]),
            (1, &[4096]),
            (1, &[0]),
        ] {
            let mut p = p.clone();
            p.programs[1].stages[0].short.clear();
            p.programs[program].stages[0].short = short(reaches);
            let why = p.check(&NEURONCORE_V3).unwrap_err();
            assert!(why.contains("cannot be chosen"), "{why}");
        }
        // Its first token would be the most likely one while the others are sampled.
        let only_decode = |p: &mut NeuronPacket| {
            p.programs[0].stages[0].cores[0].push(bind(
                "draw",
                Io::In,
                p.tensors.len() as u32,
                0,
                16,
            ));
            p.tensors.push(PlacedTensor {
                dtype: Dtype::Fp32,
                shape: vec![1, 4],
                ..tensor("draw", 0, Kind::Draw { top_k: 64 })
            });
        };
        assert!(refused(only_decode).contains("does not sample like the others"));
        // A stage that only counts, before the one that samples.
        let count = |p: &mut NeuronPacket, stage: usize| {
            let mut counts = p.programs[1].stages[0].clone();
            let dropped = bind("dropped", Io::Out, p.tensors.len() as u32, 0, 8);
            counts.cores.iter_mut().for_each(|c| c.truncate(1));
            p.programs[1].stages.insert(0, counts);
            p.programs[1].stages[stage].cores[0].push(dropped);
            p.tensors.push(PlacedTensor {
                dtype: Dtype::Uint32,
                shape: vec![2],
                ..tensor("dropped", 0, Kind::Dropped)
            });
        };
        let mut p = packet();
        prefill(&mut p);
        count(&mut p, 0);
        p.check(&NEURONCORE_V3).unwrap();
        let mut p = packet();
        prefill(&mut p);
        count(&mut p, 2);
        let e = p.check(&NEURONCORE_V3).unwrap_err();
        assert!(e.contains("every prefill run has"), "{e}");
        // A run that ends no prompt leaves the last stage out.
        let late = |p: &mut NeuronPacket| {
            let cache = p.programs[1].stages[0].cores[0][2].clone();
            p.programs[1].stages[1].cores[0].push(cache);
        };
        assert!(refused(late).contains("kv0 must come from a stage that every prefill run has"));
        assert!(refused(|p| p.programs[1].role = Role::Decode).contains("does not fit"));
        assert!(refused(|p| p.programs[1].stages[0].cores[2][2].io = Io::In).contains("in place"));
    }

    #[test]
    fn a_copy_of_a_slot_is_picked_by_position() {
        let store = |p: &mut NeuronPacket, entries| {
            let copies = PlacedTensor {
                shape: vec![3, 16384],
                ..tensor("copies", 0, Kind::Copies)
            };
            let row = Table {
                entry: 8,
                ..rows_of(8, 1)
            };
            let at = p.tensors.len() as u32;
            p.tensors.push(copies);
            p.tensors.push(PlacedTensor {
                shape: vec![4],
                ..tensor("store_row", 0, Kind::ByPosition(row))
            });
            let mut save = p.programs[0].clone();
            save.role = Role::Save { entries };
            save.stages[0].cores = vec![vec![]; 8];
            save.stages[0].cores[0] = vec![
                bind("from_kv", Io::In, 4, 0, 16384),
                bind("store_row", Io::In, at + 1, 0, 8),
                bind("kv.must_alias_input", Io::In, at, 0, 3 * 16384),
                bind("kv", Io::Out, at, 0, 3 * 16384),
            ];
            p.programs.push(save);
        };
        let mut p = packet();
        store(&mut p, 3);
        p.check(&NEURONCORE_V3).unwrap();
        assert_eq!((p.programs[0].last(), p.programs[1].last()), (4096, 2));
        let Kind::ByPosition(row) = &p.tensors.last().unwrap().kind else {
            unreachable!();
        };
        assert_eq!(row.file_bytes(p.programs[1].last()), 24);
        assert!(refused(|p| store(p, 0)).contains("does not fit"));
        let misused = refused(|p| {
            store(p, 3);
            p.programs[1].role = Role::Seal { block: 128 };
        });
        assert!(misused.contains("uses the copies"), "{misused}");
    }

    #[test]
    fn a_decode_returns_one_token_tensor_and_a_seal_returns_none() {
        assert!(refused(|p| {
            p.programs[0].stages[0].cores[3].pop();
        })
        .contains("core 3: returns tokens in 0"));
        assert!(
            refused(|p| (p.programs[0].rows, p.programs[0].slots) = (2, 2)).contains("2 values")
        );
        let draws = |p: &mut NeuronPacket, rows: u64| {
            p.tensors.push(PlacedTensor {
                dtype: Dtype::Fp32,
                shape: vec![rows, 4],
                ..tensor("draw", 0, Kind::Draw { top_k: 64 })
            });
            let draw = p.tensors.len() as u32 - 1;
            p.programs[0].stages[0].cores[0].push(bind("draw", Io::In, draw, 0, rows * 16));
        };
        assert!(refused(|p| draws(p, 2)).contains("4 values"));
        let mut p = packet();
        draws(&mut p, 1);
        p.check(&NEURONCORE_V3).unwrap();
        assert_eq!(p.draws(), Some(64));
        let mut other = packet().programs.remove(0);
        (other.slots, other.context) = (1, 4096);
        other.rows = 1;
        p.programs.push(other);
        assert!(p.check(&NEURONCORE_V3).is_err());
        assert!(refused(|p| p.programs[0].role = Role::Seal { block: 128 }).contains("not 0"));
        assert!(refused(|p| p.programs[0].role = Role::Seal { block: 100 }).contains("4096"));
        assert!(refused(|p| p.programs[0].rows = 2).contains("does not fit"));
    }

    #[test]
    fn rungs_on_the_same_slots_share_their_caches() {
        let mut p = packet();
        for t in &mut p.tensors[12..] {
            t.shape = vec![2];
        }
        (p.programs[0].rows, p.programs[0].slots) = (2, 2);
        let mut one = p.programs[0].clone();
        one.rows = 1;
        for (c, core) in (0..).zip(&mut one.stages[0].cores) {
            let ids = PlacedTensor {
                name: format!("one{c}"),
                shape: vec![1],
                ..p.tensors[12 + c as usize].clone()
            };
            core[3].tensor = p.tensors.len() as u32;
            p.tensors.push(ids);
        }
        p.programs.push(one);
        p.check(&NEURONCORE_V3).unwrap();

        p.tensors.push(tensor("other", 0, Kind::State));
        let other = p.tensors.len() as u32 - 1;
        for b in &mut p.programs[1].stages[0].cores[0][1..3] {
            b.tensor = other;
        }
        let e = p.check(&NEURONCORE_V3).unwrap_err();
        assert!(e.contains("caches differ"), "{e}");
    }

    #[test]
    fn programs_do_not_share_what_the_host_writes_for_a_run() {
        let e = refused(|p| {
            p.tensors
                .push(tensor("pos", 0, Kind::ByPosition(rows_of(16384, 1))));
            let pos = p.tensors.len() as u32 - 1;
            p.programs[0].stages[0].cores[0].push(bind("pos", Io::In, pos, 0, 16384));
            p.check(&NEURONCORE_V3).unwrap();
            let mut seal = p.programs[0].clone();
            seal.role = Role::Seal { block: 128 };
            for core in &mut seal.stages[0].cores {
                core.retain(|b| b.arg != "output_0");
            }
            p.programs.push(seal);
        });
        assert!(e.contains("shares a host tensor"), "{e}");
        assert!(refused(|p| p.programs.push(p.programs[0].clone())).contains("twice"));
    }
}
