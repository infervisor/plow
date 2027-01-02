//! Trainium engine: runs a [`NeuronPacket`] on one chip. The packet names every tensor, its home core,
//! the bytes each core binds and what the host writes before a run; nothing here knows the model.
//!
//! One thread queues every launch, core by core, and the cores run them in that order. Whatever a slot
//! needs before a run (a seal, a move between caches) goes into the same queues ahead of it, so
//! nothing waits for the host while steps are in flight.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hwspec::aws::isa::PARTITIONS;
use memmap2::Mmap;
use plow_asset::neuron_packet::{
    Binding, Kind, Limit, NeuronPacket, Place, PlacedTensor, Role, Table, TileState, NAN_ID,
};
use plow_asset::tile_program::Io;

use crate::device::neuron::{Bound, Nrt, Program, Queued, Tensor};
use crate::exec::cpu::engine::{Chunk, PackMember};
use crate::serve::cpu_serve::{First, SlotStep};
use crate::text::sample::{Draw, SamplingLimit};
use crate::{DeviceErrorInfo, Result, RuntimeError};

/// Decode steps the device may hold at once. Host reads and writes are not ordered with queued runs,
/// so each has its own copy of the tensors the host touches every run.
const IN_FLIGHT: usize = 2;

fn device<T>(what: impl Into<String>) -> Result<T> {
    Err(RuntimeError::Device(what.into()))
}

/// What `e` means to an engine whose queued runs build on each other.
fn fatal(e: &RuntimeError) -> DeviceErrorInfo {
    let info = e.device_fault().cloned();
    DeviceErrorInfo {
        fatal: true,
        ..info.unwrap_or_else(|| DeviceErrorInfo {
            operation: "neuron engine".into(),
            code: -1,
            name: e.to_string(),
            fatal: true,
        })
    }
}

fn rejected<T>(what: impl Into<String>) -> Result<T> {
    Err(RuntimeError::Rejected(what.into()))
}

fn no_prefill<T>() -> Result<T> {
    Err(RuntimeError::Unavailable(
        "the packet has no prefill program".into(),
    ))
}

fn map(path: PathBuf) -> Result<Mmap> {
    // SAFETY: packet files are not changed while the engine is loaded.
    std::fs::File::open(&path)
        .and_then(|f| unsafe { Mmap::map(&f) })
        .map_err(|source| RuntimeError::Io { path, source })
}

/// What the host writes before a run into `tensors`, which all take the same bytes.
struct HostInput {
    table: Table,
    file: Arc<Mmap>,
    tensors: Vec<usize>,
    bytes: Vec<u8>,
}

struct Loaded {
    role: Role,
    rows: u32,
    slots: u32,
    context: u32,
    limit: Option<Limit>,
    /// By stage, then core.
    stages: Vec<Vec<Arc<Program>>>,
    /// By copy of the host's tensors, then stage and core.
    bound: Vec<Vec<Vec<Arc<Bound>>>>,
    /// The launch that uses each copy, by number, until it was waited for.
    running: Vec<(u64, Vec<Queued>)>,
    /// The copy the next run takes.
    turn: usize,
    inputs: Vec<HostInput>,
    /// The tensors that take a prefill's tokens, and which of its tiles see each other.
    tokens: Vec<usize>,
    pairs: Vec<usize>,
    /// The tensors that take a run's draws.
    draws: Vec<usize>,
    /// The tensors the host reads after a run.
    sampled: Option<usize>,
    dropped: Option<usize>,
    /// The next-token tensors it updates.
    next_ids: Vec<usize>,
}

/// A queued run: its program and the copy of the host's tensors it uses.
#[derive(Clone, Copy)]
struct Launch {
    program: usize,
    copy: usize,
    number: u64,
}

/// A packet's tensors and programs on the device.
struct NeuronPrograms {
    tensors: Vec<PlacedTensor>,
    /// The most ids a row's draw may keep, if the decode programs sample.
    top_k: Option<u32>,
    /// Per packet tensor, one copy, or one per copy of its program's bindings.
    memory: Vec<Vec<Arc<Tensor>>>,
    initial: HashMap<usize, Mmap>,
    programs: Vec<Loaded>,
    launches: u64,
}

impl NeuronPrograms {
    fn load(nrt: &Arc<Nrt>, dir: &Path) -> Result<Self> {
        let path = dir.join("packet.json");
        let text = std::fs::read(&path).map_err(|source| RuntimeError::Io {
            path: path.clone(),
            source,
        })?;
        let packet: NeuronPacket =
            serde_json::from_slice(&text).map_err(|source| RuntimeError::Json {
                path: path.clone(),
                source,
            })?;
        let isa = hwspec::IsaLevel::from_arch_flag(&packet.target).and_then(|l| l.neuron());
        let Some(isa) = isa else {
            return device(format!("{}: not a NeuronCore", packet.target));
        };
        packet.check(isa).map_err(RuntimeError::Device)?;
        if nrt.cores() < packet.cores {
            return device(format!(
                "the packet runs on {} cores, {} are visible",
                packet.cores,
                nrt.cores()
            ));
        }

        let mut copies = vec![1; packet.tensors.len()];
        for p in &packet.programs {
            for t in p.uses(&packet.tensors, Kind::is_per_run) {
                copies[t as usize] = copies_of(p.role, p.slots);
            }
        }
        let mut memory = Vec::with_capacity(packet.tensors.len());
        for (t, copies) in packet.tensors.iter().zip(copies) {
            let copy = |_| nrt.alloc(t.home, &t.name, bytes(t)).map(Arc::new);
            memory.push((0..copies).map(copy).collect::<Result<Vec<_>>>()?);
        }
        let initial = upload(dir, &packet, &memory)?;
        let mut files = HashMap::new();
        let mut slices = HashMap::new();
        let mut programs = Vec::with_capacity(packet.programs.len());
        for p in &packet.programs {
            let mut stages = Vec::with_capacity(p.stages.len());
            for stage in &p.stages {
                let neff = map(dir.join(&stage.neff))?;
                stages.push(on_every_core(packet.cores, |core| {
                    let program = match stage.collective {
                        true => nrt.load_ranked(core, core, packet.cores, &neff),
                        false => nrt.load(core, &neff),
                    };
                    program.map(Arc::new)
                })?);
            }
            let mut bind = |copy: usize, bindings: &[Binding]| -> Result<Arc<Bound>> {
                let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
                for b in bindings {
                    let copies = &memory[b.tensor as usize];
                    let copy = copy % copies.len();
                    let whole = &copies[copy];
                    let (offset, len) = (b.offset as usize, b.bytes as usize);
                    let tensor = if len == whole.bytes() {
                        whole.clone()
                    } else {
                        let key = (b.tensor, copy, offset, len);
                        match slices.get(&key) {
                            Some(slice) => Arc::clone(slice),
                            None => {
                                let slice = Arc::new(nrt.slice(whole, offset, len)?);
                                slices.insert(key, slice.clone());
                                slice
                            }
                        }
                    };
                    match b.io {
                        Io::In => inputs.push((b.arg.clone(), tensor)),
                        Io::Out => outputs.push((b.arg.clone(), tensor)),
                    }
                }
                nrt.bind_io(inputs, outputs).map(Arc::new)
            };
            let copies = copies_of(p.role, p.slots);
            let mut bound = Vec::with_capacity(copies);
            for copy in 0..copies {
                let cores = |s: &plow_asset::neuron_packet::Stage| {
                    s.cores.iter().map(|b| bind(copy, b)).collect()
                };
                bound.push(p.stages.iter().map(cores).collect::<Result<Vec<_>>>()?);
            }
            let uses = |kind: fn(&Kind) -> bool| {
                let all = p.uses(&packet.tensors, kind).into_iter();
                all.map(|t| t as usize).collect::<Vec<_>>()
            };
            let mut inputs = Vec::<HostInput>::new();
            for t in uses(|k| matches!(k, Kind::ByPosition(_))) {
                let Kind::ByPosition(table) = &packet.tensors[t].kind else {
                    unreachable!("just filtered");
                };
                if let Some(input) = inputs.iter_mut().find(|i| i.table == *table) {
                    input.tensors.push(t);
                    continue;
                }
                let file = match files.get(&table.file) {
                    Some(file) => Arc::clone(file),
                    None => {
                        let file = Arc::new(map(dir.join(&table.file))?);
                        files.insert(table.file.clone(), file.clone());
                        file
                    }
                };
                let expect = table.file_bytes(p.context);
                if file.len() as u64 != expect {
                    let len = file.len();
                    return device(format!("{}: {len} bytes, not {expect}", table.file));
                }
                inputs.push(HostInput {
                    table: table.clone(),
                    file,
                    tensors: vec![t],
                    bytes: vec![0; bytes(&packet.tensors[t])],
                });
            }
            programs.push(Loaded {
                role: p.role,
                rows: p.rows,
                slots: p.slots,
                context: p.context,
                limit: p.limit,
                stages,
                running: bound.iter().map(|_| (0, Vec::new())).collect(),
                bound,
                turn: 0,
                inputs,
                tokens: uses(|k| matches!(k, Kind::Tokens)),
                pairs: uses(|k| matches!(k, Kind::TilePairs { .. })),
                draws: uses(|k| matches!(k, Kind::Draw { .. })),
                // Every core samples the same ids.
                sampled: uses(|k| matches!(k, Kind::Sampled)).first().copied(),
                dropped: uses(|k| matches!(k, Kind::Dropped)).first().copied(),
                next_ids: uses(|k| matches!(k, Kind::NextToken)),
            });
        }
        let mut set = NeuronPrograms {
            top_k: packet.draws(),
            tensors: packet.tensors,
            memory,
            initial,
            programs,
            launches: 0,
        };
        set.warm_up()?;
        Ok(set)
    }

    /// Run everything once: the first launch sets up the program on the device and, if it runs across
    /// cores, waits for its peers, so each core needs its own thread. Then clear what the runs wrote.
    fn warm_up(&mut self) -> Result<()> {
        self.clear_state()?;
        for p in &mut self.programs {
            let rows: Vec<_> = (0..p.rows).map(|slot| Place::row(slot, 0)).collect();
            p.write_inputs(&self.memory, 0, &rows)?;
            p.write_tiles(&self.tensors, &self.memory, 0, &rows, &[])?;
            p.write_draws(&self.memory, 0, &vec![Draw::GREEDY; rows.len()])?;
            for (cores, bound) in p.stages.iter().zip(&p.bound[0]) {
                std::thread::scope(|s| {
                    let cores = cores.iter().zip(bound);
                    let threads: Vec<_> = cores
                        .map(|(program, io)| s.spawn(move || program.execute(io)))
                        .collect();
                    threads.into_iter().try_for_each(join)
                })?;
            }
            if let Some(t) = p.sampled {
                ids_of(&self.memory[t][0].read_queued()?.wait()?, p.limit)?;
            }
        }
        self.clear_state()
    }

    fn clear_state(&self) -> Result<()> {
        for (i, t) in self.tensors.iter().enumerate() {
            match t.kind {
                Kind::State | Kind::Scratch | Kind::NextToken => self.memory[i][0].zero()?,
                Kind::StateFrom { .. } => self.memory[i][0].write(0, &self.initial[&i])?,
                Kind::Weight { .. } | Kind::Sampled | Kind::Dropped => {}
                Kind::ByPosition(_) | Kind::Tokens | Kind::TilePairs { .. } | Kind::Draw { .. } => {
                }
            }
        }
        Ok(())
    }

    /// Queue `program` for one row.
    fn launch_row(&mut self, program: usize, slot: u32, position: u32) -> Result<Launch> {
        self.launch(program, &[Place::row(slot, position)], &[], &[])
    }

    /// Queue `program` for `rows`, which for a prefill are tiles with their `tokens`. `draws`: one per
    /// row, if the program samples.
    fn launch(
        &mut self,
        program: usize,
        rows: &[Place],
        tokens: &[(usize, &[u32])],
        draws: &[Draw],
    ) -> Result<Launch> {
        let p = &mut self.programs[program];
        if let Some(row) = misplaced(rows, p.slots, p.context) {
            let (slots, context) = (p.slots, p.context);
            return device(format!("{row:?} on {slots} slots of {context}"));
        }
        let copy = p.turn;
        p.turn = (copy + 1) % p.bound.len();
        wait(&mut p.running[copy].1)?;
        p.write_inputs(&self.memory, copy, rows)?;
        p.write_tiles(&self.tensors, &self.memory, copy, rows, tokens)?;
        p.write_draws(&self.memory, copy, draws)?;
        self.launches += 1;
        let number = self.launches;
        p.running[copy].0 = number;
        let stages = match p.role {
            Role::Prefill { .. } if !rows.iter().any(ends_prompt) => p.stages.len() - 1,
            _ => p.stages.len(),
        };
        for (cores, bound) in p.stages.iter().zip(&p.bound[copy]).take(stages) {
            for (program, io) in cores.iter().zip(bound) {
                p.running[copy].1.push(program.submit(io)?);
            }
        }
        Ok(Launch {
            program,
            copy,
            number,
        })
    }

    /// The program on caches of `slots` whose role `pick` wants, and what it takes from the role.
    fn find<T>(&self, slots: u32, pick: impl Fn(Role) -> Option<T>) -> Option<(usize, T)> {
        let on = self.programs.iter().enumerate();
        on.filter(|(_, p)| p.slots == slots)
            .find_map(|(i, p)| Some((i, pick(p.role)?)))
    }

    /// Whoever took its copy since has waited for it.
    fn finish(&mut self, run: Launch) -> Result<()> {
        match &mut self.programs[run.program].running[run.copy] {
            (number, runs) if *number == run.number => wait(runs),
            _ => Ok(()),
        }
    }

    /// What `run` sampled, once it is done: see [`ids_of`].
    fn sampled(&mut self, run: Launch) -> Result<(Vec<u32>, Option<u32>)> {
        let p = &self.programs[run.program];
        let t = p.sampled.expect("NeuronPacket::check found it");
        let limit = p.limit;
        ids_of(&self.read(run, t)?, limit)
    }

    /// What a prefill sampled, if it `ends` prompts, and the rows its tiles dropped, if it counts them.
    fn prefilled(&mut self, run: Launch, ends: bool) -> Result<(Vec<u32>, Vec<u32>)> {
        let sampled = match ends {
            true => self.sampled(run)?.0,
            false => Vec::new(),
        };
        let dropped = match self.programs[run.program].dropped {
            Some(t) => words(&self.read(run, t)?),
            None => Vec::new(),
        };
        Ok((sampled, dropped))
    }

    fn read(&mut self, run: Launch, t: usize) -> Result<Box<[u8]>> {
        self.finish(run)?;
        self.memory[t][run.copy].read_queued()?.wait()
    }
}

impl Loaded {
    fn write_inputs(
        &mut self,
        memory: &[Vec<Arc<Tensor>>],
        copy: usize,
        rows: &[Place],
    ) -> Result<()> {
        for input in &mut self.inputs {
            for (row, place) in (0..).zip(rows) {
                let (table, file) = (&input.table, &input.file);
                if table.place(file, row, place, &mut input.bytes).is_none() {
                    return device(format!("{} has no entry for {place:?}", table.file));
                }
            }
            for &t in &input.tensors {
                memory[t][copy].write(0, &input.bytes)?;
            }
        }
        Ok(())
    }

    /// `tokens`: of some of the tiles, by tile.
    fn write_tiles(
        &self,
        tensors: &[PlacedTensor],
        memory: &[Vec<Arc<Tensor>>],
        copy: usize,
        tiles: &[Place],
        tokens: &[(usize, &[u32])],
    ) -> Result<()> {
        let Role::Prefill { block } = self.role else {
            return Ok(());
        };
        let mut ids = vec![0; (self.rows * block * 4) as usize];
        for (tile, tokens) in tokens {
            let to = ids[tile * block as usize * 4..].chunks_exact_mut(4);
            for (to, id) in to.zip(*tokens) {
                to.copy_from_slice(&id.to_le_bytes());
            }
        }
        for &t in &self.tokens {
            memory[t][copy].write(0, &ids)?;
        }
        for &t in &self.pairs {
            let Kind::TilePairs { seen, hidden } = tensors[t].kind else {
                unreachable!("filtered at load");
            };
            let values = tile_pairs(tiles).map(|sees| if sees { seen } else { hidden });
            let row: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
            memory[t][copy].write(0, &row.repeat(PARTITIONS as usize))?;
        }
        Ok(())
    }

    fn write_draws(&self, memory: &[Vec<Arc<Tensor>>], copy: usize, draws: &[Draw]) -> Result<()> {
        if self.draws.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = draws.iter().flat_map(|d| d.to_le_bytes()).collect();
        let mut tensors = self.draws.iter();
        tensors.try_for_each(|&t| memory[t][copy].write(0, &bytes))
    }
}

/// A cache skips a write past its end without an error.
fn misplaced(rows: &[Place], slots: u32, context: u32) -> Option<&Place> {
    let fits = |r: &&Place| r.slot < slots && r.first <= r.last && r.last <= context;
    rows.iter().find(|r| !fits(r))
}

fn ends_prompt(t: &Place) -> bool {
    matches!(t.state, TileState::FullEnd | TileState::Open)
}

/// An unused tile writes nothing, but it computes on its slot's cache, and that can change the last bits
/// of the others. On a slot of the same run it makes no prompt depend on one outside the run.
fn fill_up(tiles: &mut Vec<Place>, run: u32) {
    let slot = tiles.last().map_or(0, |t| t.slot);
    tiles.resize(run as usize, Place::row(slot, 0));
}

/// Of each tile, in order, which ones hold an earlier block of its prompt.
fn tile_pairs(tiles: &[Place]) -> impl Iterator<Item = bool> + '_ {
    let used = |t: &Place| t.state != TileState::Unused;
    tiles.iter().enumerate().flat_map(move |(i, a)| {
        (tiles.iter().enumerate())
            .map(move |(j, b)| j < i && used(a) && used(b) && a.slot == b.slot && b.first < a.first)
    })
}

/// The ids a run put in its `Sampled` tensor, and how many experts it needed if that is more than its
/// program has: then it has to run again. A compiler fault can turn a whole program's values into NaN.
fn ids_of(sampled: &[u8], limit: Option<Limit>) -> Result<(Vec<u32>, Option<u32>)> {
    let mut ids = words(sampled);
    let over = limit.and_then(|limit| {
        let needed = ids.pop().expect("NeuronPacket::check sized it");
        (needed > limit.most).then_some(needed)
    });
    match ids.iter().position(|id| *id >= NAN_ID) {
        Some(row) => device(format!("row {row} of a step computed NaN")),
        None => Ok((ids, over)),
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.chunks_exact(4);
    words
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Waits for every run, and reports the first that failed.
fn wait(runs: &mut Vec<Queued>) -> Result<()> {
    runs.drain(..).map(Queued::wait).fold(Ok(()), Result::and)
}

/// Every slot can need a seal in one step; a decode has one run per step in flight, and so has a prefill.
fn copies_of(role: Role, slots: u32) -> usize {
    match role {
        Role::Decode | Role::Prefill { .. } => IN_FLIGHT,
        _ => IN_FLIGHT.max(slots as usize),
    }
}

fn bytes(t: &PlacedTensor) -> usize {
    t.bytes().expect("NeuronPacket::check sized it") as usize
}

fn join<T>(thread: std::thread::ScopedJoinHandle<'_, Result<T>>) -> Result<T> {
    thread
        .join()
        .unwrap_or_else(|_| device("a core's thread panicked"))
}

fn on_every_core<T: Send>(cores: u32, f: impl Fn(u32) -> Result<T> + Sync) -> Result<Vec<T>> {
    std::thread::scope(|s| {
        let f = &f;
        let threads: Vec<_> = (0..cores).map(|c| s.spawn(move || f(c))).collect();
        threads.into_iter().map(join).collect()
    })
}

/// Write the weights, one thread per home core. Returns what caches start from.
fn upload(
    dir: &Path,
    packet: &NeuronPacket,
    memory: &[Vec<Arc<Tensor>>],
) -> Result<HashMap<usize, Mmap>> {
    let kept = on_every_core(packet.cores, |core| {
        let mut kept = Vec::new();
        for (i, t) in packet.tensors.iter().enumerate() {
            let (Kind::Weight { file: name } | Kind::StateFrom { file: name }) = &t.kind else {
                continue;
            };
            if t.home != core {
                continue;
            }
            let file = map(dir.join(name))?;
            if file.len() != bytes(t) {
                let (len, expect) = (file.len(), bytes(t));
                return device(format!("{name}: {len} bytes, not {expect}"));
            }
            match t.kind {
                Kind::Weight { .. } => memory[i][0].write(0, &file)?,
                _ => kept.push((i, file)),
            }
        }
        Ok(kept)
    })?;
    Ok(kept.into_iter().flatten().collect())
}

/// The programs on one set of caches.
struct Caches {
    /// The program that seals a full block, and the block.
    seal: Option<(usize, u32)>,
    /// The program that forgets a slot's positions from a multiple of a block on.
    truncate: Option<(usize, u32)>,
    next_ids: Vec<usize>,
}

/// A second set of caches that holds one sequence, for a one-row rung that cannot address the others.
struct Solo {
    caches: Caches,
    /// Moves a slot in, and out.
    enter: usize,
    leave: usize,
    guest: Option<usize>,
}

struct Rung {
    program: usize,
    rows: u32,
    /// Its caches are [`Solo`]'s.
    solo: bool,
}

/// What a slot's entry in the next-token tensor holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum NextId {
    Unknown,
    Known(u32),
    /// What queued step number `.0` samples for it.
    Of(u64),
    /// What prefill launch number `.0` samples for it.
    First(u64),
}

impl Slot {
    const EMPTY: Slot = Slot {
        sealed: 0,
        next: NextId::Unknown,
    };
}

/// The program that fills the caches of all slots, `tiles` blocks of prompts a run.
#[derive(Clone, Copy)]
struct Prefill {
    program: usize,
    tiles: u32,
    block: u32,
}

/// The tiles of a prefill's `members`, and the tokens of each. A prompt starts at the edge of a block and
/// only its end may leave one open.
fn tiles_of<'a>(members: &[PackMember<'a>], p: Prefill) -> Result<Vec<(Place, &'a [u32])>> {
    let mut tiles = Vec::with_capacity(p.tiles as usize);
    for m in members {
        let whole = (m.rows.len() as u32).is_multiple_of(p.block);
        if m.rows.is_empty() || !m.c0.is_multiple_of(p.block) || !(whole || m.sample) {
            return rejected(format!(
                "slot {}: {} tokens at {} do not fill blocks of {}",
                m.slot,
                m.rows.len(),
                m.c0,
                p.block
            ));
        }
        let end = m.c0 + m.rows.len() as u32;
        for (first, ids) in (m.c0..)
            .step_by(p.block as usize)
            .zip(m.rows.chunks(p.block as usize))
        {
            let last = first + ids.len() as u32 - 1;
            let state = match ids.len() as u32 == p.block {
                true if m.sample && last + 1 == end => TileState::FullEnd,
                true => TileState::Full,
                false => TileState::Open,
            };
            let slot = m.slot as u32;
            tiles.push((
                Place {
                    slot,
                    first,
                    last,
                    state,
                },
                ids,
            ));
        }
    }
    match tiles.len() <= p.tiles as usize {
        true => Ok(tiles),
        false => rejected(format!("{} blocks in a run of {}", tiles.len(), p.tiles)),
    }
}

#[derive(Clone, Copy)]
struct Slot {
    /// Leading blocks in their read-only form.
    sealed: u32,
    next: NextId,
}

/// What a step gave a row of its run.
#[derive(Clone, Copy)]
struct Row {
    slot: usize,
    /// The context if it is parked: then it writes nothing.
    position: u32,
    /// `None`: parked.
    fed: Option<Fed>,
}

#[derive(Clone, Copy)]
struct Fed {
    /// The token it reads.
    id: NextId,
    draw: Draw,
}

struct Step {
    number: u64,
    decode: Launch,
    /// What had to run before the decode.
    before: Vec<Launch>,
    /// On the one-row caches.
    solo: bool,
    rows: Vec<Row>,
    /// Its ids, when it was verified before it was asked for them.
    ids: Option<Vec<u32>>,
}

impl Step {
    fn feeds(&self, slot: usize) -> bool {
        self.rows.iter().any(|r| r.fed.is_some() && r.slot == slot)
    }

    fn learn(&mut self, slot: usize, sampled: NextId, id: u32) {
        let rows = self.rows.iter_mut().filter(|r| r.slot == slot);
        for fed in rows.filter_map(|r| r.fed.as_mut()) {
            if fed.id == sampled {
                fed.id = NextId::Known(id);
            }
        }
    }
}

/// The position to seal at before a run at `position`, for a slot with `sealed` leading blocks in their
/// read-only form. A slot that went back to an earlier position has that block open again.
fn due_seal(sealed: &mut u32, position: u32, block: u32) -> Result<Option<u32>> {
    let full = position / block;
    let was = std::mem::replace(sealed, full);
    match full.saturating_sub(was) {
        0 => Ok(None),
        1 => Ok(Some(full * block - 1)),
        _ => device(format!("blocks {was}..{full} were never sealed")),
    }
}

/// A queued prefill that ends prompts or counts dropped rows, until it is read.
struct Prefilled {
    run: Launch,
    /// By row of the run.
    tiles: Vec<(usize, Place)>,
}

/// The slots of one chip.
pub struct NeuronEngine {
    set: NeuronPrograms,
    /// Ascending rows. The widest steps every slot.
    rungs: Vec<Rung>,
    caches: Caches,
    solo: Option<Solo>,
    prefill: Option<Prefill>,
    slots: Vec<Slot>,
    /// Queued since the last step.
    pending: Vec<Launch>,
    prefilled: VecDeque<Prefilled>,
    /// What was read of them early, as a later prefill took the place of their result.
    firsts: Vec<(usize, First)>,
    /// By slot, the blocks of its prompt that dropped rows.
    dropped: Vec<Vec<u32>>,
    /// By slot, for the first token of its prompt.
    first_draws: Vec<Draw>,
    steps: VecDeque<Step>,
    submitted: u64,
    /// Steps that needed more than their program has, and ran again.
    reruns: u64,
    /// The first run that failed. It leaves the caches and the other cores in an unknown state.
    failed: Option<DeviceErrorInfo>,
}

impl NeuronEngine {
    pub fn load(nrt: &Arc<Nrt>, dir: &Path) -> Result<Self> {
        let set = NeuronPrograms::load(nrt, dir)?;
        let decodes = || {
            let all = set.programs.iter().enumerate();
            all.filter(|(_, p)| p.role == Role::Decode)
        };
        let Some(slots) = decodes().map(|(_, p)| p.slots).max() else {
            return device("the packet has no decode program");
        };
        let caches = |slots: u32| Caches {
            seal: set.find(slots, |role| match role {
                Role::Seal { block } => Some(block),
                _ => None,
            }),
            truncate: set.find(slots, |role| match role {
                Role::Truncate { block } => Some(block),
                _ => None,
            }),
            next_ids: decodes()
                .find(|(_, p)| p.slots == slots)
                .map_or_else(Vec::new, |(_, p)| p.next_ids.clone()),
        };
        let exact = (set.programs.iter()).filter_map(|p| Some(p.limit?.exact as usize));
        let exact: Vec<_> = exact.collect();
        let mut rungs = Vec::new();
        for (program, p) in decodes().filter(|(i, _)| !exact.contains(i)) {
            if !(p.rows == 1 || p.rows == slots) || !(p.slots == 1 || p.slots == slots) {
                let (rows, held) = (p.rows, p.slots);
                return device(format!("a rung of {rows} rows on {held} of {slots} slots"));
            }
            rungs.push(Rung {
                program,
                rows: p.rows,
                solo: p.slots != slots,
            });
        }
        rungs.sort_by_key(|r| r.rows);
        if rungs.last().is_none_or(|r| r.rows != slots) {
            return device(format!("no rung steps all {slots} slots"));
        }
        let find = |role| set.programs.iter().position(|p| p.role == role);
        let solo = match rungs.iter().any(|r| r.solo) {
            false => None,
            true => {
                let enter = find(Role::Move { from: slots, to: 1 });
                let leave = find(Role::Move { from: 1, to: slots });
                let (Some(enter), Some(leave)) = (enter, leave) else {
                    return device("the one-row rung's caches cannot be reached");
                };
                Some(Solo {
                    caches: caches(1),
                    enter,
                    leave,
                    guest: None,
                })
            }
        };
        let prefill = set.find(slots, |role| match role {
            Role::Prefill { block } => Some(block),
            _ => None,
        });
        let prefill = prefill.map(|(program, block)| Prefill {
            program,
            tiles: set.programs[program].rows,
            block,
        });
        let engine = NeuronEngine {
            rungs,
            caches: caches(slots),
            solo,
            prefill,
            slots: vec![Slot::EMPTY; slots as usize],
            pending: Vec::new(),
            prefilled: VecDeque::new(),
            firsts: Vec::new(),
            dropped: vec![Vec::new(); slots as usize],
            first_draws: vec![Draw::GREEDY; slots as usize],
            steps: VecDeque::with_capacity(IN_FLIGHT),
            submitted: 0,
            reruns: 0,
            failed: None,
            set,
        };
        tracing::info!(packet = %dir.display(), context = engine.context(), slots, "trainium engine ready");
        Ok(engine)
    }

    pub fn reruns(&self) -> u64 {
        self.reruns
    }

    pub fn context(&self) -> u32 {
        self.set.programs[self.rungs[0].program].context
    }

    /// Test only: make `slot` hold an already prefilled prompt of
    /// `position` tokens, its caches from `<dir>/<tensor>.bin` and `next` its next token. The files
    /// are those of the one-slot caches, which the slot then leaves like any other guest.
    pub fn restore_for_test(
        &mut self,
        slot: usize,
        dir: &Path,
        position: u32,
        next: u32,
    ) -> Result<()> {
        self.verify(slot)?;
        let mut before = Vec::new();
        self.evict(&mut before)?;
        self.settle(&before)?;
        let caches = self.solo.as_ref().map_or(&self.caches, |s| &s.caches);
        for (t, copies) in self.set.tensors.iter().zip(&self.set.memory) {
            let path = dir.join(format!("{}.bin", t.name));
            if t.kind.is_state() && path.exists() {
                let file = map(path)?;
                if file.len() != copies[0].bytes() {
                    return device(format!("{}: {} bytes", t.name, file.len()));
                }
                copies[0].write(0, &file)?;
            }
        }
        for &t in &caches.next_ids {
            self.set.memory[t][0].write(0, &next.to_le_bytes())?;
        }
        self.slots[slot] = Slot {
            sealed: caches.seal.map_or(0, |(_, block)| position / block),
            next: NextId::Known(next),
        };
        if let Some(solo) = &mut self.solo {
            solo.guest = Some(slot);
        }
        let mut before = Vec::new();
        self.evict(&mut before)?;
        if let Some((_, block)) = self.caches.truncate {
            // Nothing is cached past it, so this must change nothing.
            self.truncate(slot, position.next_multiple_of(block), &mut before)?;
        }
        self.settle(&before)
    }

    /// Forget what `slot` holds from `position` on, a multiple of the block: 0 starts a new sequence. A
    /// prefill that continues there needs it first, or its decodes see the last sequence's blocks.
    fn truncate(&mut self, slot: usize, position: u32, before: &mut Vec<Launch>) -> Result<()> {
        if let Some((program, _)) = self.caches.truncate {
            if position < self.context() {
                let run = self.set.launch_row(program, slot as u32, position)?;
                before.push(run);
            }
        }
        Ok(())
    }

    /// Move the slot in the one-row caches back to its own row.
    fn evict(&mut self, before: &mut Vec<Launch>) -> Result<()> {
        let Some(slot) = self.guest() else {
            return Ok(());
        };
        self.verify(slot)?;
        let solo = self.solo.as_mut().expect("it has a guest");
        solo.guest = None;
        before.push(self.set.launch_row(solo.leave, slot as u32, 0)?);
        Ok(())
    }

    fn guest(&self) -> Option<usize> {
        self.solo.as_ref().and_then(|s| s.guest)
    }

    /// Before a run, other than a step, that touches `slot`. The steps in flight may have to run again, and
    /// must find what they read and wrote there untouched, so wait for them and see.
    fn verify(&mut self, slot: usize) -> Result<()> {
        let limited = |s: &Step| self.set.programs[s.decode.program].limit.is_some();
        let mut unsure = (self.steps.iter()).skip_while(|s| s.ids.is_some() || !limited(s));
        if unsure.any(|s| s.feeds(slot)) {
            for i in 0..self.steps.len() {
                let read = self.read(i);
                self.latch(read)?;
            }
        }
        Ok(())
    }

    /// Wait for queued step `i`, the ones before it being read. If its program was too small for it, it runs
    /// again on the one that is not, and so does the step behind it. That is exact: a run writes cache rows
    /// by position and reads none from its own on, a parked row writes nothing, and [`Self::verify`] let
    /// nothing else follow that touches what the step did.
    fn read(&mut self, i: usize) -> Result<()> {
        if self.steps[i].ids.is_some() {
            return Ok(());
        }
        for run in std::mem::take(&mut self.steps[i].before) {
            self.set.finish(run)?;
        }
        let Step { number, decode, .. } = self.steps[i];
        let (mut ids, over) = self.set.sampled(decode)?;
        let over = over.zip(self.set.programs[decode.program].limit);
        if let Some((needed, limit)) = over {
            tracing::debug!(step = number, needed, most = limit.most, "runs again");
            self.reruns += 1;
            self.settle(&[])?;
            // A token that a step took from a prefill is no longer on the device: the step replaced it.
            while !self.prefilled.is_empty() {
                self.read_prefilled()?;
            }
            let exact = self.run_again(i, limit.exact as usize)?;
            ids = self.set.sampled(exact)?.0;
        }
        for (row, &id) in ids.iter().enumerate() {
            let Row { slot, fed, .. } = self.steps[i].rows[row];
            if fed.is_some() {
                self.learn(slot, NextId::Of(number), id);
            }
        }
        self.steps[i].ids = Some(ids);
        if over.is_some() && i + 1 < self.steps.len() {
            let program = self.steps[i + 1].decode.program;
            self.steps[i + 1].decode = self.run_again(i + 1, program)?;
        }
        Ok(())
    }

    /// Queue `program` with what step `i` gave its own. Nothing else is queued.
    fn run_again(&mut self, i: usize, program: usize) -> Result<Launch> {
        let (solo, rows) = (self.steps[i].solo, self.steps[i].rows.clone());
        self.write_ids(solo, &rows)?;
        self.launch(program, solo, &rows)
    }

    /// Give the device the tokens that the host knows. Not ordered with queued runs, which update the same
    /// tensor.
    fn write_ids(&self, solo: bool, rows: &[Row]) -> Result<()> {
        for row in rows {
            let Some(NextId::Known(id)) = row.fed.map(|f| f.id) else {
                continue;
            };
            let at = if solo { 0 } else { row.slot * 4 };
            for &t in &self.caches(solo).next_ids {
                self.set.memory[t][0].write(at, &id.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn launch(&mut self, program: usize, solo: bool, rows: &[Row]) -> Result<Launch> {
        let row = |r: &Row| Place::row(if solo { 0 } else { r.slot as u32 }, r.position);
        let draw = |r: &Row| r.fed.map_or(Draw::GREEDY, |f| f.draw);
        let draws: Vec<_> = rows.iter().map(draw).collect();
        let rows: Vec<_> = rows.iter().map(row).collect();
        self.set.launch(program, &rows, &[], &draws)
    }

    fn caches(&self, solo: bool) -> &Caches {
        match &self.solo {
            Some(s) if solo => &s.caches,
            _ => &self.caches,
        }
    }

    fn alive(&self) -> Result<()> {
        match self.failed.clone() {
            Some(info) => Err(RuntimeError::DeviceFault { info }),
            None => Ok(()),
        }
    }

    /// Nothing runs after the first failure: the caches it leaves could give a wrong answer.
    fn latch<T>(&mut self, done: Result<T>) -> Result<T> {
        done.map_err(|e| {
            let info = self.failed.get_or_insert_with(|| fatal(&e)).clone();
            RuntimeError::DeviceFault { info }
        })
    }

    /// Wait until the device has nothing left to run, `also` included. Steps keep their tokens.
    fn settle(&mut self, also: &[Launch]) -> Result<()> {
        for step in &self.steps {
            for run in step.before.iter().chain([&step.decode]) {
                self.set.finish(*run)?;
            }
        }
        let mut also = self.pending.iter().chain(also);
        also.try_for_each(|run| self.set.finish(*run))
    }

    /// Queue a run with a part of each member's prompt.
    fn prefill(&mut self, members: &[PackMember<'_>]) -> Result<()> {
        let Some(p) = self.prefill else {
            return no_prefill();
        };
        self.alive()?;
        let tiles = tiles_of(members, p)?;
        for m in members {
            let (sealed, end) = (m.c0 / p.block, m.c0 + m.rows.len() as u32);
            if end > self.context() || (m.c0 > 0 && self.slots[m.slot].sealed != sealed) {
                return rejected(format!("slot {} cannot go on at {}", m.slot, m.c0));
            }
        }
        let queued = self.queue_prefill(members, p, &tiles);
        self.latch(queued)
    }

    fn queue_prefill(
        &mut self,
        members: &[PackMember<'_>],
        p: Prefill,
        tiles: &[(Place, &[u32])],
    ) -> Result<()> {
        let next = self.set.programs[p.program].turn;
        while self.prefilled.front().is_some_and(|p| p.run.copy == next) {
            self.read_prefilled()?;
        }
        let mut before = Vec::new();
        for m in members {
            self.verify(m.slot)?;
            let guest = self.solo.as_mut().filter(|s| s.guest == Some(m.slot));
            if m.c0 > 0 {
                if guest.is_some() {
                    self.evict(&mut before)?;
                }
                continue;
            }
            if let Some(solo) = guest {
                solo.guest = None;
            }
            self.truncate(m.slot, 0, &mut before)?;
            // Nobody reads what came of the slot's last prompt any more.
            self.firsts.retain(|f| f.0 != m.slot);
            self.dropped[m.slot].clear();
            for p in &mut self.prefilled {
                p.tiles.retain(|(_, t)| t.slot as usize != m.slot);
            }
        }
        let mut rows: Vec<_> = tiles.iter().map(|t| t.0).collect();
        fill_up(&mut rows, p.tiles);
        let tokens: Vec<_> = tiles.iter().map(|t| t.1).enumerate().collect();
        let draw = |t: &Place| match ends_prompt(t) {
            true => self.first_draws[t.slot as usize],
            false => Draw::GREEDY,
        };
        let draws: Vec<_> = rows.iter().map(draw).collect();
        let run = self.set.launch(p.program, &rows, &tokens, &draws)?;
        self.pending.append(&mut before);
        self.pending.push(run);
        for m in members {
            let end = m.c0 + m.rows.len() as u32;
            self.slots[m.slot] = Slot {
                sealed: end / p.block,
                next: match m.sample {
                    true => NextId::First(run.number),
                    false => NextId::Unknown,
                },
            };
        }
        let counts = self.set.programs[p.program].dropped.is_some();
        if counts || rows.iter().any(ends_prompt) {
            let used = |(_, t): &(usize, Place)| t.state != TileState::Unused;
            let tiles = rows.into_iter().enumerate().filter(used).collect();
            self.prefilled.push_back(Prefilled { run, tiles });
        }
        Ok(())
    }

    /// Wait for the oldest of them. A prompt's first token counts only if none of its tiles dropped rows.
    fn read_prefilled(&mut self) -> Result<()> {
        let Some(Prefilled { run, tiles }) = self.prefilled.pop_front() else {
            return Ok(());
        };
        let block = self.prefill.expect("it ran").block;
        let ends = tiles.iter().any(|(_, t)| ends_prompt(t));
        let read = self.set.prefilled(run, ends);
        let (ids, dropped) = self.latch(read)?;
        for (row, tile) in tiles {
            let slot = tile.slot as usize;
            if dropped.get(row).is_some_and(|&rows| rows > 0) {
                self.dropped[slot].push(tile.first / block);
            }
            if !ends_prompt(&tile) {
                continue;
            }
            self.learn(slot, NextId::First(run.number), ids[row]);
            let dropped = std::mem::take(&mut self.dropped[slot]);
            let first = match dropped.is_empty() {
                true => First::Token(ids[row]),
                false => First::Dropped(dropped),
            };
            self.firsts.push((slot, first));
        }
        // No step took them over, so nobody else will ask whether they failed.
        let done = self.pending.iter().position(|r| r.number == run.number);
        let mut before = self.pending.drain(..done.map_or(0, |i| i + 1));
        let finished = before.try_for_each(|run| self.set.finish(run));
        drop(before);
        self.latch(finished)
    }

    /// The narrowest rung for `live` slots.
    fn rung(&self, live: usize) -> usize {
        let covers = |r: &Rung| r.rows as usize >= live;
        self.rungs.iter().position(covers).expect("the widest rung")
    }

    fn submit(&mut self, slots: &[SlotStep], rung: Option<usize>) -> Result<()> {
        self.alive()?;
        if slots.len() != self.slots.len() {
            return rejected(format!("{} slots of {}", slots.len(), self.slots.len()));
        }
        if self.steps.len() == IN_FLIGHT {
            return rejected("no step may be queued before the oldest is complete");
        }
        let context = self.context();
        let (mut live, mut first) = (0, 0);
        for (i, s) in slots.iter().enumerate().rev() {
            let SlotStep::Feed { pos, id, .. } = *s else {
                continue;
            };
            (live, first) = (live + 1, i);
            if pos >= context {
                return Err(RuntimeError::ContextLength(format!(
                    "slot {i} at position {pos} of {context}"
                )));
            }
            if id.is_none() && self.slots[i].next == NextId::Unknown {
                return rejected(format!("slot {i} has no token on the device"));
            }
        }
        if live == 0 {
            return rejected("no slot to step");
        }
        let rung = rung.unwrap_or_else(|| self.rung(live));
        if live > self.rungs[rung].rows as usize {
            return rejected(format!("{live} slots on {} rows", self.rungs[rung].rows));
        }
        let queued = self.queue(slots, rung, first);
        self.latch(queued)
    }

    fn queue(&mut self, slots: &[SlotStep], rung: usize, first: usize) -> Result<()> {
        let Rung {
            program,
            rows,
            solo,
        } = self.rungs[rung];
        let only = (rows == 1).then_some(first);
        let mut before = std::mem::take(&mut self.pending);
        if solo {
            if self.guest() != Some(first) {
                self.evict(&mut before)?;
                self.verify(first)?;
                let solo = self.solo.as_mut().expect("a solo rung has its caches");
                before.push(self.set.launch_row(solo.enter, first as u32, 0)?);
                solo.guest = Some(first);
            }
        } else if (self.guest()).is_some_and(|g| matches!(slots[g], SlotStep::Feed { .. })) {
            self.evict(&mut before)?;
        }

        let stepped = only.map_or(0..slots.len(), |slot| slot..slot + 1);
        let mut run = Vec::with_capacity(rows as usize);
        let mut unwritten = false;
        for slot in stepped {
            let SlotStep::Feed { pos, id, draw } = slots[slot] else {
                let position = self.context();
                run.push(Row {
                    slot,
                    position,
                    fed: None,
                });
                continue;
            };
            self.seal_before(slot, pos, solo, &mut before)?;
            let held = std::mem::replace(&mut self.slots[slot].next, NextId::Of(self.submitted));
            let id = id.map_or(held, NextId::Known);
            unwritten |= id != held;
            run.push(Row {
                slot,
                position: pos,
                fed: Some(Fed { id, draw }),
            });
        }
        if unwritten {
            self.settle(&before)?;
            self.write_ids(solo, &run)?;
        }
        // A seal comes after a step that fills a block. It would wait to know that the step is right, so run
        // the program that always is.
        let block = self.caches(solo).seal.map(|(_, block)| block);
        let fills =
            |r: &Row| r.fed.is_some() && block.is_some_and(|b| (r.position + 1).is_multiple_of(b));
        let exact = self.set.programs[program].limit.map(|l| l.exact as usize);
        let program = exact.filter(|_| run.iter().any(fills)).unwrap_or(program);
        let decode = self.launch(program, solo, &run)?;
        self.steps.push_back(Step {
            number: self.submitted,
            decode,
            before,
            solo,
            rows: run,
            ids: None,
        });
        self.submitted += 1;
        Ok(())
    }

    /// A run that touches `slot` at `position` needs every earlier block in its read-only form. Sealing
    /// here, and not after the run that fills a block, leaves the block open to a sequence that stops
    /// there and is continued later.
    fn seal_before(
        &mut self,
        slot: usize,
        position: u32,
        solo: bool,
        before: &mut Vec<Launch>,
    ) -> Result<()> {
        let Some((seal, block)) = self.caches(solo).seal else {
            return Ok(());
        };
        if let Some(last) = due_seal(&mut self.slots[slot].sealed, position, block)? {
            let row = if solo { 0 } else { slot as u32 };
            self.verify(slot)?;
            before.push(self.set.launch_row(seal, row, last)?);
        }
        Ok(())
    }

    fn complete(&mut self, out: &mut [u32]) -> Result<()> {
        if self.steps.is_empty() {
            return rejected("no step is queued");
        }
        let read = self.read(0);
        let read = self.latch(read);
        let step = self.steps.pop_front().expect("one is queued");
        read?;
        for (row, &id) in step.rows.iter().zip(step.ids.iter().flatten()) {
            out[row.slot] = id;
        }
        Ok(())
    }

    /// The host knows the token `id` that `sampled` left for `slot`.
    fn learn(&mut self, slot: usize, sampled: NextId, id: u32) {
        if self.slots[slot].next == sampled {
            self.slots[slot].next = NextId::Known(id);
        }
        for step in &mut self.steps {
            step.learn(slot, sampled, id);
        }
    }
}

impl crate::serve::cpu_serve::SlotEngine for NeuronEngine {
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        let bucket = |p: Prefill| (p.program, p.tiles * p.block);
        self.prefill.into_iter().map(bucket).collect()
    }
    fn prefill_block(&self) -> Option<u32> {
        self.prefill.map(|p| p.block)
    }
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        let Some(&(prog, rows)) = self.prefill_buckets().first() else {
            return no_prefill();
        };
        for c0 in (0..prompt.len() as u32).step_by(rows as usize) {
            let clen = rows.min(prompt.len() as u32 - c0);
            self.prefill_slot_chunk(slot, prompt, Chunk { prog, c0, clen })?;
        }
        let firsts = self.first_tokens()?;
        match firsts.into_iter().find(|f| f.0 == slot) {
            Some((_, First::Token(id))) => Ok(id),
            _ => device("the prompt dropped rows"),
        }
    }
    fn take_reruns(&mut self) -> u64 {
        std::mem::take(&mut self.reruns)
    }
    fn first_tokens(&mut self) -> Result<Vec<(usize, First)>> {
        let ends = |p: &Prefilled| p.tiles.iter().any(|(_, t)| ends_prompt(t));
        while self.prefilled.iter().any(ends) {
            self.read_prefilled()?;
        }
        Ok(std::mem::take(&mut self.firsts))
    }
    fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], ch: Chunk) -> Result<()> {
        let rows = &prompt[ch.c0 as usize..][..ch.clen as usize];
        let sample = (ch.c0 + ch.clen) as usize == prompt.len();
        let c0 = ch.c0;
        let member = PackMember {
            slot,
            c0,
            rows,
            sample,
        };
        self.prefill(&[member])
    }
    fn last_token(&self) -> Result<u32> {
        rejected("a queued prefill's token comes from first_tokens")
    }
    fn pack_rows(&self) -> Option<u32> {
        self.prefill.map(|p| p.tiles * p.block)
    }
    fn prefill_packed(&mut self, members: &[PackMember<'_>]) -> Result<Vec<u32>> {
        self.prefill(members)?;
        Ok(Vec::new())
    }
    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        ids: &[u32],
        dp: usize,
    ) -> Result<Vec<u32>> {
        let rung = self.rungs.iter().position(|r| r.program == dp);
        let slots: Vec<_> = (pos.iter().zip(kvlen).zip(ids))
            .map(|((&pos, &kvlen), &id)| match pos > 0 && kvlen > pos {
                true => SlotStep::Feed {
                    pos,
                    id: Some(id),
                    draw: Draw::GREEDY,
                },
                false => SlotStep::Park { pos },
            })
            .collect();
        self.submit(&slots, rung)?;
        let mut out = vec![0; self.slots.len()];
        self.complete(&mut out)?;
        Ok(out)
    }
    fn lookahead(&self) -> usize {
        IN_FLIGHT - 1
    }
    fn submit_step(&mut self, slots: &[SlotStep]) -> Result<()> {
        self.submit(slots, None)
    }
    fn complete_step(&mut self, out: &mut [u32]) -> Result<()> {
        self.complete(out)
    }
    fn batch(&self) -> usize {
        self.slots.len()
    }
    fn decode_rungs(&self) -> Vec<u32> {
        self.rungs.iter().map(|r| r.rows).collect()
    }
    fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
        let rung = &self.rungs[self.rung(rows.min(self.slots.len()))];
        (rung.program, rung.rows)
    }
    /// Only an exact continuation resumes: later blocks have overwritten what the ones before the last
    /// still need.
    fn ring_slack(&self) -> u32 {
        0
    }
    fn max_ctx(&self) -> usize {
        self.context() as usize
    }
    fn first_draw(&mut self, slot: usize, draw: Draw) {
        self.first_draws[slot] = draw;
    }
    fn sampling_limit(&self) -> Option<SamplingLimit> {
        Some(match self.set.top_k {
            Some(k) => SamplingLimit::TopK(k),
            None => SamplingLimit::Argmax,
        })
    }
    fn describe(&self) -> String {
        let cores = self.set.programs[0].stages[0].len();
        format!("trainium cores={cores} slots={}", self.slots.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOUR: Prefill = Prefill {
        program: 0,
        tiles: 4,
        block: 128,
    };

    #[test]
    fn a_row_past_the_caches_is_refused() {
        let wrong = |r: Place| misplaced(&[Place::row(0, 0), r], 32, 16_384).is_some();
        // A parked row is at the context.
        assert!(!wrong(Place::row(31, 16_384)));
        assert!(wrong(Place::row(0, 16_385)));
        assert!(wrong(Place::row(32, 0)));
        let tile = |first, last| Place {
            slot: 3,
            first,
            last,
            state: TileState::Open,
        };
        assert!(!wrong(tile(16_256, 16_383)));
        assert!(wrong(tile(16_384, 16_511)) && wrong(tile(128, 127)));
    }

    #[test]
    fn a_failed_run_is_fatal_and_keeps_its_status() {
        let oob = RuntimeError::DeviceFault {
            info: DeviceErrorInfo {
                operation: "queued run".into(),
                code: 1006,
                name: "NRT_EXEC_OOB".into(),
                fatal: false,
            },
        };
        let info = fatal(&oob);
        assert!(info.fatal);
        assert_eq!(info.to_string(), "queued run: NRT_EXEC_OOB (code 1006)");
        // So is a bug of the host's: part of a step may be queued.
        let info = fatal(&RuntimeError::Device("block 3 was never sealed".into()));
        assert!(info.fatal && info.name.contains("never sealed"));
    }

    #[test]
    fn prompts_share_a_run_block_by_block() {
        let ids: Vec<u32> = (0..1000).collect();
        let member = |slot, c0: u32, n: usize, sample| PackMember {
            slot,
            c0,
            rows: &ids[c0 as usize..][..n],
            sample,
        };
        let parts = [member(3, 256, 256, true), member(1, 0, 130, true)];
        let tiles = tiles_of(&parts, FOUR).unwrap();
        let at = |t: &(Place, &[u32])| (t.0.slot, t.0.first, t.0.last, t.0.state, t.1[0]);
        assert_eq!(
            tiles.iter().map(at).collect::<Vec<_>>(),
            [
                (3, 256, 383, TileState::Full, 256),
                (3, 384, 511, TileState::FullEnd, 384),
                (1, 0, 127, TileState::Full, 0),
                (1, 128, 129, TileState::Open, 128),
            ]
        );
        let places: Vec<_> = tiles.iter().map(|t| t.0).collect();
        let pairs: Vec<_> = tile_pairs(&places).collect();
        let sees = |i: usize, j: usize| pairs[i * 4 + j];
        let all = (0..4).flat_map(|i| (0..4).map(move |j| (i, j)));
        let seen: Vec<_> = all.filter(|&(i, j)| sees(i, j)).collect();
        assert_eq!(seen, [(1, 0), (3, 2)]);

        let mut one = places[..1].to_vec();
        fill_up(&mut one, 3);
        assert_eq!(one[1..], [Place::row(3, 0); 2]);
        assert!(tile_pairs(&one).all(|sees| !sees));
        for bad in [
            vec![member(0, 64, 128, false)],
            vec![member(0, 0, 130, false)],
            vec![member(0, 0, 0, true)],
            vec![member(0, 0, 500, true), member(1, 0, 1, true)],
        ] {
            assert!(tiles_of(&bad, FOUR).is_err());
        }
    }

    #[test]
    fn a_step_learns_the_tokens_of_the_run_it_reads_them_from() {
        let row = |slot, id: Option<NextId>| Row {
            slot,
            position: 9,
            fed: id.map(|id| Fed {
                id,
                draw: Draw::GREEDY,
            }),
        };
        let decode = Launch {
            program: 0,
            copy: 0,
            number: 0,
        };
        // After step 6, slot 1 got a new prompt and slot 2 a token from the host; slot 3 is parked.
        let (of, first, known) = (NextId::Of(6), NextId::First(6), NextId::Known(9));
        let rows = [Some(of), Some(first), Some(known), None];
        let mut step = Step {
            number: 7,
            decode,
            before: Vec::new(),
            solo: false,
            rows: rows
                .into_iter()
                .enumerate()
                .map(|(i, id)| row(i, id))
                .collect(),
            ids: None,
        };
        assert!(step.feeds(1) && !step.feeds(3));
        let fed = |s: &Step| [0, 1, 2, 3].map(|i| s.rows[i].fed.map(|f| f.id));
        (0..4).for_each(|slot| step.learn(slot, of, 40));
        let old = Some(NextId::Known(40));
        assert_eq!(fed(&step), [old, Some(first), Some(known), None]);
        step.learn(1, first, 50);
        assert_eq!(
            fed(&step),
            [old, Some(NextId::Known(50)), Some(known), None]
        );
    }

    #[test]
    fn a_step_that_cannot_be_right_has_no_ids() {
        let ids = |ids: [u32; 3], limit| {
            let ids = ids_of(&ids.map(u32::to_le_bytes).concat(), limit);
            ids.map_err(|e| e.to_string())
        };
        assert_eq!(ids([0, 262_143, 56], None).unwrap().0, [0, 262_143, 56]);
        assert!(ids([7, NAN_ID, 0], None).unwrap_err().contains("row 1"));
        let limit = Some(Limit { most: 92, exact: 1 });
        let fits = (vec![0, 262_143], None);
        assert_eq!(ids([0, 262_143, 92], limit).unwrap(), fits);
        assert_eq!(ids([0, 5, 93], limit).unwrap().1, Some(93));
    }

    #[test]
    fn a_block_is_sealed_once_and_only_when_its_slot_goes_on() {
        let mut sealed = 0;
        let mut at = |position| due_seal(&mut sealed, position, 128).map_err(|e| e.to_string());
        assert_eq!(at(127), Ok(None));
        assert_eq!(at(128), Ok(Some(127)));
        assert_eq!(at(129), Ok(None));
        // Back to a position in the block before: it is open, and sealed again when left.
        assert_eq!(at(120), Ok(None));
        assert_eq!(at(128), Ok(Some(127)));
        assert!(at(400).unwrap_err().contains("blocks 1..3"));
    }
}
