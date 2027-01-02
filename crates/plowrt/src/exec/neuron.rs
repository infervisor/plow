//! Trainium engine: runs a [`NeuronPacket`] on one chip. The packet names every tensor, its home core,
//! the bytes each core binds and what the host writes before a run; nothing here knows the model.
//!
//! One thread queues every launch, core by core, and the cores run them in that order. Whatever a slot
//! needs before a run (a seal, a move between caches) goes into the same queues ahead of it, so
//! nothing waits for the host while steps are in flight.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use plow_asset::neuron_packet::{Binding, Kind, NeuronPacket, PlacedTensor, Role, Table};
use plow_asset::tile_program::Io;

use crate::device::neuron::{Bound, Nrt, Program, Queued, Tensor};
use crate::exec::cpu::engine::Chunk;
use crate::serve::cpu_serve::SlotStep;
use crate::{Result, RuntimeError};

/// Decode steps the device may hold at once. Host reads and writes are not ordered with queued runs,
/// so each has its own copy of the tensors the host touches every run.
const IN_FLIGHT: usize = 2;

fn device<T>(what: impl Into<String>) -> Result<T> {
    Err(RuntimeError::Device(what.into()))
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
    /// By stage, then core.
    stages: Vec<Vec<Arc<Program>>>,
    /// By copy of the host's tensors, then stage and core.
    bound: Vec<Vec<Vec<Arc<Bound>>>>,
    /// The launches that still use each copy.
    running: Vec<Vec<Queued>>,
    /// The copy the next run takes.
    turn: usize,
    inputs: Vec<HostInput>,
    /// The tensor the host reads after a run.
    sampled: Option<usize>,
    /// The next-token tensors it updates.
    next_ids: Vec<usize>,
}

/// A queued run: its program and the copy of the host's tensors it uses.
#[derive(Clone, Copy)]
struct Launch {
    program: usize,
    copy: usize,
}

/// A packet's tensors and programs on the device.
struct NeuronPrograms {
    tensors: Vec<PlacedTensor>,
    /// Per packet tensor, one copy, or one per copy of its program's bindings.
    memory: Vec<Vec<Arc<Tensor>>>,
    initial: HashMap<usize, Mmap>,
    programs: Vec<Loaded>,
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
                stages,
                running: bound.iter().map(|_| Vec::new()).collect(),
                bound,
                turn: 0,
                inputs,
                // Every core samples the same ids.
                sampled: uses(|k| matches!(k, Kind::Sampled)).first().copied(),
                next_ids: uses(|k| matches!(k, Kind::NextToken)),
            });
        }
        let mut set = NeuronPrograms {
            tensors: packet.tensors,
            memory,
            initial,
            programs,
        };
        set.warm_up()?;
        Ok(set)
    }

    /// Run everything once: the first launch sets up the program on the device and, if it runs across
    /// cores, waits for its peers, so each core needs its own thread. Then clear what the runs wrote.
    fn warm_up(&mut self) -> Result<()> {
        self.clear_state()?;
        for p in &mut self.programs {
            let rows: Vec<_> = (0..p.rows).map(|slot| (slot, 0)).collect();
            p.write_inputs(&self.memory, 0, &rows)?;
            for (cores, bound) in p.stages.iter().zip(&p.bound[0]) {
                std::thread::scope(|s| {
                    let cores = cores.iter().zip(bound);
                    let threads: Vec<_> = cores
                        .map(|(program, io)| s.spawn(move || program.execute(io)))
                        .collect();
                    threads.into_iter().try_for_each(join)
                })?;
            }
        }
        self.clear_state()
    }

    fn clear_state(&self) -> Result<()> {
        for (i, t) in self.tensors.iter().enumerate() {
            match t.kind {
                Kind::State | Kind::Scratch | Kind::NextToken => self.memory[i][0].zero()?,
                Kind::StateFrom { .. } => self.memory[i][0].write(0, &self.initial[&i])?,
                Kind::Weight { .. } | Kind::Sampled | Kind::ByPosition(_) => {}
            }
        }
        Ok(())
    }

    /// Queue `program` for `rows`, a slot and a position each.
    fn launch(&mut self, program: usize, rows: &[(u32, u32)]) -> Result<Launch> {
        let p = &mut self.programs[program];
        let copy = p.turn;
        p.turn = (copy + 1) % p.bound.len();
        wait(&mut p.running[copy])?;
        p.write_inputs(&self.memory, copy, rows)?;
        for (cores, bound) in p.stages.iter().zip(&p.bound[copy]) {
            for (program, io) in cores.iter().zip(bound) {
                p.running[copy].push(program.submit(io)?);
            }
        }
        Ok(Launch { program, copy })
    }

    /// The program on caches of `slots` whose role `pick` wants, and what it takes from the role.
    fn find<T>(&self, slots: u32, pick: impl Fn(Role) -> Option<T>) -> Option<(usize, T)> {
        let on = self.programs.iter().enumerate();
        on.filter(|(_, p)| p.slots == slots)
            .find_map(|(i, p)| Some((i, pick(p.role)?)))
    }

    fn finish(&mut self, run: Launch) -> Result<()> {
        wait(&mut self.programs[run.program].running[run.copy])
    }
}

impl Loaded {
    fn write_inputs(
        &mut self,
        memory: &[Vec<Arc<Tensor>>],
        copy: usize,
        rows: &[(u32, u32)],
    ) -> Result<()> {
        for input in &mut self.inputs {
            for (row, &(slot, position)) in (0..).zip(rows) {
                let (table, file) = (&input.table, &input.file);
                if table
                    .place(file, row, slot, position, &mut input.bytes)
                    .is_none()
                {
                    return device(format!("{} has no entry for {position}", table.file));
                }
            }
            for &t in &input.tensors {
                memory[t][copy].write(0, &input.bytes)?;
            }
        }
        Ok(())
    }
}

/// Waits for every run, and reports the first that failed.
fn wait(runs: &mut Vec<Queued>) -> Result<()> {
    runs.drain(..).map(Queued::wait).fold(Ok(()), Result::and)
}

/// Every slot can need a seal in one step; a decode has one run per step in flight.
fn copies_of(role: Role, slots: u32) -> usize {
    match role {
        Role::Decode => IN_FLIGHT,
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
#[derive(Clone, Copy, PartialEq)]
enum NextId {
    Unknown,
    Known(u32),
    /// What queued step number `.0` samples for it.
    Of(u64),
}

#[derive(Clone, Copy)]
struct Slot {
    /// Leading blocks in their read-only form.
    sealed: u32,
    next: NextId,
}

struct Step {
    number: u64,
    decode: Launch,
    /// What had to run before the decode.
    before: Vec<Launch>,
    /// The slot in row 0 of a one-row run. Otherwise row `i` is slot `i`.
    only: Option<usize>,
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

/// A step's launches before its decode, and the tokens the host still has to write.
#[derive(Default)]
struct Plan {
    before: Vec<Launch>,
    ids: Vec<(usize, u32)>,
}

/// The slots of one chip.
pub struct NeuronEngine {
    set: NeuronPrograms,
    /// Ascending rows. The widest steps every slot.
    rungs: Vec<Rung>,
    caches: Caches,
    solo: Option<Solo>,
    slots: Vec<Slot>,
    steps: VecDeque<Step>,
    submitted: u64,
    /// A failed run leaves the caches and the other cores in an unknown state.
    failed: bool,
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
        let mut rungs = Vec::new();
        for (program, p) in decodes() {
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
        let empty = Slot {
            sealed: 0,
            next: NextId::Unknown,
        };
        let engine = NeuronEngine {
            rungs,
            caches: caches(slots),
            solo,
            slots: vec![empty; slots as usize],
            steps: VecDeque::with_capacity(IN_FLIGHT),
            submitted: 0,
            failed: false,
            set,
        };
        tracing::info!(packet = %dir.display(), context = engine.context(), slots, "trainium engine ready");
        Ok(engine)
    }

    pub fn context(&self) -> u32 {
        self.set.programs[self.rungs[0].program].context
    }

    /// Test only, until there is a prefill program: make `slot` hold an already prefilled prompt of
    /// `position` tokens, its caches from `<dir>/<tensor>.bin` and `next` its next token. The files
    /// are those of the one-slot caches, which the slot then leaves like any other guest.
    pub fn restore_for_test(
        &mut self,
        slot: usize,
        dir: &Path,
        position: u32,
        next: u32,
    ) -> Result<()> {
        let mut plan = Plan::default();
        self.evict(&mut plan)?;
        self.settle(&plan.before)?;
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
        let mut plan = Plan::default();
        self.evict(&mut plan)?;
        if let Some((_, block)) = self.caches.truncate {
            // Nothing is cached past it, so this must change nothing.
            self.truncate(slot, position.next_multiple_of(block), &mut plan)?;
        }
        self.settle(&plan.before)
    }

    /// Forget what `slot` holds from `position` on, a multiple of the block: 0 starts a new sequence. A
    /// prefill that continues there needs it first, or its decodes see the last sequence's blocks.
    fn truncate(&mut self, slot: usize, position: u32, plan: &mut Plan) -> Result<()> {
        if let Some((program, _)) = self.caches.truncate {
            if position < self.context() {
                let run = self.set.launch(program, &[(slot as u32, position)])?;
                plan.before.push(run);
            }
        }
        Ok(())
    }

    /// Move the slot in the one-row caches back to its own row.
    fn evict(&mut self, plan: &mut Plan) -> Result<()> {
        if let Some(solo) = &mut self.solo {
            if let Some(slot) = solo.guest {
                plan.before
                    .push(self.set.launch(solo.leave, &[(slot as u32, 0)])?);
                solo.guest = None;
            }
        }
        Ok(())
    }

    /// Wait until the device has nothing left to run, `also` included. Steps keep their tokens.
    fn settle(&mut self, also: &[Launch]) -> Result<()> {
        for step in &self.steps {
            for run in step.before.iter().chain([&step.decode]) {
                self.set.finish(*run)?;
            }
        }
        also.iter().try_for_each(|run| self.set.finish(*run))
    }

    /// The narrowest rung for `live` slots.
    fn rung(&self, live: usize) -> usize {
        let covers = |r: &Rung| r.rows as usize >= live;
        self.rungs.iter().position(covers).expect("the widest rung")
    }

    fn submit(&mut self, slots: &[SlotStep], rung: Option<usize>) -> Result<()> {
        if self.failed {
            return device("an earlier run failed");
        }
        if slots.len() != self.slots.len() {
            return rejected(format!("{} slots of {}", slots.len(), self.slots.len()));
        }
        if self.steps.len() == IN_FLIGHT {
            return rejected("no step may be queued before the oldest is complete");
        }
        let context = self.context();
        let (mut live, mut first) = (0, 0);
        for (i, s) in slots.iter().enumerate().rev() {
            let SlotStep::Feed { pos, id } = *s else {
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
        self.failed = queued.is_err();
        queued
    }

    fn queue(&mut self, slots: &[SlotStep], rung: usize, first: usize) -> Result<()> {
        let Rung {
            program,
            rows,
            solo,
        } = self.rungs[rung];
        let only = (rows == 1).then_some(first);
        let mut plan = Plan::default();
        if solo {
            let guest = self.solo.as_ref().and_then(|s| s.guest);
            if guest != Some(first) {
                self.evict(&mut plan)?;
                let solo = self.solo.as_mut().expect("a solo rung has its caches");
                plan.before
                    .push(self.set.launch(solo.enter, &[(first as u32, 0)])?);
                solo.guest = Some(first);
            }
        } else {
            let guest = self.solo.as_ref().and_then(|s| s.guest);
            if guest.is_some_and(|g| matches!(slots[g], SlotStep::Feed { .. })) {
                self.evict(&mut plan)?;
            }
        }

        let stepped = only.map_or(0..slots.len(), |slot| slot..slot + 1);
        let mut run = Vec::with_capacity(rows as usize);
        for slot in stepped {
            let row = if solo { 0 } else { slot as u32 };
            let position = match slots[slot] {
                SlotStep::Feed { pos, id } => {
                    self.seal_before(slot, pos, solo, &mut plan)?;
                    let known = id.filter(|id| self.slots[slot].next != NextId::Known(*id));
                    plan.ids.extend(known.map(|id| (slot, id)));
                    self.slots[slot].next = NextId::Of(self.submitted);
                    pos
                }
                SlotStep::Park { pos } => {
                    let pos = pos.min(self.context() - 1);
                    // A guest's own row is stale until it moves back.
                    if self.solo.as_ref().and_then(|s| s.guest) != Some(slot) {
                        self.seal_before(slot, pos, solo, &mut plan)?;
                        self.slots[slot].next = NextId::Unknown;
                    }
                    pos
                }
            };
            run.push((row, position));
        }
        if !plan.ids.is_empty() {
            // Not ordered with queued runs, which update the same tensor.
            self.settle(&plan.before)?;
            let caches = match &self.solo {
                Some(s) if solo => &s.caches,
                _ => &self.caches,
            };
            for &(slot, id) in &plan.ids {
                let at = if solo { 0 } else { slot * 4 };
                for &t in &caches.next_ids {
                    self.set.memory[t][0].write(at, &id.to_le_bytes())?;
                }
            }
        }
        let decode = self.set.launch(program, &run)?;
        self.steps.push_back(Step {
            number: self.submitted,
            decode,
            before: plan.before,
            only,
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
        plan: &mut Plan,
    ) -> Result<()> {
        let caches = match &self.solo {
            Some(s) if solo => &s.caches,
            _ => &self.caches,
        };
        let Some((seal, block)) = caches.seal else {
            return Ok(());
        };
        if let Some(last) = due_seal(&mut self.slots[slot].sealed, position, block)? {
            let row = if solo { 0 } else { slot as u32 };
            plan.before.push(self.set.launch(seal, &[(row, last)])?);
        }
        Ok(())
    }

    fn complete(&mut self, out: &mut [u32]) -> Result<()> {
        let Some(step) = self.steps.pop_front() else {
            return rejected("no step is queued");
        };
        let ids = self.tokens(&step);
        self.failed |= ids.is_err();
        let rows = ids?;
        for (row, id) in rows.chunks_exact(4).enumerate() {
            let id = u32::from_le_bytes([id[0], id[1], id[2], id[3]]);
            let slot = step.only.unwrap_or(row);
            out[slot] = id;
            if self.slots[slot].next == NextId::Of(step.number) {
                self.slots[slot].next = NextId::Known(id);
            }
        }
        Ok(())
    }

    fn tokens(&mut self, step: &Step) -> Result<Box<[u8]>> {
        for run in step.before.iter().chain([&step.decode]) {
            self.set.finish(*run)?;
        }
        let Launch { program, copy } = step.decode;
        let sampled = self.set.programs[program].sampled;
        let sampled = sampled.expect("NeuronPacket::check found it");
        self.set.memory[sampled][copy].read_queued()?.wait()
    }
}

impl crate::serve::cpu_serve::SlotEngine for NeuronEngine {
    /// Empty until packets carry a prefill program.
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        Vec::new()
    }
    fn prefill_slot(&mut self, _slot: usize, _prompt: &[u32]) -> Result<u32> {
        no_prefill()
    }
    fn prefill_slot_chunk(&mut self, _slot: usize, _prompt: &[u32], _ch: Chunk) -> Result<()> {
        no_prefill()
    }
    fn last_token(&self) -> Result<u32> {
        no_prefill()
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
                true => SlotStep::Feed { pos, id: Some(id) },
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
    fn refuses_sampling(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        let cores = self.set.programs[0].stages[0].len();
        format!("trainium cores={cores} slots={}", self.slots.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
