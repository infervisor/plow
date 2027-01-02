//! Trainium engine: runs a [`NeuronPacket`] on one chip. The packet names every tensor, its home core,
//! the bytes each core binds and what the host writes before a run; nothing here knows the model.
//!
//! One thread queues every launch, core by core, and the cores run them in that order. Whatever a slot
//! needs before a run (a seal, a cut) goes into the same queues ahead of it, so
//! nothing waits for the host while steps are in flight.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{Duration, Instant};

use hwspec::aws::isa::PARTITIONS;
use memmap2::Mmap;
use plow_asset::neuron_packet::{
    Binding, Kind, Limit, NeuronPacket, Place, PlacedTensor, Role, Table, TileState, IN_FLIGHT,
    NAN_ID,
};
use plow_asset::tile_program::Io;

use crate::device::neuron::{Bound, Nrt, Program, Queued, Tensor};
use crate::exec::cpu::engine::{Chunk, PackMember};
use crate::obs::bucket::{BucketDemand, Family};
use crate::serve::cpu_serve::{Dropped, First, SlotEngine, SlotStep, NOT_FINITE};
use crate::text::sample::{Draw, SamplingLimit};
use crate::{DeviceErrorInfo, Result, RuntimeError};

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
    File::open(&path)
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

/// What a stage may launch: an executable for any run, and faster ones that read no position from `.0` on,
/// ascending. By core.
struct Code {
    whole: Vec<Arc<Program>>,
    short: Vec<(u32, Vec<Arc<Program>>)>,
}

impl Code {
    /// The fastest that is right for a run which reads no position from `end` on.
    fn until(&self, end: u32) -> &[Arc<Program>] {
        let short = self.short.iter().find(|(reach, _)| end <= *reach);
        short.map_or(&self.whole, |(_, cores)| cores)
    }
}

struct Loaded {
    role: Role,
    rows: u32,
    slots: u32,
    context: u32,
    /// The last position a row can have.
    last: u32,
    limit: Option<Limit>,
    never_drops: bool,
    stages: Vec<Code>,
    /// By copy of the host's tensors, then stage and core.
    bound: Vec<Vec<Vec<Arc<Bound>>>>,
    /// By copy, what is queued and was not waited for, each with the number of its launch.
    running: Vec<Vec<(u64, Queued)>>,
    /// The copy the next run takes.
    turn: usize,
    /// Of a prefill: the milliseconds of a run at the load. Its runs take `slower` times that, as a slow mean.
    ms: f32,
    slower: f32,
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

/// A run with `stages`, of which those from `next` on are not queued yet.
#[derive(Clone, Copy)]
struct Run {
    program: usize,
    copy: usize,
    next: usize,
    stages: usize,
    /// What it reads of the caches ends here.
    end: u32,
}

/// A queued run, or a part of one: its program and the copy of the host's tensors it uses.
#[derive(Clone, Copy)]
struct Launch {
    program: usize,
    copy: usize,
    /// How many of the program's stages it has, without the one that samples in a prefill.
    layers: usize,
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
    /// When this launch started, if the host saw the one before it end.
    start: Option<(u64, Instant)>,
}

/// So many parts of runs are in the mean of how long a prefill takes. At full load a chip reaches its power
/// limit within a minute, and its products then take up to 1.6 times as long.
const PARTS: f32 = 64.0;
/// The other widths follow, so that one which was too slow to run gets its turn once the chip is cool again.
const PARTS_OF_OTHERS: f32 = 8.0 * PARTS;

/// The cores the packet in `dir` runs on, for a server.
pub fn packet_cores(dir: &Path) -> Result<u32> {
    served_cores(&read_packet(dir)?)
}

fn served_cores(packet: &NeuronPacket) -> Result<u32> {
    let prefill = |p: &plow_asset::neuron_packet::Program| matches!(p.role, Role::Prefill { .. });
    match packet.cores {
        0 => device("a packet for 0 cores"),
        _ if !packet.programs.iter().any(prefill) => {
            device("the packet has no prefill program: a server could take no prompt")
        }
        cores => Ok(cores),
    }
}

fn read_packet(dir: &Path) -> Result<NeuronPacket> {
    let path = dir.join("packet.json");
    let text = std::fs::read(&path).map_err(|source| RuntimeError::Io {
        path: path.clone(),
        source,
    })?;
    serde_json::from_slice(&text).map_err(|source| RuntimeError::Json { path, source })
}

impl NeuronPrograms {
    fn load(nrt: &Arc<Nrt>, first: u32, dir: &Path, lost: &Lost) -> Result<Self> {
        let packet = read_packet(dir)?;
        let isa = hwspec::IsaLevel::from_arch_flag(&packet.target).and_then(|l| l.neuron());
        let Some(isa) = isa else {
            return device(format!("{}: not a NeuronCore", packet.target));
        };
        packet.check(isa).map_err(RuntimeError::Device)?;
        if nrt.cores() < first + packet.cores {
            return device(format!(
                "the packet runs on {} cores from core {first} on, {} are visible",
                packet.cores,
                nrt.cores()
            ));
        }

        let mut copies = vec![1; packet.tensors.len()];
        for p in &packet.programs {
            for t in p.uses(&packet.tensors, Kind::is_per_run) {
                copies[t as usize] = p.role.copies(p.slots);
            }
        }
        let mut memory = Vec::with_capacity(packet.tensors.len());
        for (t, copies) in packet.tensors.iter().zip(copies) {
            let copy = |_| nrt.alloc(first + t.home, &t.name, bytes(t)).map(Arc::new);
            memory.push((0..copies).map(copy).collect::<Result<Vec<_>>>()?);
        }
        let initial = upload(dir, &packet, &memory)?;
        if packet
            .programs
            .iter()
            .any(|p| p.stages.iter().any(|s| s.collective))
        {
            meet(nrt, first, packet.cores, lost)?;
        }
        let mut files = HashMap::new();
        let mut slices = HashMap::new();
        let mut programs = Vec::with_capacity(packet.programs.len());
        for p in &packet.programs {
            let mut stages = Vec::with_capacity(p.stages.len());
            for stage in &p.stages {
                let load = |neff: &str| {
                    let neff = map(dir.join(neff))?;
                    on_every_core(packet.cores, |core| {
                        let program = match stage.collective {
                            true => {
                                let cores = packet.cores;
                                lose(lost, nrt.load_ranked(first + core, core, cores, &neff))
                            }
                            false => nrt.load(first + core, &neff),
                        };
                        program.map(Arc::new)
                    })
                };
                let short = stage.short.iter().map(|s| Ok((s.reach, load(&s.neff)?)));
                stages.push(Code {
                    whole: load(&stage.neff)?,
                    short: short.collect::<Result<_>>()?,
                });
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
            let copies = p.role.copies(p.slots);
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
                let expect = table.file_bytes(p.last());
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
                last: p.last(),
                limit: p.limit,
                never_drops: p.never_drops,
                stages,
                running: bound.iter().map(|_| Vec::new()).collect(),
                bound,
                turn: 0,
                ms: 0.0,
                slower: 1.0,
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
            start: None,
        };
        set.warm_up()?;
        Ok(set)
    }

    /// Run everything once: the first launch sets up the program on the device and, if it runs across
    /// cores, waits for its peers, so each core needs its own thread. Then clear what the runs wrote.
    fn warm_up(&mut self) -> Result<()> {
        self.clear_state()?;
        for p in &mut self.programs {
            let rows = warm_rows(p.rows, p.slots);
            p.write_inputs(&self.memory, 0, &rows)?;
            p.write_tiles(&self.tensors, &self.memory, 0, &rows, &[])?;
            p.write_draws(&self.memory, 0, &vec![Draw::GREEDY; rows.len()])?;
            let codes = p.stages.iter().zip(&p.bound[0]).flat_map(|(code, bound)| {
                let short = code.short.iter().map(|(_, cores)| cores);
                short.chain([&code.whole]).map(move |cores| (cores, bound))
            });
            for (programs, bound) in codes {
                let execute = |core| programs[core as usize].execute(&bound[core as usize]);
                on_every_core(programs.len() as u32, execute)?;
            }
            if let Some(t) = p.sampled {
                let (ids, _) = ids_of(&self.memory[t][0].read_queued()?.wait()?, p.limit);
                if ids.contains(&NOT_FINITE) {
                    return device("a program computed NaN before there was a prompt");
                }
            }
        }
        for program in 0..self.programs.len() {
            let Loaded {
                role, rows, slots, ..
            } = self.programs[program];
            if !matches!(role, Role::Prefill { .. }) {
                continue;
            }
            let rows = warm_rows(rows, slots);
            let mut least = f32::INFINITY;
            for _ in 0..3 {
                let mut run = self.begin(program, &rows, &[], &vec![Draw::GREEDY; rows.len()])?;
                let start = Instant::now();
                let run = self.go_on(&mut run, usize::MAX)?;
                self.finish(run)?;
                least = least.min(start.elapsed().as_secs_f32() * 1e3);
            }
            self.programs[program].ms = least;
        }
        self.clear_state()
    }

    fn clear_state(&self) -> Result<()> {
        for (i, t) in self.tensors.iter().enumerate() {
            match t.kind {
                Kind::State | Kind::Scratch | Kind::Shared | Kind::NextToken => {
                    self.memory[i][0].zero()?
                }
                Kind::StateFrom { .. } => self.memory[i][0].write(0, &self.initial[&i])?,
                Kind::Weight { .. } | Kind::Copies | Kind::Sampled | Kind::Dropped => {}
                Kind::ByPosition(_) | Kind::Tokens | Kind::TilePairs { .. } | Kind::Draw { .. } => {
                }
            }
        }
        Ok(())
    }

    /// Queue `program` for one row.
    fn launch_row(&mut self, program: usize, slot: u32, position: u32) -> Result<Launch> {
        self.launch(program, &[Place::row(slot, position)], &[])
    }

    fn launch(&mut self, program: usize, rows: &[Place], draws: &[Draw]) -> Result<Launch> {
        let mut run = self.begin(program, rows, &[], draws)?;
        self.go_on(&mut run, usize::MAX)
    }

    /// Make `program` ready for `rows`, which for a prefill are tiles with their `tokens`. `draws`: one per
    /// row, if the program samples.
    fn begin(
        &mut self,
        program: usize,
        rows: &[Place],
        tokens: &[(usize, &[u32])],
        draws: &[Draw],
    ) -> Result<Run> {
        let p = &mut self.programs[program];
        if let Some(row) = misplaced(rows, p.slots, p.last) {
            let (role, slots, last) = (p.role, p.slots, p.last);
            return device(format!("{role:?}: {row:?} on {slots} slots up to {last}"));
        }
        let copy = p.turn;
        p.turn = (copy + 1) % p.bound.len();
        wait(&mut p.running[copy], u64::MAX)?;
        p.write_inputs(&self.memory, copy, rows)?;
        p.write_tiles(&self.tensors, &self.memory, copy, rows, tokens)?;
        p.write_draws(&self.memory, copy, draws)?;
        let stages = match p.role {
            Role::Prefill { .. } if !rows.iter().any(ends_prompt) => p.stages.len() - 1,
            _ => p.stages.len(),
        };
        let end = match p.role {
            Role::Prefill { block } => read_until(rows, block),
            _ => p.context,
        };
        Ok(Run {
            program,
            copy,
            next: 0,
            stages,
            end,
        })
    }

    /// Queue the next `stages` of `run`. The last one of a program is not worth a part of its own: it goes
    /// with the one before.
    fn go_on(&mut self, run: &mut Run, stages: usize) -> Result<Launch> {
        self.launches += 1;
        let (number, p) = (self.launches, &mut self.programs[run.program]);
        let to = run.next.saturating_add(stages);
        let last = p.stages.len() - 1;
        let to = match to < last {
            true => to,
            false => run.stages,
        };
        let queued = p.stages.iter().zip(&p.bound[run.copy]);
        for (code, bound) in queued.take(to).skip(run.next) {
            for (program, io) in code.until(run.end).iter().zip(bound) {
                p.running[run.copy].push((number, program.submit(io)?));
            }
        }
        let layers = to.min(last) - run.next;
        run.next = to;
        Ok(Launch {
            program: run.program,
            copy: run.copy,
            layers,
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
        let p = &mut self.programs[run.program];
        let queued = &mut p.running[run.copy];
        let Some((_, last)) = queued.iter().rfind(|q| q.0 <= run.number) else {
            return Ok(());
        };
        let runs = !last.is_done()?;
        wait(queued, run.number)?;
        let end = runs.then(Instant::now);
        // If the next one waits behind it, that starts now.
        let next = end.filter(|_| self.launches > run.number);
        let start = std::mem::replace(&mut self.start, next.map(|at| (run.number + 1, at)));
        if let (Some(end), Some((number, start))) = (end, start) {
            if number == run.number && p.ms > 0.0 {
                let whole = (p.stages.len() - 1) as f32 / run.layers as f32;
                let slower = (end - start).as_secs_f32() * 1e3 * whole / p.ms;
                for (i, p) in self.programs.iter_mut().enumerate() {
                    let parts = match i == run.program {
                        true => PARTS,
                        false => PARTS_OF_OTHERS,
                    };
                    p.slower += (slower - p.slower) / parts;
                }
            }
        }
        Ok(())
    }

    /// What `run` sampled, once it is done: see [`ids_of`].
    fn sampled(&mut self, run: Launch) -> Result<(Vec<u32>, Option<u32>)> {
        let p = &self.programs[run.program];
        let t = p.sampled.expect("NeuronPacket::check found it");
        let limit = p.limit;
        Ok(ids_of(&self.read(run, t)?, limit))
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
            let Kind::TilePairs {
                seen,
                hidden,
                group,
            } = tensors[t].kind
            else {
                unreachable!("filtered at load");
            };
            let groups = tiles.chunks(group.unwrap_or(self.rows) as usize);
            let values = (groups.flat_map(tile_pairs)).map(|sees| if sees { seen } else { hidden });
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

/// Rows to run a program with before there is a sequence. A prefill can have more tiles than slots.
fn warm_rows(rows: u32, slots: u32) -> Vec<Place> {
    (0..rows).map(|row| Place::row(row % slots, 0)).collect()
}

/// The first token of `slot`'s prompt. The others stay for who asks for them.
fn take_first(firsts: &mut Vec<(usize, First)>, slot: usize) -> Option<First> {
    let at = firsts.iter().position(|f| f.0 == slot)?;
    Some(firsts.remove(at).1)
}

/// A cache skips a write past its end without an error.
fn misplaced(rows: &[Place], slots: u32, last: u32) -> Option<&Place> {
    let fits = |r: &&Place| r.slot < slots && r.first <= r.last && r.last <= last;
    rows.iter().find(|r| !fits(r))
}

fn ends_prompt(t: &Place) -> bool {
    matches!(t.state, TileState::FullEnd | TileState::Open)
}

/// The end of the last block that a prefill of `tiles` may read.
fn read_until(tiles: &[Place], block: u32) -> u32 {
    let used = tiles.iter().filter(|t| t.state != TileState::Unused);
    used.map(|t| t.first + block).max().unwrap_or(0)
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

/// The ids a run put in its `Sampled` tensor, [`NOT_FINITE`] for a row of NaN, and how many experts it
/// needed if that is more than its program has: then it has to run again.
fn ids_of(sampled: &[u8], limit: Option<Limit>) -> (Vec<u32>, Option<u32>) {
    let mut ids = words(sampled);
    let over = limit.and_then(|limit| {
        let needed = ids.pop().expect("NeuronPacket::check sized it");
        (needed > limit.most).then_some(needed)
    });
    for id in ids.iter_mut().filter(|id| **id >= NAN_ID) {
        *id = NOT_FINITE;
    }
    (ids, over)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.chunks_exact(4);
    words
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Waits for what launch `number` and the ones before it queued, and reports the first that failed.
fn wait(queued: &mut Vec<(u64, Queued)>, number: u64) -> Result<()> {
    let done = queued.partition_point(|q| q.0 <= number);
    let done = queued.drain(..done).map(|(_, run)| run.wait());
    done.fold(Ok(()), Result::and)
}

fn bytes(t: &PlacedTensor) -> usize {
    t.bytes().expect("NeuronPacket::check sized it") as usize
}

fn join<T>(thread: std::thread::ScopedJoinHandle<'_, Result<T>>) -> Result<T> {
    thread
        .join()
        .unwrap_or_else(|_| device("a core's thread panicked"))
}

/// Run `f` for each core on a thread of its own. None starts before all are there: they wait for each other.
fn on_every_core<T: Send>(cores: u32, f: impl Fn(u32) -> Result<T> + Sync) -> Result<Vec<T>> {
    let (f, all) = (&f, &OnceLock::new());
    std::thread::scope(|s| {
        let start = |core| {
            let run = move || match *all.wait() {
                true => f(core),
                false => device("its peers have no threads"),
            };
            std::thread::Builder::new().spawn_scoped(s, run)
        };
        let threads: std::io::Result<Vec<_>> = (0..cores).map(start).collect();
        all.get_or_init(|| threads.is_ok());
        let threads = threads.map_err(|e| {
            RuntimeError::Device(format!("a thread for each of {cores} cores: {e}"))
        })?;
        threads.into_iter().map(join).collect()
    })
}

/// The first core that failed while others may wait for it inside libnrt, where nothing ends them.
type Lost = OnceLock<(Instant, DeviceErrorInfo)>;

fn lose<T>(lost: &Lost, done: Result<T>) -> Result<T> {
    done.inspect_err(|e| {
        let _ = lost.set((Instant::now(), fatal(e)));
    })
}

/// Connect the cores of a group.
fn meet(nrt: &Nrt, first: u32, cores: u32, lost: &Lost) -> Result<()> {
    let _alone = nrt.meeting();
    let meet = |core| lose(lost, nrt.meet(first + core, core, cores));
    on_every_core(cores, meet).map(drop)
}

/// The peers of a core that failed have this long to fail too.
const GRACE: Duration = Duration::from_secs(10);
/// Most of a start is to read the weights, and a disk may be slow.
const START: Duration = Duration::from_secs(30 * 60);

/// Run `load`, and give up when it can no longer end. Its threads then stay in libnrt until the process ends,
/// and no other start can work before.
fn start<T: Send + 'static>(
    nrt: &Arc<Nrt>,
    (grace, limit): (Duration, Duration),
    load: impl FnOnce(&Lost) -> Result<T> + Send + 'static,
) -> Result<T> {
    let fault = |info: &DeviceErrorInfo| Err(RuntimeError::DeviceFault { info: info.clone() });
    if let Some(info) = nrt.stuck.get() {
        return fault(info);
    }
    let (began, lost) = (Instant::now(), Arc::new(Lost::new()));
    let (done, loaded) = mpsc::channel();
    let run = {
        let lost = lost.clone();
        move || drop(done.send(load(&lost)))
    };
    let thread = std::thread::Builder::new().name("neuron-load".into());
    let thread = thread.spawn(run);
    thread.map_err(|e| RuntimeError::Device(format!("a thread to load with: {e}")))?;
    let late = || DeviceErrorInfo {
        operation: "neuron engine".into(),
        code: -1,
        name: format!("not loaded after {} s", limit.as_secs()),
        fatal: true,
    };
    loop {
        match loaded.recv_timeout(Duration::from_millis(100).min(grace)) {
            Ok(loaded) => return loaded,
            Err(mpsc::RecvTimeoutError::Disconnected) => return device("the load panicked"),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        let lost = lost.get().filter(|(at, _)| at.elapsed() > grace);
        let why = lost.map(|(_, info)| info.clone());
        if let Some(info) = why.or_else(|| (began.elapsed() > limit).then(late)) {
            tracing::error!(%info, "a start hangs: this process has to end before another");
            let _ = nrt.stuck.set(info);
        }
        // Or a start beside this one is.
        if let Some(info) = nrt.stuck.get() {
            return fault(info);
        }
    }
}

/// Weights are read in parts of this size. To send mapped files takes a third longer with four chips at once.
const READ: usize = 4 << 20;

/// Write the weights, one thread per home core. Returns what caches start from.
fn upload(
    dir: &Path,
    packet: &NeuronPacket,
    memory: &[Vec<Arc<Tensor>>],
) -> Result<HashMap<usize, Mmap>> {
    let kept = on_every_core(packet.cores, |core| {
        let mut kept = Vec::new();
        let mut buffer = vec![0; READ];
        for (i, t) in packet.tensors.iter().enumerate() {
            let (Kind::Weight { file: name } | Kind::StateFrom { file: name }) = &t.kind else {
                continue;
            };
            if t.home != core {
                continue;
            }
            let path = dir.join(name);
            let failed = |source| RuntimeError::Io {
                path: path.clone(),
                source,
            };
            let mut file = File::open(&path).map_err(failed)?;
            let (len, expect) = (file.metadata().map_err(failed)?.len(), bytes(t));
            if len != expect as u64 {
                return device(format!("{name}: {len} bytes, not {expect}"));
            }
            if matches!(t.kind, Kind::StateFrom { .. }) {
                kept.push((i, map(path)?));
                continue;
            }
            for at in (0..expect).step_by(READ) {
                let part = &mut buffer[..READ.min(expect - at)];
                file.read_exact(part).map_err(failed)?;
                memory[i][0].write(at, part)?;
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

struct Rung {
    program: usize,
    rows: u32,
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

/// A program that fills the caches of all slots, `tiles` blocks of prompts a run.
#[derive(Clone, Copy)]
struct Prefill {
    program: usize,
    tiles: u32,
    block: u32,
    never_drops: bool,
}

/// The narrowest of `prefills`, which are ascending, that holds `tiles`, or the widest.
fn narrowest(prefills: &[Prefill], tiles: usize) -> Option<Prefill> {
    let holds = |p: &&Prefill| p.tiles as usize >= tiles;
    prefills.iter().find(holds).or(prefills.last()).copied()
}

/// Of each number of blocks, the cheapest way to get them in: its milliseconds, and its widest run.
/// `forms`: the tiles and milliseconds of each.
fn cheapest(forms: impl Iterator<Item = (u32, f32)> + Clone, ways: &mut [(f32, u32)]) {
    for blocks in 1..ways.len() {
        let way =
            |(tiles, ms): (u32, f32)| (ms + ways[blocks.saturating_sub(tiles as usize)].0, tiles);
        let less = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1));
        ways[blocks] = forms.clone().map(way).min_by(less).unwrap_or_default();
    }
}

/// How many of the oldest runs to read before `program` uses `copy` of its tensors again. Programs count
/// their copies apart, so a run of another one may be older.
fn read_first(prefilled: &VecDeque<Prefilled>, program: usize, copy: usize) -> usize {
    let holds = |p: &Prefilled| (p.run.program, p.run.copy) == (program, copy);
    prefilled.iter().rposition(holds).map_or(0, |at| at + 1)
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

/// The programs that copy a slot's whole blocks to one of `entries` places, and back.
#[derive(Clone, Copy)]
struct Store {
    save: usize,
    load: usize,
    entries: u32,
    block: u32,
}

/// A queued prefill that ends prompts or counts dropped rows, until it is read.
struct Prefilled {
    run: Launch,
    /// By row of the run.
    tiles: Vec<(usize, Place)>,
}

/// A prefill run until all its stages are queued.
struct UnderWay {
    run: Run,
    tiles: Vec<Place>,
    /// Its last two parts that are.
    parts: [Option<Launch>; 2],
}

/// The runs up to `number` that may not have been waited for: those of the steps, and those that no step has
/// taken over.
fn queued_until(steps: &VecDeque<Step>, pending: &[Launch], number: u64) -> Vec<Launch> {
    let taken = steps
        .iter()
        .flat_map(|s| s.before.iter().chain([&s.decode]));
    let all = taken.chain(pending);
    all.filter(|r| r.number <= number).copied().collect()
}

/// The slots of one chip.
pub struct NeuronEngine {
    set: NeuronPrograms,
    /// Ascending rows. The widest steps every slot.
    rungs: Vec<Rung>,
    caches: Caches,
    /// Ascending tiles, all of the same block.
    prefills: Vec<Prefill>,
    /// By the number of blocks that wait: [`cheapest`].
    ways: Vec<(f32, u32)>,
    store: Option<Store>,
    /// The place of the store that holds a slot without a prompt, to clean others with.
    empty: Option<u32>,
    slots: Vec<Slot>,
    /// Queued since the last step.
    pending: Vec<Launch>,
    /// How many stages of the widest prefill may come between two steps.
    stages: usize,
    under_way: Option<UnderWay>,
    /// Copies of slots that are in it, each with its place. They come behind it.
    saves: Vec<(u32, u32)>,
    /// In the order in which they end.
    prefilled: VecDeque<Prefilled>,
    /// What was read of them early, as a later prefill took the place of their result.
    firsts: Vec<(usize, First)>,
    /// By slot, the blocks of its prompt that have to run again.
    dropped: Vec<Dropped>,
    /// Runs of the widest prefill that dropped rows.
    refused: u64,
    /// By slot, until its next first token: its prompt starts over. Only the widest prefill has room for any block
    /// that is alone in a run.
    again: Vec<bool>,
    /// By slot, for the first token of its prompt.
    first_draws: Vec<Draw>,
    steps: VecDeque<Step>,
    submitted: u64,
    /// Steps that needed more than their program has, and ran again.
    reruns: u64,
    /// The rows that the last complete step was fed.
    stepped: usize,
    buckets: Arc<BucketDemand>,
    /// The first run that failed. It leaves the caches and the other cores in an unknown state.
    failed: Option<DeviceErrorInfo>,
}

impl NeuronEngine {
    /// On the chip whose cores start at logical core `first`.
    pub fn load(nrt: &Arc<Nrt>, first: u32, dir: &Path) -> Result<Self> {
        let (on, dir) = (nrt.clone(), dir.to_path_buf());
        start(nrt, (GRACE, START), move |lost| {
            NeuronEngine::load_on(&on, first, &dir, lost)
        })
    }

    fn load_on(nrt: &Arc<Nrt>, first: u32, dir: &Path, lost: &Lost) -> Result<Self> {
        let set = NeuronPrograms::load(nrt, first, dir, lost)?;
        let decodes = || {
            let all = set.programs.iter().enumerate();
            all.filter(|(_, p)| p.role == Role::Decode)
        };
        let Some(slots) = decodes().map(|(_, p)| p.slots).max() else {
            return device("the packet has no decode program");
        };
        let caches = Caches {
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
            if p.slots != slots {
                let (rows, held) = (p.rows, p.slots);
                return device(format!("a rung of {rows} rows on {held} of {slots} slots"));
            }
            rungs.push(Rung {
                program,
                rows: p.rows,
            });
        }
        rungs.sort_by_key(|r| r.rows);
        if rungs.last().is_none_or(|r| r.rows != slots) {
            return device(format!("no rung steps all {slots} slots"));
        }
        let on_slots = set.programs.iter().enumerate();
        let prefills = on_slots.filter(|(_, p)| p.slots == slots);
        let prefills = prefills.filter_map(|(program, p)| match p.role {
            Role::Prefill { block } => Some(Prefill {
                program,
                tiles: p.rows,
                block,
                never_drops: p.never_drops,
            }),
            _ => None,
        });
        let mut prefills: Vec<_> = prefills.collect();
        prefills.sort_by_key(|p| p.tiles);
        let save = set.find(slots, |role| match role {
            Role::Save { entries } => Some(entries),
            _ => None,
        });
        let load = set.find(slots, |role| match role {
            Role::Load { entries } => Some(entries),
            _ => None,
        });
        let store = match (save, load, prefills.last()) {
            (None, None, _) | (_, _, None) => None,
            (Some((save, entries)), Some((load, same)), Some(&Prefill { block, .. }))
                if entries == same =>
            {
                Some(Store {
                    save,
                    load,
                    entries,
                    block,
                })
            }
            _ => return device("the packet's save, load and prefill do not go together"),
        };
        let most = prefills.last().map_or(0, |p| p.tiles as usize);
        let mut engine = NeuronEngine {
            rungs,
            caches,
            ways: vec![(0.0, 0); most + 1],
            prefills,
            store,
            empty: None,
            slots: vec![Slot::EMPTY; slots as usize],
            pending: Vec::new(),
            stages: usize::MAX,
            under_way: None,
            saves: Vec::with_capacity(slots as usize),
            prefilled: VecDeque::new(),
            firsts: Vec::new(),
            dropped: (0..slots).map(|_| Dropped::default()).collect(),
            refused: 0,
            again: vec![false; slots as usize],
            first_draws: vec![Draw::GREEDY; slots as usize],
            steps: VecDeque::with_capacity(IN_FLIGHT),
            submitted: 0,
            reruns: 0,
            stepped: 0,
            buckets: Arc::default(),
            failed: None,
            set,
        };
        engine.keep_empty()?;
        engine.weigh();
        for p in &engine.prefills {
            let ms = engine.set.programs[p.program].ms;
            tracing::info!(blocks = p.tiles, ms, "a prefill run takes");
        }
        tracing::info!(packet = %dir.display(), core = first, context = engine.context(), slots, "trainium engine ready");
        Ok(engine)
    }

    /// From now on so many stages of the widest prefill may come between two steps, 0: all.
    pub fn split_prefill(&mut self, stages: u32) {
        self.stages = match stages {
            0 => usize::MAX,
            n => n as usize,
        };
    }

    /// What a run of each width is worth now.
    fn weigh(&mut self) {
        let ms = |p: &Prefill| {
            let of = &self.set.programs[p.program];
            (p.tiles, of.ms * of.slower)
        };
        cheapest(self.prefills.iter().map(ms), &mut self.ways);
    }

    fn keep_empty(&mut self) -> Result<()> {
        let Some(store) = self.store.filter(|s| s.entries > 1) else {
            return Ok(());
        };
        let place = store.entries - 1;
        let run = self.set.launch_row(store.save, 0, place)?;
        self.set.finish(run)?;
        self.empty = Some(place);
        Ok(())
    }

    /// A row of NaN costs its own request if its slot can be cleaned, and the engine if not.
    fn check(&self, ids: &[u32]) -> Result<()> {
        match ids.iter().position(|id| *id == NOT_FINITE) {
            Some(row) if self.empty.is_none() => device(format!("row {row} of a run computed NaN")),
            _ => Ok(()),
        }
    }

    pub fn reruns(&self) -> u64 {
        self.reruns
    }

    pub fn context(&self) -> u32 {
        self.set.programs[self.rungs[0].program].context
    }

    /// Test only: fill the caches from `<dir>/<tensor>.bin`. `prompts` are the slots they are of, each with
    /// its number of tokens and its next one.
    pub fn restore_for_test(&mut self, dir: &Path, prompts: &[(usize, u32, u32)]) -> Result<()> {
        self.settle(&[])?;
        for (t, copies) in self.set.tensors.iter().zip(&self.set.memory) {
            if t.kind.is_state() {
                let file = map(dir.join(format!("{}.bin", t.name)))?;
                if file.len() != copies[0].bytes() {
                    return device(format!("{}: {} bytes", t.name, file.len()));
                }
                copies[0].write(0, &file)?;
            }
        }
        self.slots.fill(Slot::EMPTY);
        for &(slot, position, next) in prompts {
            for &t in &self.caches.next_ids {
                self.set.memory[t][0].write(slot * 4, &next.to_le_bytes())?;
            }
            self.slots[slot] = Slot {
                sealed: self.caches.seal.map_or(0, |(_, block)| position / block),
                next: NextId::Known(next),
            };
        }
        Ok(())
    }

    /// Test only: from now on every step of a limited program runs again on the one without a limit. Returns
    /// how many are limited.
    pub fn rerun_for_test(&mut self) -> usize {
        let limits = self
            .set
            .programs
            .iter_mut()
            .filter_map(|p| p.limit.as_mut());
        limits.map(|limit| limit.most = 0).count()
    }

    /// Test only: the bytes of a copy, by tensor.
    pub fn copy_for_test(&mut self, place: usize) -> Result<Vec<(String, Vec<u8>)>> {
        self.settle(&[])?;
        let entries = self.store.map_or(0, |s| s.entries as usize);
        if place >= entries {
            return rejected(format!("no copy {place} of {entries}"));
        }
        let memory = self.set.tensors.iter().zip(&self.set.memory);
        let copies = memory.filter(|(t, _)| t.kind == Kind::Copies);
        let read = copies.map(|(t, m)| {
            let bytes = m[0].bytes() / entries;
            let mut out = vec![0; bytes];
            m[0].read(place * bytes, &mut out)?;
            Ok((t.name.clone(), out))
        });
        read.collect()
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

    /// Before a run, other than a step, that touches `slot`. The steps in flight may have to run again, and
    /// must find what they read and wrote there untouched, so wait for them and see. And a prefill that is
    /// under way there has to end before.
    fn verify(&mut self, slot: usize) -> Result<()> {
        if self.holds(slot) {
            self.queue_stages(usize::MAX)?;
        }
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
        self.check(&ids)?;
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
        let rows = self.steps[i].rows.clone();
        self.write_ids(&rows)?;
        self.launch(program, &rows)
    }

    /// Give the device the tokens that the host knows. Not ordered with queued runs, which update the same
    /// tensor.
    fn write_ids(&self, rows: &[Row]) -> Result<()> {
        for row in rows {
            let Some(NextId::Known(id)) = row.fed.map(|f| f.id) else {
                continue;
            };
            for &t in &self.caches.next_ids {
                self.set.memory[t][0].write(row.slot * 4, &id.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn launch(&mut self, program: usize, rows: &[Row]) -> Result<Launch> {
        let row = |r: &Row| Place::row(r.slot as u32, r.position);
        let draw = |r: &Row| r.fed.map_or(Draw::GREEDY, |f| f.draw);
        let draws: Vec<_> = rows.iter().map(draw).collect();
        let rows: Vec<_> = rows.iter().map(row).collect();
        self.set.launch(program, &rows, &draws)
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

    /// The prefill for a run of `members`.
    fn form(&self, members: &[PackMember<'_>]) -> Option<Prefill> {
        let widest = *self.prefills.last()?;
        let blocks = |m: &PackMember<'_>| m.rows.len().div_ceil(widest.block as usize);
        let tiles = members.iter().map(blocks).sum();
        match members.iter().any(|m| self.again[m.slot]) {
            true if widest.never_drops || tiles == 1 => Some(widest),
            _ => narrowest(&self.prefills, tiles),
        }
    }

    /// Queue a run with a part of each member's prompt.
    fn prefill(&mut self, members: &[PackMember<'_>]) -> Result<()> {
        let Some(p) = self.form(members) else {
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

    /// Wait for what the next run of `p` cannot be queued before.
    fn make_way(&mut self, p: Prefill) -> Result<()> {
        // A run's stages hand each other what every run of the program writes to the same place.
        if self.prefills.last().map(|w| w.program) == Some(p.program) {
            self.queue_stages(usize::MAX)?;
        }
        let next = self.set.programs[p.program].turn;
        for _ in 0..read_first(&self.prefilled, p.program, next) {
            self.read_prefilled()?;
        }
        Ok(())
    }

    fn queue_prefill(
        &mut self,
        members: &[PackMember<'_>],
        p: Prefill,
        tiles: &[(Place, &[u32])],
    ) -> Result<()> {
        self.make_way(p)?;
        let widest = self.prefills.last().map(|w| w.program) == Some(p.program);
        let mut before = Vec::new();
        for m in members {
            self.verify(m.slot)?;
            if m.c0 > 0 {
                continue;
            }
            self.vacate(m.slot);
            self.truncate(m.slot, 0, &mut before)?;
        }
        let mut rows: Vec<_> = tiles.iter().map(|t| t.0).collect();
        fill_up(&mut rows, p.tiles);
        let tokens: Vec<_> = tiles.iter().map(|t| t.1).enumerate().collect();
        let draw = |t: &Place| match ends_prompt(t) {
            true => self.first_draws[t.slot as usize],
            false => Draw::GREEDY,
        };
        let draws: Vec<_> = rows.iter().map(draw).collect();
        let run = self.set.begin(p.program, &rows, &tokens, &draws)?;
        self.pending.append(&mut before);
        let rows_of = |tiles: usize| tiles * p.block as usize;
        let (live, all) = (rows_of(tiles.len()), rows_of(p.tiles as usize));
        self.buckets.record(Family::Prefill, live, all, None);
        for m in members {
            let end = m.c0 + m.rows.len() as u32;
            self.slots[m.slot] = Slot {
                sealed: end / p.block,
                next: NextId::Unknown,
            };
        }
        let (tiles, parts) = (rows, [None; 2]);
        let part = UnderWay { run, tiles, parts };
        self.weigh();
        if widest {
            self.under_way = self.queue_part(part, self.stages)?;
        } else {
            self.queue_part(part, usize::MAX)?;
        }
        Ok(())
    }

    /// Queue the next `stages` of a run, which is given back if it has more.
    fn queue_part(&mut self, mut part: UnderWay, stages: usize) -> Result<Option<UnderWay>> {
        let run = self.set.go_on(&mut part.run, stages)?;
        self.pending.push(run);
        part.parts = [part.parts[1], Some(run)];
        if part.run.next < part.run.stages {
            return Ok(Some(part));
        }
        let ends = part.tiles.iter().filter(|t| ends_prompt(t));
        for slot in ends.map(|t| t.slot as usize) {
            self.slots[slot].next = NextId::First(run.number);
        }
        let counts = self.set.programs[run.program].dropped.is_some();
        if counts || part.tiles.iter().any(ends_prompt) {
            let used = |(_, t): &(usize, Place)| t.state != TileState::Unused;
            let tiles = part.tiles.into_iter().enumerate().filter(used).collect();
            self.prefilled.push_back(Prefilled { run, tiles });
        }
        Ok(None)
    }

    /// Queue the next `stages` of the prefill that is under way, and behind the last of them the copies.
    fn queue_stages(&mut self, stages: usize) -> Result<()> {
        let Some(part) = self.under_way.take() else {
            return Ok(());
        };
        self.under_way = self.queue_part(part, stages)?;
        if self.under_way.is_none() {
            while let Some((slot, place)) = self.saves.pop() {
                self.queue_save(slot, place)?;
            }
        }
        Ok(())
    }

    fn queue_save(&mut self, slot: u32, place: u32) -> Result<()> {
        let store = self.store.expect("a place to copy to");
        let run = self.set.launch_row(store.save, slot, place)?;
        self.pending.push(run);
        Ok(())
    }

    /// Drop what is left of `slot`'s last prompt. Nobody reads its tokens any more.
    fn vacate(&mut self, slot: usize) {
        self.firsts.retain(|f| f.0 != slot);
        self.dropped[slot] = Dropped::default();
        for p in &mut self.prefilled {
            p.tiles.retain(|(_, t)| t.slot as usize != slot);
        }
    }

    fn queue_load(&mut self, store: Store, place: usize, slot: usize, rows: u32) -> Result<()> {
        self.verify(slot)?;
        self.vacate(slot);
        let run = (self.set).launch_row(store.load, slot as u32, place as u32)?;
        self.pending.push(run);
        self.slots[slot] = Slot {
            sealed: rows / store.block,
            next: NextId::Unknown,
        };
        Ok(())
    }

    /// Wait for the oldest of them. A prompt's first token counts only if none of its tiles dropped rows.
    fn read_prefilled(&mut self) -> Result<()> {
        let Some(Prefilled { run, tiles }) = self.prefilled.pop_front() else {
            return Ok(());
        };
        let widest = *self.prefills.last().expect("it ran");
        let ends = tiles.iter().any(|(_, t)| ends_prompt(t));
        // A first token is only as good as every run up to it, and a queued step may have taken them over.
        let mut earlier = queued_until(&self.steps, &self.pending, run.number).into_iter();
        let finished = earlier.try_for_each(|run| self.set.finish(run));
        self.latch(finished)?;
        self.pending.retain(|r| r.number > run.number);
        let read = self.set.prefilled(run, ends);
        let (ids, dropped) = self.latch(read)?;
        let checked = self.check(&ids);
        self.latch(checked)?;
        let wide = run.program == widest.program;
        self.refused += u64::from(wide && dropped.iter().any(|&rows| rows > 0));
        // With all its blocks of that run, since the next one as wide may have no room for others of them.
        let narrows = wide && !widest.never_drops && self.prefills.len() > 1 && tiles.len() > 1;
        let drops = |row: usize| dropped.get(row).is_some_and(|&rows| rows > 0);
        let refused = tiles.iter().filter(|(row, _)| narrows && drops(*row));
        let refused: Vec<_> = refused.map(|(_, t)| t.slot).collect();
        for (row, tile) in tiles {
            let (slot, block) = (tile.slot as usize, tile.first / widest.block);
            if refused.contains(&tile.slot) {
                self.dropped[slot].narrow.push(block);
            } else if drops(row) {
                self.dropped[slot].lone.push(block);
            }
            if !ends_prompt(&tile) {
                continue;
            }
            self.learn(slot, NextId::First(run.number), ids[row]);
            let dropped = std::mem::take(&mut self.dropped[slot]);
            let first = match ids[row] {
                NOT_FINITE => First::NotFinite,
                id if dropped == Dropped::default() => First::Token(id),
                _ => First::Dropped(dropped),
            };
            self.again[slot] = !matches!(first, First::Token(_));
            self.firsts.push((slot, first));
        }
        Ok(())
    }

    /// Wait for every prefill that ends a prompt.
    fn read_firsts(&mut self) -> Result<()> {
        let ends = |p: &Prefilled| p.tiles.iter().any(|(_, t)| ends_prompt(t));
        while self.prefilled.iter().any(ends) {
            self.read_prefilled()?;
        }
        Ok(())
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
        let mut live = 0;
        for (i, s) in slots.iter().enumerate() {
            let SlotStep::Feed { pos, id, .. } = *s else {
                continue;
            };
            live += 1;
            if pos >= context {
                return Err(RuntimeError::ContextLength(format!(
                    "slot {i} at position {pos} of {context}"
                )));
            }
            if self.holds(i) || id.is_none() && self.slots[i].next == NextId::Unknown {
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
        let queued = self.queue(slots, rung);
        self.latch(queued)
    }

    fn queue(&mut self, slots: &[SlotStep], rung: usize) -> Result<()> {
        let Rung { program, rows } = self.rungs[rung];
        let mut before = std::mem::take(&mut self.pending);
        // A run with a row for every slot has them in order. In a narrower one the spare rows name slot 0.
        let every = rows as usize == slots.len();
        let fed = |slot: &usize| matches!(slots[*slot], SlotStep::Feed { .. });
        let stepped = (0..slots.len()).filter(|slot| every || fed(slot));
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
            self.seal_before(slot, pos, &mut before)?;
            let held = std::mem::replace(&mut self.slots[slot].next, NextId::Of(self.submitted));
            let id = id.map_or(held, NextId::Known);
            unwritten |= id != held;
            run.push(Row {
                slot,
                position: pos,
                fed: Some(Fed { id, draw }),
            });
        }
        run.resize(
            rows as usize,
            Row {
                slot: 0,
                position: self.context(),
                fed: None,
            },
        );
        if unwritten {
            self.settle(&before)?;
            self.write_ids(&run)?;
        }
        // A seal comes after a step that fills a block. It would wait to know that the step is right, so run
        // the program that always is.
        let block = self.caches.seal.map(|(_, block)| block);
        let fills =
            |r: &Row| r.fed.is_some() && block.is_some_and(|b| (r.position + 1).is_multiple_of(b));
        let exact = self.set.programs[program].limit.map(|l| l.exact as usize);
        let program = exact.filter(|_| run.iter().any(fills)).unwrap_or(program);
        let decode = self.launch(program, &run)?;
        self.steps.push_back(Step {
            number: self.submitted,
            decode,
            before,
            rows: run,
            ids: None,
        });
        self.submitted += 1;
        Ok(())
    }

    /// A run that touches `slot` at `position` needs every earlier block in its read-only form. Sealing
    /// here, and not after the run that fills a block, leaves the block open to a sequence that stops
    /// there and is continued later.
    fn seal_before(&mut self, slot: usize, position: u32, before: &mut Vec<Launch>) -> Result<()> {
        let Some((seal, block)) = self.caches.seal else {
            return Ok(());
        };
        if let Some(last) = due_seal(&mut self.slots[slot].sealed, position, block)? {
            self.verify(slot)?;
            before.push(self.set.launch_row(seal, slot as u32, last)?);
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
        // The spare rows of a narrow rung all name slot 0.
        let ids = step.rows.iter().zip(step.ids.iter().flatten());
        self.stepped = 0;
        for (row, &id) in ids.filter(|(row, _)| row.fed.is_some()) {
            out[row.slot] = id;
            self.stepped += 1;
        }
        Ok(())
    }

    /// The host knows the token `id` that `sampled` left for `slot`.
    fn learn(&mut self, slot: usize, sampled: NextId, id: u32) {
        // A step that runs again still feeds the slot, and needs an id of the table.
        let id = if id == NOT_FINITE { 0 } else { id };
        if self.slots[slot].next == sampled {
            self.slots[slot].next = NextId::Known(id);
        }
        for step in &mut self.steps {
            step.learn(slot, sampled, id);
        }
    }
}

impl SlotEngine for NeuronEngine {
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        // A run takes a narrower one by itself.
        let bucket = |p: &Prefill| (p.program, p.tiles * p.block);
        self.prefills.last().into_iter().map(bucket).collect()
    }
    fn observe_buckets(&mut self, buckets: &Arc<BucketDemand>) {
        let rows = self.prefills.iter().map(|p| (p.tiles * p.block) as usize);
        buckets.declare(Family::Prefill, rows);
        self.buckets = Arc::clone(buckets);
    }
    fn prefill_block(&self) -> Option<u32> {
        self.prefills.last().map(|p| p.block)
    }
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        let Some(&(prog, rows)) = self.prefill_buckets().first() else {
            return no_prefill();
        };
        for c0 in (0..prompt.len() as u32).step_by(rows as usize) {
            let clen = rows.min(prompt.len() as u32 - c0);
            self.prefill_slot_chunk(slot, prompt, Chunk { prog, c0, clen })?;
        }
        let queued = self.queue_stages(usize::MAX);
        self.latch(queued)?;
        self.read_firsts()?;
        match take_first(&mut self.firsts, slot) {
            Some(First::Token(id)) => Ok(id),
            Some(First::NotFinite) => Err(RuntimeError::NotFinite),
            _ => device("the prompt dropped rows"),
        }
    }
    fn stepped_rows(&self) -> Option<usize> {
        Some(self.stepped)
    }
    fn take_reruns(&mut self) -> u64 {
        std::mem::take(&mut self.reruns)
    }
    fn take_refused(&mut self) -> u64 {
        std::mem::take(&mut self.refused)
    }
    fn places(&self) -> usize {
        let kept = self.store.map_or(0, |s| s.entries as usize);
        kept - usize::from(self.empty.is_some())
    }
    fn clean(&mut self, slot: usize) -> Result<()> {
        let (Some(store), Some(empty)) = (self.store, self.empty) else {
            return Ok(());
        };
        self.alive()?;
        let queued = self.queue_load(store, empty as usize, slot, 0);
        self.latch(queued)
    }
    fn save(&mut self, slot: usize, place: usize) -> Result<()> {
        self.alive()?;
        if self.store.is_none() {
            return rejected("the packet keeps no copies");
        }
        // If a copy to this place still waits, its slot was given away and nobody will ask for it.
        self.saves.retain(|s| s.1 != place as u32);
        let (held, slot, place) = (self.holds(slot), slot as u32, place as u32);
        if held {
            self.saves.push((slot, place));
            return Ok(());
        }
        // Behind the prefill whose rows it copies: a core runs what is queued in order.
        let queued = self.queue_save(slot, place);
        self.latch(queued)
    }
    fn restore(&mut self, place: usize, slot: usize, rows: u32) -> Result<()> {
        self.alive()?;
        let Some(store) = self.store else {
            return rejected("the packet keeps no copies");
        };
        let queued = self.queue_load(store, place, slot, rows);
        self.latch(queued)
    }
    fn under_way(&self) -> bool {
        self.under_way.is_some()
    }
    fn holds(&self, slot: usize) -> bool {
        let of = |run: &UnderWay| run.tiles.iter().any(|t| t.slot as usize == slot);
        self.under_way.as_ref().is_some_and(of)
    }
    fn narrower_blocks(&self) -> u32 {
        match &self.prefills[..] {
            [.., next, _] => next.tiles,
            _ => u32::MAX,
        }
    }
    fn passing_blocks(&self) -> u32 {
        match &self.prefills[..] {
            [.., next, _] if self.stages != usize::MAX => next.tiles,
            _ => 0,
        }
    }
    fn go_on(&mut self) -> Result<()> {
        self.alive()?;
        // With no step to wait for, the host would queue all parts at once, and a short prompt came too late.
        let before = self.under_way.as_ref().and_then(|run| run.parts[0]);
        if let Some(run) = before.filter(|_| self.steps.is_empty()) {
            let done = self.set.finish(run);
            self.latch(done)?;
        }
        let queued = self.queue_stages(self.stages);
        self.latch(queued)
    }
    fn first_tokens(&mut self) -> Result<Vec<(usize, First)>> {
        self.read_firsts()?;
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
        self.prefills.last().map(|p| p.tiles * p.block)
    }
    fn run_blocks(&self, waiting: u32) -> u32 {
        let most = self.ways.len() - 1;
        self.ways[most.min(waiting as usize)].1
    }
    fn has_room(&self) -> bool {
        self.prefills.last().is_some_and(|p| p.never_drops)
    }
    fn dropped_before(&mut self, members: &[PackMember<'_>]) -> Result<Vec<(usize, Dropped)>> {
        self.alive()?;
        if let Some(p) = self.form(members) {
            let waited = self.make_way(p);
            self.latch(waited)?;
        }
        let begun = members.iter().filter(|m| m.c0 > 0).map(|m| m.slot);
        let dropped = begun.map(|slot| (slot, self.dropped[slot].clone()));
        let dropped: Vec<_> = dropped.filter(|d| d.1 != Dropped::default()).collect();
        for (slot, _) in &dropped {
            self.again[*slot] = true;
        }
        Ok(dropped)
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
        match out.contains(&NOT_FINITE) {
            true => Err(RuntimeError::NotFinite),
            false => Ok(out),
        }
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
    fn picks_rung(&self) -> bool {
        true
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
        let cores = self.set.programs[0].stages[0].whole.len();
        format!("trainium cores={cores} slots={}", self.slots.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::neuron::fake;
    use crate::serve::cpu_serve::CpuServe;
    use crate::serve::engine::SeqEngine;
    use plow_asset::neuron_packet::{Binding, NeuronPacket};

    const FOUR: Prefill = Prefill {
        program: 0,
        tiles: 4,
        block: 128,
        never_drops: false,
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

        // An open tile counts as a whole block, an unused one not at all.
        assert_eq!(read_until(&places, 128), 512);
        assert_eq!(read_until(&places[2..], 128), 256);
        assert_eq!(read_until(&[places[2], Place::row(1, 4000)], 128), 128);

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
    fn a_core_that_fails_at_the_start_does_not_leave_its_peers_waiting() {
        static WAIT: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        static FAILED: std::sync::Barrier = std::sync::Barrier::new(2);
        let _alone = fake::ALONE.lock();
        let nrt = fake::open(|_, _| ());
        let patience = (Duration::from_millis(50), Duration::from_secs(60));
        let group = |patience, first, nrt: &Arc<Nrt>| {
            let on = nrt.clone();
            start(nrt, patience, move |lost| meet(&on, first, 4, lost))
        };
        group(patience, 0, &nrt).unwrap();
        // If all fail, that is the end of it.
        *fake::MEETS.lock() = |_| 1;
        let e = group(patience, 0, &nrt).unwrap_err();
        assert!(!e.is_fatal() && nrt.stuck.get().is_none(), "{e}");

        let wait = WAIT.lock();
        // The address of the first core is in use. Its peers try to connect to it, and another group waits
        // for its turn.
        *fake::MEETS.lock() = |core| match core {
            0 => {
                FAILED.wait();
                1
            }
            _ => {
                drop(WAIT.lock());
                0
            }
        };
        let errors = std::thread::scope(|s| {
            let one = s.spawn(|| group(patience, 0, &nrt).unwrap_err());
            FAILED.wait();
            [group(patience, 4, &nrt).unwrap_err(), one.join().unwrap()]
        });
        for e in errors {
            let text = "device fault: nrt_build_global_comm: NRT_FAILURE (code 1)";
            assert!(e.is_fatal() && e.to_string() == text, "{e}");
        }
        assert!(group(patience, 0, &nrt).unwrap_err().is_fatal());
        drop(wait);
        *fake::MEETS.lock() = |_| 0;
        let (old, open) = (Arc::downgrade(&nrt), || fake::open(|_, _| ()));
        drop(nrt);
        while old.strong_count() > 0 {
            std::thread::yield_now();
        }

        // None fails, but one never comes.
        let (nrt, wait) = (open(), WAIT.lock());
        *fake::MEETS.lock() = |core| {
            drop((core == 3).then(|| WAIT.lock()));
            0
        };
        let soon = (patience.0, Duration::from_millis(200));
        let e = group(soon, 0, &nrt).unwrap_err();
        assert!(
            e.is_fatal() && e.to_string().contains("not loaded after"),
            "{e}"
        );
        drop(wait);
        *fake::MEETS.lock() = |_| 0;
        let old = Arc::downgrade(&nrt);
        drop(nrt);
        while old.strong_count() > 0 {
            std::thread::yield_now();
        }
    }

    /// An engine of eight slots on one core with a prefill of each of `widths`. Its executables do what
    /// [`mock_run`] says.
    fn mock_engine(widths: &[u32]) -> NeuronEngine {
        mock_store(widths, 0)
    }

    /// The same with a store, if it has `entries`.
    fn mock_store(widths: &[u32], entries: u32) -> NeuronEngine {
        let name = format!("plowrt-neuron-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut tensors = Vec::new();
        let mut tensor = |name: String, n: u32, kind| {
            tensors.push(PlacedTensor {
                name,
                dtype: hwspec::aws::isa::Dtype::Uint32,
                shape: vec![n.into()],
                home: 0,
                kind,
            });
            let (tensor, bytes) = (tensors.len() as u32 - 1, u64::from(n) * 4);
            move |arg: &str, io| Binding {
                arg: arg.into(),
                io,
                tensor,
                offset: 0,
                bytes,
            }
        };
        let stage = |neff: String, bindings| {
            std::fs::write(dir.join(&neff), &neff).unwrap();
            plow_asset::neuron_packet::Stage {
                neff,
                short: Vec::new(),
                collective: false,
                cores: vec![bindings],
            }
        };
        let program = |role, rows, stages| plow_asset::neuron_packet::Program {
            role,
            rows,
            slots: SLOTS,
            context: 4096,
            limit: None,
            never_drops: false,
            stages,
        };
        let sampled = tensor("sampled".into(), SLOTS, Kind::Sampled);
        let decode = stage("decode".into(), vec![sampled("ids", Io::Out)]);
        let mut programs = vec![program(Role::Decode, SLOTS, vec![decode])];
        for &tiles in widths {
            let mut own = |name: &str, n, kind| tensor(format!("{name}{tiles}"), n, kind);
            let tokens = own("tokens", tiles * 128, Kind::Tokens);
            let dropped = own("dropped", tiles, Kind::Dropped);
            let sampled = own("sampled", tiles, Kind::Sampled);
            let (seen, hidden) = (1.0, 0.0);
            let group = Some(4).filter(|_| tiles == WIDE);
            let kind = Kind::TilePairs {
                seen,
                hidden,
                group,
            };
            let pairs = own("pairs", 128 * tiles * group.unwrap_or(tiles), kind);
            let io = vec![
                tokens("tokens", Io::In),
                pairs("pairs", Io::In),
                dropped("dropped", Io::Out),
            ];
            let layers = stage(format!("layers{tiles}"), io);
            let io = vec![tokens("tokens", Io::In), sampled("ids", Io::Out)];
            let head = stage(format!("head{tiles}"), io);
            let more = (1..LAYER_STAGES).filter(|_| tiles == WIDE);
            let more = more.map(|_| stage("more".into(), vec![tokens("tokens", Io::In)]));
            let stages = [layers].into_iter().chain(more).chain([head]).collect();
            let role = Role::Prefill { block: 128 };
            let mut prefill = program(role, tiles, stages);
            prefill.never_drops = tiles == WIDE;
            programs.push(prefill);
        }
        if entries > 0 {
            let copies = tensor("copies".into(), entries, Kind::Copies);
            let save = stage("save".into(), vec![copies("copies", Io::Out)]);
            let load = stage("load".into(), vec![copies("copies", Io::In)]);
            programs.push(program(Role::Save { entries }, 1, vec![save]));
            programs.push(program(Role::Load { entries }, 1, vec![load]));
        }
        let packet = NeuronPacket {
            version: plow_asset::neuron_packet::VERSION,
            target: "trn2".into(),
            cores: 1,
            tensors,
            programs,
        };
        let text = serde_json::to_vec(&packet).unwrap();
        std::fs::write(dir.join("packet.json"), text).unwrap();
        let mut engine = NeuronEngine::load(&fake::open(mock_run), 0, &dir).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        for p in &engine.prefills {
            engine.set.programs[p.program].ms = mock_ms(p.tiles);
        }
        engine.weigh();
        fake::RAN.lock().clear();
        engine
    }

    const SLOTS: u32 = 8;

    fn mock_ms(tiles: u32) -> f32 {
        15.0 + 4.0 * tiles as f32
    }

    /// A prefill of so many tiles takes them in groups of four, and says that it never drops rows. Its layers
    /// are in so many stages, the others' in one.
    const WIDE: u32 = 16;
    const LAYER_STAGES: usize = 5;

    /// A tile that starts with this token drops a row in the prefill of two tiles.
    const CROWDED: u32 = 77;

    /// A tile that starts with this token computes NaN.
    const BROKEN: u32 = 78;

    /// A tile that starts with this token drops a row in every prefill.
    const ALWAYS_CROWDED: u32 = 79;

    /// A tile that starts with this token and `n` more drops a row in the prefill of `n` tiles.
    const REFUSED: u32 = 80;

    /// The token after a tile is the one it starts with plus 1,000.
    fn mock_run(neff: &str, io: &fake::Bindings) {
        let Some(tokens) = io.read("tokens") else {
            return;
        };
        let starts = tokens.chunks_exact(128).map(|tile| tile[0]);
        if neff.starts_with("head") {
            let id = |s| match s {
                BROKEN => NAN_ID | 262_144,
                s => s + 1000,
            };
            io.write("ids", &starts.map(id).collect::<Vec<_>>());
        } else if neff.starts_with("layers") {
            let count = |s| match s {
                CROWDED => u32::from(neff == "layers2"),
                ALWAYS_CROWDED => 1,
                80..100 => u32::from(neff == format!("layers{}", s - REFUSED)),
                _ => 0,
            };
            io.write("dropped", &starts.map(count).collect::<Vec<_>>());
        }
    }

    /// Queue a prompt of `tiles` blocks in `slot`, the last of which starts with `last`.
    fn queue_prompt(engine: &mut NeuronEngine, slot: usize, tiles: usize, last: u32) {
        let mut rows = vec![1; tiles * 128];
        rows[(tiles - 1) * 128] = last;
        let (c0, sample) = (0, true);
        let member = PackMember {
            slot,
            c0,
            rows: &rows,
            sample,
        };
        engine.prefill_packed(&[member]).unwrap();
    }

    /// The prefills since the last call, by their tiles.
    fn widths_run() -> Vec<u32> {
        let ran = std::mem::take(&mut *fake::RAN.lock());
        let layers = ran.iter().filter_map(|neff| neff.strip_prefix("layers"));
        layers.map(|tiles| tiles.parse().unwrap()).collect()
    }

    #[test]
    fn prompts_on_two_prefills_get_their_own_first_tokens() {
        let _alone = fake::ALONE.lock();
        for (widths, ran) in [
            (&[4, 2][..], [4, 4, 2, 2, 4, 2]),
            (&[4], [4; 6]),
            (&[2, 6], [6, 6, 2, 2, 6, 2]),
        ] {
            let mut engine = mock_engine(widths);
            assert_eq!(engine.pack_rows(), widths.iter().max().map(|t| t * 128));
            let metrics = Arc::new(crate::obs::Metrics::default());
            engine.observe_buckets(&metrics.buckets);
            // The last of them takes the tensors of the third, which is behind the second in the queue.
            let prompts = [3, 3, 1, 2, 3, 1];
            for (slot, tiles) in prompts.into_iter().enumerate() {
                queue_prompt(&mut engine, slot, tiles, 10 + slot as u32);
            }
            assert_eq!(widths_run(), ran);
            let mut firsts = engine.first_tokens().unwrap();
            firsts.sort_by_key(|f| f.0);
            let own = |slot| (slot, First::Token(1010 + slot as u32));
            assert_eq!(firsts, (0..6).map(own).collect::<Vec<_>>());

            let mut text = String::new();
            let models = [("m".into(), metrics, true)];
            crate::obs::bucket::write(&mut text, &models, &["model=\"m\"".into()]);
            for tiles in widths {
                let runs = ran.iter().filter(|t| *t == tiles).count();
                let used = prompts.iter().zip(ran).filter(|(_, t)| t == tiles);
                let free: usize = used.map(|(n, t)| (t as usize - n) * 128).sum();
                let of = format!(
                    "{{model=\"m\",family=\"prefill\",capacity=\"{}\"}}",
                    tiles * 128
                );
                for (name, n) in [("launches", runs), ("padded_rows", free)] {
                    let line = format!("plowrt_bucket_{name}_total{of} {n}\n");
                    assert!(text.contains(&line), "{line}{text}");
                }
            }
        }
    }

    #[test]
    fn a_prefill_waits_only_for_the_run_whose_tensors_it_takes() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[2, 4]);
        queue_prompt(&mut engine, 0, 3, 10);
        queue_prompt(&mut engine, 1, 1, 11);
        assert_eq!(engine.prefilled.len(), 2);
    }

    #[test]
    fn a_prompt_of_nan_is_fatal_if_its_slot_cannot_be_cleaned() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[4]);
        queue_prompt(&mut engine, 0, 1, BROKEN);
        assert!(engine.first_tokens().unwrap_err().is_fatal());

        let mut engine = mock_store(&[2, 4], 4);
        assert_eq!(engine.places(), 3, "one holds the empty slot");
        queue_prompt(&mut engine, 0, 1, BROKEN);
        queue_prompt(&mut engine, 1, 1, 20);
        let firsts = engine.first_tokens().unwrap();
        assert_eq!(firsts, [(0, First::NotFinite), (1, First::Token(1020))]);
        // A step that runs again feeds this, not an id outside the table.
        assert_eq!(engine.slots[0].next, NextId::Known(0));
        engine.clean(0).unwrap();
        queue_prompt(&mut engine, 0, 1, 21);
        assert_eq!(engine.first_tokens().unwrap(), [(0, First::Token(1021))]);
        let ran = std::mem::take(&mut *fake::RAN.lock());
        let narrow = ["layers2", "head2"];
        let want = [&narrow[..], &narrow, &["load", "layers4", "head4"]].concat();
        assert_eq!(ran, want);
    }

    #[test]
    fn a_block_that_dropped_rows_runs_alone_on_the_widest_prefill() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[2, 4]);
        queue_prompt(&mut engine, 3, 1, CROWDED);
        queue_prompt(&mut engine, 5, 1, 20);
        let firsts = engine.first_tokens().unwrap();
        let (lone, narrow) = (vec![0], vec![]);
        let lone = Dropped { lone, narrow };
        assert_eq!(firsts, [(3, First::Dropped(lone)), (5, First::Token(1020))]);
        assert_eq!(widths_run(), [2, 2]);
        queue_prompt(&mut engine, 3, 1, CROWDED);
        queue_prompt(&mut engine, 5, 1, 21);
        let firsts = engine.first_tokens().unwrap();
        assert_eq!(firsts, [(3, First::Token(1077)), (5, First::Token(1021))]);
        queue_prompt(&mut engine, 3, 2, 22);
        assert_eq!(widths_run(), [4, 2, 2]);
    }

    #[test]
    fn a_shared_run_is_as_wide_as_all_its_blocks() {
        let _alone = fake::ALONE.lock();
        let engine = Box::new(mock_engine(&[2, 4]));
        let mut serve = CpuServe::from_engine(engine, Path::new("none")).unwrap();
        // One of ten blocks is passed by three, then by one, and then it is alone.
        let mut ran = Vec::new();
        for short in [300, 100, 0] {
            let prompts = [(0, vec![5; 1280]), (1, vec![6; short])];
            let prompts = &prompts[..1 + usize::from(short > 0)];
            for (slot, prompt) in prompts {
                (serve.prepare_packed_prefill_slot(*slot, prompt, 512)).unwrap();
            }
            let rows =
                |p: &(usize, Vec<u32>)| serve.packable_prefill_span(p.0, 512).unwrap().n_rows;
            let rows: Vec<_> = prompts.iter().map(rows).collect();
            let members: Vec<_> = prompts.iter().map(|p| (p.0, &p.1[..])).collect();
            widths_run();
            serve.advance_packed_prefill(&members).unwrap();
            ran.push((rows, widths_run()));
            if short > 0 {
                serve.first_tokens().unwrap();
                SeqEngine::release(&mut serve, 1);
            }
        }
        let want = [
            (vec![128, 300], vec![4]),
            (vec![384, 100], vec![4]),
            (vec![512], vec![4]),
        ];
        assert_eq!(ran, want);
    }

    fn prefills(tiles: &[u32]) -> Vec<Prefill> {
        let of = |(program, &tiles)| Prefill {
            program,
            tiles,
            block: 128,
            never_drops: false,
        };
        tiles.iter().enumerate().map(of).collect()
    }

    #[test]
    fn a_run_takes_the_narrowest_prefill_that_holds_its_tiles() {
        let widths = |of: &[u32]| -> Vec<u32> {
            let all = prefills(of);
            let run = |tiles| narrowest(&all, tiles).unwrap().tiles;
            (1..=7).map(run).collect()
        };
        assert_eq!(widths(&[2, 4]), [2, 2, 4, 4, 4, 4, 4]);
        assert_eq!(widths(&[2, 4, 6]), [2, 2, 4, 4, 6, 6, 6]);
        assert_eq!(widths(&[4]), [4; 7]);
        assert!(narrowest(&[], 1).is_none());
    }

    #[test]
    fn a_run_is_as_wide_as_its_time_allows() {
        let first = |forms: &[(u32, f32)], most: usize| -> Vec<u32> {
            let mut ways = vec![(0.0, 0); most + 1];
            cheapest(forms.iter().copied(), &mut ways);
            ways[1..].iter().map(|w| w.1).collect()
        };
        assert_eq!(first(&[(2, 24.0), (4, 33.0)], 4), [2, 2, 4, 4]);
        // Ten blocks take 90 ms in three narrow runs, and eleven 99.
        let narrow = [2, 2, 4, 4, 4, 4, 4, 4, 4, 4];
        let (two, four) = ((2, 24.0), (4, 33.0));
        assert_eq!(
            first(&[two, four, (16, 95.0)], 16),
            [&narrow[..], &[16; 6]].concat()
        );
        // At the power limit, with more products in the wide one.
        let hot = first(&[(2, 28.0), (4, 42.0), (16, 144.0)], 16);
        assert_eq!(hot, [&narrow[..], &[4, 4, 16, 16, 16, 16]].concat());
        // Of two ways that take as long, the one with the wider run first.
        assert_eq!(first(&[(2, 20.0), (4, 40.0)], 4), [2, 2, 4, 4]);
        assert_eq!(first(&[], 2), [0, 0]);
    }

    #[test]
    fn the_time_of_a_run_is_a_mean_of_what_the_host_saw() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[2, 4]);
        let [other, program] = [0, 1].map(|i| engine.prefills[i].program);
        // The mock takes no time.
        let slower = |e: &NeuronEngine, program: usize| e.set.programs[program].slower;
        let launch = |engine: &mut NeuronEngine, slot| {
            queue_prompt(engine, slot, 3, 10);
            *engine.pending.last().unwrap()
        };
        let see = |engine: &mut NeuronEngine, run, runs: bool| {
            *fake::BUSY.lock() = u32::from(runs);
            engine.set.finish(run).unwrap();
            slower(engine, program)
        };
        let (a, b) = (launch(&mut engine, 0), launch(&mut engine, 1));
        assert_eq!((a.program, a.layers), (program, 1));
        assert_eq!(see(&mut engine, a, true), 1.0, "nobody knows when it began");
        let mean = see(&mut engine, b, true);
        let less = [1.0 - mean, 1.0 - slower(&engine, other)];
        let want = [1.0 / PARTS, 1.0 / PARTS_OF_OTHERS];
        let near = |(a, b): (f32, f32)| (0.9 * b..1.1 * b).contains(&a);
        assert!(less.into_iter().zip(want).all(near), "{less:?}");
        // Nothing waited behind the last one, so the next began when it was queued.
        let (c, d) = (launch(&mut engine, 2), launch(&mut engine, 3));
        assert_eq!(see(&mut engine, c, true), mean);
        // It was over before the host looked.
        assert_eq!(see(&mut engine, d, false), mean);
        assert_eq!(see(&mut engine, d, true), mean);
    }

    #[test]
    fn a_tile_sees_the_earlier_ones_of_its_prompt_in_its_group() {
        let _alone = fake::ALONE.lock();
        let prompt = vec![1; 1024];
        let members = [(0, 5), (1, 2), (2, 4)].map(|(slot, blocks)| PackMember {
            slot,
            c0: 0,
            rows: &prompt[..blocks * 128],
            sample: true,
        });
        let mut engine = mock_engine(&[4, WIDE]);
        engine.prefill_packed(&members).unwrap();
        let wide = &engine.set.programs[engine.prefills[1].program];
        let mut bytes = vec![0; 128 * 16 * 4 * 4];
        let copy = engine.pending[0].copy;
        let pairs = &engine.set.memory[wide.pairs[0]][copy];
        pairs.read(0, &mut bytes).unwrap();
        let table = words(&bytes);
        assert_eq!(table[..64], table[127 * 64..]);
        let seen = |tile: usize| -> Vec<usize> {
            let row = &table[tile * 4..][..4];
            (0..4).filter(|&j| row[j] != 0).collect()
        };
        let first = [vec![], vec![0], vec![0, 1], vec![0, 1, 2]];
        // The end of the first prompt, the second one, and the start of the third.
        let second = [vec![], vec![], vec![1], vec![]];
        let third = [vec![], vec![0], vec![0, 1], vec![]];
        let want = [first, second, third, Default::default()].concat();
        assert_eq!((0..16).map(seen).collect::<Vec<_>>(), want);
    }

    fn serve(widths: &[u32]) -> CpuServe {
        CpuServe::from_engine(Box::new(mock_engine(widths)), Path::new("none")).unwrap()
    }

    /// Prefill what fits of `prompts` in one run: the blocks each of them has in it, and the widths that ran.
    fn next_run(serve: &mut CpuServe, prompts: &[(usize, Vec<u32>)]) -> (Vec<u32>, Vec<u32>) {
        for (slot, prompt) in prompts {
            (serve.prepare_packed_prefill_slot(*slot, prompt, u32::MAX)).unwrap();
        }
        let blocks = |slot| {
            let span = serve.packable_prefill_span(slot, u32::MAX)?;
            Some(span.n_rows.div_ceil(128))
        };
        let run = prompts.iter().filter_map(|p| Some((p, blocks(p.0)?)));
        let (run, blocks): (Vec<_>, _) = run.unzip();
        let members: Vec<_> = run.iter().map(|p| (p.0, &p.1[..])).collect();
        widths_run();
        serve.advance_packed_prefill(&members).unwrap();
        (blocks, widths_run())
    }

    #[test]
    fn eight_waiting_blocks_go_in_two_runs_and_nine_in_one() {
        let _alone = fake::ALONE.lock();
        let mut serve = serve(&[2, 4, WIDE]);
        let prompts = [(0, vec![5; 5 * 128]), (1, vec![6; 3 * 128])];
        assert_eq!(next_run(&mut serve, &prompts), (vec![1, 3], vec![4]));
        assert_eq!(next_run(&mut serve, &prompts[..1]), (vec![4], vec![4]));
        let prompts = [(2, vec![5; 5 * 128]), (3, vec![6; 3 * 128 + 1])];
        assert_eq!(next_run(&mut serve, &prompts), (vec![5, 4], vec![WIDE]));
        // A prompt that runs alone.
        for (blocks, ran) in [(8, vec![4, 4]), (9, vec![WIDE]), (22, vec![WIDE, 4, 2])] {
            let prompt = vec![7; blocks * 128];
            for _ in &ran {
                serve.prefill_chunk(4, &prompt, u32::MAX).unwrap();
            }
            assert_eq!(widths_run(), ran, "{blocks} blocks");
            let firsts = SeqEngine::first_tokens(&mut serve).unwrap();
            assert!(firsts.iter().any(|f| f.0 == 4));
            SeqEngine::release(&mut serve, 4);
        }
    }

    #[test]
    fn a_prompt_that_starts_over_shares_a_wide_run() {
        let _alone = fake::ALONE.lock();
        let mut serve = serve(&[2, 4, WIDE]);
        let prompts = [
            (0, vec![CROWDED; 130]),
            (1, vec![ALWAYS_CROWDED; 3]),
            (2, vec![6; 64]),
        ];
        let tokens = |serve: &mut CpuServe| -> Vec<_> {
            let firsts = SeqEngine::first_tokens(serve).unwrap().into_iter();
            firsts.map(|(slot, token)| (slot, token.ok())).collect()
        };
        assert_eq!(next_run(&mut serve, &prompts[..1]), (vec![2], vec![2]));
        assert_eq!(tokens(&mut serve), []);
        assert_eq!(next_run(&mut serve, &prompts), (vec![2, 1, 1], vec![WIDE]));
        // One of them drops rows even there: the second time it fails, and nobody else.
        let others = [(0, Some(CROWDED + 1000)), (2, Some(1006))];
        assert_eq!(tokens(&mut serve), others);
        assert_eq!(next_run(&mut serve, &prompts[1..2]), (vec![1], vec![WIDE]));
        assert_eq!(tokens(&mut serve), [(1, None)]);
    }

    #[test]
    fn the_blocks_of_a_refused_wide_run_take_narrow_ones() {
        let _alone = fake::ALONE.lock();
        // The result of a run is read as the second one after it begins, so the prompt starts over there or at its end.
        let early = [vec![4, 4, 2, 2], vec![4; 7]].concat();
        for (widths, want) in [
            (&[2, 4, WIDE][..], vec![WIDE, WIDE, 4, 4, 4, 4, WIDE]),
            (&[2, 4], early),
        ] {
            let mut engine = mock_engine(widths);
            let widest = engine.prefills.last_mut().unwrap();
            widest.never_drops = false;
            let refused = REFUSED + widest.tiles;
            let mut serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
            let mut prompt = vec![7; 32 * 128 - 1];
            prompt[3 * 128] = refused;
            let mut ran = Vec::new();
            let first = loop {
                serve.prefill_chunk(4, &prompt, u32::MAX).unwrap();
                ran.extend(widths_run());
                if let Some(first) = SeqEngine::first_tokens(&mut serve).unwrap().pop() {
                    break first;
                }
            };
            assert!(matches!(first, (4, Ok(1007))));
            assert_eq!(ran, want);
            assert_eq!(SeqEngine::take_refused(&mut serve), 1);
        }
    }

    /// What ran since the last call.
    fn ran() -> String {
        std::mem::take(&mut *fake::RAN.lock()).join(" ")
    }

    fn feed(slot: usize, id: Option<u32>) -> Vec<SlotStep> {
        let (pos, draw) = (200, Draw::GREEDY);
        let of = |s| match s == slot {
            true => SlotStep::Feed { pos, id, draw },
            false => SlotStep::Park { pos: 0 },
        };
        (0..SLOTS as usize).map(of).collect()
    }

    #[test]
    fn steps_run_between_the_parts_of_a_wide_run() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[4, WIDE]);
        queue_prompt(&mut engine, 7, 1, 30);
        assert_eq!(engine.first_tokens().unwrap(), [(7, First::Token(1030))]);
        ran();
        for (stages, want) in [
            (
                1,
                "layers16 decode more decode more decode more decode more head16 decode",
            ),
            (
                2,
                "layers16 more decode more more decode more head16 decode",
            ),
            (4, "layers16 more more more decode more head16 decode"),
            (5, "layers16 more more more more head16 decode"),
            (0, "layers16 more more more more head16 decode"),
        ] {
            engine.split_prefill(stages);
            queue_prompt(&mut engine, 0, 9, 10);
            loop {
                let under_way = engine.under_way();
                for id in [None, Some(5)].into_iter().filter(|_| under_way) {
                    let early = engine.submit_step(&feed(0, id)).unwrap_err();
                    assert!(!early.is_fatal(), "{early}");
                    assert_eq!(engine.first_tokens().unwrap(), []);
                }
                engine.submit_step(&feed(7, None)).unwrap();
                engine.complete_step(&mut [0; SLOTS as usize]).unwrap();
                if !under_way {
                    break;
                }
                engine.go_on().unwrap();
            }
            assert_eq!(engine.first_tokens().unwrap(), [(0, First::Token(1010))]);
            assert_eq!(ran(), want);
        }
        // A run that ends no prompt has no head.
        engine.split_prefill(3);
        let rows = vec![1; 16 * 128];
        let member = PackMember {
            slot: 0,
            c0: 0,
            rows: &rows,
            sample: false,
        };
        engine.prefill_packed(&[member]).unwrap();
        engine.go_on().unwrap();
        assert!(!engine.under_way());
        assert_eq!(ran(), "layers16 more more more more");
    }

    #[test]
    fn a_narrow_run_passes_a_wide_one_of_other_prompts() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[4, WIDE]);
        engine.split_prefill(2);
        queue_prompt(&mut engine, 0, 9, 10);
        queue_prompt(&mut engine, 1, 2, 11);
        assert_eq!(engine.first_tokens().unwrap(), [(1, First::Token(1011))]);
        queue_prompt(&mut engine, 2, 1, 12);
        engine.go_on().unwrap();
        engine.go_on().unwrap();
        let narrow = "layers4 head4";
        let want = format!("layers16 more {narrow} {narrow} more more more head16");
        assert_eq!(ran(), want);
        // First tokens come in the order in which the runs end.
        let firsts = [(2, First::Token(1012)), (0, First::Token(1010))];
        assert_eq!(engine.first_tokens().unwrap(), firsts);

        // Not one with a prompt in the same slot, nor a second wide one.
        queue_prompt(&mut engine, 0, 9, 10);
        queue_prompt(&mut engine, 0, 1, 13);
        let whole = "layers16 more more more more head16";
        assert_eq!(ran(), format!("{whole} {narrow}"));
        queue_prompt(&mut engine, 1, 9, 14);
        queue_prompt(&mut engine, 2, 9, 15);
        assert_eq!(ran(), format!("{whole} layers16 more"));
        assert!(engine.under_way());
        let firsts = [(0, First::Token(1013)), (1, First::Token(1014))];
        assert_eq!(engine.first_tokens().unwrap(), firsts);
    }

    #[test]
    fn without_steps_a_run_has_two_parts_on_the_device() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_engine(&[2, 4, WIDE]);
        assert_eq!(engine.passing_blocks(), 0);
        engine.split_prefill(1);
        assert_eq!(engine.passing_blocks(), 4);
        queue_prompt(&mut engine, 0, 9, 10);
        let wide = engine.prefills[2].program;
        let stages = |e: &NeuronEngine| e.set.programs[wide].running.iter().map(Vec::len).sum();
        let mut queued: Vec<usize> = vec![stages(&engine)];
        while engine.under_way() {
            engine.go_on().unwrap();
            queued.push(stages(&engine));
        }
        // The head came with the last one.
        assert_eq!(queued, [1, 2, 2, 2, 3]);
    }

    #[test]
    fn a_copy_of_a_slot_waits_for_its_run() {
        let _alone = fake::ALONE.lock();
        let mut engine = mock_store(&[4, WIDE], 5);
        engine.split_prefill(3);
        ran();
        queue_prompt(&mut engine, 0, 9, 10);
        engine.save(0, 1).unwrap();
        engine.save(0, 2).unwrap();
        assert_eq!(ran(), "layers16 more more");
        // Slot 0 was given up and one of its places given to slot 3. Its own copy would come behind that.
        engine.save(3, 2).unwrap();
        engine.restore(0, 4, 128).unwrap();
        assert_eq!(ran(), "save load");
        engine.go_on().unwrap();
        assert_eq!(ran(), "more more head16 save");
        // What replaces the slot's contents comes behind the run and the copy.
        for clean in [true, false] {
            queue_prompt(&mut engine, 0, 9, 10);
            engine.save(0, 1).unwrap();
            ran();
            let replaced = match clean {
                true => engine.clean(0),
                false => engine.restore(1, 0, 128),
            };
            replaced.unwrap();
            assert_eq!(ran(), "more more head16 save load");
        }
    }

    #[test]
    fn a_prefill_reads_what_its_own_copy_still_holds() {
        let queued = |runs: &[(usize, usize)]| -> VecDeque<Prefilled> {
            let run = |(number, &(program, copy))| Prefilled {
                run: Launch {
                    program,
                    copy,
                    layers: 1,
                    number,
                },
                tiles: Vec::new(),
            };
            (0..).zip(runs).map(run).collect()
        };
        // One program takes its two copies in turn.
        assert_eq!(read_first(&queued(&[(0, 0), (0, 1)]), 0, 0), 1);
        assert_eq!(read_first(&queued(&[(0, 1)]), 0, 0), 0);
        // The same number of another program is another tensor.
        assert_eq!(read_first(&queued(&[(1, 0)]), 0, 0), 0);
        // And what has to be read may not be the oldest.
        assert_eq!(read_first(&queued(&[(1, 1), (0, 0)]), 0, 0), 2);
        assert_eq!(read_first(&queued(&[(1, 0), (0, 0), (1, 1)]), 0, 0), 2);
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
            layers: 1,
            number: 0,
        };
        // After step 6, slot 1 got a new prompt and slot 2 a token from the host; slot 3 is parked.
        let (of, first, known) = (NextId::Of(6), NextId::First(6), NextId::Known(9));
        let rows = [Some(of), Some(first), Some(known), None];
        let mut step = Step {
            number: 7,
            decode,
            before: Vec::new(),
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
    fn a_server_needs_a_packet_with_a_prefill() {
        let program = |role| plow_asset::neuron_packet::Program {
            role,
            rows: 1,
            slots: 1,
            context: 128,
            limit: None,
            never_drops: false,
            stages: Vec::new(),
        };
        let mut packet = NeuronPacket {
            version: plow_asset::neuron_packet::VERSION,
            target: "trn2".into(),
            cores: 8,
            tensors: Vec::new(),
            programs: vec![program(Role::Decode)],
        };
        let refused = served_cores(&packet).unwrap_err().to_string();
        assert!(refused.contains("no prefill program"), "{refused}");
        packet.programs.push(program(Role::Prefill { block: 128 }));
        assert_eq!(served_cores(&packet).unwrap(), 8);
    }

    #[test]
    fn a_warm_up_names_only_slots_that_exist() {
        assert!(misplaced(&warm_rows(8, 4), 4, 4096).is_none());
        let slots = |rows| -> Vec<u32> { warm_rows(rows, 4).iter().map(|r| r.slot).collect() };
        assert_eq!(slots(4), [0, 1, 2, 3]);
    }

    #[test]
    fn one_prompts_first_token_leaves_the_others() {
        let mut firsts = vec![(3, First::Token(30)), (1, First::Token(10))];
        assert_eq!(take_first(&mut firsts, 1), Some(First::Token(10)));
        assert_eq!(firsts, [(3, First::Token(30))]);
        assert_eq!(take_first(&mut firsts, 1), None);
        assert_eq!(firsts.len(), 1);
    }

    #[test]
    fn a_first_token_waits_for_the_runs_that_a_step_took_over() {
        let run = |number| Launch {
            program: 0,
            copy: 0,
            layers: 1,
            number,
        };
        // A prompt's truncate and first prefill, a step that took them over, and its last prefill behind it.
        let step = Step {
            number: 0,
            decode: run(3),
            before: vec![run(1), run(2)],
            rows: Vec::new(),
            ids: None,
        };
        let steps = VecDeque::from([step]);
        let of = |pending: &[Launch], number| -> Vec<u64> {
            let runs = queued_until(&steps, pending, number);
            runs.iter().map(|r| r.number).collect()
        };
        assert_eq!(of(&[run(4)], 4), [1, 2, 3, 4]);
        // Not for what was queued behind it.
        assert_eq!(of(&[run(4), run(5), run(6)], 5), [1, 2, 3, 4, 5]);
        assert_eq!(of(&[], 2), [1, 2]);
    }

    #[test]
    fn a_row_of_nan_has_no_id_of_its_own() {
        let ids = |ids: [u32; 3], limit| ids_of(&ids.map(u32::to_le_bytes).concat(), limit);
        assert_eq!(ids([0, 262_143, 56], None).0, [0, 262_143, 56]);
        // The flag comes with whatever id the head then found.
        let nan = NAN_ID | 262_144;
        assert_eq!(ids([7, nan, 0], None).0, [7, NOT_FINITE, 0]);
        let limit = Some(Limit { most: 92, exact: 1 });
        assert_eq!(ids([0, 262_143, 92], limit), (vec![0, 262_143], None));
        assert_eq!(ids([NAN_ID, 5, 93], limit), (vec![NOT_FINITE, 5], Some(93)));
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
