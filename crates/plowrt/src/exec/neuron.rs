//! Trainium engine: runs a [`NeuronPacket`] on one chip. The packet names every tensor, its home core,
//! the bytes each core binds and what the host writes before a run; nothing here knows the model.
//!
//! One thread queues every launch, core by core. A decode is launched on all cores; the program that
//! seals a full KV block follows it in the same queues.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use plow_asset::neuron_packet::{Binding, Kind, NeuronPacket, PlacedTensor, Role};
use plow_asset::tile_program::Io;

use crate::device::neuron::{Bound, Nrt, Program, Queued, Tensor};
use crate::exec::cpu::engine::Chunk;
use crate::{Result, RuntimeError};

/// Runs of a program the device may hold at once. Host reads and writes are not ordered with queued
/// runs, so each of these has its own copy of the tensors the host touches every run.
const IN_FLIGHT: usize = 2;

fn device<T>(what: impl Into<String>) -> Result<T> {
    Err(RuntimeError::Device(what.into()))
}

fn map(path: PathBuf) -> Result<Mmap> {
    // SAFETY: packet files are not changed while the engine is loaded.
    std::fs::File::open(&path)
        .and_then(|f| unsafe { Mmap::map(&f) })
        .map_err(|source| RuntimeError::Io { path, source })
}

/// The table entry a run at `position` takes.
fn entry(table: &[u8], bytes: usize, every: u32, position: u32) -> Option<&[u8]> {
    table.chunks_exact(bytes).nth((position / every) as usize)
}

struct Loaded {
    role: Role,
    rows: u32,
    context: u32,
    cores: Vec<Program>,
    /// By run in flight, then core.
    bound: Vec<Vec<Bound>>,
    /// The tensors the host writes before a run.
    tables: Vec<usize>,
    /// The tensor the host reads after a run.
    sampled: Option<usize>,
}

/// A packet's tensors and programs on the device.
pub struct NeuronPrograms {
    tensors: Vec<PlacedTensor>,
    /// Per packet tensor, one copy, or [`IN_FLIGHT`] if the host touches it every run.
    memory: Vec<Vec<Arc<Tensor>>>,
    /// The file of each tensor that is written again after load.
    files: HashMap<usize, Mmap>,
    programs: Vec<Loaded>,
}

impl NeuronPrograms {
    pub fn load(nrt: &Arc<Nrt>, dir: &Path) -> Result<Self> {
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

        let mut memory = Vec::with_capacity(packet.tensors.len());
        for t in &packet.tensors {
            let copies = match t.kind {
                Kind::ByPosition { .. } | Kind::Sampled => IN_FLIGHT,
                Kind::Weight { .. } | Kind::State | Kind::StateFrom { .. } | Kind::NextToken => 1,
            };
            let copy = |_| nrt.alloc(t.home, &t.name, bytes(t)).map(Arc::new);
            memory.push((0..copies).map(copy).collect::<Result<Vec<_>>>()?);
        }
        let files = upload(dir, &packet, &memory)?;
        let mut slices = HashMap::new();
        let mut programs = Vec::with_capacity(packet.programs.len());
        for p in &packet.programs {
            let neff = map(dir.join(&p.neff))?;
            let mut bind = |run: usize, bindings: &[Binding]| -> Result<Bound> {
                let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
                for b in bindings {
                    let copies = &memory[b.tensor as usize];
                    let whole = &copies[run % copies.len()];
                    let (offset, len) = (b.offset as usize, b.bytes as usize);
                    let tensor = if len == whole.bytes() {
                        whole.clone()
                    } else {
                        let key = (b.tensor, run % copies.len(), offset, len);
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
                nrt.bind_io(inputs, outputs)
            };
            let bound = (0..IN_FLIGHT)
                .map(|run| p.cores.iter().map(|b| bind(run, b)).collect())
                .collect::<Result<Vec<Vec<_>>>>()?;
            let uses = |kind: fn(&Kind) -> bool| {
                let all = p.cores.iter().flatten().map(|b| b.tensor as usize);
                let mut v: Vec<_> = all.filter(|t| kind(&packet.tensors[*t].kind)).collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            programs.push(Loaded {
                role: p.role,
                rows: p.rows,
                context: p.context,
                cores: on_every_core(packet.cores, |core| match p.collective {
                    true => nrt.load_ranked(core, core, packet.cores, &neff),
                    false => nrt.load(core, &neff),
                })?,
                bound,
                tables: uses(|k| matches!(k, Kind::ByPosition { .. })),
                // Every core samples the same ids.
                sampled: uses(|k| matches!(k, Kind::Sampled)).first().copied(),
            });
        }
        let mut set = NeuronPrograms {
            tensors: packet.tensors,
            memory,
            files,
            programs,
        };
        set.warm_up()?;
        Ok(set)
    }

    /// Run everything once: the first launch sets up the program on the device and, if it runs across
    /// cores, waits for its peers, so each core needs its own thread. Then clear what the runs wrote.
    fn warm_up(&mut self) -> Result<()> {
        self.clear_state()?;
        for p in &self.programs {
            self.write_tables(p, 0, 0)?;
        }
        for p in &mut self.programs {
            std::thread::scope(|s| {
                let cores = p.cores.iter_mut().zip(&mut p.bound[0]);
                let threads: Vec<_> = cores
                    .map(|(c, b)| s.spawn(move || c.execute(&b.inputs, &mut b.outputs)))
                    .collect();
                threads.into_iter().try_for_each(join)
            })?;
        }
        self.clear_state()
    }

    /// Everything a program keeps between runs, as a new sequence finds it.
    fn clear_state(&self) -> Result<()> {
        for (i, t) in self.tensors.iter().enumerate() {
            match t.kind {
                Kind::State | Kind::NextToken => self.memory[i][0].zero()?,
                Kind::StateFrom { .. } => self.memory[i][0].write(0, &self.files[&i])?,
                Kind::Weight { .. } | Kind::Sampled | Kind::ByPosition { .. } => {}
            }
        }
        Ok(())
    }

    fn write_tables(&self, p: &Loaded, run: usize, position: u32) -> Result<()> {
        for &i in &p.tables {
            let Kind::ByPosition { every, .. } = self.tensors[i].kind else {
                unreachable!("tables are ByPosition");
            };
            let to = &self.memory[i][run];
            let Some(from) = entry(&self.files[&i], to.bytes(), every, position) else {
                return device(format!(
                    "{} has no entry for {position}",
                    self.tensors[i].name
                ));
            };
            to.write(0, from)?;
        }
        Ok(())
    }

    fn launch<'a>(&self, p: &'a Loaded, run: usize, position: u32) -> Result<Vec<Queued<'a>>> {
        self.write_tables(p, run, position)?;
        let cores = p.cores.iter().zip(&p.bound[run]);
        cores
            .map(|(c, b)| c.submit(&b.inputs, &b.outputs))
            .collect()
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

/// Write the weights, one thread per home core. Returns the files that later runs read again.
fn upload(
    dir: &Path,
    packet: &NeuronPacket,
    memory: &[Vec<Arc<Tensor>>],
) -> Result<HashMap<usize, Mmap>> {
    let kept = on_every_core(packet.cores, |core| {
        let mut kept = Vec::new();
        for (i, t) in packet.tensors.iter().enumerate() {
            let (Some(name), true) = (t.kind.file(), t.home == core) else {
                continue;
            };
            let file = map(dir.join(name))?;
            let expect = match t.kind {
                Kind::ByPosition { every, .. } => {
                    let uses = |c: &Vec<Binding>| c.iter().any(|b| b.tensor as usize == i);
                    let users = packet.programs.iter().filter(|p| p.cores.iter().any(uses));
                    let entries = users.map(|p| p.context / every).max().unwrap_or(0);
                    bytes(t) * entries as usize
                }
                _ => bytes(t),
            };
            if file.len() != expect {
                return device(format!("{name}: {} bytes, not {expect}", file.len()));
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

/// A step on the device: its decode, and the seal that follows a position that fills a block.
struct Step<'a> {
    runs: Vec<Queued<'a>>,
    sampled: &'a Tensor,
}

impl Step<'_> {
    fn finish(self) -> Result<u32> {
        for run in self.runs {
            run.wait()?;
        }
        let id = self.sampled.read_queued()?.wait()?;
        Ok(u32::from_le_bytes([id[0], id[1], id[2], id[3]]))
    }
}

/// One sequence at a time, on a packet with one decode rung of one row.
pub struct NeuronEngine {
    set: NeuronPrograms,
    decode: usize,
    seal: Option<(usize, u32)>,
    /// The id the device feeds to the next decode.
    next: Option<u32>,
    /// A failed run leaves the caches and the other cores in an unknown state.
    failed: bool,
}

impl NeuronEngine {
    pub fn load(nrt: &Arc<Nrt>, dir: &Path) -> Result<Self> {
        let set = NeuronPrograms::load(nrt, dir)?;
        let mut decodes = (0..set.programs.len()).filter(|&i| set.programs[i].role == Role::Decode);
        let (Some(decode), None) = (decodes.next(), decodes.next()) else {
            return device("the packet has not exactly one decode rung");
        };
        if set.programs[decode].rows != 1 {
            return device("the decode rung is not one row");
        }
        let seal = set
            .programs
            .iter()
            .enumerate()
            .find_map(|(i, p)| match p.role {
                Role::Seal { block } => Some((i, block)),
                Role::Decode => None,
            });
        let engine = NeuronEngine {
            set,
            decode,
            seal,
            next: None,
            failed: false,
        };
        tracing::info!(packet = %dir.display(), context = engine.context(), "trainium engine ready");
        Ok(engine)
    }

    pub fn context(&self) -> u32 {
        self.set.programs[self.decode].context
    }

    /// Test only, until there is a prefill program: take the whole cache of an already prefilled
    /// prompt from `<dir>/<tensor>.bin`.
    pub fn restore_cache_for_test(&mut self, dir: &Path) -> Result<()> {
        for (t, copies) in self.set.tensors.iter().zip(&self.set.memory) {
            if matches!(t.kind, Kind::State | Kind::StateFrom { .. }) {
                let file = map(dir.join(format!("{}.bin", t.name)))?;
                if file.len() != copies[0].bytes() {
                    return device(format!("{}: {} bytes", t.name, file.len()));
                }
                copies[0].write(0, &file)?;
            }
        }
        Ok(())
    }

    /// Refuse what cannot run before anything is launched, and put `id` where the next decode reads it.
    fn prepare(&mut self, position: u32, id: u32, steps: u32) -> Result<()> {
        if self.failed {
            return device("an earlier run failed");
        }
        let context = self.context();
        if position.checked_add(steps).is_none_or(|end| end > context) {
            return Err(RuntimeError::ContextLength(format!(
                "{steps} tokens from position {position} of {context}"
            )));
        }
        if self.next != Some(id) {
            for (t, copies) in self.set.tensors.iter().zip(&self.set.memory) {
                if matches!(t.kind, Kind::NextToken) {
                    copies[0].write(0, &id.to_le_bytes())?;
                }
            }
            self.next = Some(id);
        }
        Ok(())
    }

    fn step(&self, run: usize, position: u32) -> Result<Step<'_>> {
        let p = &self.set.programs[self.decode];
        let mut runs = self.set.launch(p, run, position)?;
        if let Some((seal, _)) = self.seal.filter(|(_, block)| (position + 1) % block == 0) {
            runs.extend(self.set.launch(&self.set.programs[seal], run, position)?);
        }
        let sampled = p.sampled.expect("NeuronPacket::check found it");
        Ok(Step {
            runs,
            sampled: &self.set.memory[sampled][run],
        })
    }

    fn settle<T>(&mut self, out: Result<T>) -> Result<T> {
        self.failed = out.is_err();
        out
    }

    /// The token after `id` at `position`.
    pub fn decode(&mut self, position: u32, id: u32) -> Result<u32> {
        self.prepare(position, id, 1)?;
        let out = self.step(0, position).and_then(Step::finish);
        let out = self.settle(out)?;
        self.next = Some(out);
        Ok(out)
    }

    /// `steps` tokens after `id`, with the next step queued while one runs: the device feeds each
    /// token back itself.
    pub fn decode_ahead(&mut self, position: u32, id: u32, steps: u32) -> Result<Vec<u32>> {
        self.prepare(position, id, steps)?;
        let ids = self.run_ahead(position, steps);
        let ids = self.settle(ids)?;
        self.next = ids.last().copied().or(self.next);
        Ok(ids)
    }

    fn run_ahead(&self, position: u32, steps: u32) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(steps as usize);
        let mut queued = VecDeque::with_capacity(IN_FLIGHT);
        for i in 0..steps {
            if queued.len() == IN_FLIGHT {
                let oldest: Step<'_> = queued.pop_front().expect("it is full");
                ids.push(oldest.finish()?);
            }
            queued.push_back(self.step(i as usize % IN_FLIGHT, position + i)?);
        }
        for step in queued {
            ids.push(step.finish()?);
        }
        Ok(ids)
    }
}

impl crate::serve::cpu_serve::SlotEngine for NeuronEngine {
    /// Empty until packets carry a prefill program, which the serving wrapper refuses.
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        Vec::new()
    }
    fn prefill_slot(&mut self, _slot: usize, _prompt: &[u32]) -> Result<u32> {
        Err(RuntimeError::Rejected("no prefill program".into()))
    }
    fn prefill_slot_chunk(&mut self, _slot: usize, _prompt: &[u32], _ch: Chunk) -> Result<()> {
        Err(RuntimeError::Rejected("no prefill program".into()))
    }
    fn last_token(&self) -> Result<u32> {
        Err(RuntimeError::Rejected("no prefill program".into()))
    }
    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        _kvlen: &[u32],
        ids: &[u32],
        _dp: usize,
    ) -> Result<Vec<u32>> {
        let (&[position], &[id]) = (pos, ids) else {
            return Err(RuntimeError::Rejected(format!("{} slots of 1", pos.len())));
        };
        Ok(vec![self.decode(position, id)?])
    }
    fn batch(&self) -> usize {
        1
    }
    fn decode_rungs(&self) -> Vec<u32> {
        vec![1]
    }
    fn decode_prog_for(&self, _rows: usize) -> (usize, u32) {
        (self.decode, 1)
    }
    /// Only an exact continuation resumes: a seal has rewritten the blocks behind the last one.
    fn ring_slack(&self) -> u32 {
        0
    }
    fn max_ctx(&self) -> usize {
        self.context() as usize
    }
    fn describe(&self) -> String {
        let cores = self.set.programs[self.decode].cores.len();
        format!("trainium cores={cores} rows=1")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_entry_covers_its_positions_and_ends_with_the_file() {
        let table: Vec<u8> = (0..12).collect();
        assert_eq!(entry(&table, 4, 1, 2), Some(&[8, 9, 10, 11][..]));
        assert_eq!(entry(&table, 4, 1, 3), None);
        assert_eq!(entry(&table, 4, 128, 127), Some(&[0, 1, 2, 3][..]));
        assert_eq!(entry(&table, 4, 128, 128), Some(&[4, 5, 6, 7][..]));
    }
}
