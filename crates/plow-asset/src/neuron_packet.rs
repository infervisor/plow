//! Trainium packet (`packet.json`): the compiled programs of one chip, the HBM stack that holds each
//! tensor, and the bytes of it every core binds. The runtime places and binds from this alone.

use std::collections::{BTreeMap, HashSet};

use hwspec::aws::isa::{Dtype, HbmMap, NeuronIsa};
use serde::{Deserialize, Serialize};

use crate::tile_program::{dtype_name, Io};

pub const VERSION: u32 = 1;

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
    /// Kept between runs, zero at load.
    State,
    /// State that every sequence starts from this file.
    StateFrom { file: String },
    /// Each row's next token id. The host writes it when a sequence starts; a decode run updates it.
    NextToken,
    /// Token ids a run sampled, for the host.
    Sampled,
    /// Written by the host before a run: entry `position / every` of this file. One row only, so the
    /// runtime needs no rope, mask or cache address rule.
    ByPosition { file: String, every: u32 },
}

impl Kind {
    pub fn file(&self) -> Option<&str> {
        match self {
            Kind::Weight { file } | Kind::StateFrom { file } | Kind::ByPosition { file, .. } => {
                Some(file)
            }
            Kind::State | Kind::NextToken | Kind::Sampled => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Decode,
    /// Rewrites a full KV block into its read-only form, after the decode of every `block`-th position.
    Seal {
        block: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub role: Role,
    pub rows: u32,
    /// Positions its caches hold per row.
    pub context: u32,
    /// Executable in the packet directory. Every core loads the same one.
    pub neff: String,
    /// The cores exchange data and must all launch it.
    pub collective: bool,
    /// Bindings of each core, by core number.
    pub cores: Vec<Vec<Binding>>,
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

impl NeuronPacket {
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
        for t in &self.tensors {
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
            *used = used.saturating_add(bytes);
        }
        if let Some((stack, used)) = stacks.iter().find(|(_, b)| **b > map.stack_usable.0) {
            return Err(format!("HBM stack {stack} would hold {used} bytes"));
        }
        for p in &self.programs {
            if p.cores.len() != self.cores as usize {
                return Err(format!("{}: {} cores bound", p.neff, p.cores.len()));
            }
            if !plain_name(&p.neff) {
                return Err(format!("{}: not in the packet", p.neff));
            }
            if matches!(p.role, Role::Seal { block } if block == 0 || p.context % block != 0) {
                return Err(format!("{}: {:?} of {}", p.neff, p.role, p.context));
            }
            for (core, bindings) in (0..).zip(&p.cores) {
                self.check_bindings(core, bindings, &map)
                    .and_then(|()| self.check_host_io(p, bindings))
                    .map_err(|e| format!("{} core {core}: {e}", p.neff))?;
            }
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
            if b.io == Io::Out && matches!(t.kind, Kind::Weight { .. } | Kind::ByPosition { .. }) {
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
    fn check_host_io(&self, p: &Program, bindings: &[Binding]) -> Result<(), String> {
        let mut sampled = 0;
        for b in bindings {
            let t = self.tensor(b)?;
            match t.kind {
                Kind::ByPosition { every, .. }
                    if p.rows != 1 || every == 0 || p.context % every != 0 =>
                {
                    return Err(format!(
                        "{} every {every} positions of {} x {}",
                        t.name, p.rows, p.context
                    ));
                }
                Kind::Sampled | Kind::NextToken if t.bytes() != Some(u64::from(p.rows) * 4) => {
                    return Err(format!("{} is not one id per row", t.name));
                }
                Kind::Sampled => sampled += u32::from(b.io == Io::Out),
                _ => {}
            }
        }
        let expect = u32::from(p.role == Role::Decode);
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

    /// Bytes `core` binds in `program` outside its own stack, where it reads at `HbmMap::near`.
    pub fn near_bytes(&self, isa: &NeuronIsa, program: &Program, core: u32) -> Option<u64> {
        let map = isa.hbm?;
        let bindings = program.cores.get(core as usize)?;
        let near = bindings.iter().filter(|b| {
            self.tensor(b)
                .is_ok_and(|t| map.bandwidth(core, t.home) == Some(map.near))
        });
        Some(near.map(|b| b.bytes).sum())
    }
}

fn plain_name(file: &str) -> bool {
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
                context: 4096,
                neff: "decode_r1.neff".into(),
                collective: true,
                cores: cores.collect(),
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
            assert_eq!(p.near_bytes(&NEURONCORE_V3, &p.programs[0], core), Some(0));
        }
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<NeuronPacket>(&text).unwrap(), p);
    }

    #[test]
    fn near_memory_is_counted_and_the_far_half_is_refused() {
        let mut p = packet();
        p.tensors[0].home = 2;
        p.check(&NEURONCORE_V3).unwrap();
        let near = |core| p.near_bytes(&NEURONCORE_V3, &p.programs[0], core);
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
    }

    #[test]
    fn bad_bindings_are_refused() {
        let core0 = |p: &mut NeuronPacket, i: usize, edit: fn(&mut Binding)| {
            edit(&mut p.programs[0].cores[0][i]);
        };
        assert!(refused(|p| core0(p, 0, |b| b.offset = 8193)).contains("outside w0"));
        assert!(refused(|p| core0(p, 0, |b| b.offset = u64::MAX)).contains("outside w0"));
        assert!(refused(|p| core0(p, 0, |b| b.tensor = 99)).contains("no tensor 99"));
        assert!(refused(|p| core0(p, 2, |b| b.tensor = 5)).contains("not updated in place"));
        assert!(refused(|p| core0(p, 2, |b| b.arg = "w".into())).contains("not updated in place"));
        assert!(refused(|p| core0(p, 0, |b| b.io = Io::Out)).contains("overwrite w0"));
        assert!(refused(|p| p.programs[0].cores.truncate(7)).contains("7 cores bound"));
    }
    #[test]
    fn files_stay_in_the_packet_and_host_tables_cover_the_context() {
        let kind = |k: Kind| refused(|p| p.tensors[0].kind = k);
        for file in ["../w.bin", "/w.bin", ""] {
            assert!(kind(Kind::Weight { file: file.into() }).contains("not in the packet"));
        }
        let table = |every| Kind::ByPosition {
            file: "pos.bin".into(),
            every,
        };
        let mut p = packet();
        p.tensors[0].kind = table(128);
        p.check(&NEURONCORE_V3).unwrap();
        assert!(kind(table(0)).contains("every 0"));
        assert!(kind(table(3)).contains("every 3"));
        assert!(refused(|p| {
            p.tensors[0].kind = table(1);
            p.programs[0].rows = 2;
        })
        .contains("2 x 4096"));
    }

    #[test]
    fn a_decode_returns_one_token_tensor_and_a_seal_returns_none() {
        assert!(refused(|p| {
            p.programs[0].cores[3].pop();
        })
        .contains("core 3: returns tokens in 0"));
        assert!(refused(|p| p.programs[0].rows = 2).contains("one id per row"));
        assert!(refused(|p| p.programs[0].role = Role::Seal { block: 128 }).contains("not 0"));
        assert!(refused(|p| p.programs[0].role = Role::Seal { block: 100 }).contains("100"));
    }
}
