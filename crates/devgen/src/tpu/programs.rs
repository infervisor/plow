//! Programs over a set's persistent state. Every program takes the whole state in plan order,
//! each tensor aliased to the result of the same index, then its step arguments.

use std::path::Path;

use plow_asset::tpu_object::{ArgKind, ArgSig, ObjectSig};

use super::catalog::{Catalog, Request, TensorSpec};
use super::hlo::{Bin, Elem, Func, Module, Ty, Val};
use super::{gemma4, plan, weights};

/// A checkpoint's set, planned: its weights and the state that fits beside them.
#[derive(Clone, Debug)]
pub struct Planned {
    pub model: gemma4::Model,
    pub set: StateSet,
    pub weights: Vec<weights::Weight>,
    pub weight_bytes: u64,
    pub slot_bytes: u64,
}

/// Plan a checkpoint's set at `ctx` rows per slot with prefill chunks of at most
/// `widest_prefill` rows for TPU v6e. `slots` `None` takes as many as the device holds.
pub fn plan_checkpoint(
    hf_dir: &Path,
    slots: Option<u32>,
    ctx: u32,
    widest_prefill: u32,
) -> Result<Planned, String> {
    plan_checkpoint_for(
        hf_dir,
        &hwspec::google::tpu::TPU_V6E,
        slots,
        ctx,
        widest_prefill,
    )
}

/// Plan a checkpoint's set for the given Google TPU `spec`.
pub fn plan_checkpoint_for(
    hf_dir: &Path,
    spec: &hwspec::GpuSpec,
    slots: Option<u32>,
    ctx: u32,
    widest_prefill: u32,
) -> Result<Planned, String> {
    if spec.vendor != hwspec::Vendor::Google {
        return Err(format!(
            "tpu planner requires a Google TPU spec, got {} ({:?})",
            spec.name, spec.vendor
        ));
    }
    let cfg_path = hf_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(format!("{}: missing config.json", cfg_path.display()));
    }
    let cfg = crate::config::cfg_from(hf_dir);
    if cfg.arch != crate::config::Arch::Gemma4 || !cfg.moe || cfg.top_k == 0 {
        return Err(format!(
            "{}: tpu emitter currently supports routed Gemma-4 MoE checkpoints only",
            hf_dir.display()
        ));
    }
    if cfg.kv_shared != 0 || cfg.ple != 0 || !cfg.tied {
        return Err(format!(
            "{}: unsupported Gemma-4 features (kv_shared={}, ple={}, tied={})",
            hf_dir.display(),
            cfg.kv_shared,
            cfg.ple,
            cfg.tied
        ));
    }
    if cfg.rope_scale != packet::rope::RopeScale::None || (cfg.attn_scale - 1.0).abs() > 1e-6 {
        return Err(format!(
            "{}: unsupported rope_scale or non-unit attn_scale ({})",
            hf_dir.display(),
            cfg.attn_scale
        ));
    }
    if ctx < 128 || ctx % 128 != 0 {
        return Err(format!(
            "ctx {ctx} must be at least 128 and a multiple of 128"
        ));
    }
    if widest_prefill == 0 || widest_prefill >= ctx {
        return Err(format!(
            "widest prefill {widest_prefill} must be in 1..{ctx}"
        ));
    }
    let reader = crate::checkpoint::TensorReader::open_with_sidecars(hf_dir)?;
    let weights = weights::inventory(&reader.tensors(), &cfg.prefix)?;
    let weight_bytes = weights.iter().map(weights::Weight::bytes).sum();
    let layers = plan::kv_layers(&cfg);
    let ring = plan::ring_rows(cfg.window, widest_prefill);
    if cfg.window > 0 && (ring < 128 || ring % 128 != 0) {
        return Err(format!(
            "sliding ring {ring} must be at least 128 and a multiple of 128"
        ));
    }
    let slot_bytes = plan::slot_bytes(&layers, ring, ctx);
    let usable = plan::usable_bytes_for(spec);
    let fit = plan::max_slots(usable, weight_bytes, slot_bytes, widest_prefill);
    let slots = match (slots, fit) {
        (Some(want), Some(fit)) if want <= fit => want,
        (Some(want), fit) => {
            return Err(format!(
                "{want} slots do not fit beside {weight_bytes} bytes of weights and a {widest_prefill}-row prefill: at most {}",
                fit.unwrap_or(0)
            ))
        }
        (None, Some(fit)) => fit,
        (None, None) => return Err("no room for one slot beside the weights".into()),
    };
    Ok(Planned {
        model: gemma4::Model::of(&cfg),
        set: StateSet {
            state: plan::state(&layers, slots, ring, ctx),
            slots,
            ctx,
            ring,
            window: cfg.window,
        },
        weights,
        weight_bytes,
        slot_bytes,
    })
}

/// What every program of a set agrees on.
#[derive(Clone, Debug)]
pub struct StateSet {
    pub state: Vec<(String, Ty)>,
    pub slots: u32,
    pub ctx: u32,
    pub ring: u32,
    pub window: u32,
}

impl StateSet {
    pub(super) fn sig(&self, program: &str, step: &[(&str, &Ty)]) -> ObjectSig {
        let state = self.state.iter().enumerate().map(|(i, (name, ty))| ArgSig {
            name: name.clone(),
            kind: ArgKind::State,
            dtype: ty.elem.sig().into(),
            shape: ty.shape.clone(),
            result: Some(i),
            parts: Vec::new(),
        });
        let step = step.iter().map(|(name, ty)| ArgSig {
            name: name.to_string(),
            kind: ArgKind::Step,
            dtype: ty.elem.sig().into(),
            shape: ty.shape.clone(),
            result: None,
            parts: Vec::new(),
        });
        ObjectSig {
            program: program.to_string(),
            rows: 0,
            slots: self.slots as usize,
            ctx: self.ctx as usize,
            ring: self.ring,
            window: self.window,
            attend: 0,
            pad_clamped: true,
            args: state.chain(step).collect(),
            results: self
                .state
                .iter()
                .map(|(n, _)| n.clone())
                .chain(["out.tokens".to_string()])
                .collect(),
            ..ObjectSig::default()
        }
    }
}

fn one_slot(ty: &Ty) -> Vec<i64> {
    let mut shape = ty.shape.clone();
    shape[0] = 1;
    shape
}

/// 8-bit elements: a graph-level update of such a tensor copies it, so slots are written by
/// the `put_slot` kernel.
fn eight_bit(ty: &Ty) -> bool {
    matches!(
        ty.elem,
        Elem::I8 | Elem::U8 | Elem::F8E4M3Fn | Elem::F8E4M3B11Fnuz
    )
}

fn put_slot(cache: &Ty) -> Request {
    Request {
        kernel: "put_slot".into(),
        args: vec![
            Some(TensorSpec::of(cache)),
            Some(TensorSpec::of(&Ty::new(Elem::I32, &[]))),
            Some(TensorSpec::of(&Ty::new(cache.elem, &one_slot(cache)))),
        ],
        params: serde_json::Value::Null,
        settings: serde_json::Value::Null,
    }
}

/// The cards `swap` and `copy` call: one `put_slot` per distinct cache type.
pub fn slot_requests(set: &StateSet) -> Vec<Request> {
    let mut out: Vec<Request> = Vec::new();
    for (_, ty) in set.state.iter().filter(|(_, ty)| eight_bit(ty)) {
        let r = put_slot(ty);
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Exchange slots `in.a` and `in.b`.
    Swap,
    /// Slot `in.a`'s whole state into slot `in.b`.
    Copy,
    /// Slot `in.a`'s whole state out: one flat result per element type, `out.<type>`, the
    /// state tensors of that type one after another. The state is left as it is.
    Save,
    /// The reverse: `in.<type>` vectors, as `save` returned them, into slot `in.a`.
    Load,
}

/// Element types of a set's state in order of first appearance, each with the state tensors of
/// that type and the elements one slot of each holds.
fn by_type(set: &StateSet) -> Vec<(Elem, Vec<(usize, i64)>)> {
    let mut groups: Vec<(Elem, Vec<(usize, i64)>)> = Vec::new();
    for (i, (_, ty)) in set.state.iter().enumerate() {
        let n: i64 = ty.shape[1..].iter().product();
        match groups.iter_mut().find(|g| g.0 == ty.elem) {
            Some(g) => g.1.push((i, n)),
            None => groups.push((ty.elem, vec![(i, n)])),
        }
    }
    groups
}

/// The `save` or `load` program of a set: one slot's state to or from the host.
fn park_program(
    catalog: &Catalog,
    set: &StateSet,
    mv: Move,
) -> Result<(Module, ObjectSig), String> {
    let name = if mv == Move::Save { "save" } else { "load" };
    let mut module = Module::new(&format!("plow_{name}"));
    let mut f = Func::new("main", true);
    let state: Vec<Val> = set
        .state
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| f.state_arg(ty.clone(), i))
        .collect();
    let index = Ty::new(Elem::I32, &[1]);
    let in_a = f.arg(index.clone());
    let a = f.reshape(&in_a, &[]);
    let zero = f.const_i(Ty::new(Elem::I32, &[]), 0);
    let groups = by_type(set);
    let flat: Vec<Ty> = groups
        .iter()
        .map(|(elem, parts)| Ty::new(*elem, &[parts.iter().map(|p| p.1).sum()]))
        .collect();
    let at = |x: &Val| -> Vec<Val> {
        let mut v = vec![a.clone()];
        v.extend((1..x.ty.shape.len()).map(|_| zero.clone()));
        v
    };
    let mut results: Vec<Val> = state.clone();
    let mut sig;
    if mv == Move::Save {
        for (_, parts) in &groups {
            let pieces: Vec<Val> = parts
                .iter()
                .map(|&(i, n)| {
                    let x = &state[i];
                    let at = at(x);
                    let piece =
                        f.dynamic_slice(x, &at.iter().collect::<Vec<_>>(), &one_slot(&x.ty));
                    f.reshape(&piece, &[n])
                })
                .collect();
            results.push(f.concat(&pieces.iter().collect::<Vec<_>>(), 0));
        }
        sig = set.sig(name, &[("in.a", &index)]);
        sig.results.pop();
        sig.results
            .extend(groups.iter().map(|(e, _)| format!("out.{}", e.sig())));
    } else {
        let names: Vec<String> = groups
            .iter()
            .map(|(e, _)| format!("in.{}", e.sig()))
            .collect();
        for ((_, parts), ty) in groups.iter().zip(&flat) {
            let v = f.arg(ty.clone());
            let mut off = 0;
            for &(i, n) in parts {
                let x = &state[i];
                let piece = f.slice(&v, &[off], &[off + n]);
                let piece = f.reshape(&piece, &one_slot(&x.ty));
                off += n;
                results[i] = if eight_bit(&x.ty) {
                    let request = put_slot(&x.ty);
                    let card = catalog
                        .find(&request)
                        .ok_or_else(|| format!("the catalog has no put_slot card for {}", x.ty))?;
                    catalog.call(&mut module, &mut f, card, &[x, &a, &piece])?
                } else {
                    let at = at(x);
                    f.update_slice(x, &piece, &at.iter().collect::<Vec<_>>())
                };
            }
        }
        results.push(in_a.clone());
        let mut steps: Vec<(&str, &Ty)> = vec![("in.a", &index)];
        steps.extend(names.iter().map(String::as_str).zip(&flat));
        sig = set.sig(name, &steps);
    }
    f.ret(&results.iter().collect::<Vec<_>>());
    module.func(f);
    Ok((module, sig))
}

/// The `swap` or `copy` program of a set.
pub fn slot_program(
    catalog: &Catalog,
    set: &StateSet,
    mv: Move,
) -> Result<(Module, ObjectSig), String> {
    let name = match mv {
        Move::Swap => "swap",
        Move::Copy => "copy",
        Move::Save | Move::Load => return park_program(catalog, set, mv),
    };
    let mut module = Module::new(&format!("plow_{name}"));
    let mut f = Func::new("main", true);
    let state: Vec<Val> = set
        .state
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| f.state_arg(ty.clone(), i))
        .collect();
    let index = Ty::new(Elem::I32, &[1]);
    let (in_a, in_b) = (f.arg(index.clone()), f.arg(index.clone()));
    let (a, b) = (f.reshape(&in_a, &[]), f.reshape(&in_b, &[]));
    let zero = f.const_i(Ty::new(Elem::I32, &[]), 0);

    let mut results = Vec::with_capacity(state.len() + 1);
    for x in &state {
        let at = |slot: &'_ Val| -> Vec<Val> {
            let mut v = vec![slot.clone()];
            v.extend((1..x.ty.shape.len()).map(|_| zero.clone()));
            v
        };
        let (at_a, at_b) = (at(&a), at(&b));
        let (at_a, at_b): (Vec<&Val>, Vec<&Val>) = (at_a.iter().collect(), at_b.iter().collect());
        let size = one_slot(&x.ty);
        let xa = f.dynamic_slice(x, &at_a, &size);
        let moved = if eight_bit(&x.ty) {
            let request = put_slot(&x.ty);
            let card = catalog
                .find(&request)
                .ok_or_else(|| format!("the catalog has no put_slot card for {}", x.ty))?;
            match mv {
                Move::Swap => {
                    let xb = f.dynamic_slice(x, &at_b, &size);
                    let first = catalog.call(&mut module, &mut f, card, &[x, &a, &xb])?;
                    catalog.call(&mut module, &mut f, card, &[&first, &b, &xa])?
                }
                _ => catalog.call(&mut module, &mut f, card, &[x, &b, &xa])?,
            }
        } else {
            match mv {
                Move::Swap => {
                    let xb = f.dynamic_slice(x, &at_b, &size);
                    let first = f.update_slice(x, &xb, &at_a);
                    f.update_slice(&first, &xa, &at_b)
                }
                _ => f.update_slice(x, &xa, &at_b),
            }
        };
        results.push(moved);
    }
    results.push(f.bin(Bin::Add, &in_a, &in_b));
    f.ret(&results.iter().collect::<Vec<_>>());
    module.func(f);
    Ok((module, set.sig(name, &[("in.a", &index), ("in.b", &index)])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tpu::plan::KvLayer;

    fn set() -> StateSet {
        let layers = [
            KvLayer {
                kv_heads: 8,
                head_dim: 256,
                full: false,
            },
            KvLayer {
                kv_heads: 2,
                head_dim: 512,
                full: true,
            },
        ];
        StateSet {
            state: plan::state(&layers, 4, 2048, 4096),
            slots: 4,
            ctx: 4096,
            ring: 2048,
            window: 1024,
        }
    }

    #[test]
    fn a_slot_is_saved_and_loaded_as_one_vector_per_element_type() {
        let s = set();
        let (module, sig) = slot_program(&Catalog::default(), &s, Move::Save).unwrap();
        // two caches and two scale tensors: one 8-bit vector, one f32 vector, state untouched
        let per = |i: usize| s.state[i].1.shape[1..].iter().product::<i64>();
        let caches: i64 = (0..4).filter(|&i| eight_bit(&s.state[i].1)).map(per).sum();
        let scales: i64 = (0..4).filter(|&i| !eight_bit(&s.state[i].1)).map(per).sum();
        assert_eq!(sig.program, "save");
        assert_eq!(sig.results.len(), 6);
        assert!(sig.results[4].starts_with("out.f8") && sig.results[5] == "out.f32");
        assert_eq!(sig.args.len(), 5);
        let text = module.text();
        assert!(
            text.contains(&format!("tensor<{caches}x"))
                && text.contains(&format!("tensor<{scales}xf32>"))
        );

        // loading takes the same vectors back; without a put_slot card it cannot write a cache
        let e = slot_program(&Catalog::default(), &s, Move::Load)
            .map(|_| ())
            .unwrap_err();
        assert!(e.contains("put_slot"), "{e}");
    }

    #[test]
    fn slot_programs_ask_for_one_put_slot_card_per_cache_type() {
        let r = slot_requests(&set());
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].kernel, "put_slot");
        assert_eq!(r[0].args[0].as_ref().unwrap().shape, vec![4, 16, 2048, 256]);
        assert_eq!(r[0].args[1].as_ref().unwrap().shape, Vec::<i64>::new());
        assert_eq!(r[1].args[2].as_ref().unwrap().shape, vec![1, 4, 4096, 512]);
    }

    #[test]
    fn signature_lists_state_then_step_with_each_state_aliased() {
        let s = set();
        let index = Ty::new(Elem::I32, &[1]);
        let sig = s.sig("copy", &[("in.a", &index), ("in.b", &index)]);
        assert_eq!(sig.args.len(), 6);
        assert_eq!(sig.args[3].name, "kv.s.1");
        assert_eq!(sig.args[3].result, Some(3));
        assert_eq!(sig.args[5].kind, ArgKind::Step);
        assert_eq!(sig.results.len(), 5);
        assert_eq!(sig.results[4], "out.tokens");
        assert_eq!(
            (sig.slots, sig.ctx, sig.ring, sig.window),
            (4, 4096, 2048, 1024)
        );
    }
}
