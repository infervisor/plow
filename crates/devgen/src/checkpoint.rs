//! Checkpoint (safetensors) reads: shard discovery, per-layer `layer_scalar`
//! immediates, and tensor-name coverage. Split out of `lib.rs` (module breakdown);
//! pure I/O — no `Cfg`/`Builder` deps. `layer_scalars`/`validate_coverage` are the
//! cross-module entry points; the rest are module-private.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::Value;

/// `__metadata__` key `scripts/tts/header_only.py` writes on a safetensors file that carries a
/// header and no tensor data. Explicit, so a truncated real checkpoint is still an error.
const HEADER_ONLY: &str = "plow.header_only";

static HEADER_ONLY_READ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this process has bound any header-only checkpoint; its packets are structure-only.
pub(crate) fn header_only_used() -> bool {
    HEADER_ONLY_READ.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `dir`'s shards are header-only (and records that they were read).
pub(crate) fn header_only_dir(dir: &Path) -> bool {
    has_shards(dir)
        && shard_files(dir)
            .iter()
            .any(|p| read_header(p).unwrap_or_else(|e| panic!("{e}")).header_only)
}

struct Header {
    json: Value,
    data_start: u64,
    header_only: bool,
}

fn read_header(path: &Path) -> Result<Header, String> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut length = [0; 8];
    file.read_exact(&mut length)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let header_bytes = u64::from_le_bytes(length);
    let mut bytes =
        vec![
            0;
            usize::try_from(header_bytes)
                .map_err(|_| format!("{}: safetensors header is too large", path.display()))?
        ];
    file.read_exact(&mut bytes)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let json: Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("{}: bad safetensors header: {error}", path.display()))?;
    if !json.is_object() {
        return Err(format!(
            "{}: safetensors header is not an object",
            path.display()
        ));
    }
    let data_start = 8u64
        .checked_add(header_bytes)
        .ok_or_else(|| format!("{}: safetensors offset overflows", path.display()))?;
    let header_only = json["__metadata__"][HEADER_ONLY] == "1";
    if header_only {
        let len = file
            .metadata()
            .map_err(|error| format!("{}: {error}", path.display()))?
            .len();
        if len != data_start {
            return Err(format!(
                "{}: header-only marker on a file that carries tensor data",
                path.display()
            ));
        }
        HEADER_ONLY_READ.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(Header {
        json,
        data_start,
        header_only,
    })
}

fn has_shards(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.filter_map(Result::ok)
            .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("safetensors"))
    })
}

pub(crate) struct TensorReader {
    entries: HashMap<String, TensorEntry>,
}

struct TensorEntry {
    path: PathBuf,
    offset: u64,
    bytes: usize,
    dtype: String,
    shape: Vec<u64>,
    header_only: bool,
}

impl plow_asset::neuron_weights::Tensors for TensorReader {
    fn shape(&self, name: &str) -> Result<&[u64], String> {
        self.shape(name)
    }

    fn read(
        &self,
        name: &str,
        range: Option<std::ops::Range<usize>>,
    ) -> Result<(&str, Vec<u8>), String> {
        match range {
            Some(range) => self.read_range(name, range),
            None => self.read(name),
        }
    }
}

impl TensorReader {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let mut entries = HashMap::new();
        for path in shard_files(dir) {
            let Header {
                json: header,
                data_start,
                header_only,
            } = read_header(&path)?;
            for (name, value) in header.as_object().expect("checked object") {
                if name == "__metadata__" {
                    continue;
                }
                let offsets = value["data_offsets"]
                    .as_array()
                    .filter(|offsets| offsets.len() == 2)
                    .ok_or_else(|| format!("{name}: missing safetensors data offsets"))?;
                let start = offsets[0]
                    .as_u64()
                    .ok_or_else(|| format!("{name}: invalid safetensors start offset"))?;
                let end = offsets[1]
                    .as_u64()
                    .ok_or_else(|| format!("{name}: invalid safetensors end offset"))?;
                let entry = TensorEntry {
                    path: path.clone(),
                    offset: data_start
                        .checked_add(start)
                        .ok_or_else(|| format!("{name}: safetensors offset overflows"))?,
                    bytes: usize::try_from(
                        end.checked_sub(start)
                            .ok_or_else(|| format!("{name}: safetensors offsets are reversed"))?,
                    )
                    .map_err(|_| format!("{name}: safetensors tensor is too large"))?,
                    dtype: value["dtype"]
                        .as_str()
                        .ok_or_else(|| format!("{name}: missing safetensors dtype"))?
                        .to_owned(),
                    shape: serde_json::from_value(value["shape"].clone())
                        .map_err(|e| format!("{name}: safetensors shape: {e}"))?,
                    header_only,
                };
                if entries.insert(name.clone(), entry).is_some() {
                    return Err(format!("duplicate checkpoint tensor {name}"));
                }
            }
        }
        Ok(Self { entries })
    }

    pub(crate) fn tensor_info(&self, name: &str) -> Result<(&str, usize), String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("checkpoint has no {name}"))?;
        Ok((entry.dtype.as_str(), entry.bytes))
    }

    pub(crate) fn shape(&self, name: &str) -> Result<&[u64], String> {
        let entry = self.entries.get(name);
        let entry = entry.ok_or_else(|| format!("checkpoint has no {name}"))?;
        Ok(&entry.shape)
    }

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub(crate) fn weight_source(
        &self,
        name: &str,
    ) -> Result<plow_asset::packet_weights::WeightSource, String> {
        let (dtype, _) = self.tensor_info(name)?;
        let dt = plow_asset::packet_weights::WeightDType::from_safetensors(dtype)
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(plow_asset::packet_weights::WeightSource::new(name, dt))
    }

    /// Look up a matching per-row F32 scale tensor for a pre-quantized `F8_E4M3` weight.
    pub(crate) fn fp8_row_scale_source(
        &self,
        weight_name: &str,
        expected_rows: usize,
    ) -> Option<plow_asset::packet_weights::WeightSource> {
        let candidates = [
            format!("{weight_name}_scale"),
            weight_name
                .strip_suffix(".weight")
                .map(|s| format!("{s}.weight_scale"))
                .unwrap_or_default(),
        ];
        for cand in candidates {
            if cand.is_empty() {
                continue;
            }
            if let Ok((dtype, bytes)) = self.tensor_info(&cand) {
                if dtype == "F32" && bytes == expected_rows * 4 {
                    return Some(plow_asset::packet_weights::WeightSource::new(
                        cand,
                        plow_asset::packet_weights::WeightDType::F32,
                    ));
                }
            }
        }
        None
    }

    pub(crate) fn elem_count(&self, name: &str) -> Result<usize, String> {
        let (dtype, bytes) = self.tensor_info(name)?;
        let elem = match dtype {
            "F32" => 4,
            "BF16" | "F16" => 2,
            "F8_E4M3" => 1,
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        if bytes % elem != 0 {
            return Err(format!("{name}: byte len {bytes} not divisible by {elem}"));
        }
        Ok(bytes / elem)
    }

    pub(crate) fn read(&self, name: &str) -> Result<(&str, Vec<u8>), String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("checkpoint has no {name}"))?;
        self.read_range(name, 0..entry.bytes)
    }

    pub(crate) fn read_range(
        &self,
        name: &str,
        range: std::ops::Range<usize>,
    ) -> Result<(&str, Vec<u8>), String> {
        use std::io::{Read, Seek, SeekFrom};
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("checkpoint has no {name}"))?;
        if range.start > range.end || range.end > entry.bytes {
            return Err(format!("{name}: checkpoint read is outside the tensor"));
        }
        if entry.header_only {
            return Ok((&entry.dtype, vec![0; range.len()]));
        }
        let offset = entry
            .offset
            .checked_add(range.start as u64)
            .ok_or_else(|| format!("{name}: checkpoint offset overflows"))?;
        let mut file = std::fs::File::open(&entry.path)
            .map_err(|error| format!("{}: {error}", entry.path.display()))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| format!("{}: {error}", entry.path.display()))?;
        let mut bytes = vec![0; range.len()];
        file.read_exact(&mut bytes)
            .map_err(|error| format!("{}: {error}", entry.path.display()))?;
        Ok((&entry.dtype, bytes))
    }
}

/// Read the `layer_scalar` values out of the checkpoint.
///
/// The RESIDUAL op takes its scale as an IMMEDIATE in the packet, not as a tensor — so the
/// compiler, not the runtime, has to know it. That means plowc reads the safetensors
/// headers. This is the right place for it: `layer_scalar` is a compile-time constant of
/// the network, exactly like the tile size.
/// Discover the checkpoint's shard files, newest-bug-first.
///
/// FIXED: this used to read `model.safetensors.index.json` unconditionally and
/// panic on the Gemma-4 12B checkpoint, which is a single unsharded
/// `model.safetensors` with **no index file at all**. It also trusted the index
/// on the 31B *partial* checkpoint, whose `model.safetensors.index.json` names
/// files (`model-0000N-of-00002.safetensors`) that do not exist on disk — only
/// the `.partial.safetensors` ones do.
///
/// So don't trust the index: enumerate what is actually there. Same resolution
/// order as `plowrt::memory::container::Safetensors::open_dir` — a complete
/// non-partial shard set, else a partial set, else single-file
/// `model.safetensors`.
fn shard_files(dir: &Path) -> Vec<PathBuf> {
    let mut sets: HashMap<(u32, bool), Vec<(u32, PathBuf)>> = HashMap::new();
    let mut single = None;
    for ent in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let ent = ent.unwrap();
        let fname = ent.file_name();
        let Some(f) = fname.to_str() else { continue };
        if f == "model.safetensors" {
            single = Some(ent.path());
            continue;
        }
        // Suffix must be exactly ".safetensors" so sidecars like
        // "model-00001-of-00002.safetensors.header.json" don't match.
        let Some(rest) = f.strip_prefix("model-") else {
            continue;
        };
        let Some((i, rest)) = rest.split_once("-of-") else {
            continue;
        };
        let (t, partial) = match rest.strip_suffix(".partial.safetensors") {
            Some(t) => (t, true),
            None => match rest.strip_suffix(".safetensors") {
                Some(t) => (t, false),
                None => continue,
            },
        };
        let (Ok(i), Ok(t)) = (i.parse::<u32>(), t.parse::<u32>()) else {
            continue;
        };
        sets.entry((t, partial)).or_default().push((i, ent.path()));
    }
    // Complete = exactly 1..=t (HF's 1-based `model-0000i-of-0000N`) or exactly 0..=t (OpenAI's
    // 0-based numbering: gpt-oss ships model-00000..00002-of-00002, N+1 files).
    let mut complete: Vec<_> = sets
        .iter()
        .filter(|((t, _), v)| {
            let mut ix: Vec<u32> = v.iter().map(|(i, _)| *i).collect();
            ix.sort_unstable();
            ix.dedup();
            ix == (1..=*t).collect::<Vec<_>>() || ix == (0..=*t).collect::<Vec<_>>()
        })
        .collect();
    // Prefer the non-partial set when both are complete at the same total.
    complete.sort_by_key(|((t, p), _)| (*p, *t));
    if complete.len() > 1 {
        let keys: Vec<_> = complete.iter().map(|(k, _)| **k).collect();
        assert!(
            keys.len() == 2 && keys[0].0 == keys[1].0 && keys[0].1 != keys[1].1,
            "{}: ambiguous checkpoint — {} complete shard sets {keys:?}; a stray shard-named \
             file silently changes what loads",
            dir.display(),
            keys.len()
        );
    }
    if let Some((_, v)) = complete.first() {
        let mut v = (*v).clone();
        v.sort_by_key(|(i, _)| *i);
        return v.into_iter().map(|(_, p)| p).collect();
    }
    if let Some((k, v)) = sets.iter().next() {
        panic!(
            "{}: incomplete shard set (-of-{:05}{}): {} of {} present",
            dir.display(),
            k.0,
            if k.1 { " .partial" } else { "" },
            v.len(),
            k.0
        );
    }
    // Published checkpoints with their own shard names (Qwen3.8-27B-FP8: layers-N, mtp, outside):
    // the index's file set, every file present.
    if single.is_none() {
        let index = dir.join("model.safetensors.index.json");
        if let Ok(text) = std::fs::read_to_string(&index) {
            let v: serde_json::Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", index.display()));
            let files: std::collections::BTreeSet<&str> = v["weight_map"]
                .as_object()
                .unwrap_or_else(|| panic!("{}: no weight_map", index.display()))
                .values()
                .filter_map(serde_json::Value::as_str)
                .collect();
            let paths: Vec<PathBuf> = files.iter().map(|f| dir.join(f)).collect();
            if let Some(missing) = paths.iter().find(|p| !p.is_file()) {
                panic!(
                    "{}: indexed shard {} missing",
                    dir.display(),
                    missing.display()
                );
            }
            if !paths.is_empty() {
                return paths;
            }
        }
    }
    // THE fallback that was missing: single-file, no index (Gemma-4 12B).
    vec![single.unwrap_or_else(|| {
        panic!(
            "{}: no safetensors checkpoint (looked for \
             model-{{i}}-of-{{n}}[.partial].safetensors and model.safetensors)",
            dir.display()
        )
    })]
}

pub(crate) fn layer_scalars(dir: &Path, layers: u32, prefix: &str) -> Vec<f32> {
    // Config-only / net-json emit: with no safetensors there is nothing to read
    // the learned scalar from, but `layer_scalar` is only a RESIDUAL immediate —
    // it changes numerics, never the packet structure or the counter graph. Fall
    // back to the identity scale (1.0) so a structural devblob emit succeeds, and
    // say so on stderr, mirroring the coverage gate's own no-safetensors skip.
    // `shard_files` PANICS on an empty dir, so this guard must precede it.
    if !has_shards(dir) || header_only_dir(dir) {
        eprintln!(
            "devgen: {} has no tensor data — layer_scalar defaults to 1.0 \
             (structural emit; weights are unbound and numerics are not representative)",
            dir.display()
        );
        return vec![1.0f32; layers as usize];
    }
    // name -> shard file, built from the files that actually exist rather than
    // from an index that may be absent (12B) or stale (31B partial).
    let mut hdr_cache: HashMap<PathBuf, (Value, u64)> = HashMap::new();
    let mut map: HashMap<String, PathBuf> = HashMap::new();
    for p in shard_files(dir) {
        // Read ONLY the header, never the 23 GB of shard data behind a few `[1]` scalars.
        let Header {
            json: h,
            data_start,
            ..
        } = read_header(&p).unwrap_or_else(|e| panic!("{e}"));
        for k in h.as_object().expect("header object").keys() {
            if k != "__metadata__" {
                map.insert(k.clone(), p.clone());
            }
        }
        hdr_cache.insert(p, (h, data_start));
    }
    let mut out = Vec::with_capacity(layers as usize);
    for l in 0..layers {
        let name = format!("{prefix}layers.{l}.layer_scalar");
        let path = map
            .get(&name)
            .unwrap_or_else(|| panic!("checkpoint has no {name}"))
            .clone();
        let (hdr, data0) = &hdr_cache[&path];
        let (data0, path) = (*data0, path.clone());
        let ent = &hdr[&name];
        assert_eq!(ent["dtype"].as_str().unwrap(), "BF16", "{name} dtype");
        let off = ent["data_offsets"][0].as_u64().unwrap();
        let mut f = std::fs::File::open(path).unwrap();
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(data0 + off)).unwrap();
        let mut b = [0u8; 2];
        f.read_exact(&mut b).unwrap();
        let bits = (u16::from_le_bytes(b) as u32) << 16;
        out.push(f32::from_bits(bits));
    }
    out
}

/// Every tensor name `dir`'s shards carry, verbatim; empty when it has no shards.
pub(crate) fn shipped_names(dir: &Path) -> HashSet<String> {
    if has_shards(dir) {
        ckpt_names_all(dir)
    } else {
        HashSet::new()
    }
}

/// Every tensor name the checkpoint actually ships, unfiltered.
fn ckpt_names_all(dir: &Path) -> HashSet<String> {
    let mut out = HashSet::new();
    for p in shard_files(dir) {
        let h = read_header(&p).unwrap_or_else(|e| panic!("{e}")).json;
        for k in h.as_object().expect("header object").keys() {
            if k != "__metadata__" {
                out.insert(k.clone());
            }
        }
    }
    out
}

/// The namespaces this checkpoint puts its transformer layers under, DERIVED from the tensor
/// names rather than assumed, with a count each.
///
/// `<something>.layers.<N>.<...>` is the one naming rule every architecture in this tree shares,
/// so the text before the first `.layers.` *is* the weight prefix. Measured, on the checkpoints on
/// this box:
///
/// | checkpoint | derived |
/// |---|---|
/// | GLM-5.2, Llama, Qwen3 | `model.` |
/// | Gemma-4 multimodal | `model.language_model.` (+ a vision-tower namespace) |
/// | Kimi-K3 | `language_model.model.` — and **nothing** under `model.` |
///
/// Returned as a map because a multimodal checkpoint legitimately has more than one (the vision
/// tower has `.layers.` too). The caller does not need to pick the right one — it only needs to
/// know whether the prefix it was *given* is among them.
fn layer_namespaces(names: &HashSet<String>) -> std::collections::BTreeMap<String, usize> {
    let mut out = std::collections::BTreeMap::new();
    for n in names {
        if let Some((head, _)) = n.split_once(".layers.") {
            *out.entry(format!("{head}.layers.")).or_insert(0) += 1;
        }
    }
    out
}

/// Bidirectional checkpoint coverage gate.
///
/// `--hf-dir` has had this since day one (`hf_config::validate_against_checkpoint`,
/// and `tests/hf_dir_compile.rs` calls the two failure modes out by name), but THIS
/// binary — the one every asset-build script actually runs — had no check at all. It
/// declares weights by name and never reads the checkpoint back, and the runtime's
/// only net (`plowrt::memory::container`) errors on a MISSING name, never on an
/// unused one. That is a pull model: extra checkpoint tensors are simply never
/// looked up.
///
/// Measured consequence, gemma-4-E4B-it: after one null-default the emitter produced
/// a clean, loadable, warning-free packet that had silently dropped **5.4 GiB** of
/// per-layer-embedding weights (reporting `weights 8.6 GiB` for a 14.0 GiB model).
/// It would have loaded and generated fluent, wrong text. Both directions matter:
/// the forward check catches a typo'd/renamed weight, the reverse check catches an
/// architecture the emitter does not implement.
///
/// Only `prefix*` names participate. Activations (`act.`), inputs (`in.`), KV rings
/// (`kv.`), compiler-materialised tables (rope) and the fp8 twins (`fp8/`, which live
/// in a sibling directory, not `dir`) are all out of scope by construction.
/// Layer index in a `...layers.<N>....` tensor name, if it has one.
fn layer_of(name: &str) -> Option<usize> {
    let rest = name.split_once(".layers.")?.1;
    rest.split('.').next()?.parse().ok()
}

pub(crate) fn validate_coverage(
    dir: &Path,
    prefix: &str,
    declared: &[String],
    // `--block l..r`: the plan deliberately covers ONLY these layers, so every
    // other layer's weights — and the global ones (embeddings, final norm,
    // lm_head) — are legitimately uncovered. Without this the reverse check
    // reads a block asset as "an architecture the emitter does not implement"
    // and refuses to emit, which is what kept the single-block harness
    // (`examples/block_run.rs`) unusable on any real checkpoint. The FORWARD
    // check is untouched: a weight the block plan binds must still exist.
    block: Option<std::ops::Range<usize>>,
    // Substrings marking a checkpoint tensor as legitimately consumed WITHOUT being declared.
    //
    // The reverse check's whole value is that an unclaimed weight is a missing op, so every entry
    // here is a hole punched in it and must name a mechanism that actually reads the bytes —
    // never "we do not use this". Kimi-K3 needs three, and each is a different mechanism:
    //
    //   `.experts.`        bound by NAME PATTERN, not as packet tensors (`bind_packed_experts`,
    //                      plowrt exec/amd.rs:1621). 494,592 tensors; declaring them would put
    //                      the whole 1.5 TB expert set in the blob's tensor table.
    //   `_res_norm.weight` / `_res_proj.weight`
    //                      FOLDED at load: plowrt's `fold_res_score` (exec/amd.rs:1912) derives
    //                      the declared `*_res_score.weight` [H] f32 from the norm/proj pair,
    //                      because `score_weight = norm.weight * proj.weight.squeeze(0)` and the
    //                      model never uses either factor alone.
    //   `q_b_proj` / `kv_b_proj`
    //                      ABSORBED host-side into `derived.{q_absorb,q_rope,v_absorb}` by
    //                      scripts/kimi_k3_prep.py. The raw factors are genuinely dead once
    //                      absorbed — verified numerically equivalent to ~1e-6 relative.
    //
    // A waiver is a SUBSTRING and therefore blunt: `_res_proj.weight` waives the model-level
    // `output_attn_res_proj.weight` too. That is intended here (same fold, same mechanism) but it
    // is exactly how `output_attn_res` stayed invisible, so widen one only with the mechanism in
    // hand.
    indirect: &[&str],
    // CONDITIONAL waivers: `(suffix, produced_suffix)`. A checkpoint tensor ending `suffix` is
    // covered ONLY IF the plan declares the same name with `suffix` replaced by
    // `produced_suffix` — i.e. only if the thing that consumes it is actually emitted.
    //
    // This exists because a flat substring waiver is what HID the original bug. K3's
    // `output_attn_res_{norm,proj}` end in `_res_norm.weight`/`_res_proj.weight`, so any blanket
    // waiver for the per-layer pairs silently covers the model-level pair too — and the model-level
    // AttnRes being absent was precisely the defect. Keyed on the produced name, a dropped op
    // stops declaring `…_res_score.weight`, its two factors go unclaimed, and the gate fires.
    paired: &[(&str, &str)],
    // The mirror of `indirect`: substrings marking a DECLARED name the checkpoint legitimately
    // does not contain, because something produces it before the bind rather than shipping it.
    // Same rule — each entry names a producer, never "it is fine that this is absent".
    synthesized: &[&str],
) -> Result<(), String> {
    // A directory with NO safetensors at all is not a coverage failure -- there is nothing to
    // cross-check against. Emitting a blob from a bare config.json is legitimate (the structural
    // golden tests do exactly that), and `shard_files` PANICS rather than returning empty, so
    // reaching it here aborts a valid emit. Say so on stderr rather than skipping silently: a
    // genuinely missing checkpoint is still visible, it just no longer kills the process from
    // inside a gate whose whole purpose is comparing two sets, one of which does not exist.
    if !has_shards(dir) {
        eprintln!(
            "devgen: {} has no .safetensors — skipping the checkpoint coverage gate \
             (nothing to compare the plan against)",
            dir.display()
        );
        return Ok(());
    }
    // THE PREFIX ITSELF IS CHECKED FIRST, because a wrong one turns this entire gate into a
    // no-op rather than a failure: `ckpt` and `want` are both filtered by it, so a prefix that
    // matches nothing compares the empty set against the empty set and returns Ok. That is the
    // §4 shape one level up — the check exists, is correct, and nothing routes to it.
    //
    // Kimi-K3 is the live case: all 497 052 language-tower tensors are `language_model.model.…`
    // and ZERO start with `model.`, so a plan declared under `model.` would pass this gate
    // silently, allocate every weight, upload none, and decode from zeroed memory.
    let all = ckpt_names_all(dir);
    let ckpt: HashSet<String> = all
        .iter()
        .filter(|k| k.starts_with(prefix))
        .cloned()
        .collect();
    if ckpt.is_empty() {
        let ns = layer_namespaces(&all);
        return Err(format!(
            "weight prefix `{prefix}` matches NOTHING in {} ({} tensors).\n\
             The coverage gate below compares declared-vs-shipped WITHIN the prefix, so an \
             unmatched prefix makes it compare two empty sets and pass — every weight would then \
             be allocated, never uploaded, and read as zeros at run time.\n\
             This checkpoint's own layer namespaces, derived from its tensor names:\n    {}\n\
             Fix the prefix the plan declares (devgen `Cfg::prefix` / `GlmCfg::prefix`, \
             plowc `HfSynthesis::prefix`), not this gate.",
            dir.display(),
            all.len(),
            if ns.is_empty() {
                "(none — no tensor name contains `.layers.`)".to_string()
            } else {
                ns.iter()
                    .map(|(p, n)| format!("{p}*  ({n} tensors)"))
                    .collect::<Vec<_>>()
                    .join("\n    ")
            },
        ));
    }
    // A weight is covered if the plan binds EITHER the bf16 tensor or its fp8 twin.
    // Under PLOW_FP8 the projections are declared as `fp8/<name>` (the twins live in a
    // sibling dir, so they are not in `ckpt`) and the bf16 original is deliberately
    // superseded — counting it "uncovered" would fail every fp8 build.
    //
    // THIS STRIP IS A COVERAGE MAPPING, NOT A KEY LOOKUP. It answers "is the bf16 weight <name>
    // covered by something the plan binds?", so it maps the twin's name back to the bf16 name it
    // supersedes. It is NOT the fp8 checkpoint key rule: that key is `fp8/<name>` VERBATIM, prefix
    // included, and nothing strips it on the way in (see the `fp8/` key contract in lib.rs). The
    // distinction matters because a loader that copied this line is precisely how the two-spelling
    // bug happened — a freshly quantized checkpoint could not load at all.
    let want: HashSet<&str> = declared
        .iter()
        .map(|s| {
            s.strip_prefix("fp8/")
                .or_else(|| s.strip_prefix("mxfp4/"))
                .or_else(|| s.strip_prefix("affineq4/"))
                .unwrap_or(s.as_str())
        })
        .filter(|n| n.starts_with(prefix))
        .collect();

    // Forward: only bf16 names are resolvable against `dir`. fp8 twins are checked by
    // the loader against the twin directory, not here.
    let mut missing: Vec<&str> = declared
        .iter()
        .map(|s| s.as_str())
        .filter(|n| n.starts_with(prefix) && !ckpt.contains(*n))
        // Produced before the bind — see `synthesized`'s contract above.
        .filter(|n| !synthesized.iter().any(|w| n.contains(w)))
        .collect();
    // `layer_scalar` is read by `layer_scalars()` as a compile-time immediate and
    // folded into the residual epilogue, so it is legitimately never declared.
    let mut uncovered: Vec<&str> = ckpt
        .iter()
        .map(|s| s.as_str())
        .filter(|n| !want.contains(*n) && !n.ends_with(".layer_scalar"))
        // Consumed indirectly — see `indirect`'s contract above.
        .filter(|n| !indirect.iter().any(|w| n.contains(w)))
        // Consumed only if its consumer was emitted — see `paired`'s contract above.
        .filter(|n| {
            !paired.iter().any(|(suf, produced)| {
                n.strip_suffix(suf)
                    .is_some_and(|stem| want.contains(format!("{stem}{produced}").as_str()))
            })
        })
        // In block mode only the block's own layers are in scope.
        .filter(|n| match &block {
            None => true,
            Some(r) => layer_of(n).is_some_and(|l| r.contains(&l)),
        })
        .collect();
    if missing.is_empty() && uncovered.is_empty() {
        return Ok(());
    }
    missing.sort_unstable();
    uncovered.sort_unstable();

    let sample = |v: &[&str]| v.iter().take(8).copied().collect::<Vec<_>>().join("\n    ");
    let mut e = String::from("checkpoint coverage failed:\n");
    if !missing.is_empty() {
        e.push_str(&format!(
            "  plan weights NOT in the checkpoint ({}):\n    {}\n",
            missing.len(),
            sample(&missing)
        ));
    }
    if !uncovered.is_empty() {
        e.push_str(&format!(
            "  checkpoint tensors NOT covered by the plan ({}):\n    {}\n",
            uncovered.len(),
            sample(&uncovered)
        ));
        e.push_str(
            "  -> this checkpoint uses weights this emitter does not implement.\n     \
             Compiling anyway would DROP them and emit a silently-wrong model.\n",
        );
    }
    Err(e)
}

#[cfg(test)]
mod header_only_tests {
    use super::*;

    fn shard(dir: &Path, metadata: Value, data: &[u8]) {
        let header = serde_json::json!({
            "__metadata__": metadata,
            "w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        });
        let raw = serde_json::to_vec(&header).unwrap();
        let mut bytes = (raw.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&raw);
        bytes.extend_from_slice(data);
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("plow-header-only-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn marked_header_only_shards_read_as_zeros_and_mark_the_process() {
        let dir = scratch("marked");
        shard(&dir, serde_json::json!({"plow.header_only": "1"}), &[]);
        let reader = TensorReader::open(&dir).unwrap();
        assert_eq!(reader.read("w").unwrap(), ("F32", vec![0; 24]));
        assert!(header_only_used());
        assert!(header_only_dir(&dir));
        assert_eq!(layer_scalars(&dir, 2, "model."), [1.0, 1.0]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_marker_on_real_data_or_an_unmarked_truncated_shard_is_an_error() {
        let dir = scratch("forged");
        shard(&dir, serde_json::json!({"plow.header_only": "1"}), &[1; 24]);
        assert!(TensorReader::open(&dir)
            .err()
            .unwrap()
            .contains("carries tensor data"));
        shard(&dir, serde_json::json!({}), &[1; 8]);
        let reader = TensorReader::open(&dir).unwrap();
        assert!(
            reader.read("w").is_err(),
            "a truncated real checkpoint must not read as zeros"
        );
        assert!(!header_only_dir(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod paired_tests {
    use super::*;

    const K3_PAIRED: &[(&str, &str)] = &[
        ("_res_norm.weight", "_res_score.weight"),
        ("_res_proj.weight", "_res_score.weight"),
    ];

    /// The `paired` rule reproduced on the two names that mattered.
    ///
    /// This is the regression test for the Kimi-K3 bring-up bug: the model-level
    /// `_apply_output_attn_res` was never emitted, so `output_attn_res_{norm,proj}` sat in the
    /// checkpoint claimed by nothing and the model decoded one constant token forever. A FLAT
    /// substring waiver for `_res_proj.weight` — the obvious way to write this — covers the
    /// model-level pair as collateral and would have kept the bug invisible. Keyed on the
    /// PRODUCED name it does not.
    fn covered(ckpt: &str, declared: &[&str]) -> bool {
        !K3_PAIRED.iter().any(|(suf, produced)| {
            ckpt.strip_suffix(suf)
                .is_some_and(|stem| declared.contains(&format!("{stem}{produced}").as_str()))
        })
    }

    #[test]
    fn the_output_mix_weights_are_covered_only_when_its_op_is_emitted() {
        let norm = "language_model.model.output_attn_res_norm.weight";
        let proj = "language_model.model.output_attn_res_proj.weight";
        let emitted = ["language_model.model.output_attn_res_score.weight"];

        // Op emitted -> its two factors are legitimately undeclared.
        assert!(
            !covered(norm, &emitted),
            "norm should be waived when the mix is emitted"
        );
        assert!(
            !covered(proj, &emitted),
            "proj should be waived when the mix is emitted"
        );

        // Op DROPPED -> both go unclaimed and the gate must fail the emit. Note the per-layer
        // score weights are still declared, which is exactly the state the real bug was in.
        let per_layer = ["language_model.model.layers.0.self_attention_res_score.weight"];
        assert!(
            covered(norm, &per_layer),
            "a dropped output mix must un-cover its norm"
        );
        assert!(
            covered(proj, &per_layer),
            "a dropped output mix must un-cover its proj"
        );
    }

    /// The per-layer pairs keep working, and one layer's score does not cover another's.
    #[test]
    fn a_paired_waiver_does_not_leak_across_stems() {
        let l0 = "language_model.model.layers.0.mlp_res_norm.weight";
        assert!(!covered(
            l0,
            &["language_model.model.layers.0.mlp_res_score.weight"]
        ));
        // A DIFFERENT layer's score must not cover layer 0's weight.
        assert!(covered(
            l0,
            &["language_model.model.layers.1.mlp_res_score.weight"]
        ));
        // Nor must a different stem on the same layer.
        assert!(covered(
            l0,
            &["language_model.model.layers.0.self_attention_res_score.weight"]
        ));
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    fn names(v: &[&str]) -> HashSet<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// The weight prefix is DERIVED from the checkpoint's own names, so a checkpoint that nests
    /// its tower under a wrapper is describable without a per-model patch. Spellings are verbatim
    /// from the three checkpoints on this box (Kimi-K3's from its
    /// `model.safetensors.index.json`: 497 052 `language_model.…` entries, ZERO `model.…`).
    #[test]
    fn the_layer_namespace_is_derived_from_the_tensor_names() {
        let glm = names(&[
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.77.mlp.gate.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]);
        assert_eq!(
            layer_namespaces(&glm).keys().collect::<Vec<_>>(),
            vec!["model.layers."]
        );

        let k3 = names(&[
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.3.self_attn.kv_a_proj_with_mqa.weight",
            "language_model.lm_head.weight",
            "vision_tower.encoder.blocks.0.wqkv.weight",
            "mm_projector.proj.0.weight",
        ]);
        let k3ns = layer_namespaces(&k3);
        assert_eq!(
            k3ns.keys().collect::<Vec<_>>(),
            vec!["language_model.model.layers."]
        );
        // The point of the derivation: `model.` is NOT among them, and a plan declared under it
        // would have matched nothing — which is what made the coverage gate below a no-op.
        assert!(!k3ns.contains_key("model.layers."));

        // A multimodal checkpoint legitimately has MORE THAN ONE, which is why the caller checks
        // membership rather than taking a unique answer.
        let gemma = names(&[
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight",
        ]);
        assert_eq!(layer_namespaces(&gemma).len(), 2);
    }

    /// Counts come out with the namespaces, because the refusal quotes them: "`model.` matches
    /// nothing; this checkpoint has `language_model.model.layers.*` (497 051 tensors)" is
    /// actionable and "prefix mismatch" is not.
    #[test]
    fn the_namespaces_carry_their_tensor_counts() {
        let n = names(&[
            "a.layers.0.w",
            "a.layers.1.w",
            "b.layers.0.w",
            "no_layers_here.weight",
        ]);
        let ns = layer_namespaces(&n);
        assert_eq!(ns.get("a.layers."), Some(&2));
        assert_eq!(ns.get("b.layers."), Some(&1));
        assert_eq!(
            ns.len(),
            2,
            "a name without `.layers.` contributes no namespace"
        );
    }
}
