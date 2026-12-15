use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct InterpreterProfile {
    pub(super) tag: &'static str,
    pub(super) decode_file: &'static str,
    pub(super) prefill_file: &'static str,
    pub(super) decode_symbol: &'static str,
    pub(super) prefill_symbol: &'static str,
    pub(super) embedded_decode: &'static str,
}

pub(super) fn interpreter_profile(cc: (u32, u32)) -> Option<InterpreterProfile> {
    match cc {
        (9, 0) => Some(InterpreterProfile {
            tag: "sm90a",
            decode_file: "interp_sm90a.cubin",
            prefill_file: "interp_sm90a_pf.cubin",
            decode_symbol: "_Z12interp_sm90a11PlowProgram",
            prefill_symbol: "_Z15interp_sm90a_pf11PlowProgram",
            embedded_decode: "interp_sm90a",
        }),
        (12, 0) => Some(InterpreterProfile {
            tag: "sm120",
            decode_file: "interp_sm120.cubin",
            prefill_file: "interp_sm120_pf.cubin",
            decode_symbol: "_Z12interp_sm12011PlowProgram",
            prefill_symbol: "_Z15interp_sm120_pf11PlowProgram",
            embedded_decode: "interp_sm120",
        }),
        (8, 9) => Some(InterpreterProfile {
            tag: "sm89",
            decode_file: "interp_sm89.cubin",
            prefill_file: "interp_sm89_pf.cubin",
            decode_symbol: "_Z11interp_sm8911PlowProgram",
            prefill_symbol: "_Z14interp_sm89_pf11PlowProgram",
            embedded_decode: "interp_sm89",
        }),
        _ => None,
    }
}

impl InterpreterProfile {
    /// The file name this arch's build scripts write for `role`. Tried FIRST
    /// when scanning the assets dir — and never trusted, because the image
    /// itself says what it is (see [`resolve_interp_image`]).
    pub(super) fn file(&self, role: Role) -> &'static str {
        match role {
            Role::Decode => self.decode_file,
            Role::Prefill => self.prefill_file,
        }
    }

    /// The entry symbol this arch's objects are EXPECTED to carry. Only a
    /// fallback for an image with no readable symbol table; the discovered
    /// symbol wins.
    pub(super) fn symbol(&self, role: Role) -> &'static str {
        match role {
            Role::Decode => self.decode_symbol,
            Role::Prefill => self.prefill_symbol,
        }
    }
}

/// `PLOW_NV_CUBIN{,_PF}` — force one image, bypassing discovery.
pub(super) fn image_override_name(role: Role) -> &'static str {
    match role {
        Role::Decode => "PLOW_NV_CUBIN",
        Role::Prefill => "PLOW_NV_CUBIN_PF",
    }
}

/// A resolved interpreter object: its bytes, the entry symbol IT declares, and
/// a human-readable provenance for the log line.
pub(super) struct InterpImage {
    pub(super) image: Vec<u8>,
    pub(super) entry: String,
    pub(super) source: String,
}

/// Nothing in an assets dir that an interpreter object could plausibly be is
/// anywhere near this large; the cap keeps a stray checkpoint shard sharing the
/// directory from being slurped into memory during discovery.
pub(super) const CUBIN_SCAN_MAX: u64 = 64 << 20;

/// Read a candidate only if it is small enough and starts with ELF64 magic —
/// the two cheap tests that keep discovery off `model.pkt` and the weights.
pub(super) fn read_cubin_candidate(path: &Path) -> Option<Vec<u8>> {
    let md = std::fs::metadata(path).ok()?;
    if !md.is_file() || md.len() > CUBIN_SCAN_MAX {
        return None;
    }
    let image = std::fs::read(path).ok()?;
    cubin::is_elf64_le(&image).then_some(image)
}

pub(super) fn interp_candidate(
    image: &[u8],
    profile: &InterpreterProfile,
    want_sm: u32,
    role: Role,
    fp8_kv: bool,
) -> std::result::Result<String, String> {
    let Some(info) = cubin::inspect(image) else {
        return Err("not an ELF cubin".into());
    };
    if cubin::global_u32(image, plow_asset::mixed_step::OBJECT_CAPABILITY).is_some() {
        return Err("mixed-step auxiliary object is not an ordinary interpreter".into());
    }
    if cubin::global_u32(image, plow_asset::packed_prefill::CAPABILITY).is_some() {
        return Err("packed-prefill auxiliary object is not an ordinary interpreter".into());
    }
    if info.sm != want_sm {
        return Err(format!("built for sm_{}, device is sm_{want_sm}", info.sm));
    }
    if cubin::global_u32(image, "plow_fp8_kv_abi") != fp8_kv.then_some(1) {
        return Err("FP8 KV object capability does not match packet".into());
    }
    match info.interp_entry(role) {
        Some(sym) => Ok(sym.to_string()),
        None if info.entries.is_empty() => Ok(profile.symbol(role).to_string()),
        None => Err(format!(
            "no {} entry — has {}",
            role.as_str(),
            cubin::describe(image)
        )),
    }
}

pub(super) fn embedded_interp_image(
    blob: &DevBlob,
    raw: &[u8],
    profile: &InterpreterProfile,
    want_sm: u32,
    role: Role,
    fp8_kv: bool,
    rejected: &mut Vec<String>,
) -> Option<InterpImage> {
    for s in blob
        .sections
        .iter()
        .filter(|s| s.kind == packet::devbuild::SECT_CUBIN)
    {
        let Some(data) = raw.get(s.offset..s.offset + s.size) else {
            continue;
        };
        match interp_candidate(data, profile, want_sm, role, fp8_kv) {
            Ok(entry) => {
                return Some(InterpImage {
                    image: data.to_vec(),
                    entry,
                    source: format!("embedded section '{}'", s.name),
                })
            }
            Err(why) => rejected.push(format!("embedded '{}': {why}", s.name)),
        }
    }
    None
}

pub(super) fn filesystem_interp_image(
    assets_dir: &Path,
    profile: &InterpreterProfile,
    want_sm: u32,
    role: Role,
    fp8_kv: bool,
    rejected: &mut Vec<String>,
) -> Option<InterpImage> {
    let mut paths = vec![assets_dir.join(profile.file(role))];
    if let Ok(rd) = std::fs::read_dir(assets_dir) {
        let mut rest: Vec<std::path::PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p != &paths[0])
            .collect();
        rest.sort();
        paths.extend(rest);
    }
    for path in paths {
        let Some(image) = read_cubin_candidate(&path) else {
            continue;
        };
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        match interp_candidate(&image, profile, want_sm, role, fp8_kv) {
            Ok(entry) => {
                return Some(InterpImage {
                    image,
                    entry,
                    source: name,
                })
            }
            Err(why) => rejected.push(format!("{name}: {why}")),
        }
    }
    None
}

/// Find the interpreter object for `role` BY CONTENT.
///
/// A cubin names its own SM (`e_flags`) and its own entry points (`.symtab`),
/// so the loader can select the right image out of a bundle instead of trusting
/// file names — which are the one part of the artifact nothing validates. The
/// decode/prefill pair is trivially swappable (`build_sm90a_cubin.sh` derives
/// the prefill path from the decode one, so an argument without the `.cubin`
/// suffix writes decode to `<x>` and prefill to `<x>_pf.cubin`), and the
/// symptom of getting it wrong used to be
/// `cuModuleGetFunction(_Z12interp_sm90a11PlowProgram): CUDA_ERROR_NOT_FOUND`
/// with no indication of what the loaded image actually was.
///
/// Priority: `PLOW_NV_CUBIN{,_PF}` (forced — an override that does not match is
/// an error, never a silent fallback) → embedded `SECT_CUBIN` sections → the
/// assets dir, profile file name first. Candidates whose SM disagrees with the
/// live device are rejected here, where the message can say so, rather than in
/// the driver as `CUDA_ERROR_INVALID_IMAGE` or worse.
///
/// `Ok(None)` = no candidate anywhere carries this role. That is fatal for
/// decode and a documented decode-only fallback for prefill, so the decision
/// belongs to the caller.
pub(super) fn resolve_interp_image(
    assets_dir: &Path,
    blob: &DevBlob,
    raw: &[u8],
    profile: &InterpreterProfile,
    want_sm: u32,
    role: Role,
) -> Result<Option<InterpImage>> {
    let fp8_kv = blob.progs.iter().flat_map(|p| &p.insts).any(|inst| {
        matches!(
            DevOp::from_u16(inst.op),
            Some(DevOp::HeadNormRopeFp8 | DevOp::FlashDecodeFp8 | DevOp::FlashPrefillFp8)
        )
    });
    // Accept an image iff it is a cubin for THIS device carrying THIS role.
    // `None` from `inspect` means unparseable, not "no entry" — a hand-built
    // object with a stripped symbol table still loads under the profile's
    // expected symbol, which is what the pre-discovery loader always did.
    let judge = |image: &[u8]| interp_candidate(image, profile, want_sm, role, fp8_kv);

    // 1. Operator override: forced, and loud when wrong. The CLI flag is read
    // as well as the env var — declaring `--nv-cubin` and then consulting only
    // the environment makes the flag parse and do nothing.
    let var = image_override_name(role);
    let cfg_image = {
        let nv = &crate::config::RuntimeConfig::get().nv;
        match role {
            Role::Decode => nv.cubin.clone(),
            Role::Prefill => nv.cubin_pf.clone(),
        }
    };
    if let Some(p) = cfg_image {
        let path = std::path::PathBuf::from(&p);
        let image = std::fs::read(&path).map_err(|source| RuntimeError::Io {
            path: path.clone(),
            source,
        })?;
        let entry =
            judge(&image).map_err(|why| RuntimeError::Device(format!("{var}={p}: {why}")))?;
        return Ok(Some(InterpImage {
            image,
            entry,
            source: format!("{var}={p}"),
        }));
    }

    let mut rejected: Vec<String> = Vec::new();

    // 2. Embedded sections. The section NAME is not load-bearing: `plowc
    //    --embed-cubin` labels every image `interp_sm120` regardless of the arch
    //    it just compiled, so only the content can decide.
    if let Some(image) =
        embedded_interp_image(blob, raw, profile, want_sm, role, fp8_kv, &mut rejected)
    {
        return Ok(Some(image));
    }

    // 3. The assets dir — the profile's expected name first, then everything
    //    else that looks like a cubin, so a misnamed bundle still serves.
    if let Some(image) =
        filesystem_interp_image(assets_dir, profile, want_sm, role, fp8_kv, &mut rejected)
    {
        return Ok(Some(image));
    }

    if !rejected.is_empty() {
        tracing::debug!(
            role = role.as_str(),
            rejected = rejected.join("; "),
            "no interpreter object matched"
        );
    }
    Ok(None)
}

/// Every cubin-shaped file in the assets dir and what it really contains — the
/// body of the "no object found" errors, so an operator sees the mismatch
/// (wrong arch, swapped pair, stale bundle) instead of just a missing name.
pub(super) fn describe_candidates(assets_dir: &Path) -> String {
    let Ok(rd) = std::fs::read_dir(assets_dir) else {
        return "  (assets dir unreadable)".into();
    };
    let mut paths: Vec<std::path::PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    let lines: Vec<String> = paths
        .iter()
        .filter_map(|p| {
            let image = read_cubin_candidate(p)?;
            Some(format!(
                "  {} — {}",
                p.file_name().unwrap_or_default().to_string_lossy(),
                cubin::describe(&image)
            ))
        })
        .collect();
    if lines.is_empty() {
        "  (no cubin in the assets dir)".into()
    } else {
        lines.join("\n")
    }
}

/// Model-load timeline. Reads `RuntimeConfig::get().load_profile`.
pub(super) fn load_profile() -> bool {
    RuntimeConfig::get().load_profile
}

/// The shared storage-source enum (`Vmm` is the CUDA default —
/// `PLOW_WEIGHT_VMM=0` drops to `Flat`, `PLOW_WEIGHT_SLAB=0` to `PerTensor`;
/// see the `_weight_slab` field doc for the measurements) and its commit
/// chunk.

/// Block until a VMM-slab byte range ending at device address `dend` is
/// committed (no-op for every other storage kind — VMM has no demand paging,
/// so a DMA or memset below the mapper watermark must wait, not fault).
/// Accumulates blocked time into `acc` (ms).
pub(super) fn slab_commit_wait(ws: &WeightSlab, dend: u64, acc: &mut f64) -> Result<()> {
    if let WeightSlab::Vmm(s) = ws {
        if dend > s.base() && dend - s.base() <= s.len() {
            let t = std::time::Instant::now();
            s.wait_mapped(dend - s.base())?;
            *acc += t.elapsed().as_secs_f64() * 1e3;
        }
    }
    Ok(())
}

pub(super) fn slab_carve(
    be: &CudaBackend,
    sections: [usize; 2],
) -> Result<(DeviceMem, [DeviceMem; 2])> {
    let bytes = sections[0]
        .checked_add(sections[1])
        .ok_or_else(|| RuntimeError::Rejected("CUDA slab size overflow".into()))?;
    let slab = be.alloc(0, bytes.max(4) as u64)?;
    let views = [
        slab.subview(0, sections[0] as u64)?,
        slab.subview(sections[0] as u64, sections[1] as u64)?,
    ];
    Ok((slab, views))
}
