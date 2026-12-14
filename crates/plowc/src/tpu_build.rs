//! TPU object build: each emitted StableHLO module compiled and serialized through the PJRT C
//! API of `libtpu.so`, with a build record (`objects.json`). The compile entry points live
//! here, not in the runtime (docs/arch/32-tpu-backend.md, rule R1).

use std::ffi::c_void;
use std::path::Path;

use plow_asset::tpu_object::{ObjectEntry, ObjectKey, ObjectSet, OBJECT_SET};
use plowrt::device::pjrt::PjrtDevice;
use sha2::{Digest, Sha256};

/// Table slots, `(offsetof(PJRT_Api, f) - 40) / 8` in `pjrt_c_api.h`.
mod slot {
    pub const CLIENT_COMPILE: usize = 20;
    pub const EXECUTABLE_DESTROY: usize = 40;
    pub const EXECUTABLE_SERIALIZE: usize = 49;
    pub const LOADED_EXECUTABLE_DESTROY: usize = 50;
    pub const LOADED_EXECUTABLE_GET_EXECUTABLE: usize = 51;
}

/// `CompileOptionsProto { executable_build_options { num_replicas: 1 num_partitions: 1 } }`.
/// Debug options are left to the library: its defaults compile the same code as a client's
/// full default set, and a partial set is refused.
pub const COMPILE_OPTIONS: &[u8] = &[0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];

type Opaque = *mut c_void;

#[repr(C)]
struct Program {
    struct_size: usize,
    extension_start: Opaque,
    code: *const u8,
    code_size: usize,
    format: *const u8,
    format_size: usize,
}

#[repr(C)]
struct Compile {
    struct_size: usize,
    extension_start: Opaque,
    client: Opaque,
    program: *const Program,
    compile_options: *const u8,
    compile_options_size: usize,
    executable: Opaque,
}

#[repr(C)]
struct GetExecutable {
    struct_size: usize,
    extension_start: Opaque,
    loaded_executable: Opaque,
    executable: Opaque,
}

#[repr(C)]
struct Serialize {
    struct_size: usize,
    extension_start: Opaque,
    executable: Opaque,
    serialized_bytes: *const u8,
    serialized_bytes_size: usize,
    serialized_executable: Opaque,
    deleter: Option<unsafe extern "C" fn(Opaque)>,
}

#[repr(C)]
struct Handle {
    struct_size: usize,
    extension_start: Opaque,
    handle: Opaque,
}

fn sized<A>() -> A {
    // Safety: every argument struct is integers, raw pointers and an optional function
    // pointer, all valid zeroed; the first field is its size.
    unsafe {
        let mut a: A = std::mem::zeroed();
        *(&mut a as *mut A as *mut usize) = std::mem::size_of::<A>();
        a
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// Compile one StableHLO module (text or bytecode) and return the serialized executable.
pub fn compile(dev: &PjrtDevice, module: &[u8], options: &[u8]) -> Result<Vec<u8>, String> {
    let err = |e: plowrt::RuntimeError| e.to_string();
    let format = b"mlir";
    let mut program: Program = sized();
    program.code = module.as_ptr();
    program.code_size = module.len();
    program.format = format.as_ptr();
    program.format_size = format.len();
    let mut c: Compile = sized();
    c.client = dev.client_handle();
    c.program = &program;
    c.compile_options = options.as_ptr();
    c.compile_options_size = options.len();
    // Safety: each struct below is the argument struct of the slot it is passed to, and the
    // borrowed module, format and options outlive the call.
    unsafe { dev.call_slot(slot::CLIENT_COMPILE, &mut c, "compile") }.map_err(err)?;
    let destroy = |index: usize, handle: Opaque, what: &str| {
        let mut d: Handle = sized();
        d.handle = handle;
        // Safety: `handle` came from the library and is destroyed once.
        let _ = unsafe { dev.call_slot(index, &mut d, what) };
    };
    let serialized = (|| {
        let mut g: GetExecutable = sized();
        g.loaded_executable = c.executable;
        // Safety: as above.
        unsafe {
            dev.call_slot(
                slot::LOADED_EXECUTABLE_GET_EXECUTABLE,
                &mut g,
                "get executable",
            )
        }
        .map_err(err)?;
        let mut s: Serialize = sized();
        s.executable = g.executable;
        // Safety: as above.
        let done = unsafe { dev.call_slot(slot::EXECUTABLE_SERIALIZE, &mut s, "serialize") }
            .map_err(err)
            .and_then(|()| {
                // Safety: the library returns `serialized_bytes_size` bytes that live until
                // the deleter runs, which happens once, after the copy.
                let res = if s.serialized_bytes_size == 0 {
                    Ok(Vec::new())
                } else if s.serialized_bytes.is_null() {
                    Err("pjrt serialize returned null bytes with non-zero size".into())
                } else {
                    Ok(unsafe {
                        std::slice::from_raw_parts(s.serialized_bytes, s.serialized_bytes_size)
                    }
                    .to_vec())
                };
                if let Some(delete) = s.deleter {
                    unsafe { delete(s.serialized_executable) };
                }
                res
            });
        destroy(slot::EXECUTABLE_DESTROY, g.executable, "executable destroy");
        done
    })();
    destroy(
        slot::LOADED_EXECUTABLE_DESTROY,
        c.executable,
        "loaded executable destroy",
    );
    serialized
}

/// What `build_dir` did with one module.
pub struct Built {
    pub program: String,
    /// Compile and serialize time; `None` = the executable on disk was current.
    pub seconds: Option<f64>,
    pub bytes: usize,
}

/// Which modules of `names` must be compiled: every one unless `old` was written under `key`
/// and records the module's digest together with the executable now on disk.
fn stale<'a>(
    old: Option<&ObjectSet>,
    key: &ObjectKey,
    names: &'a [(String, String, Option<String>)],
) -> Vec<&'a str> {
    names
        .iter()
        .filter(|(program, module, tpx)| {
            !old.is_some_and(|o| {
                o.key == *key
                    && o.objects.iter().any(|e| {
                        e.program == *program
                            && e.module_sha256 == *module
                            && Some(&e.tpx_sha256) == tpx.as_ref()
                    })
            })
        })
        .map(|(program, _, _)| program.as_str())
        .collect()
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn optional_hash(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(sha256(&bytes))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn paired_packet_hash(dir: &Path) -> Result<String, String> {
    for cand in [dir.join("model.pkt"), dir.join("../model.pkt")] {
        if cand.is_file() {
            let bytes = std::fs::read(&cand).map_err(|e| format!("{}: {e}", cand.display()))?;
            return Ok(sha256(&bytes));
        }
    }
    Ok(String::new())
}

/// Compile every `<name>.mlir` in `dir` to `<name>.tpx` and write the build record. A module
/// whose recorded digest, executable and key are unchanged is not compiled again.
pub fn build_dir(
    lib: &Path,
    dir: &Path,
    mut each: impl FnMut(&Built),
) -> Result<ObjectSet, String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let dev = PjrtDevice::open(lib).map_err(|e| e.to_string())?;
    let key = ObjectKey {
        platform_version: dev.platform_version().map_err(|e| e.to_string())?,
        pjrt_api: dev.api_version(),
        libtpu_sha256: dev.lib_sha256().to_string(),
        compile_options: hex(COMPILE_OPTIONS),
        libtpu_init_args: std::env::var("LIBTPU_INIT_ARGS").unwrap_or_default(),
        packet_hash: paired_packet_hash(dir)?,
    };
    let record = dir.join(OBJECT_SET);
    let old: Option<ObjectSet> = std::fs::read(&record)
        .ok()
        .and_then(|t| serde_json::from_slice(&t).ok());
    let mut modules: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "mlir"))
        .collect();
    modules.sort();
    if modules.is_empty() {
        return Err(format!("no .mlir module in {}", dir.display()));
    }
    let mut names = Vec::new();
    for path in &modules {
        let program = path.file_stem().unwrap().to_string_lossy().into_owned();
        let module = sha256(&std::fs::read(path).map_err(|e| io(path, e))?);
        let tpx = std::fs::read(path.with_extension("tpx"))
            .ok()
            .map(|b| sha256(&b));
        names.push((program, module, tpx));
    }
    let todo = stale(old.as_ref(), &key, &names);
    // Preserve every still-current entry up front so an interruption or compile error
    // midway never wipes already-valid entries from `objects.json`.
    let mut set = ObjectSet {
        asr_sha256: optional_hash(&dir.join("asr.json"))?,
        key: key.clone(),
        objects: old
            .as_ref()
            .filter(|o| o.key == key)
            .map(|o| {
                o.objects
                    .iter()
                    .filter(|e| {
                        names.iter().any(|(p, m, x)| {
                            *p == e.program
                                && *m == e.module_sha256
                                && x.as_deref() == Some(e.tpx_sha256.as_str())
                        })
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default(),
    };
    for (path, (program, module, tpx)) in modules.iter().zip(&names) {
        let out = path.with_extension("tpx");
        let (tpx_sha256, seconds, bytes) = if todo.contains(&program.as_str()) {
            let text = std::fs::read(path).map_err(|e| io(path, e))?;
            let t = std::time::Instant::now();
            let blob =
                compile(&dev, &text, COMPILE_OPTIONS).map_err(|e| format!("{program}: {e}"))?;
            let seconds = t.elapsed().as_secs_f64();
            write_atomic(&out, &blob)?;
            (sha256(&blob), Some(seconds), blob.len())
        } else {
            let bytes = std::fs::metadata(&out).map_err(|e| io(&out, e))?.len() as usize;
            (
                tpx.clone().expect("a current executable is on disk"),
                None,
                bytes,
            )
        };
        each(&Built {
            program: program.clone(),
            seconds,
            bytes,
        });
        let entry = ObjectEntry {
            program: program.clone(),
            signature_sha256: optional_hash(&path.with_extension("json"))?,
            module_sha256: module.clone(),
            tpx_sha256,
        };
        if let Some(slot) = set.objects.iter_mut().find(|e| e.program == *program) {
            *slot = entry;
        } else {
            set.objects.push(entry);
        }
        set.objects.sort_by(|a, b| a.program.cmp(&b.program));
        // the record is current after every module, so an interrupted build resumes
        let text = serde_json::to_string_pretty(&set).map_err(|e| e.to_string())?;
        write_atomic(&record, text.as_bytes())?;
    }
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a live TPU"]
    fn transposed_result_reads_back_in_logical_row_order() {
        use plowrt::device::pjrt::{Arg, ElemTy};
        let lib = std::env::var("PB_TPU_LIB").unwrap();
        let dev = PjrtDevice::open(Path::new(&lib)).unwrap();
        let module = br#"module {
            func.func public @main(%x: tensor<16x64xi32>) -> tensor<64x16xi32> {
                %y = stablehlo.transpose %x, dims = [1, 0] : (tensor<16x64xi32>) -> tensor<64x16xi32>
                return %y : tensor<64x16xi32>
            }
        }"#;
        let exec = dev
            .load(&compile(&dev, module, COMPILE_OPTIONS).unwrap())
            .unwrap();
        let data: Vec<u8> = (0..1024i32).flat_map(i32::to_ne_bytes).collect();
        let input = dev
            .buffer_from_host(0, ElemTy::S32, &[16, 64], &data)
            .unwrap();
        let (out, _) = dev.execute(&exec, vec![Arg::Keep(&input)]).unwrap();
        let values = dev.readback(&out[0]).unwrap();
        let expected: Vec<u8> = (0..64)
            .flat_map(|r| (0..16).map(move |c| (64 * c + r) as i32))
            .flat_map(i32::to_ne_bytes)
            .collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn argument_structs_have_the_header_layout() {
        assert_eq!(std::mem::size_of::<Program>(), 48);
        assert_eq!(std::mem::size_of::<Compile>(), 56);
        assert_eq!(std::mem::size_of::<Serialize>(), 56);
        let c: Compile = sized();
        assert_eq!(c.struct_size, 56);
        assert!(c.executable.is_null());
    }

    #[test]
    fn only_a_changed_module_executable_or_key_is_compiled_again() {
        let key = ObjectKey {
            platform_version: "p".into(),
            ..ObjectKey::default()
        };
        let entry = |p: &str| ObjectEntry {
            signature_sha256: None,
            program: p.into(),
            module_sha256: format!("m-{p}"),
            tpx_sha256: format!("x-{p}"),
        };
        let old = ObjectSet {
            asr_sha256: None,
            key: key.clone(),
            objects: vec![entry("copy"), entry("swap")],
        };
        let on_disk = |p: &str, m: &str, x: Option<&str>| {
            (p.to_string(), m.to_string(), x.map(str::to_string))
        };
        let names = vec![
            on_disk("copy", "m-copy", Some("x-copy")),
            on_disk("swap", "m-swap-edited", Some("x-swap")),
            on_disk("decode-1", "m-decode-1", None),
        ];
        assert_eq!(stale(Some(&old), &key, &names), ["swap", "decode-1"]);
        assert_eq!(stale(None, &key, &names).len(), 3);
        let other = ObjectKey {
            platform_version: "q".into(),
            ..ObjectKey::default()
        };
        assert_eq!(stale(Some(&old), &other, &names).len(), 3);
        let gone = vec![on_disk("copy", "m-copy", None)];
        assert_eq!(stale(Some(&old), &key, &gone), ["copy"]);
    }
}
