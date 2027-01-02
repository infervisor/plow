//! Explicit residency control for the slot engines: CPU, Metal and Trainium.
use super::{
    admin::{err, LoadRequest, LoadResponse, UnloadRequest},
    dp::MAX_DP,
    engine::CpuServe,
    mux::{self, MuxConfig},
    placement::DpSpec,
    AppState, Residency,
};
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub struct PortableManager {
    mux: MuxConfig,
    checkpoints: RwLock<FxHashMap<String, PathBuf>>,
}
impl PortableManager {
    pub fn new(mux: MuxConfig) -> Self {
        Self {
            mux,
            checkpoints: RwLock::new(FxHashMap::default()),
        }
    }
    pub fn register(&self, slug: String, checkpoint: PathBuf) {
        self.checkpoints.write().insert(slug, checkpoint);
    }

    pub async fn load(
        &self,
        state: &Arc<AppState>,
        req: LoadRequest,
        assets: Option<PathBuf>,
    ) -> Response {
        if req.evict || req.device.is_some_and(|d| d != 0) {
            return err(
                StatusCode::BAD_REQUEST,
                "CPU/Metal control supports device 0 without automatic eviction",
            );
        }
        let known = state.registry.contains(&req.model);
        if known && !self.checkpoints.read().contains_key(&req.model) {
            return err(
                StatusCode::NOT_IMPLEMENTED,
                "model is not managed by the CPU/Metal slot engine",
            );
        }
        let dir = match (assets, state.registry.get(&req.model)) {
            (Some(dir), Ok(bundle)) if bundle.dir.canonicalize().ok().as_ref() != Some(&dir) => {
                return err(
                    StatusCode::CONFLICT,
                    "model has different assets; deregister first",
                )
            }
            (Some(dir), _) => dir,
            (None, Ok(bundle)) => bundle.dir.clone(),
            _ => {
                return err(
                    StatusCode::NOT_FOUND,
                    "unknown model; supply assets to register it",
                )
            }
        };
        let saved = self.checkpoints.read().get(&req.model).cloned();
        let checkpoint = req
            .checkpoint
            .as_ref()
            .map(PathBuf::from)
            .or(saved.clone())
            .unwrap_or_else(|| crate::asset::serve::checkpoint_dir(&dir));
        if saved.as_ref().is_some_and(|p| p != &checkpoint) {
            return err(
                StatusCode::CONFLICT,
                "model has a different checkpoint; deregister first",
            );
        }
        for alias in &req.aliases {
            if state.registry.contains(alias)
                || state
                    .registry
                    .resolve(alias)
                    .is_some_and(|s| s != req.model)
            {
                return err(StatusCode::CONFLICT, "alias is already assigned");
            }
        }
        let started = Instant::now();
        if !state.has_gpu_engine(&req.model) {
            let st = state.clone();
            let slug = req.model.clone();
            let ckpt = checkpoint.clone();
            let loaded = tokio::task::spawn_blocking(move || -> Result<_, String> {
                if !known {
                    st.registry
                        .load(&dir, Some(slug.clone()))
                        .map_err(|e| e.to_string())?;
                }
                let result = (|| {
                    let bundle = st.registry.get(&slug).map_err(|e| e.to_string())?;
                    if bundle.tokenizer().is_byte_fallback() {
                        return Err("a real tokenizer is required".into());
                    }
                    let blob = find_packet(&dir)
                        .map_err(|e| e.to_string())?
                        .ok_or("no compiled model packet")?;
                    let cfg = st
                        .bundle_engine_config(&slug, &dir)
                        .map_err(|e| e.to_string())?;
                    crate::config::scoped(Some(cfg), || SlotDevice::open(&blob)?.load(0, &ckpt))
                        .map_err(|e| {
                            if e.is_fatal() {
                                let dead = &st.model_metrics(&slug).engine_dead;
                                dead.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            e.to_string()
                        })
                })();
                if result.is_err() && !known {
                    let _ = st.registry.unload(&slug);
                }
                result
            })
            .await;
            let engine = match loaded {
                Ok(Ok(e)) => e,
                Ok(Err(e)) => return err(StatusCode::BAD_REQUEST, e),
                Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            };
            self.register(req.model.clone(), checkpoint);
            state.install_gpu_engine(req.model.clone(), super::engine::ServeEngine::Cpu(engine));
        }
        if state.mux(&req.model).is_none() {
            let bundle = match state.registry.get(&req.model) {
                Ok(b) => b,
                Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            };
            let m = mux::spawn(req.model.clone(), bundle, state.clone(), self.mux);
            state.install_mux(req.model.clone(), m);
        }
        for alias in req.aliases {
            if let Err(e) = state.registry.add_alias(alias, &req.model) {
                return err(StatusCode::CONFLICT, e);
            }
        }
        state.set_residency(&req.model, Residency::Auto);
        Json(LoadResponse {
            model: req.model,
            state: "resident",
            load_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
        .into_response()
    }

    pub async fn unload(&self, state: &Arc<AppState>, req: UnloadRequest) -> Response {
        if !self.checkpoints.read().contains_key(&req.model) {
            return err(
                StatusCode::NOT_FOUND,
                "model is not managed by the CPU/Metal slot engine",
            );
        }
        state.set_residency(&req.model, Residency::Unloading);
        let started = Instant::now();
        if let Some(m) = state.remove_mux(&req.model) {
            match crate::serve::admin::unload_drain(req.drain_timeout_ms) {
                None => m.preempt().await,
                Some(deadline) => {
                    if tokio::time::timeout(deadline, m.drain()).await.is_err() {
                        tracing::info!(model = %req.model, timeout_ms = deadline.as_millis() as u64, "drain deadline passed — preempting live generations");
                        m.preempt().await;
                    }
                }
            }
        }
        let stop_ms = started.elapsed().as_secs_f64() * 1000.0;
        let started = Instant::now();
        let engine = state.remove_gpu_engine(&req.model);
        if let Err(e) = tokio::task::spawn_blocking(move || drop(engine)).await {
            return err(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
        state.set_residency(&req.model, Residency::Unloaded);
        if req.deregister {
            let _ = state.registry.unload(&req.model);
            self.checkpoints.write().remove(&req.model);
            state.clear_slug_group(&req.model);
            state.set_residency(&req.model, Residency::Auto);
        }
        // Native backends do not yet expose reliable allocation accounting.
        Json(serde_json::json!({"model":req.model,"state":"unloaded","stop_ms":stop_ms,
            "unload_ms":started.elapsed().as_secs_f64()*1000.0,"freed_mib":null,"pool_trimmed_mib":null,"deregistered":req.deregister})).into_response()
    }
}

/// The compiled model a slot engine serves from `dir`: a device blob, or a Trainium packet.
pub fn find_packet(dir: &Path) -> crate::Result<Option<PathBuf>> {
    let trainium = dir.join(plow_asset::neuron_packet::BUNDLE_PATH);
    if trainium.is_file() {
        return Ok(Some(trainium));
    }
    crate::asset::devblob::DevBlob::find_in_dir(dir)
}

/// What runs a compiled model.
pub struct SlotDevice {
    blob: PathBuf,
    /// A Trainium packet's, and the cores one engine takes. Every engine shares one connection.
    #[cfg(feature = "neuron")]
    chips: Option<(Arc<crate::device::neuron::Nrt>, u32)>,
}

impl SlotDevice {
    pub fn open(blob: &Path) -> crate::Result<Self> {
        let trainium = blob.ends_with(plow_asset::neuron_packet::BUNDLE_PATH);
        #[cfg(not(feature = "neuron"))]
        if trainium {
            return Err(crate::RuntimeError::Device(format!(
                "{}: a Trainium packet needs a plowrt built with the neuron feature",
                blob.display()
            )));
        }
        Ok(SlotDevice {
            blob: blob.to_path_buf(),
            #[cfg(feature = "neuron")]
            chips: match trainium {
                true => {
                    let cores = crate::exec::neuron::packet_cores(packet_dir(blob))?;
                    crate::dist::neuron::check_packed(blob)?;
                    let nrt = crate::device::neuron::Nrt::open()?;
                    crate::dist::neuron::warn_of_libnrt(blob, &nrt.version()?);
                    Some((nrt, cores))
                }
                false => None,
            },
        })
    }

    /// The ranks `dp` asks for of `slug`, each on a chip of its own.
    pub fn ranks(&self, dp: &DpSpec, slug: &str) -> Result<usize, String> {
        #[cfg(feature = "neuron")]
        let chips = (self.chips.as_ref()).map(|(nrt, cores)| (nrt.cores() / cores) as usize);
        #[cfg(not(feature = "neuron"))]
        let chips = None;
        ranks_on(chips, dp, slug)
    }

    /// The CPUs on the socket of rank `rank`'s chip, if the host says which that is.
    pub fn cpus(&self, rank: usize) -> Vec<usize> {
        #[cfg(feature = "neuron")]
        if let Some((nrt, cores)) = &self.chips {
            return nrt.socket_cpus(first_core(rank, *cores));
        }
        let _ = rank;
        Vec::new()
    }

    /// Load `ranks` engines at the same time.
    pub fn load_ranks(&self, ranks: usize, checkpoint: &Path) -> crate::Result<Vec<CpuServe>> {
        let scope = crate::config::current_scope();
        std::thread::scope(|s| {
            let load = |r| {
                let load = move || crate::config::scoped(scope, || self.load(r, checkpoint));
                std::thread::Builder::new().spawn_scoped(s, load)
            };
            let loads: std::io::Result<Vec<_>> = (0..ranks).map(load).collect();
            let loads = loads.map_err(|e| {
                crate::RuntimeError::Device(format!("a thread for each of {ranks} ranks: {e}"))
            })?;
            let engines = loads
                .into_iter()
                .map(|t| t.join().expect("a load panicked"));
            engines.collect()
        })
    }

    pub fn load(&self, rank: usize, checkpoint: &Path) -> crate::Result<CpuServe> {
        #[cfg(feature = "neuron")]
        if let Some((nrt, cores)) = &self.chips {
            let dir = packet_dir(&self.blob);
            let mut engine =
                crate::exec::neuron::NeuronEngine::load(nrt, first_core(rank, *cores), dir)?;
            engine.split_prefill(crate::config::RuntimeConfig::get().pf_stages);
            return CpuServe::from_engine(Box::new(engine), checkpoint);
        }
        debug_assert_eq!(rank, 0);
        load_host_engine(&self.blob, checkpoint)
    }
}

#[cfg(feature = "neuron")]
fn packet_dir(blob: &Path) -> &Path {
    blob.parent().expect("the packet is in a directory")
}

/// Rank `rank`'s first logical core: the chips that are visible, in order.
#[cfg(feature = "neuron")]
fn first_core(rank: usize, cores: u32) -> u32 {
    rank as u32 * cores
}

/// `chips`: the Trainium chips that are visible. `None`: an engine that has the whole machine.
fn ranks_on(chips: Option<usize>, dp: &DpSpec, slug: &str) -> Result<usize, String> {
    match (chips, dp.ranks(slug, chips.unwrap_or(1))) {
        (_, 1) => Ok(1),
        (Some(_), n) if n > MAX_DP => Err(format!("{slug}: --dp {n} exceeds {MAX_DP} ranks")),
        (Some(chips), n) if n <= chips => Ok(n),
        (Some(chips), n) => Err(format!(
            "{slug}: --dp {n} needs {n} Trainium chips, {chips} visible (NEURON_RT_VISIBLE_CORES)"
        )),
        (None, n) => Err(format!(
            "{slug}: --dp {n} is not supported by the CPU and Metal engines"
        )),
    }
}

fn load_host_engine(blob: &Path, checkpoint: &Path) -> crate::Result<CpuServe> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if crate::config::RuntimeConfig::get().apple.backend.as_deref() != Some("cpu") {
        let engine = crate::exec::apple::MetalEngine::load(blob, checkpoint)?;
        return CpuServe::from_engine(Box::new(engine), checkpoint);
    }
    let cpu = &crate::config::RuntimeConfig::get().cpu;
    let opts = crate::exec::cpu::engine::CpuEngineOpts {
        threads: cpu.threads as usize,
        numa: cpu.numa.clone(),
        spin_us: cpu.spin_us,
        topology: None,
        isa: match cpu.isa {
            crate::config::CpuIsa::Scalar => crate::exec::cpu::ffi::Isa::Scalar,
            crate::config::CpuIsa::Avx512 => crate::exec::cpu::ffi::Isa::Avx512,
            _ => crate::exec::cpu::ffi::Isa::Amx,
        },
    };
    CpuServe::load(blob, checkpoint, &opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::placement::parse_dp;

    #[test]
    fn a_rank_needs_a_chip_of_its_own() {
        let ranks = |chips, dp: &str| ranks_on(chips, &parse_dp(&[dp.into()]).unwrap(), "m");
        assert_eq!(ranks(Some(4), "2"), Ok(2));
        assert_eq!(ranks(Some(4), "all"), Ok(4));
        assert_eq!(ranks(Some(4), "other=3"), Ok(1));
        let e = ranks(Some(4), "5").unwrap_err();
        assert!(e.contains("5 Trainium chips, 4 visible"), "{e}");
        for dp in ["all", "33"] {
            let e = ranks(Some(128), dp).unwrap_err();
            assert!(e.contains("exceeds 32 ranks"), "{e}");
        }
        for chips in [None, Some(1)] {
            assert_eq!(ranks(chips, "1"), Ok(1));
            assert_eq!(ranks(chips, "all"), Ok(1));
            assert!(ranks(chips, "2").is_err());
        }
    }

    #[test]
    #[cfg(feature = "neuron")]
    fn a_packet_is_read_before_the_runtime_opens() {
        let dir = std::env::temp_dir().join(format!("plow_no_cores_{}", std::process::id()));
        let blob = dir.join(plow_asset::neuron_packet::BUNDLE_PATH);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        let packet = r#"{"version":4,"target":"trn2","cores":0,"tensors":[],"programs":[]}"#;
        std::fs::write(&blob, packet).unwrap();
        let e = SlotDevice::open(&blob).err().unwrap().to_string();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(e.contains("0 cores"), "{e}");
    }

    #[test]
    #[cfg(feature = "neuron")]
    fn ranks_take_the_visible_cores_in_order() {
        assert_eq!([0, 1, 3].map(|r| first_core(r, 8)), [0, 8, 24]);
    }
}
