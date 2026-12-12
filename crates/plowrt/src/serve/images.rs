//! Buffered image generation and editing through the OpenRouter Images API.
mod admission;
mod layout;

use super::mm::{
    image_cached_flow::{CachedFlowModel, CachedFlowPackets},
    image_edit::{EditModel, EditPackets, PreparedEditReference},
    image_flow_map::{FlowMapModel, FlowMapPackets},
    media,
};
use axum::{
    extract::{DefaultBodyLimit, FromRequest, Path, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

enum PreparedReferences {
    Edit(Vec<PreparedEditReference<'static>>),
    FlowMap(Vec<media::Rgb>),
    CachedFlow(Vec<image::RgbaImage>),
}

pub enum ImageModel {
    Edit(EditModel),
    FlowMap(FlowMapModel),
    CachedFlow(CachedFlowModel),
}

impl ImageModel {
    pub fn open(path: &std::path::Path) -> crate::Result<Self> {
        #[derive(Deserialize)]
        struct Kind {
            pipeline: Option<String>,
        }
        let invalid = |msg: String| crate::RuntimeError::Rejected(msg);
        let file = std::fs::File::open(path).map_err(|e| invalid(e.to_string()))?;
        let kind: Kind = serde_json::from_reader(file).map_err(|e| invalid(e.to_string()))?;
        match kind.pipeline.as_deref() {
            None => EditModel::open(path).map(Self::Edit),
            Some("cached_flow") => CachedFlowModel::open(path).map(Self::CachedFlow),
            Some("flow_map") => FlowMapModel::open(path).map(Self::FlowMap),
            Some(value) => Err(invalid(format!("unsupported image pipeline {value}"))),
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Edit(m) => &m.bundle.model,
            Self::FlowMap(m) => &m.bundle.model,
            Self::CachedFlow(m) => &m.bundle.model,
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::Edit(m) => m.bundle.text_rows as usize,
            Self::FlowMap(m) => m.bundle.text_rows,
            Self::CachedFlow(m) => m.bundle.text_rows,
        }
    }

    fn reference_count(&self) -> usize {
        match self {
            Self::Edit(m) => m.reference_count(),
            Self::FlowMap(m) => m.bundle.references.len(),
            Self::CachedFlow(m) => m.reference_count(),
        }
    }

    fn reference_buckets(&self) -> Vec<[u32; 2]> {
        match self {
            Self::Edit(m) => std::iter::once(m.bundle.reference_size)
                .chain(
                    m.bundle
                        .additional_references
                        .iter()
                        .map(|r| r.reference_size),
                )
                .collect(),
            Self::FlowMap(m) => m.bundle.references.iter().map(|r| r.size).collect(),
            Self::CachedFlow(m) => m.reference_sizes().collect(),
        }
    }

    fn matches_references(&self, sizes: &[[u32; 2]]) -> bool {
        match self {
            Self::Edit(m) => m.matches_references(sizes),
            Self::FlowMap(m) => m
                .bundle
                .references
                .iter()
                .map(|r| r.size)
                .eq(sizes.iter().copied()),
            Self::CachedFlow(m) => m.reference_sizes().eq(sizes.iter().copied()),
        }
    }

    fn permits_legacy_reference_resize(&self) -> bool {
        matches!(self, Self::Edit(m) if m.permits_legacy_reference_resize())
    }

    fn same_profile(&self, other: &Self) -> bool {
        if self.size() != other.size()
            || self.rows() != other.rows()
            || self.reference_buckets() != other.reference_buckets()
        {
            return false;
        }
        match (self, other) {
            (Self::Edit(a), Self::Edit(b)) => {
                a.bundle.reference_size == b.bundle.reference_size
                    && a.bundle.conditioning_size == b.bundle.conditioning_size
                    && a.bundle.vision_size == b.bundle.vision_size
                    && a.permits_legacy_reference_resize() == b.permits_legacy_reference_resize()
            }
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }

    pub fn size(&self) -> [u32; 2] {
        match self {
            Self::Edit(m) => m.bundle.target_size,
            Self::FlowMap(m) => m.bundle.target_size,
            Self::CachedFlow(m) => m.bundle.target_size,
        }
    }
}

enum ResidentPackets {
    Edit(EditPackets),
    FlowMap(FlowMapPackets),
    CachedFlow(CachedFlowPackets),
}

#[derive(Default)]
pub struct ImageMetrics {
    requests: AtomicU64,
    completed: AtomicU64,
    rejected_full: AtomicU64,
    expired: AtomicU64,
    cancelled: AtomicU64,
    loads: AtomicU64,
    queued: AtomicU64,
    running: AtomicU64,
}

impl ImageMetrics {
    pub(super) fn write_metrics(&self, out: &mut String) {
        use std::fmt::Write;
        for (name, metric) in [
            ("requests_total", &self.requests),
            ("completed_total", &self.completed),
            ("queue_full_total", &self.rejected_full),
            ("expired_total", &self.expired),
            ("cancelled_total", &self.cancelled),
            ("profile_loads_total", &self.loads),
            ("queued", &self.queued),
            ("running", &self.running),
        ] {
            writeln!(
                out,
                "plowrt_image_{name} {}",
                metric.load(Ordering::Relaxed)
            )
            .unwrap();
        }
    }
}

struct Count<'a>(&'a AtomicU64);
impl<'a> Count<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Images {
    app: Option<Arc<super::AppState>>,
    metrics: Arc<ImageMetrics>,
    request_timeout: Duration,
    admission: Arc<admission::Admission>,
    slots: Arc<tokio::sync::Semaphore>,
    preprocess: Arc<tokio::sync::Semaphore>,
    queue_timeout: Duration,
    models: BTreeMap<String, Vec<Arc<ImageModel>>>,
    devices: Vec<(
        u8,
        parking_lot::Mutex<Option<(Arc<ImageModel>, ResidentPackets)>>,
    )>,
}

pub fn open_profiles(paths: &[PathBuf]) -> crate::Result<BTreeMap<String, Vec<Arc<ImageModel>>>> {
    let mut models = BTreeMap::<String, Vec<Arc<ImageModel>>>::new();
    for path in paths {
        let model = ImageModel::open(path)?;
        let key = model.id().to_ascii_lowercase();
        let variants = models.entry(key.clone()).or_default();
        if variants
            .iter()
            .any(|m| std::mem::discriminant(m.as_ref()) != std::mem::discriminant(&model))
        {
            return Err(crate::RuntimeError::Rejected(format!(
                "image bundles disagree on pipeline for {key}"
            )));
        }
        if variants.iter().any(|m| m.same_profile(&model)) {
            return Err(crate::RuntimeError::Rejected(format!(
                "duplicate image profile at {:?} for {key}",
                model.size()
            )));
        }
        variants.push(Arc::new(model));
    }
    Ok(models)
}

pub fn router(paths: &[PathBuf]) -> crate::Result<Router> {
    router_with_queue(
        paths,
        &crate::config::ImageServingConfig {
            devices: vec![0],
            capacity: 8,
            queue_timeout_ms: 120000,
            request_timeout_ms: 300000,
            affinity_ms: 2000,
        },
        Arc::default(),
    )
}

pub fn router_with_queue(
    paths: &[PathBuf],
    config: &crate::config::ImageServingConfig,
    metrics: Arc<ImageMetrics>,
) -> crate::Result<Router> {
    image_router(paths, config, metrics, None)
}

pub fn server_router(
    paths: &[PathBuf],
    config: &crate::config::ImageServingConfig,
    app: Arc<super::AppState>,
) -> crate::Result<Router> {
    image_router(paths, config, app.image_metrics.clone(), Some(app))
}

fn image_router(
    paths: &[PathBuf],
    config: &crate::config::ImageServingConfig,
    metrics: Arc<ImageMetrics>,
    app: Option<Arc<super::AppState>>,
) -> crate::Result<Router> {
    let devices = &config.devices;
    let capacity = config.capacity;
    let timeout_ms = config.queue_timeout_ms;
    let affinity_ms = config.affinity_ms;
    if devices.is_empty()
        || devices
            .iter()
            .enumerate()
            .any(|(i, d)| devices[..i].contains(d))
    {
        return Err(crate::RuntimeError::Rejected(
            "image devices must be distinct CUDA ordinals".into(),
        ));
    }
    if capacity > tokio::sync::Semaphore::MAX_PERMITS - devices.len()
        || timeout_ms == 0
        || config.request_timeout_ms == 0
    {
        return Err(crate::RuntimeError::Rejected(
            "invalid image queue capacity or timeout".into(),
        ));
    }
    let models = open_profiles(paths)?;
    let state = Arc::new(Images {
        app,
        metrics,
        request_timeout: Duration::from_millis(config.request_timeout_ms),
        models,
        slots: Arc::new(tokio::sync::Semaphore::new(capacity + devices.len())),
        preprocess: Arc::new(tokio::sync::Semaphore::new(2)),
        queue_timeout: Duration::from_millis(timeout_ms),
        admission: admission::Admission::new(devices.len(), Duration::from_millis(affinity_ms)),
        devices: devices
            .iter()
            .map(|&d| (d, parking_lot::Mutex::new(None)))
            .collect(),
    });
    Ok(Router::new()
        .route("/api/v1/images/models", get(catalog))
        .route(
            "/api/v1/images/models/:author/:slug/endpoints",
            get(endpoints),
        )
        .route("/api/v1/images", post(generate))
        .layer(DefaultBodyLimit::max(24 * 1024 * 1024))
        .with_state(state))
}

type ApiError = (StatusCode, Json<Value>);
fn error(status: StatusCode, msg: impl Into<String>) -> ApiError {
    (
        status,
        Json(json!({"error":{"code":status.as_u16(),"message":msg.into()}})),
    )
}
fn bad(msg: impl Into<String>) -> ApiError {
    error(StatusCode::BAD_REQUEST, msg)
}
fn output_geometry([w, h]: [u32; 2]) -> (String, Option<&'static str>) {
    let (mut a, mut b) = (w, h);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let ratio = format!("{}:{}", w / a, h / a);
    let resolution = match w.max(h) {
        1024 => Some("1K"),
        2048 => Some("2K"),
        4096 => Some("4K"),
        _ => None,
    };
    (ratio, resolution)
}
fn describe(m: &ImageModel, supports_resolution: bool, references: bool) -> Value {
    let mut parameters = vec![
        "size",
        "aspect_ratio",
        "seed",
        "output_format",
        "response_format",
        "n",
        "provider",
    ];
    let inputs = if references {
        parameters.push("input_references");
        vec!["text", "image"]
    } else {
        vec!["text"]
    };
    if supports_resolution {
        parameters.push("resolution");
    }
    json!({
        "id": m.id(), "name": m.id(),
        "architecture": {"input_modalities": inputs, "output_modalities": ["image"]},
        "supported_parameters": parameters
    })
}
async fn catalog(State(s): State<Arc<Images>>) -> Json<Value> {
    let entries = s
        .models
        .values()
        .map(|variants| {
            describe(
                &variants[0],
                variants
                    .iter()
                    .any(|m| output_geometry(m.size()).1.is_some()),
                variants.iter().any(|m| m.reference_count() > 0),
            )
        })
        .collect::<Vec<_>>();
    Json(json!({"data":entries}))
}
async fn endpoints(
    State(s): State<Arc<Images>>,
    Path((author, slug)): Path<(String, String)>,
) -> Result<Json<Value>, ApiError> {
    let variants = s
        .models
        .get(&format!("{author}/{slug}").to_ascii_lowercase())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown image model"))?;
    let profiles: Vec<_> = variants
        .iter()
        .map(|m| {
            let mut profile = endpoint_profile(m);
            if let Some((_, policies)) = native_upsampler(s.app.as_deref(), m) {
                profile["supports_layout_upsampling"] = policies.t2i_bbox.is_some().into();
                profile["provider_options"]["prompt_upsampling"] = false.into();
            }
            profile
        })
        .collect();
    Ok(Json(
        json!({"data":{"id":variants[0].id(),"endpoints":profiles}}),
    ))
}
fn endpoint_profile(m: &ImageModel) -> Value {
    let [w, h] = m.size();
    let (aspect, resolution) = output_geometry(m.size());
    let (references, options, step_range, rows) = match m {
        ImageModel::Edit(m) => {
            let b = &m.bundle;
            (
                json!({
                    "min": m.reference_count(), "max": m.reference_count(), "schemes": ["data"],
                    "allows_reference_resize_fallback": m.permits_legacy_reference_resize(),
                    "vae_sizes": std::iter::once(b.reference_size)
                        .chain(b.additional_references.iter().map(|r| r.reference_size))
                        .collect::<Vec<_>>(),
                }),
                json!({"num_inference_steps":b.default_steps,"true_cfg_scale":b.default_guidance,"negative_prompt":b.default_negative_prompt}),
                b.step_range,
                b.text_rows as usize,
            )
        }
        ImageModel::FlowMap(m) => {
            let b = &m.bundle;
            let n = b.references.len();
            (
                json!({"min":n,"max":n,"schemes":if n == 0 {vec![]} else {vec!["data"]}, "sizes":b.references.iter().map(|r|r.size).collect::<Vec<_>>()}),
                json!({"num_inference_steps":b.default_steps,"boxes":[]}),
                b.step_range,
                b.text_rows,
            )
        }
        ImageModel::CachedFlow(m) => {
            let b = &m.bundle;
            let n = m.reference_count();
            (
                json!({"min":n,"max":n,"schemes":if n == 0 {vec![]} else {vec!["data"]},"sizes":m.reference_sizes().collect::<Vec<_>>()}),
                json!({"num_inference_steps":b.default_steps,"true_cfg_scale":1.0,"negative_prompt":null}),
                b.step_range,
                b.text_rows,
            )
        }
    };
    let min_rows = match m {
        ImageModel::FlowMap(model) => rows - model.bundle.prompt.padding.as_ref().unwrap().multiple + 1,
        _ => 1,
    };
    json!({
            "provider_name": "Plow",
            "images_per_request": 1,
            "execution_batch_sizes": [1],
            "supported_parameters": describe(m, resolution.is_some(), m.reference_count() > 0)["supported_parameters"],
            "sizes": [format!("{w}x{h}")],
            "aspect_ratios": [aspect], "resolutions": resolution.into_iter().collect::<Vec<_>>(),
            "input_references": references,
            "output_formats": ["png","jpeg","webp"],
            "provider_options": options,
            "num_inference_steps_range": step_range,
            "min_conditioning_rows": min_rows, "max_conditioning_rows": rows
    })
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct EditOptions {
    prompt_upsampling: Option<bool>,
    #[serde(default)]
    boxes: Vec<layout::BoxInput>,
    num_inference_steps: Option<usize>,
    true_cfg_scale: Option<f32>,
    negative_prompt: Option<String>,
}
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Options {
    plow: EditOptions,
}
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Provider {
    options: Options,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    prompt: String,
    #[serde(default)]
    input_references: Vec<String>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    resolution: Option<String>,
    seed: Option<u64>,
    output_format: Option<String>,
    response_format: Option<String>,
    n: Option<usize>,
    #[serde(default)]
    provider: Provider,
}

impl Request {
    fn matches_geometry(&self, [w, h]: [u32; 2]) -> bool {
        let (aspect, resolution) = output_geometry([w, h]);
        self.size.as_deref().is_none_or(|s| s == format!("{w}x{h}"))
            && self
                .aspect_ratio
                .as_deref()
                .is_none_or(|a| a == "auto" || a == aspect)
            && self
                .resolution
                .as_deref()
                .is_none_or(|r| Some(r) == resolution)
    }
}

fn validate_options(m: &ImageModel, r: &Request) -> Result<(usize, f32, Option<String>), ApiError> {
    let opt = &r.provider.options.plow;
    let (steps, guidance, negative) = match m {
        ImageModel::Edit(m) => {
            if r.input_references.len() != m.reference_count() {
                return Err(bad("incorrect number of references for this profile"));
            }
            let steps = m
                .bundle
                .steps(opt.num_inference_steps)
                .map_err(|e| bad(e.to_string()))?;
            let guidance = opt.true_cfg_scale.unwrap_or(m.bundle.default_guidance);
            let negative = opt
                .negative_prompt
                .clone()
                .unwrap_or_else(|| m.bundle.default_negative_prompt.clone());
            if !guidance.is_finite() || guidance < 0. || negative.len() > 32768 {
                return Err(bad("invalid guidance or negative prompt length"));
            }
            m.check_prompts(&r.prompt, &negative, guidance)
                .map_err(|e| bad(e.to_string()))?;
            (steps, guidance, Some(negative))
        }
        ImageModel::FlowMap(m) => {
            if r.input_references.len() != m.bundle.references.len()
                || opt.true_cfg_scale.is_some()
                || opt.negative_prompt.is_some()
            {
                return Err(bad(
                    "this bundle accepts a text prompt and num_inference_steps",
                ));
            }
            m.check_prompt(&r.prompt).map_err(|e| bad(e.to_string()))?;
            (
                m.steps(opt.num_inference_steps)
                    .map_err(|e| bad(e.to_string()))?,
                1.,
                None,
            )
        }
        ImageModel::CachedFlow(m) => {
            if r.input_references.len() != m.reference_count() {
                return Err(bad("incorrect number of references for this Turbo profile"));
            }
            let guidance = opt.true_cfg_scale.unwrap_or(1.);
            let negative = opt.negative_prompt.clone();
            if !guidance.is_finite() || negative.as_ref().is_some_and(|s| s.len() > 32768) {
                return Err(bad("invalid guidance or negative prompt length"));
            }
            m.check_prompt(&r.prompt).map_err(|e| bad(e.to_string()))?;
            if let Some(text) = negative.as_deref().filter(|_| guidance > 1.) {
                m.check_prompt(text).map_err(|e| bad(e.to_string()))?;
            }
            (
                m.steps(opt.num_inference_steps)
                    .map_err(|e| bad(e.to_string()))?,
                guidance,
                negative,
            )
        }
    };
    Ok((steps, guidance, negative))
}

fn native_upsampler<'a>(
    app: Option<&super::AppState>,
    model: &'a ImageModel,
) -> Option<(
    &'a super::mm::image_flow_map::PromptUpsampler,
    &'a super::mm::image_flow_map::TextPromptPolicies,
)> {
    let ImageModel::FlowMap(flow) = model else {
        return None;
    };
    let spec = flow.bundle.prompt_upsampler.as_ref()?;
    let state = app?;
    let alias = state.registry.resolve(&spec.model);
    let slug = alias.as_deref().unwrap_or(&spec.model);
    if !state.has_gpu_engine(slug)
        || state
            .model_metrics(slug)
            .engine_dead
            .load(Ordering::Relaxed)
        || state.registry.get(slug).ok()?.chat_template().is_none()
    {
        return None;
    }
    Some((spec, flow.upsampler_policy.as_ref()?))
}

async fn expand_prompt(
    state: &Images,
    profile: &ImageModel,
    prompt: &str,
    boxes: Vec<Value>,
) -> Result<String, ApiError> {
    let (spec, policies) = native_upsampler(state.app.as_deref(), profile).ok_or_else(|| {
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prompt upsampler is unavailable",
        )
    })?;
    let (policy, prompt, locked) = if boxes.is_empty() {
        (
            policies.t2i.as_str(),
            std::borrow::Cow::Borrowed(prompt),
            Vec::new(),
        )
    } else {
        let policy = policies
            .t2i_bbox
            .as_deref()
            .ok_or_else(|| bad("text layout policy is unavailable"))?;
        let request = layout::request(prompt, &boxes);
        if request.len() > 32768 {
            return Err(bad("layout request exceeds the 32768-byte prompt limit"));
        }
        (policy, std::borrow::Cow::Owned(request), boxes)
    };
    let request = serde_json::from_value(json!({
        "model": spec.model,
        "messages": [
            {"role":"system","content":[{"type":"text","text":policy}]},
            {"role":"user","content":[{"type":"text","text":prompt}]}
        ],
        "chat_template_kwargs":{"enable_thinking":false},
        "temperature":0.0, "presence_penalty":0.0, "frequency_penalty":0.0,
        "max_tokens":spec.max_new_tokens, "stream":false
    }))
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let response = super::chat::chat_completions(
        State(state.app.as_ref().unwrap().clone()),
        Default::default(),
        Ok(Json(request)),
    )
    .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .map_err(|e| error(StatusCode::BAD_GATEWAY, e.to_string()))?;
    let data: Value =
        serde_json::from_slice(&body).map_err(|e| error(StatusCode::BAD_GATEWAY, e.to_string()))?;
    if !status.is_success() {
        return Err(error(
            status,
            data["error"]["message"]
                .as_str()
                .unwrap_or("prompt upsampling failed"),
        ));
    }
    data["choices"][0]["message"]["content"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            if locked.is_empty() {
                text.to_owned()
            } else {
                layout::reconcile(text, locked)
            }
        })
        .ok_or_else(|| {
            error(
                StatusCode::BAD_GATEWAY,
                "prompt upsampler returned an empty caption",
            )
        })
}

struct CancelOnDrop<'a> {
    flag: Arc<AtomicBool>,
    metrics: &'a ImageMetrics,
    finished: bool,
}
impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.flag.store(true, Ordering::Relaxed);
            self.metrics.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

async fn generate(
    State(s): State<Arc<Images>>,
    request: axum::extract::Request,
) -> Result<impl IntoResponse, ApiError> {
    s.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let mut cancel = CancelOnDrop {
        flag: Arc::default(),
        metrics: &s.metrics,
        finished: false,
    };
    let result = tokio::time::timeout(
        s.request_timeout,
        run_image(s.clone(), request, cancel.flag.clone()),
    )
    .await;
    cancel.finished = true;
    let response = match result {
        Ok(response) => response,
        Err(_) => {
            cancel.flag.store(true, Ordering::Relaxed);
            s.metrics.expired.fetch_add(1, Ordering::Relaxed);
            Err(error(
                StatusCode::GATEWAY_TIMEOUT,
                "image request deadline exceeded",
            ))
        }
    };
    if response.is_ok() {
        s.metrics.completed.fetch_add(1, Ordering::Relaxed);
    }
    response
}

async fn run_image(
    s: Arc<Images>,
    request: axum::extract::Request,
    cancelled: Arc<AtomicBool>,
) -> Result<impl IntoResponse, ApiError> {
    let arrived = Instant::now();
    let deadline = arrived
        .checked_add(s.queue_timeout)
        .ok_or_else(|| bad("invalid queue timeout"))?;
    let slot = s.slots.clone().try_acquire_owned().map_err(|_| {
        s.metrics.rejected_full.fetch_add(1, Ordering::Relaxed);
        error(StatusCode::TOO_MANY_REQUESTS, "image queue is full")
    })?;
    let queued = Count::enter(&s.metrics.queued);
    let expired = || {
        s.metrics.expired.fetch_add(1, Ordering::Relaxed);
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "image queue deadline exceeded",
        )
    };
    let Json(mut r) =
        tokio::time::timeout_at(deadline.into(), Json::<Request>::from_request(request, &s))
            .await
            .map_err(|_| expired())?
            .map_err(|e| error(e.status(), e.body_text()))?;
    let variants = s
        .models
        .get(&r.model.to_ascii_lowercase())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown image model"))?;
    if r.prompt.trim().is_empty() || r.prompt.len() > 32768 {
        return Err(bad("prompt must contain 1–32768 bytes"));
    }
    if r.n.unwrap_or(1) != 1 {
        return Err(bad("this endpoint returns one image per request"));
    }
    if r.response_format
        .as_deref()
        .is_some_and(|s| s != "b64_json")
    {
        return Err(bad("supported response_format is b64_json"));
    }
    let (format, mime) = match r.output_format.as_deref().unwrap_or("png") {
        "png" => (image::ImageFormat::Png, "image/png"),
        "jpeg" => (image::ImageFormat::Jpeg, "image/jpeg"),
        "webp" => (image::ImageFormat::WebP, "image/webp"),
        _ => return Err(bad("supported output formats are png, jpeg and webp")),
    };
    let mut candidates: Vec<_> = variants
        .iter()
        .filter(|m| r.matches_geometry(m.size()) && m.reference_count() == r.input_references.len())
        .cloned()
        .collect();
    if candidates.is_empty() {
        return Err(bad(
            "no installed image profile matches the requested geometry and reference count",
        ));
    }
    // Within the default geometry and smallest viable text bucket, prefer a geometry-specific profile.
    candidates.sort_by_key(|m| {
        (
            variants.iter().position(|v| v.size() == m.size()).unwrap(),
            m.rows(),
            m.permits_legacy_reference_resize(),
        )
    });
    let has_boxes = !r.provider.options.plow.boxes.is_empty();
    if has_boxes && !matches!(candidates[0].as_ref(), ImageModel::FlowMap(_)) {
        return Err(bad("this model does not accept layout boxes"));
    }
    let boxes =
        layout::canvas(&r.provider.options.plow.boxes, r.input_references.len()).map_err(bad)?;
    let mut upsample_time = Duration::ZERO;
    if r.provider.options.plow.prompt_upsampling == Some(true) {
        candidates.retain(|m| matches!(m.as_ref(), ImageModel::FlowMap(flow) if flow.bundle.prompt_upsampler.is_some()));
        if candidates.is_empty() {
            return Err(bad(
                "prompt upsampling is unavailable for the requested profile",
            ));
        }
        let first = candidates
            .iter()
            .find(|m| {
                native_upsampler(s.app.as_deref(), m)
                    .is_some_and(|(_, policy)| !has_boxes || policy.t2i_bbox.is_some())
            })
            .ok_or_else(|| {
                error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no live prompt upsampler for the requested mode",
                )
            })?;
        if r.provider.options.plow.true_cfg_scale.is_some()
            || r.provider.options.plow.negative_prompt.is_some()
        {
            return Err(bad("this profile takes a prompt and step count"));
        }
        let started = Instant::now();
        r.prompt =
            tokio::time::timeout_at(deadline.into(), expand_prompt(&s, first, &r.prompt, boxes))
                .await
                .map_err(|_| expired())??;
        upsample_time = started.elapsed();
    } else if !boxes.is_empty() {
        r.prompt = layout::caption(&r.prompt, &boxes);
        if r.prompt.len() > 32768 {
            return Err(bad("layout caption exceeds the 32768-byte prompt limit"));
        }
    }
    let cpu = tokio::time::timeout_at(deadline.into(), s.preprocess.clone().acquire_owned())
        .await
        .map_err(|_| expired())?
        .expect("image preprocessing stays open");
    let seed = r.seed.unwrap_or_else(rand::random);
    let prepared = tokio::task::spawn_blocking(move || {
        let _cpu = cpu;
        let mut r = r;
        let keep_alpha = matches!(candidates[0].as_ref(), ImageModel::CachedFlow(_));
        let count = r.input_references.len();
        let mut rgba = Vec::with_capacity(if keep_alpha { count } else { 0 });
        let mut references = Vec::with_capacity(if keep_alpha { 0 } else { count });
        let mut sizes = Vec::with_capacity(r.input_references.len());
        let mut remaining_pixels = 32 * 1024 * 1024;
        for reference in &r.input_references {
            let (kind, bytes) = media::data_url(reference).map_err(bad)?;
            if !kind.starts_with("image/") {
                return Err(bad("reference must be an image data URL"));
            }
            let image = media::decode_pixels(&bytes, remaining_pixels).map_err(bad)?;
            let (width, height) = (image.width(), image.height());
            remaining_pixels -= u64::from(width) * u64::from(height);
            sizes.push([width, height]);
            if keep_alpha {
                rgba.push(image.into_rgba8());
            } else {
                references.push(media::Rgb {
                    width,
                    height,
                    data: image.into_rgb8().into_raw(),
                });
            }
        }
        let mut reason = None;
        let mut compatible: Vec<_> = candidates.into_iter().filter_map(|m| {
            if m.matches_references(&sizes) { Some((false, m)) }
            else if m.permits_legacy_reference_resize() {
                Some((true, m))
            } else { None }
        }).collect();
        compatible.sort_by_key(|(legacy, _)| *legacy);
        for (_, m) in compatible {
            match validate_options(&m, &r) {
                Ok(options) => {
                    r.input_references.clear();
                    let inputs = match m.as_ref() {
                        ImageModel::Edit(edit) => PreparedReferences::Edit(
                            edit.prepare_references(references.into_iter().map(std::borrow::Cow::Owned))
                                .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
                        ),
                        ImageModel::FlowMap(_) => PreparedReferences::FlowMap(references),
                        ImageModel::CachedFlow(_) => PreparedReferences::CachedFlow(rgba),
                    };
                    return Ok((m, options, inputs, r.prompt, slot));
                }
                Err(e) => reason = Some(e),
            }
        }
        Err(reason.unwrap_or_else(|| bad("no installed profile accepts this input")))
    });
    let internal_join =
        |e: tokio::task::JoinError| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    let (m, (steps, guidance, negative), inputs, prompt, slot) =
        tokio::time::timeout_at(deadline.into(), prepared)
            .await
            .map_err(|_| expired())?
            .map_err(internal_join)??;
    let prepared_at = Instant::now();
    let profile = Arc::as_ptr(&m) as usize;
    let (ticket, ready) = s.admission.enter(profile, arrived);
    let worker = tokio::time::timeout_at(deadline.into(), ready)
        .await
        .map_err(|_| expired())?
        .expect("ticket owns dispatch");
    if Instant::now() >= deadline {
        return Err(expired());
    }
    let dispatched = Instant::now();
    drop(queued);
    let (data, timing) = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let active = Count::enter(&s.metrics.running);
        let (ordinal, device) = &s.devices[worker];
        let mut resident = device.lock();
        let internal =
            |e: crate::RuntimeError| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        let (image, samples) = crate::exec::flow_match::observe_image(
            *ordinal,
            cancelled.clone(),
            || -> crate::Result<_> {
                crate::exec::flow_match::image_stage("load")?;
                if resident
                    .as_ref()
                    .is_none_or(|(active, _)| !Arc::ptr_eq(active, &m))
                {
                    // EditPackets validates both packet paths before reusing device state.
                    let edit = match resident.take() {
                        Some((_, ResidentPackets::Edit(p))) if matches!(m.as_ref(), ImageModel::Edit(_)) => Some(p),
                        _ => None,
                    };
                    s.metrics.loads.fetch_add(1, Ordering::Relaxed);
                    let packets = match m.as_ref() {
                        ImageModel::Edit(_) => ResidentPackets::Edit(edit.unwrap_or_default()),
                        ImageModel::FlowMap(flow) => ResidentPackets::FlowMap(flow.load_packets()?),
                        ImageModel::CachedFlow(flow) => {
                            ResidentPackets::CachedFlow(flow.load_packets()?)
                        }
                    };
                    *resident = Some((Arc::clone(&m), packets));
                }
                crate::exec::flow_match::image_stage("condition")?;
                match (
                    m.as_ref(),
                    resident.as_mut().map(|(_, p)| p),
                    inputs,
                ) {
                    (ImageModel::Edit(m), Some(ResidentPackets::Edit(p)), PreparedReferences::Edit(refs)) => m
                        .edit_prepared_resident(
                            p,
                            refs,
                            &prompt,
                            negative.as_deref().unwrap_or_default(),
                            steps,
                            guidance,
                            seed,
                        )
                        .map(image::DynamicImage::ImageRgb8),
                    (ImageModel::FlowMap(flow), Some(ResidentPackets::FlowMap(p)), PreparedReferences::FlowMap(refs)) => flow
                        .generate_with_references(p, &prompt, steps, seed, &refs)
                        .map(image::DynamicImage::ImageRgb8),
                    (ImageModel::CachedFlow(flow), Some(ResidentPackets::CachedFlow(p)), PreparedReferences::CachedFlow(rgba)) => flow
                        .generate_references_guided(p, &rgba, &prompt, negative.as_deref(), steps, guidance, seed)
                        .map(image::DynamicImage::ImageRgba8),
                    _ => unreachable!(
                        "validated request and resident packets belong to the selected model"
                    ),
                }
            },
        );
        if matches!(&image, Err(e) if !matches!(e, crate::RuntimeError::ImageCancelled)) {
            resident.take();
        }
        ticket.set_resident(worker, resident.as_ref().map(|_| profile));
        drop(resident);
        drop(active);
        drop(ticket);
        let output_start = Instant::now();
        let image = image.map_err(internal)?;
        let bytes = encode_image(image, format)
            .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let data = image_response(m.id(), created, mime, bytes.as_ref())
            .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let mut timing = format!(
            "prepare;dur={:.3}, queue;dur={:.3}",
            (prepared_at - arrived - upsample_time).as_secs_f64() * 1000.,
            (dispatched - prepared_at).as_secs_f64() * 1000.
        );
        use std::fmt::Write;
        if !upsample_time.is_zero() {
            write!(
                timing,
                ", upsample;dur={:.3}",
                upsample_time.as_secs_f64() * 1000.
            )
            .unwrap();
        }
        for (stage, elapsed) in samples {
            write!(timing, ", {stage};dur={:.3}", elapsed.as_secs_f64() * 1000.).unwrap();
        }
        write!(
            timing,
            ", output;dur={:.3}",
            output_start.elapsed().as_secs_f64() * 1000.
        )
        .unwrap();
        Ok::<_, ApiError>((data, timing))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok((
        [
            (header::CONTENT_TYPE, "application/json".to_owned()),
            (header::HeaderName::from_static("server-timing"), timing),
        ],
        data,
    ))
}

fn image_response(
    model: &str,
    created: u64,
    mime: &str,
    bytes: &[u8],
) -> serde_json::Result<Vec<u8>> {
    let mut body = Vec::with_capacity(bytes.len().div_ceil(3) * 4 + model.len() + mime.len() + 96);
    body.extend_from_slice(br#"{"created":"#);
    serde_json::to_writer(&mut body, &created)?;
    body.extend_from_slice(br#","model":"#);
    serde_json::to_writer(&mut body, model)?;
    body.extend_from_slice(br#","data":[{"media_type":"#);
    serde_json::to_writer(&mut body, mime)?;
    body.extend_from_slice(br#","b64_json":""#);
    base64_simd::STANDARD.encode_append(bytes, &mut body);
    body.extend_from_slice(br#""}]}"#);
    Ok(body)
}

enum EncodedImage {
    Bytes(Vec<u8>),
    Jpeg(turbojpeg::OwnedBuf),
}

impl AsRef<[u8]> for EncodedImage {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Jpeg(bytes) => bytes.as_ref(),
        }
    }
}

fn encode_image(
    image: image::DynamicImage,
    format: image::ImageFormat,
) -> image::ImageResult<EncodedImage> {
    use image::{DynamicImage, ImageFormat};
    let output = match (image, format) {
        (DynamicImage::ImageRgba8(rgba), ImageFormat::Jpeg) => {
            let rgb = image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
                let px = rgba.get_pixel(x, y).0;
                let a = u32::from(px[3]);
                image::Rgb(std::array::from_fn(|i| {
                    ((u32::from(px[i]) * a + 255 * (255 - a) + 127) / 255) as u8
                }))
            });
            DynamicImage::ImageRgb8(rgb)
        }
        (image, _) => image,
    };
    if format == ImageFormat::Jpeg {
        let rgb = output.into_rgb8();
        let width = rgb.width() as usize;
        let pixels = turbojpeg::Image {
            pixels: rgb.as_raw().as_slice(),
            width,
            pitch: width * 3,
            height: rgb.height() as usize,
            format: turbojpeg::PixelFormat::RGB,
        };
        return turbojpeg::compress(pixels, 75, turbojpeg::Subsamp::None)
            .map(EncodedImage::Jpeg)
            .map_err(|e| {
                image::ImageError::Encoding(image::error::EncodingError::new(format.into(), e))
            });
    }
    let mut bytes = std::io::Cursor::new(Vec::new());
    output.write_to(&mut bytes, format)?;
    Ok(EncodedImage::Bytes(bytes.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn a_stalled_upload_is_bounded_and_releases_admission_on_disconnect() {
        use axum::{
            body::{Body, Bytes},
            http::Request,
        };
        use tower::ServiceExt;
        let metrics = Arc::new(ImageMetrics::default());
        let router = router_with_queue(
            &[],
            &crate::config::ImageServingConfig {
                devices: vec![0],
                capacity: 0,
                queue_timeout_ms: 5000,
                request_timeout_ms: 5000,
                affinity_ms: 0,
            },
            metrics.clone(),
        )
        .unwrap();
        let post = |body| {
            Request::post("/api/v1/images")
                .header("content-type", "application/json")
                .body(body)
                .unwrap()
        };
        let (polled, waiting) = tokio::sync::oneshot::channel();
        let blocked = futures::stream::once(async move {
            let _ = polled.send(());
            std::future::pending::<Result<Bytes, std::io::Error>>().await
        });
        let upload = tokio::spawn(router.clone().oneshot(post(Body::from_stream(blocked))));
        waiting.await.unwrap();
        assert_eq!(metrics.queued.load(Ordering::Relaxed), 1);
        let rejected = router
            .clone()
            .oneshot(post(Body::from("{}")))
            .await
            .unwrap();
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        upload.abort();
        assert!(upload.await.unwrap_err().is_cancelled());
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.queued.load(Ordering::Relaxed), 0);
        let valid = Body::from(r#"{"model":"unknown","prompt":"hello"}"#);
        assert_eq!(
            router.oneshot(post(valid)).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn a_request_deadline_releases_the_upload_slot() {
        use axum::{
            body::{Body, Bytes},
            http::Request,
        };
        use tower::ServiceExt;
        let metrics = Arc::new(ImageMetrics::default());
        let router = router_with_queue(
            &[],
            &crate::config::ImageServingConfig {
                devices: vec![0],
                capacity: 0,
                queue_timeout_ms: 5000,
                request_timeout_ms: 10,
                affinity_ms: 0,
            },
            metrics.clone(),
        )
        .unwrap();
        let body = Body::from_stream(futures::stream::pending::<Result<Bytes, std::io::Error>>());
        let request = Request::post("/api/v1/images")
            .header("content-type", "application/json")
            .body(body)
            .unwrap();
        assert_eq!(
            router.oneshot(request).await.unwrap().status(),
            StatusCode::GATEWAY_TIMEOUT
        );
        assert_eq!(metrics.expired.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.queued.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn image_response_round_trips_escaped_metadata_and_padded_base64() {
        let model = "test/escaped\"name";
        let value: Value =
            serde_json::from_slice(&image_response(model, 42, "image/png", &[251, 255]).unwrap())
                .unwrap();
        assert_eq!(
            value,
            json!({"model": model, "created": 42, "data": [{"media_type": "image/png", "b64_json": "+/8="}]})
        );
    }

    #[test]
    fn rgba_keeps_alpha_in_lossless_formats_and_composites_jpeg_on_white() {
        let rgba = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            16,
            16,
            image::Rgba([255, 0, 0, 128]),
        ));
        for format in [image::ImageFormat::Png, image::ImageFormat::WebP] {
            let data = encode_image(rgba.clone(), format).unwrap();
            assert_eq!(
                image::load_from_memory(data.as_ref()).unwrap().to_rgba8(),
                rgba.to_rgba8()
            );
        }
        let data = encode_image(rgba, image::ImageFormat::Jpeg).unwrap();
        let rgb = image::load_from_memory(data.as_ref()).unwrap().to_rgb8();
        assert!(rgb.pixels().all(|p| p
            .0
            .into_iter()
            .zip([255, 127, 127])
            .all(|(a, b)| a.abs_diff(b) <= 2)));
    }

    #[test]
    fn installed_geometry_and_nested_provider_options() {
        assert_eq!(output_geometry([1024, 1024]), ("1:1".into(), Some("1K")));
        assert_eq!(output_geometry([960, 640]), ("3:2".into(), None));
        let value = json!({"model":"qwen/test","prompt":"Edit","input_references":["data:image/png;base64,AA=="],
            "provider":{"options":{"plow":{"num_inference_steps":8,"true_cfg_scale":3.0,"negative_prompt":"red"}}}});
        let text_only: Request = serde_json::from_value(json!({
            "model": "black-forest-labs/flux-3-image-klein", "prompt": "A boat.",
            "provider":{"options":{"plow":{"num_inference_steps":3}}}
        }))
        .unwrap();
        assert!(text_only.input_references.is_empty());
        assert_eq!(text_only.provider.options.plow.num_inference_steps, Some(3));
        let mut geometry: Request = serde_json::from_value(json!({
            "model":"qwen/test","prompt":"Edit","resolution":"1K","aspect_ratio":"auto"
        }))
        .unwrap();
        assert!(geometry.matches_geometry([1024, 1024]));
        assert!(!geometry.matches_geometry([192, 192]));
        geometry.size = Some("192x192".into());
        assert!(!geometry.matches_geometry([1024, 1024]));
        assert!(!geometry.matches_geometry([192, 192]));
        let r: Request = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(r.provider.options.plow.num_inference_steps, Some(8));
        let mut unsupported = value;
        unsupported["provider"]["options"]["plow"]["typo"] = true.into();
        assert!(serde_json::from_value::<Request>(unsupported).is_err());
    }
}
