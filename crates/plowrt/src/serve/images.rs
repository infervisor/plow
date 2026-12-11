//! Buffered image generation and editing through the OpenRouter Images API.
use super::mm::{
    image_cached_flow::{CachedFlowModel, CachedFlowPackets},
    image_edit::{EditModel, EditPackets},
    image_flow_map::{FlowMapModel, FlowMapPackets},
    media,
};
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use base64::{display::Base64Display, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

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

struct Images {
    models: BTreeMap<String, Vec<Arc<ImageModel>>>,
    device: Arc<tokio::sync::Mutex<Option<(Arc<ImageModel>, ResidentPackets)>>>,
}

pub fn router(paths: &[PathBuf]) -> crate::Result<Router> {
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
        if variants.iter().any(|m| m.size() == model.size()) {
            return Err(crate::RuntimeError::Rejected(format!(
                "duplicate image size {:?} for {key}",
                model.size()
            )));
        }
        variants.push(Arc::new(model));
    }
    let state = Arc::new(Images {
        models,
        device: Arc::new(tokio::sync::Mutex::new(None)),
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
fn describe(m: &ImageModel, supports_resolution: bool) -> Value {
    let mut parameters = vec![
        "size",
        "aspect_ratio",
        "seed",
        "output_format",
        "response_format",
        "n",
        "provider",
    ];
    let inputs = match m {
        ImageModel::Edit(_) => {
            parameters.push("input_references");
            vec!["text", "image"]
        }
        ImageModel::FlowMap(_) | ImageModel::CachedFlow(_) => vec!["text"],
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
    let profiles: Vec<_> = variants.iter().map(|m| endpoint_profile(m)).collect();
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
                json!({"min":1,"max":1,"schemes":["data"]}),
                json!({"num_inference_steps":b.default_steps,"true_cfg_scale":b.default_guidance,"negative_prompt":b.default_negative_prompt}),
                b.step_range,
                b.text_rows as usize,
            )
        }
        ImageModel::FlowMap(m) => {
            let b = &m.bundle;
            (
                json!({"min":0,"max":0,"schemes":[]}),
                json!({"num_inference_steps":b.default_steps}),
                b.step_range,
                b.text_rows,
            )
        }
        ImageModel::CachedFlow(m) => {
            let b = &m.bundle;
            (
                json!({"min":0,"max":0,"schemes":[]}),
                json!({"num_inference_steps":b.default_steps,"true_cfg_scale":1.0,"negative_prompt":null}),
                b.step_range,
                b.text_rows,
            )
        }
    };
    json!({
            "provider_name": "Plow",
            "supported_parameters": describe(m, resolution.is_some())["supported_parameters"],
            "sizes": [format!("{w}x{h}")],
            "aspect_ratios": [aspect], "resolutions": resolution.into_iter().collect::<Vec<_>>(),
            "input_references": references,
            "output_formats": ["png","jpeg","webp"],
            "provider_options": options,
            "num_inference_steps_range": step_range,
            "max_conditioning_rows": rows
    })
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct EditOptions {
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

async fn generate(
    State(s): State<Arc<Images>>,
    request: Result<Json<Request>, axum::extract::rejection::JsonRejection>,
) -> Result<impl IntoResponse, ApiError> {
    let Json(r) = request.map_err(|e| error(e.status(), e.body_text()))?;
    let variants = s
        .models
        .get(&r.model.to_ascii_lowercase())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown image model"))?;
    let m = variants
        .iter()
        .find(|m| r.matches_geometry(m.size()))
        .cloned()
        .ok_or_else(|| bad("requested geometry conflicts with the installed image sizes"))?;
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
    let opt = r.provider.options.plow;
    let (steps, guidance, negative) = match m.as_ref() {
        ImageModel::Edit(m) => {
            if r.input_references.len() != 1 {
                return Err(bad("this model takes one reference"));
            }
            let steps = m
                .bundle
                .steps(opt.num_inference_steps)
                .map_err(|e| bad(e.to_string()))?;
            let guidance = opt.true_cfg_scale.unwrap_or(m.bundle.default_guidance);
            let negative = opt
                .negative_prompt
                .unwrap_or_else(|| m.bundle.default_negative_prompt.clone());
            if !guidance.is_finite() || guidance < 0. || negative.len() > 32768 {
                return Err(bad("invalid guidance or negative prompt length"));
            }
            m.check_prompts(&r.prompt, &negative, guidance)
                .map_err(|e| bad(e.to_string()))?;
            (steps, guidance, Some(negative))
        }
        ImageModel::FlowMap(m) => {
            if !r.input_references.is_empty()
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
            if !r.input_references.is_empty() {
                return Err(bad("this bundle takes text input"));
            }
            let guidance = opt.true_cfg_scale.unwrap_or(1.);
            let negative = opt.negative_prompt;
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
    let seed = r.seed.unwrap_or_else(rand::random);
    let mut resident = s
        .device
        .clone()
        .try_lock_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "image device is busy"))?;
    let data = tokio::task::spawn_blocking(move || {
        // Reject damaged uploads before evicting the resident model.
        let reference = r.input_references.first().map(|reference| {
            let (kind, bytes) = media::data_url(reference).map_err(bad)?;
            if !kind.starts_with("image/") {
                return Err(bad("reference must be an image data URL"));
            }
            media::decode_image(&bytes, 32 * 1024 * 1024).map_err(bad)
        }).transpose()?;
        if resident.as_ref().is_some_and(|(active, _)| !Arc::ptr_eq(active, &m)) {
            resident.take();
        }
        let internal = |e: crate::RuntimeError| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        if resident.is_none() {
            let packets = match m.as_ref() {
                ImageModel::Edit(_) => ResidentPackets::Edit(EditPackets::default()),
                ImageModel::FlowMap(flow) => ResidentPackets::FlowMap(flow.load_packets().map_err(internal)?),
                ImageModel::CachedFlow(flow) => ResidentPackets::CachedFlow(flow.load_packets().map_err(internal)?),
            };
            *resident = Some((Arc::clone(&m), packets));
        }
        let image = match (m.as_ref(), resident.as_mut().map(|(_, p)| p), reference.as_ref()) {
            (ImageModel::Edit(m), Some(ResidentPackets::Edit(p)), Some(rgb)) =>
                m.edit_resident(p, rgb, &r.prompt, negative.as_deref().unwrap_or_default(), steps, guidance, seed).map(image::DynamicImage::ImageRgb8),
            (ImageModel::FlowMap(flow), Some(ResidentPackets::FlowMap(p)), None) =>
                flow.generate(p, &r.prompt, steps, seed).map(image::DynamicImage::ImageRgb8),
            (ImageModel::CachedFlow(flow), Some(ResidentPackets::CachedFlow(p)), None) =>
                flow.generate_guided(p, &r.prompt, negative.as_deref(), steps, guidance, seed).map(image::DynamicImage::ImageRgba8),
            _ => unreachable!("validated request and resident packets belong to the selected model"),
        };
        if image.is_err() { resident.take(); }
        drop(resident);
        let image = image.map_err(internal)?;
        let bytes = encode_image(image, format)
            .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        image_response(m.id(), created, mime, &bytes)
            .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(([(header::CONTENT_TYPE, "application/json")], data))
}

fn image_response(
    model: &str,
    created: u64,
    mime: &str,
    bytes: &[u8],
) -> serde_json::Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Output<'a> {
        created: u64,
        model: &'a str,
        data: [Image<'a>; 1],
    }
    #[derive(Serialize)]
    struct Image<'a> {
        media_type: &'a str,
        #[serde(serialize_with = "base64_image")]
        b64_json: &'a [u8],
    }
    fn base64_image<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&Base64Display::new(bytes, &STANDARD))
    }
    let mut body = Vec::with_capacity(bytes.len().div_ceil(3) * 4 + model.len() + mime.len() + 96);
    serde_json::to_writer(
        &mut body,
        &Output {
            model,
            created,
            data: [Image {
                media_type: mime,
                b64_json: bytes,
            }],
        },
    )?;
    Ok(body)
}

fn encode_image(
    image: image::DynamicImage,
    format: image::ImageFormat,
) -> image::ImageResult<Vec<u8>> {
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
    let mut bytes = std::io::Cursor::new(Vec::new());
    output.write_to(&mut bytes, format)?;
    Ok(bytes.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_response_round_trips_escaped_metadata_and_padded_base64() {
        let model = "test/escaped\"name";
        let value: Value = serde_json::from_slice(
            &image_response(model, 42, "image/png", &[251, 255]).unwrap(),
        )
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
                image::load_from_memory(&data).unwrap().to_rgba8(),
                rgba.to_rgba8()
            );
        }
        let data = encode_image(rgba, image::ImageFormat::Jpeg).unwrap();
        let rgb = image::load_from_memory(&data).unwrap().to_rgb8();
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
