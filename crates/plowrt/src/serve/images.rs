//! Buffered image editing through the OpenRouter Images API.
use super::mm::{image_edit::EditModel, media};
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

struct Images {
    models: BTreeMap<String, Arc<EditModel>>,
    device: Arc<tokio::sync::Semaphore>,
}

pub fn router(paths: &[PathBuf]) -> crate::Result<Router> {
    let mut models = BTreeMap::new();
    for path in paths {
        let model = EditModel::open(path)?;
        let key = model.bundle.model.to_ascii_lowercase();
        if models.insert(key.clone(), Arc::new(model)).is_some() {
            return Err(crate::RuntimeError::Rejected(format!(
                "duplicate image model {key}"
            )));
        }
    }
    let state = Arc::new(Images {
        models,
        device: Arc::new(tokio::sync::Semaphore::new(1)),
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
fn describe(m: &EditModel) -> Value {
    let b = &m.bundle;
    let mut parameters = vec![
        "input_references",
        "size",
        "aspect_ratio",
        "seed",
        "output_format",
        "response_format",
        "n",
        "provider",
    ];
    if output_geometry(b.target_size).1.is_some() {
        parameters.push("resolution");
    }
    json!({
        "id": b.model, "name": b.model,
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
        "supported_parameters": parameters
    })
}
async fn catalog(State(s): State<Arc<Images>>) -> Json<Value> {
    Json(json!({"data":s.models.values().map(|m|describe(m)).collect::<Vec<_>>()}))
}
async fn endpoints(
    State(s): State<Arc<Images>>,
    Path((author, slug)): Path<(String, String)>,
) -> Result<Json<Value>, ApiError> {
    let m = s
        .models
        .get(&format!("{author}/{slug}").to_ascii_lowercase())
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown image model"))?;
    let b = &m.bundle;
    let [w, h] = b.target_size;
    let (aspect, resolution) = output_geometry(b.target_size);
    Ok(Json(json!({"data":{
        "id": b.model,
        "endpoints": [{
            "provider_name": "Plow",
            "supported_parameters": describe(m)["supported_parameters"],
            "sizes": [format!("{w}x{h}")],
            "aspect_ratios": [aspect], "resolutions": resolution.into_iter().collect::<Vec<_>>(),
            "input_references": {"min": 1, "max": 1, "schemes": ["data"]},
            "output_formats": ["png","jpeg","webp"],
            "provider_options": {
                "num_inference_steps": b.default_steps, "true_cfg_scale": b.default_guidance,
                "negative_prompt": b.default_negative_prompt
            },
            "max_conditioning_rows": b.text_rows
        }]
    }})))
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

async fn generate(
    State(s): State<Arc<Images>>,
    request: Result<Json<Request>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(r) = request.map_err(|e| error(e.status(), e.body_text()))?;
    let m = s
        .models
        .get(&r.model.to_ascii_lowercase())
        .cloned()
        .ok_or_else(|| error(StatusCode::NOT_FOUND, "unknown image model"))?;
    let b = &m.bundle;
    let [w, h] = b.target_size;
    if r.prompt.trim().is_empty() || r.prompt.len() > 32768 {
        return Err(bad("prompt must contain 1–32768 bytes"));
    }
    if r.n.unwrap_or(1) != 1 || r.input_references.len() != 1 {
        return Err(bad("this model takes one reference and returns one image"));
    }
    let (aspect, resolution) = output_geometry(b.target_size);
    if r.aspect_ratio
        .as_deref()
        .is_some_and(|a| a != "auto" && a != aspect)
        || r.resolution
            .as_deref()
            .is_some_and(|r| Some(r) != resolution)
    {
        return Err(bad(format!(
            "requested geometry conflicts with the installed {w}x{h} packet"
        )));
    }
    if r.size.is_some_and(|s| s != format!("{w}x{h}")) {
        return Err(bad(format!("installed packet supports {w}x{h}")));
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
    let steps = opt.num_inference_steps.unwrap_or(b.default_steps);
    let guidance = opt.true_cfg_scale.unwrap_or(b.default_guidance);
    let negative = opt
        .negative_prompt
        .unwrap_or_else(|| b.default_negative_prompt.clone());
    if !(1..=150).contains(&steps)
        || !guidance.is_finite()
        || guidance < 0.0
        || negative.len() > 32768
    {
        return Err(bad(
            "invalid edit step count, guidance, or negative prompt length",
        ));
    }
    m.check_prompts(&r.prompt, &negative, guidance)
        .map_err(|e| bad(e.to_string()))?;
    let seed = r.seed.unwrap_or_else(rand::random);
    let permit = s
        .device
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "image device is busy"))?;
    let data=tokio::task::spawn_blocking(move || {
        let _permit=permit;
        let (kind,bytes)=media::data_url(&r.input_references[0]).map_err(bad)?;
        if !kind.starts_with("image/"){return Err(bad("reference must be an image data URL"));}
        let rgb=media::decode_image(&bytes,32*1024*1024).map_err(bad)?;
        let rgb=m.edit(&rgb,&r.prompt,&negative,steps,guidance,seed).map_err(|e|error(StatusCode::INTERNAL_SERVER_ERROR,e.to_string()))?;
        let mut encoded=std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(rgb).write_to(&mut encoded,format).map_err(|e|error(StatusCode::INTERNAL_SERVER_ERROR,e.to_string()))?;
        let data=base64::engine::general_purpose::STANDARD.encode(encoded.into_inner());
        Ok::<_,ApiError>(json!({"created":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs(),
          "model":m.bundle.model,"data":[{"b64_json":data,"media_type":mime}]}))
    }).await.map_err(|e|error(StatusCode::INTERNAL_SERVER_ERROR,e.to_string()))??;
    Ok(Json(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn installed_geometry_and_nested_provider_options() {
        assert_eq!(output_geometry([1024, 1024]), ("1:1".into(), Some("1K")));
        assert_eq!(output_geometry([960, 640]), ("3:2".into(), None));
        let value = json!({"model":"qwen/test","prompt":"Edit","input_references":["data:image/png;base64,AA=="],
            "provider":{"options":{"plow":{"num_inference_steps":8,"true_cfg_scale":3.0,"negative_prompt":"red"}}}});
        let r: Request = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(r.provider.options.plow.num_inference_steps, Some(8));
        let mut unsupported = value;
        unsupported["provider"]["options"]["plow"]["typo"] = true.into();
        assert!(serde_json::from_value::<Request>(unsupported).is_err());
    }
}
