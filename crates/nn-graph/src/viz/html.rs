//! Self-contained HTML viewer (`viewer.html`) with the bundle inlined.

use super::types::{OpCategory, VizModelBundle};

const VIEWER: &str = include_str!("viewer.html");

/// Graph libraries, pinned. `script_base` replaces the CDN with a host that serves these files
/// under the same names (a site self-hosting them from npm).
const SCRIPTS: [(&str, &str); 3] = [
    (
        "cytoscape.min.js",
        "https://cdn.jsdelivr.net/npm/cytoscape@3.30.4/dist/cytoscape.min.js",
    ),
    (
        "dagre.min.js",
        "https://cdn.jsdelivr.net/npm/dagre@0.8.5/dist/dagre.min.js",
    ),
    (
        "cytoscape-dagre.js",
        "https://cdn.jsdelivr.net/npm/cytoscape-dagre@2.5.0/cytoscape-dagre.js",
    ),
];

/// Render the viewer. `embed` drops standalone chrome (theme toggle) for an iframe on a model
/// page; the page sets the theme with `?theme=light|dark` or a `plow-viz:theme` message.
pub fn render_html(bundle: &VizModelBundle, embed: bool, script_base: Option<&str>) -> String {
    render(bundle, embed, script_base, false)
}

pub fn render_live_html(bundle: &VizModelBundle, embed: bool, script_base: Option<&str>) -> String {
    render(bundle, embed, script_base, true)
}

fn render(bundle: &VizModelBundle, embed: bool, script_base: Option<&str>, live: bool) -> String {
    let scripts: String = SCRIPTS
        .iter()
        .map(|(file, cdn)| {
            let src = match script_base {
                Some(base) => format!("{}/{file}", base.trim_end_matches('/')),
                None => cdn.to_string(),
            };
            format!("<script src=\"{}\"></script>\n", html_escape(&src))
        })
        .collect();
    let categories: serde_json::Map<String, serde_json::Value> = OpCategory::ALL
        .iter()
        .map(|c| {
            let (dark, light) = c.colors();
            let key = serde_json::to_value(c).expect("category serializes");
            let key = key.as_str().expect("unit variant").to_string();
            (
                key,
                serde_json::json!({ "label": c.label(), "dark": dark, "light": light }),
            )
        })
        .collect();
    let (bundle_json, lazy) = split_lazy(bundle);
    VIEWER
        .replace("__LIVE__", if live { "true" } else { "false" })
        .replace(
            "__CSS__",
            concat!(include_str!("theme.css"), "\n", include_str!("viewer.css")),
        )
        .replace("__FLOW__", include_str!("viewer-flow.js"))
        .replace("__JS__", include_str!("viewer.js"))
        .replace("__TITLE__", &html_escape(&bundle.title))
        .replace(
            "__MODE__",
            if embed {
                "mode-embed"
            } else {
                "mode-standalone"
            },
        )
        .replace("__SCRIPTS__", &scripts)
        .replace("__CATEGORIES__", &script_json(&categories))
        .replace("__BUNDLE__", &bundle_json)
        .replace("__LAZY__", &lazy)
}

/// Pages past this size inline only the default network's graph; the rest are gzip + base64
/// blocks the viewer decodes when a network is opened.
const LAZY_BYTES: usize = 8 << 20;

fn split_lazy(bundle: &VizModelBundle) -> (String, String) {
    use base64::Engine;
    use std::io::Write;
    let mut value = serde_json::to_value(bundle).expect("viz bundle serializes");
    let whole = script_json(&value);
    if whole.len() <= LAZY_BYTES {
        return (whole, String::new());
    }
    let mut lazy = String::new();
    let networks = value["networks"].as_array_mut().expect("networks array");
    for (i, net) in networks.iter_mut().enumerate() {
        if net["id"] == bundle.default_network.as_str() {
            continue;
        }
        let part =
            serde_json::json!({ "graph": net["graph"].take(), "stages": net["stages"].take() });
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        serde_json::to_writer(&mut gz, &part).expect("viz bundle serializes");
        gz.flush().expect("in-memory gzip");
        let bytes = gz.finish().expect("in-memory gzip");
        net["graph"] = serde_json::to_value(super::VizGraph::default()).expect("graph serializes");
        net["stages"] = serde_json::json!([]);
        net["lazy"] = serde_json::json!(i);
        lazy.push_str(&format!(
            "<script type=\"application/gzip-base64\" id=\"lazy-{i}\">{}</script>\n",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        ));
    }
    (script_json(&value), lazy)
}

/// JSON safe inside a `<script>` element.
fn script_json(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v)
        .expect("viz bundle serializes")
        .replace('<', "\\u003c")
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
