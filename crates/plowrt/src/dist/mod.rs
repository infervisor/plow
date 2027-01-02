//! Asset distribution: resolve a model reference against a live machine, fetch
//! what is missing, and hand `serve` a directory it already knows how to load.
//!
//! The split is deliberate. This module resolves and materializes; it never
//! serves. `serve` reads only from the local store and performs **no network
//! I/O** — a missing blob is an error naming the `pull` that would fix it — so
//! the serving process keeps no egress and CI can pin that property.
//!
//! Selection lives in `plow_asset::dist` rather than here, because the packer
//! needs the same rule: a variant the rule could never pick must not be
//! publishable. Two implementations could disagree, which is the hazard
//! `exec/gpu.rs`'s pairing check already refuses on principle.

pub mod fetch;
/// Build the manifests a registry publish needs, from a recipe and a built
/// directory. Publish-side only, like `pack` itself: `serve` never calls it.
#[cfg(feature = "dist")]
pub mod manifest;
/// What a Trainium bundle carries, and what it has packed again.
pub mod neuron;
pub mod prepare;
pub mod pull;
/// `plowrt push`: write a built variant straight into a registry bucket or
/// directory. Publish-side only, like `manifest`.
#[cfg(feature = "dist")]
pub mod push;
pub mod reference;
/// `plowrt push-runtime`: record released binaries in a registry. Publish-side only.
#[cfg(feature = "dist")]
pub mod runtime;
pub mod sign;
pub mod sink;
pub mod store;
/// Checkpoint views: a prepared checkpoint carried as only the bytes prep derived.
pub mod view;
pub mod weights;

pub use fetch::{transport, Fetch};
pub use pull::{pull, Resolved, Transfer};
pub use reference::Reference;
pub use store::{Digest, Store};

use plow_asset::dist::{Constraints, LiveTarget, ModelIndex, Variant};

/// Describe the machine `plowrt` is running on, for selection.
///
/// `gpus` is how many devices of the *same* kind are visible, which bounds the
/// parallelism a variant may ask for. The CPU reference backend reports no
/// silicon and therefore no fingerprint; it is described as `cpu` so a GPU
/// variant is refused at selection rather than at first token.
pub fn live_target(backends: &[std::sync::Arc<dyn crate::device::Backend>]) -> LiveTarget {
    let gpus = backends.len() as u32;
    let fingerprint = backends.first().and_then(|b| b.fingerprint());
    // Trainium runs no packets through a `Backend`. A GPU goes before it, as it does in `serve`.
    #[cfg(feature = "neuron")]
    if fingerprint.is_none() {
        let chips = crate::device::neuron::chips(std::path::Path::new("/sys/class/neuron_device"));
        if let Some((fp, n)) = chips {
            return describe(Some(fp), n, backends);
        }
    }
    describe(fingerprint, gpus, backends)
}

fn describe(
    fingerprint: Option<hwspec::isa::HardwareFingerprint>,
    gpus: u32,
    backends: &[std::sync::Arc<dyn crate::device::Backend>],
) -> LiveTarget {
    match fingerprint {
        Some(fp) => LiveTarget {
            vendor: match fp.isa.vendor() {
                hwspec::Vendor::Nvidia => "nvidia",
                hwspec::Vendor::Amd => "amd",
                hwspec::Vendor::Apple => "apple",
                hwspec::Vendor::Intel => "intel",
                hwspec::Vendor::Aws => "aws",
            }
            .to_string(),
            isa: fp.isa.arch_flag().to_string(),
            sku: Some(fp.sku.clone()),
            units: fp.units,
            mem_bytes: fp.mem_bytes,
            gpus,
            toolchain: fp.toolchain.clone(),
        },
        None => LiveTarget {
            vendor: "cpu".into(),
            isa: "cpu".into(),
            sku: None,
            units: backends
                .first()
                .map(|b| b.enumerate().len() as u32)
                .unwrap_or(0),
            mem_bytes: 0,
            gpus,
            toolchain: None,
        },
    }
}

/// Turn a reference's explicit `:label@gN` into selection constraints.
pub fn constraints_for(r: &Reference) -> Constraints {
    Constraints {
        label: r.label.clone(),
        generation: r.generation,
        oversub: crate::config::RuntimeConfig::get().amd.oversub,
        ..Default::default()
    }
}

/// Pick the variant this machine should run, or explain why none fits.
///
/// Operates on an index already in hand. [`pull::resolve`] is the layer above:
/// it fetches the index and the manifests, then calls this.
pub fn select_variant<'a>(
    index: &'a ModelIndex,
    r: &Reference,
    live: &LiveTarget,
    extra: Constraints,
) -> Result<&'a Variant, String> {
    index.validate()?;
    let c = Constraints {
        label: r.label.clone().or(extra.label),
        generation: r.generation.or(extra.generation),
        ..extra
    };
    plow_asset::dist::select(&index.variants, live, &c)
}
