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
pub mod tpu;
/// Checkpoint views: a prepared checkpoint carried as only the bytes prep derived.
pub mod view;
pub mod weights;

pub use fetch::{transport, Fetch};
pub use pull::{pull, Resolved, Transfer};
pub use reference::Reference;
pub use store::{Digest, Store};

use plow_asset::dist::{Constraints, LiveTarget, ModelIndex, Variant};

/// Detect Google TPU accelerators via Linux PCI sysfs without opening `libtpu.so` (which would
/// claim exclusive chip ownership). Returns `(spec, chip_count)` for known PCI device IDs.
fn probe_sysfs_tpu() -> Option<(&'static hwspec::GpuSpec, u32)> {
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return None;
        };
        let mut count = 0u32;
        let mut found: Option<&'static hwspec::GpuSpec> = None;
        for entry in entries.flatten() {
            let dir = entry.path();
            let Ok(vendor) = std::fs::read_to_string(dir.join("vendor")) else {
                continue;
            };
            if vendor.trim() != "0x1ae0" {
                continue;
            }
            let Ok(device) = std::fs::read_to_string(dir.join("device")) else {
                continue;
            };
            // Google TPU PCI IDs: 0x006f = TPU v6e (Trillium).
            let spec = match device.trim() {
                "0x006f" => Some(&hwspec::google::tpu::TPU_V6E),
                _ => None,
            };
            if let Some(s) = spec {
                found = Some(s);
                count += 1;
            }
        }
        return found.map(|s| (s, count));
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Describe the machine `plowrt` is running on, for selection.
///
/// `gpus` is how many devices of the *same* kind are visible, which bounds the
/// parallelism a variant may ask for. The CPU reference backend reports no
/// silicon and therefore no fingerprint; when Google TPU silicon is present in
/// PCI sysfs it is reported directly without opening `libtpu.so`.
pub fn live_target(backends: &[std::sync::Arc<dyn crate::device::Backend>]) -> LiveTarget {
    let gpus = backends.len() as u32;
    match backends.first().and_then(|b| b.fingerprint()) {
        Some(fp) => LiveTarget {
            vendor: match fp.isa.vendor() {
                hwspec::Vendor::Nvidia => "nvidia",
                hwspec::Vendor::Amd => "amd",
                hwspec::Vendor::Apple => "apple",
                hwspec::Vendor::Intel => "intel",
                hwspec::Vendor::Google => "google",
            }
            .to_string(),
            isa: fp.isa.arch_flag().to_string(),
            sku: Some(fp.sku.clone()),
            units: fp.units,
            mem_bytes: fp.mem_bytes,
            gpus,
            toolchain: fp.toolchain.clone(),
        },
        None => {
            if let Some((spec, count)) = probe_sysfs_tpu() {
                if let Some(isa) = hwspec::IsaLevel::from_spec(spec) {
                    return LiveTarget {
                        vendor: "google".into(),
                        isa: isa.arch_flag().to_string(),
                        sku: Some(spec.name.to_string()),
                        units: spec.sm_count,
                        mem_bytes: spec.mem.capacity.0,
                        gpus: count,
                        toolchain: None,
                    };
                }
            }
            LiveTarget {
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
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_target_probes_sysfs_tpu_when_present_without_loading_libtpu() {
        let target = live_target(&[]);
        if let Some((spec, count)) = probe_sysfs_tpu() {
            assert_eq!(target.vendor, "google");
            assert_eq!(target.isa, "tpu_v6e");
            assert_eq!(target.sku.as_deref(), Some(spec.name));
            assert_eq!(target.gpus, count);
            assert!(target.gpus >= 1);
        } else {
            assert_eq!(target.vendor, "cpu");
        }
    }
}
