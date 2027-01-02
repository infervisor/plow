//! A Trainium bundle through a registry and back, with a model small enough to pack in a test.

use super::*;
use crate::dist::manifest::{generate, BundleArgs, Generated, Overrides};
use crate::dist::{prepare, pull, push, reference, sign, sink, transport, Store};
use plow_asset::dist::LiveTarget;
use plow_asset::neuron_weights::tiny;

const RECIPE: &str = r#"
schema = "plow.recipe.v1"
name = "tiny"
label = "trn2-dp16-fp8"
plow_git = "1972fa37ac7a6f632cd5ece0b32fe37ab76eec75"

[target]
vendor = "aws"
isa = "trn2"
sku = "Trainium2"
units = 8
max_ctx = 16384

[checkpoint]
source = "hf:someone/tiny"
revision = "8b770f9e69e6b35ef320d4cd70a99a4ab6dd022f"
shards = 1

[serve.env]
PLOW_DP = "16"
"#;

struct Fixture {
    root: PathBuf,
    plan: PackedWeights,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let temp = crate::dist::manifest::portable_temp_dir();
        let root = temp.join(format!("plow-neuron-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["assets/neuron", "registry", "snapshot"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        let checkpoint = tiny::Checkpoint::new();
        let plan = tiny::emit(&checkpoint, &root.join("assets/neuron"));
        let f = Fixture { root, plan };
        f.write("recipe.toml", RECIPE);
        f.write("snapshot/model.safetensors", checkpoint.file());
        f.write("snapshot/config.json", "{}");
        f.write("snapshot/tokenizer.json", "{}");
        f.write("assets/weights.json", r#"{"network":"tiny"}"#);
        let json = serde_json::to_vec(&f.plan).unwrap();
        f.write("assets/neuron/packed-weights.json", json);
        let packet = serde_json::to_vec(&tiny::packet(&f.plan)).unwrap();
        f.write("assets/neuron/packet.json", packet);
        f.write("assets/neuron/places.bin", [1; 64]);
        f.write("assets/neuron/ranks.bin", [2; 64]);
        // The plan that the executable was compiled from stays at home.
        f.write("assets/neuron/decode.plan.json", "{}");
        f.write(
            "assets/neuron/decode.neff",
            b"\x02\0\0f&M/tmp/plow-neff/decode/kernel.neff\0code",
        );
        f.trace(|_| ());
        f
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.root.join(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.root.join(name)).unwrap()
    }

    /// A trace check of the executable and the packet as they are now.
    fn trace(&self, edit: impl FnOnce(&mut serde_json::Value)) {
        let sha = |name| {
            let digest = crate::dist::Digest::of(&self.read(name));
            digest.as_str().to_string()
        };
        let mut found = serde_json::json!({
            "packet_sha256": sha("assets/neuron/packet.json"), "passed": true, "missing": [],
            "programs": {"decode.neff": {"sha256": sha("assets/neuron/decode.neff"), "passed": true}},
        });
        edit(&mut found);
        self.write("assets/neuron/trace-check.json", found.to_string());
    }

    fn pack(&self) -> crate::Result<Generated> {
        generate(
            &self.root.join("recipe.toml"),
            &self.root.join("assets"),
            None,
            Overrides::default(),
            &BundleArgs::default(),
        )
    }

    fn refused(&self) -> String {
        self.pack().err().expect("it packed").to_string()
    }

    fn push(&self) -> push::Outcome {
        let g = self.pack().unwrap();
        g.bundle.validate().unwrap();
        let assets = self.root.join("assets");
        let src = push::Sources {
            assets: &assets,
            objects: &assets,
            checkpoint: None,
        };
        let sink = sink::FileSink::new(self.root.join("registry"));
        let trust = sign::Trust::none();
        push::push(
            &sink,
            g.bundle,
            g.objset,
            &src,
            None,
            &trust,
            &Default::default(),
        )
        .unwrap()
    }

    /// `load` into `store`, as the command does it.
    fn load(&self, store: &str) -> crate::Result<(PathBuf, pull::Resolved)> {
        let registry = format!("file://{}", self.root.join("registry").display());
        let fetch = transport(&registry)?;
        let model = reference::parse("infervisor/tiny").unwrap();
        let live = trn2(16);
        let resolved = pull::resolve(&*fetch, &model, &live, Default::default())?;
        let store = Store::open(self.root.join(store))?;
        let (dir, _) = pull::pull(&store, &*fetch, &resolved)?;
        let snapshot = self.root.join("snapshot");
        prepare::build(store.root(), &resolved.bundle, &dir, &snapshot)?;
        Ok((dir, resolved))
    }
}

fn trn2(gpus: u32) -> LiveTarget {
    LiveTarget {
        vendor: "aws".into(),
        isa: "trn2".into(),
        sku: Some("Trainium2".into()),
        units: 8,
        mem_bytes: 96 << 30,
        gpus,
        toolchain: None,
    }
}

#[test]
fn a_loaded_bundle_has_every_file_of_the_build_and_its_weights_did_not_travel() {
    let f = Fixture::new("round");
    f.push();
    let (dir, resolved) = f.load("store").unwrap();
    let packet = tiny::packet(&f.plan);
    let data = packet.tensors.iter().filter_map(|t| t.kind.file());
    for name in packet.neffs().into_iter().chain(data) {
        let (built, loaded) = (
            f.read(&format!("assets/neuron/{name}")),
            std::fs::read(dir.join("neuron").join(name)).unwrap(),
        );
        assert!(built == loaded, "{name}");
    }
    check(&dir.join(BUNDLE_PATH)).unwrap();

    let b = &resolved.bundle;
    let names: Vec<_> = b.files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "weights.json",
            "neuron/packet.json",
            "neuron/decode.neff",
            "neuron/trace-check.json",
            "neuron/packed-weights.json",
            "neuron/places.bin",
            "neuron/ranks.bin"
        ]
    );
    assert_eq!(b.runtime_env["PLOW_DP"], "16");
    assert!(b.objset.is_none());
    let id = &resolved.variant.build.objset_id;
    assert!(id.starts_with("neff-"), "{id}");

    // Another generation with the same weights packs nothing, and keeps them if its checkpoint is gone.
    let weight = dir.join("neuron/embedding.bin");
    let packed = std::fs::read_link(&weight).unwrap();
    let written = std::fs::metadata(&packed).unwrap().modified().unwrap();
    f.write("assets/neuron/places.bin", [3; 64]);
    assert!(!f.push().unchanged);
    let (next, _) = f.load("store").unwrap();
    assert_ne!(next, dir);
    assert_eq!(
        std::fs::read_link(next.join("neuron/embedding.bin")).unwrap(),
        packed
    );
    let now = std::fs::metadata(&packed).unwrap().modified().unwrap();
    assert_eq!(now, written);
}

#[test]
fn a_packed_weight_that_changed_is_not_served_and_load_packs_it_again() {
    let f = Fixture::new("changed");
    f.push();
    let (dir, _) = f.load("store").unwrap();
    let packet = dir.join(BUNDLE_PATH);
    check_packed(&packet).unwrap();
    let weight = packet.with_file_name("router.bin");
    let was = std::fs::read(&weight).unwrap();
    let mut now = was.clone();
    now[0] ^= 1;
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(&weight, now).unwrap();
    let e = check_packed(&packet).unwrap_err().to_string();
    assert!(e.contains("router.bin: changed after"), "{e}");
    f.load("store").unwrap();
    assert_eq!(std::fs::read(&weight).unwrap(), was);
    check_packed(&packet).unwrap();
    // The build's own directory has nothing to compare with.
    check_packed(&f.root.join("assets").join(BUNDLE_PATH)).unwrap();
}

#[test]
fn serve_takes_the_settings_of_the_bundle_unless_the_host_has_its_own() {
    use crate::asset::serve::asset_env_defaults;
    let f = Fixture::new("settings");
    f.push();
    let (dir, _) = f.load("store").unwrap();
    let found = asset_env_defaults(&[dir.clone()], |_| None).unwrap();
    let manifest = dir.join("bundle.json").display().to_string();
    assert_eq!(found, [("PLOW_DP".into(), "16".into(), manifest)]);
    let own = |k: &str| (k == "PLOW_DP").then(|| "2".to_string());
    assert!(asset_env_defaults(&[dir], own).unwrap().is_empty());
    // An asset directory that was never packed has none.
    let built = f.root.join("assets");
    assert!(asset_env_defaults(&[built], |_| None).unwrap().is_empty());
}

#[test]
fn another_checkpoint_is_refused_and_leaves_nothing() {
    let f = Fixture::new("shard");
    f.push();
    let mut shard = f.read("snapshot/model.safetensors");
    *shard.last_mut().unwrap() ^= 1;
    f.write("snapshot/model.safetensors", shard);
    let e = f.load("store").err().unwrap().to_string();
    assert!(e.contains("packed files differ"), "{e}");
    let left = std::fs::read_dir(f.root.join("store/checkpoints")).unwrap();
    let left = left.map(|e| e.unwrap().file_name().into_string().unwrap());
    assert!(left.filter(|n| n.contains('+')).count() == 0);

    // What a killed run left does not stay, nor does it get into the next one.
    f.write("snapshot/model.safetensors", tiny::Checkpoint::new().file());
    f.load("store").unwrap();
    let store = f.root.join("store/checkpoints");
    let packed = || {
        let all = std::fs::read_dir(&store)
            .unwrap()
            .map(|e| e.unwrap().path());
        let mut all: Vec<_> = all
            .filter(|p| p.display().to_string().contains('+'))
            .collect();
        assert_eq!(all.len(), 1, "{all:?}");
        all.remove(0)
    };
    let whole = packed();
    let partial = PathBuf::from(format!("{}.partial", whole.display()));
    std::fs::rename(&whole, &partial).unwrap();
    std::fs::write(partial.join("rest"), "of a killed run").unwrap();
    f.load("store").unwrap();
    assert_eq!(packed(), whole);
    assert!(!whole.join("rest").exists());
}

#[test]
fn a_packet_without_a_passed_trace_check_of_its_files_does_not_pack() {
    let f = Fixture::new("trace");
    f.pack().unwrap();
    f.trace(|v| v["programs"]["decode.neff"]["passed"] = false.into());
    assert!(f.refused().contains("decode.neff failed"));
    f.trace(|v| v["passed"] = false.into());
    assert!(f.refused().contains("the check failed"));
    std::fs::remove_file(f.root.join("assets/neuron/trace-check.json")).unwrap();
    assert!(f.refused().contains("neuron_check.sh --packet"));

    f.trace(|_| ());
    let neff = [&f.read("assets/neuron/decode.neff")[..], b"more"].concat();
    f.write("assets/neuron/decode.neff", neff);
    assert!(f.refused().contains("not the file that was checked"));
    f.trace(|_| ());
    f.pack().unwrap();
    let packet = [&f.read("assets/neuron/packet.json")[..], b"\n"].concat();
    f.write("assets/neuron/packet.json", packet);
    assert!(f.refused().contains("another packet.json"));
}

#[test]
fn an_executable_that_names_its_build_host_does_not_pack() {
    let f = Fixture::new("host");
    f.write(
        "assets/neuron/decode.neff",
        b"\x02/data/someone/tmp/x/kernel.neff\0code",
    );
    f.trace(|_| ());
    let e = f.refused();
    assert!(e.contains("names a path of its build host"), "{e}");
}

#[test]
fn a_bundle_carries_no_weight_of_a_checkpoint() {
    let mut f = Fixture::new("weight");
    f.write("assets/neuron/router.bin", [0; 512]);
    assert!(f.refused().contains("router.bin: not the file"));
    f.plan.files.remove("router.bin");
    let json = serde_json::to_vec(&f.plan).unwrap();
    f.write("assets/neuron/packed-weights.json", json);
    let e = f.refused();
    assert!(e.contains("router.bin: a weight that"), "{e}");
}

#[test]
fn a_trainium_bundle_takes_no_object_directory() {
    let f = Fixture::new("objects");
    let (recipe, assets) = (f.root.join("recipe.toml"), f.root.join("assets"));
    let g = generate(
        &recipe,
        &assets,
        Some(&assets),
        Overrides::default(),
        &BundleArgs::default(),
    );
    let e = g.err().unwrap().to_string();
    assert!(e.contains("it has no object directory"), "{e}");
}
