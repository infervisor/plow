"""Enforce workspace layout, Cargo workspace deps, CMake cubin builds, and nn-graph/plowc hygiene.

Run:
    python3 -m unittest scripts/tests/test_repo_structure.py
"""

from collections import defaultdict
from pathlib import Path
import re
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]

ALLOWED_SCRIPTS_SUBDIRS = {
    "asr",
    "bench",
    "campaign",
    "ci",
    "dsv41_nv",
    "fa4_aot",
    "gdn_aot",
    "gen_kernels",
    "llm",
    "mm",
    "nv_tp",
    "serve_test",
    "tests",
    "tts",
    "twoengine",
    "vllm_capture_site",
    "voice",
}

# Frozen legacy top-level build scripts: may shrink, never grow.
LEGACY_TOP_LEVEL_BUILD_SCRIPTS = {
    "build_dsa_bench.sh",
    "build_dsa_tp.sh",
    "build_dsv41_sm90a.sh",
    "build_gemm_blk.sh",
    "build_gemma_lt.sh",
    "build_gfx942.sh",
    "build_gfx942_config_selftest.sh",
    "build_gfx950.sh",
    "build_gfx950_qwen.sh",
    "build_glm52_decode.sh",
    "build_glm52_mla_pf_obj.sh",
    "build_glm52_real.sh",
    "build_glm53_gfx942_serving_objects.sh",
    "build_glm_fold_lt.sh",
    "build_glm_lt.sh",
    "build_kda_decode_fused_poc.sh",
    "build_kda_real.sh",
    "build_mla_sparse_aiter.sh",
    "build_moe_aiter.sh",
    "build_sm120_cubin.sh",
    "build_sm90a_cubin.sh",
    "build_sm90a_gemma4_segments.sh",
}

# Frozen legacy standalone compile examples: new models MUST compile through devgen + plowc.
LEGACY_COMPILE_EXAMPLES = {
    "crates/devgen/examples/mxfp4_reaches_compiler.rs",
    "crates/plowrt/examples/asr/nemotron_rnnt_compile.rs",
    "crates/plowrt/examples/codec_compile.rs",
    "crates/plowrt/examples/maya2_depth_compile.rs",
}

MODALITY_SCRIPT_DIRS = ("asr", "tts", "voice", "llm", "mm")


class RepoStructureTests(unittest.TestCase):
    def test_shared_dependencies_use_workspace_dependencies(self):
        root_toml = tomllib.loads((ROOT / "Cargo.toml").read_text())
        ws_deps = set((root_toml.get("workspace") or {}).get("dependencies", {}).keys())
        members = [
            ROOT / m / "Cargo.toml"
            for m in (root_toml.get("workspace") or {}).get("members", [])
        ]
        by_dep: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
        for manifest in members:
            doc = tomllib.loads(manifest.read_text())
            rel = manifest.relative_to(ROOT).as_posix()
            for section in ("dependencies", "dev-dependencies", "build-dependencies"):
                for name, spec in (doc.get(section) or {}).items():
                    is_ws = isinstance(spec, dict) and spec.get("workspace") is True
                    by_dep[name].append((rel, section, is_ws))

        violations = []
        for dep, uses in sorted(by_dep.items()):
            distinct_crates = {rel for rel, _, _ in uses}
            non_ws = [(rel, sec) for rel, sec, is_ws in uses if not is_ws]
            if len(distinct_crates) > 1 and non_ws:
                violations.append(
                    f"{dep} (in [workspace.dependencies]={dep in ws_deps}): "
                    + ", ".join(f"{rel} [{sec}]" for rel, sec in non_ws)
                )
        self.assertEqual(
            violations,
            [],
            "Shared dependencies must live in root [workspace.dependencies] and use "
            "`workspace = true`:\n  " + "\n  ".join(violations),
        )

    def test_no_unapproved_scripts_subdirectories(self):
        actual = {
            p.name
            for p in (ROOT / "scripts").iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
        }
        extra = sorted(actual - ALLOWED_SCRIPTS_SUBDIRS)
        self.assertEqual(
            extra,
            [],
            f"Unapproved scripts/ subdirectories (put tools where their kind lives): {extra}",
        )

    def test_no_per_model_shell_build_scripts_or_direct_nvcc_in_modalities(self):
        bad_builds = []
        bad_nvcc = []
        for sub in MODALITY_SCRIPT_DIRS:
            subdir = ROOT / "scripts" / sub
            if not subdir.is_dir():
                continue
            for p in sorted(subdir.rglob("*.sh")):
                rel = p.relative_to(ROOT).as_posix()
                if p.name.endswith("_build.sh") or p.name.startswith("build_"):
                    bad_builds.append(rel)
                for lineno, line in enumerate(p.read_text().splitlines(), 1):
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        continue
                    if re.search(r"\bnvcc\b", stripped):
                        bad_nvcc.append(f"{rel}:{lineno}")
        self.assertEqual(
            bad_builds,
            [],
            "Per-model shell build scripts are forbidden; emit through plowc + CMake: "
            + ", ".join(bad_builds),
        )
        self.assertEqual(
            bad_nvcc,
            [],
            "Direct nvcc invocations in modality scripts are forbidden; use runtime/CMakeLists.txt: "
            + ", ".join(bad_nvcc),
        )

    def test_no_new_top_level_build_scripts(self):
        actual = {p.name for p in (ROOT / "scripts").glob("build_*.sh")}
        extra = sorted(actual - LEGACY_TOP_LEVEL_BUILD_SCRIPTS)
        self.assertEqual(
            extra,
            [],
            f"New top-level scripts/build_*.sh scripts are forbidden (use CMake + plowc): {extra}",
        )

    def test_no_new_standalone_compile_examples(self):
        actual = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "crates").glob("*/examples/**/*compile*.rs")
        }
        extra = sorted(actual - LEGACY_COMPILE_EXAMPLES)
        self.assertEqual(
            extra,
            [],
            "Standalone model compile examples are forbidden; wire models into devgen + plowc: "
            + ", ".join(extra),
        )

    def test_cmake_is_single_source_of_truth_for_cubin_targets(self):
        cmake = (ROOT / "runtime" / "CMakeLists.txt").read_text()
        for symbol in (
            "PLOW_CUBIN_SPEECH",
            "PLOW_CUBIN_SPEECH_ONLY",
            "sm120_cubins",
            "nv_cubins",
        ):
            self.assertIn(
                symbol,
                cmake,
                f"runtime/CMakeLists.txt missing required plowc cubin interface `{symbol}`",
            )

    def test_nn_graph_model_modules_are_registered(self):
        models_dir = ROOT / "crates" / "nn-graph" / "src" / "models"
        mod_rs = (models_dir / "mod.rs").read_text()
        unregistered = []
        for p in sorted(models_dir.glob("*.rs")):
            if p.name == "mod.rs":
                continue
            stem = p.stem
            if not re.search(rf"\bmod\s+{re.escape(stem)}\s*;", mod_rs):
                unregistered.append(p.relative_to(ROOT).as_posix())
        self.assertEqual(
            unregistered,
            [],
            f"nn-graph model file(s) not registered in models/mod.rs: {unregistered}",
        )

    def test_production_recipes_use_unified_emit_and_never_disable_rewrite(self):
        bad_build = []
        bad_rewrite = []
        for p in sorted((ROOT / "recipes" / "infervisor").glob("*/*.toml")):
            doc = tomllib.loads(p.read_text())
            rel = p.relative_to(ROOT).as_posix()
            if "build" in doc:
                bad_build.append(rel)
            emit_env = (doc.get("emit") or {}).get("env") or {}
            if str(emit_env.get("PLOW_EMIT_REWRITE", "")).strip() == "0":
                bad_rewrite.append(rel)
        self.assertEqual(
            bad_build,
            [],
            f"Production recipes must use [emit] (plowc), never [build]: {bad_build}",
        )
        self.assertEqual(
            bad_rewrite,
            [],
            f"Production recipes must never set PLOW_EMIT_REWRITE = \"0\": {bad_rewrite}",
        )

    def test_host_scheduler_has_no_global_mutable_policy_state(self):
        policy = (ROOT / "crates" / "plowrt" / "src" / "serve" / "policy.rs").read_text()
        bad = [
            name
            for name in ("CLASS", "CALM_SINCE", "PF_WIDE", "PF_CALM_SINCE")
            if re.search(rf"\bstatic\s+{name}\b", policy)
        ]
        self.assertEqual(
            bad,
            [],
            "serve/policy.rs must keep per-engine PolicyState, not global mutable statics: "
            + ", ".join(bad),
        )

    def test_host_scheduler_production_serve_uses_wall_clock_decide_at(self):
        serve_dir = ROOT / "crates" / "plowrt" / "src" / "serve"
        violations = []
        for p in sorted(serve_dir.rglob("*.rs")):
            if p.name == "tests.rs" or p.name.endswith("_tests.rs"):
                continue
            text = p.read_text()
            prod = text.split("#[cfg(test)]", 1)[0]
            if re.search(r"\.decide\s*\(\s*RungLoad\b", prod):
                violations.append(p.relative_to(ROOT).as_posix())
        self.assertEqual(
            violations,
            [],
            "Production serve code must call RungController::decide_at(load, dt_ms), "
            "not tick-only decide(load): " + ", ".join(violations),
        )

    def test_host_scheduler_core_invariants_and_lean_ci_wiring(self):
        rungs = (ROOT / "crates" / "plowrt" / "src" / "sched" / "rungs.rs").read_text()
        for required in (
            "fn can_expand_to(",
            "fn decide_at(",
            "settled_at_target",
            "fn itl_floor(",
        ):
            self.assertIn(
                required,
                rungs,
                f"crates/plowrt/src/sched/rungs.rs missing core scheduler guard `{required}`",
            )

        lean_ci = (ROOT / "scripts" / "lean_correctness_ci.sh").read_text()
        for required in (
            "sched::sim_tests::dst_real_budget_outputs_satisfy_lean_kv_budget_contract",
            "sched::sim_tests::dst_real_rung_controller_traces_satisfy_lean_mux_sched_contract",
        ):
            self.assertIn(
                required,
                lean_ci,
                f"scripts/lean_correctness_ci.sh missing real-producer scheduler Lean test `{required}`",
            )

    def test_retired_scheduler_knobs_stay_retired(self):
        retired_suffixes = (
            "DECODE_ELASTIC_RUNG",
            "DECODE_ELASTIC_WAIT_MS",
            "SHED_QUEUE_DEPTH",
            "KV_RESERVE_OUTPUT_TOKENS",
            "KV_SOFT_RESERVE_OUTPUT_TOKENS",
        )
        knob_spec = (ROOT / "crates" / "plowrt" / "src" / "knob_spec.rs").read_text()
        config_rs = (ROOT / "crates" / "plowrt" / "src" / "config.rs").read_text()
        for suffix in retired_suffixes:
            env_name = "PLOW_" + suffix
            self.assertIn(
                f'"{env_name}"',
                knob_spec,
                f"Retired scheduler knob {env_name} must remain listed in RETIRED_ENV",
            )
            self.assertIsNone(
                re.search(rf'KnobSpec::new\([^;\n]*"{env_name}"', knob_spec),
                f"Retired scheduler knob {env_name} must not be re-registered in knob_spec.rs",
            )
            self.assertNotIn(
                f'"{env_name}"',
                config_rs,
                f"Retired scheduler knob {env_name} must not reappear in config.rs",
            )

    def test_host_scheduler_shared_pressure_and_step_primitives(self):
        mem_mod = (ROOT / "crates" / "plowrt" / "src" / "memory" / "mod.rs").read_text()
        kv_store = (ROOT / "crates" / "plowrt" / "src" / "memory" / "kv_store.rs").read_text()
        vmm = (ROOT / "crates" / "plowrt" / "src" / "memory" / "vmm.rs").read_text()
        self.assertIn("struct ChurnPressure", mem_mod)
        for name, text in (("kv_store.rs", kv_store), ("vmm.rs", vmm)):
            self.assertIn(
                "ChurnPressure",
                text,
                f"crates/plowrt/src/memory/{name} must use shared memory::ChurnPressure for backend parity",
            )
            self.assertNotIn(
                "struct PressureWindow",
                text,
                f"crates/plowrt/src/memory/{name} must not duplicate ChurnPressure as PressureWindow",
            )

        tick_cost = (ROOT / "crates" / "plowrt" / "src" / "sched" / "tick_cost.rs").read_text()
        slo = (ROOT / "crates" / "plowrt" / "src" / "sched" / "slo.rs").read_text()
        self.assertIn("pub struct TickCost", tick_cost)
        for shared in (
            "effective_prefill_budget",
            "candidate_order_key",
            "isolated_launch",
        ):
            self.assertIn(
                shared,
                slo,
                f"crates/plowrt/src/sched/slo.rs must delegate to shared step::{shared}",
            )

        mux_rs = (ROOT / "crates" / "plowrt" / "src" / "serve" / "mux.rs").read_text()
        self.assertIn(
            "codel.reset()",
            mux_rs,
            "crates/plowrt/src/serve/mux.rs must reset CoDel guard before parking idle",
        )
        self.assertIn(
            "overload_shed.swap(false",
            mux_rs,
            "crates/plowrt/src/serve/mux.rs must clear overload_shed atomic before parking idle",
        )
        shared_pfx = (
            ROOT / "crates" / "plowrt" / "src" / "exec" / "amd" / "shared_prefix.rs"
        ).read_text()
        self.assertIn(
            "with_siblings",
            shared_pfx,
            "crates/plowrt/src/exec/amd/shared_prefix.rs must aggregate sibling VMM pools in prefix_probe()",
        )


if __name__ == "__main__":
    unittest.main()
