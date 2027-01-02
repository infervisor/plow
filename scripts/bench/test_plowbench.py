import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HELPERS = Path(__file__).resolve().with_name("plowbench.sh")


class ServerLifecycleTests(unittest.TestCase):
    def check_stop(self, ignore_term):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "server"
            server.write_text(
                f"#!{sys.executable}\n"
                "import os, signal, time\n"
                "from pathlib import Path\n"
                "if os.environ['TEST_IGNORE_TERM'] == '1':\n"
                "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "Path(os.environ['TEST_PIDFILE']).write_text(str(os.getpid()))\n"
                "time.sleep(600)\n"
            )
            server.chmod(0o755)
            unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            try:
                result = subprocess.run([
                    "bash", "-c",
                    'source "$1"; pb_serve_start "$2" assets objects 12345 "$3" 600; '
                    'for i in {1..100}; do test -s "$TEST_PIDFILE" && break; sleep .05; done; '
                    'test -s "$TEST_PIDFILE" || exit 2; pb_serve_stop',
                    "test", str(HELPERS), str(server), str(root / "server.log"),
                ], env=dict(os.environ, TEST_PIDFILE=str(root / "pid"),
                            TEST_IGNORE_TERM=str(int(ignore_term))), timeout=25)
                self.assertEqual(result.returncode, 0)
                child_pid = int((root / "pid").read_text())
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_stop_only_owned_server(self):
        self.check_stop(False)

    def test_timeout_escalates_only_owned_server(self):
        self.check_stop(True)


class ResultTests(unittest.TestCase):
    def test_rejects_partial_tokens_missing_metrics_and_nonfinite(self):
        result = dict(completed=8, total_output_tokens=1024, output_throughput=3000, request_throughput=10)
        result.update({f"{stat}_{metric}_ms": 1.0 for stat in ("mean", "median", "p99")
                       for metric in ("ttft", "tpot", "itl", "e2el")})
        cases = [(result, 0), (dict(result, completed=7), 1),
                 (dict(result, total_output_tokens=8), 1),
                 (dict(result, mean_ttft_ms=float("nan")), 1),
                 ({k: v for k, v in result.items() if k != "p99_e2el_ms"}, 1)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            for value, rc in cases:
                path.write_text(json.dumps(value))
                check = subprocess.run(["bash", "-c", 'source "$1"; pb_validate_result "$2" 8 128',
                                        "test", str(HELPERS), str(path)], capture_output=True)
                self.assertEqual(check.returncode, rc, check.stderr)


class ObjectTests(unittest.TestCase):
    native = ("interp_decode.elf", "interp_prefill.elf", "interp_flash.elf")

    def check_objects(self, objects, arch, assets):
        return subprocess.run([
            "bash", "-c", 'source "$1"; pb_check_objects "$2" "$3" "$4"',
            "test", str(HELPERS), str(objects), arch, str(assets),
        ], capture_output=True, text=True)

    def test_native_architectures_require_their_interpreters_not_cdna_vendor_kernels(self):
        for arch in ("gfx950", "gfx1201"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for name in self.native:
                    (root / name).touch()
                self.assertEqual(self.check_objects(root, arch, root).returncode, 0)
                for name in self.native:
                    (root / name).unlink()
                    result = self.check_objects(root, arch, root)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stdout)
                    (root / name).touch()

    def test_gfx942_still_requires_pinned_vendor_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in self.native:
                (root / name).touch()
            result = self.check_objects(root, "gfx942", root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("pinned vendor kernel", result.stdout)

    def test_gfx950_mixed_precision_still_requires_specialized_interpreters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in self.native:
                (root / name).touch()
            (root / "build.json").write_text(json.dumps({
                "features": {k: True for k in ("fp8_kv", "a4w4", "mla", "moe")},
            }))
            result = self.check_objects(root, "gfx950", root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("mixed FP8-KV/MXFP4", result.stdout)
            for name in ("interp_decode_fp8kv.elf", "interp_decode_fp8kv_gq.elf",
                         "interp_flash_fp8kv.elf", "interp_flash_fp8kv_gq.elf",
                         "interp_prefill_fp8kv_mla_moe_a4w4_full.elf",
                         "interp_prefill_fp8kv_mla_moe_a4w4_full_gq.elf"):
                (root / name).touch()
            self.assertEqual(self.check_objects(root, "gfx950", root).returncode, 0)


class TrainiumTests(unittest.TestCase):
    def sh(self, call, *args):
        return subprocess.run(["bash", "-c", f'source "$1"; shift; {call}', "test", str(HELPERS), *map(str, args)],
                              capture_output=True, text=True, env={"PATH": os.environ["PATH"]})

    def bundle(self, root):
        (root / "neuron").mkdir()
        packet = root / "neuron/packet.json"
        packet.write_text(json.dumps(dict(
            target="trn2",
            programs=[dict(role=dict(prefill=dict(block=128)),
                           stages=[dict(neff="step.neff", short=[dict(reach=128, neff="short.neff")],
                                        cores=[[dict(tensor=0)]])])],
            tensors=[dict(kind="state", name="token.r8.c0"), dict(kind=dict(weight=dict(file="w.bin"))),
                     dict(kind=dict(by_position=dict(file="pos.bin"))),
                     dict(kind=dict(tile_pairs=dict(seen=0.0, hidden=-1.0)))],
        )))
        for name in ("step.neff", "short.neff", "w.bin", "pos.bin"):
            (packet.parent / name).write_text(name)
        self.checked(packet, step=True, short=True)
        return packet

    def checked(self, packet, **programs):
        entries = {f"{name}.neff": dict(sha256=hashlib.sha256(f"{name}.neff".encode()).hexdigest(), passed=passed)
                   for name, passed in programs.items()}
        (packet.parent / "trace-check.json").write_text(json.dumps(dict(programs=entries)))

    def test_the_packet_names_the_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            self.bundle(Path(directory))
            self.assertEqual(self.sh('pb_detect_arch "" "$1"', directory).stdout.strip(), "trn2")

    def test_every_file_of_the_packet_must_be_there(self):
        with tempfile.TemporaryDirectory() as directory:
            packet = self.bundle(Path(directory))
            whole = self.sh('pb_check_neuron_files "$1"', packet)
            self.assertEqual(whole.returncode, 0, whole.stdout)
            self.assertIn("2 NEFF(s), 2 of them trace-checked, and 2 data file(s)", whole.stdout)
            for name in ("step.neff", "short.neff", "w.bin", "pos.bin"):
                (packet.parent / name).unlink()
                result = self.sh('pb_check_neuron_files "$1"', packet)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stdout)
                (packet.parent / name).write_text(name)

    def test_only_a_block_benchmark_takes_a_packet_without_a_prefill(self):
        with tempfile.TemporaryDirectory() as directory:
            packet = self.bundle(Path(directory))
            whole = json.loads(packet.read_text())
            whole["programs"][0]["role"] = "decode"
            packet.write_text(json.dumps(whole))
            served = self.sh('pb_check_neuron_files "$1" serve', packet)
            self.assertEqual(served.returncode, 1)
            self.assertIn("no prefill program", served.stdout)
            self.assertEqual(self.sh('pb_check_neuron_files "$1" block', packet).returncode, 0)

    def test_every_program_served_needs_a_trace_check_of_this_very_neff(self):
        with tempfile.TemporaryDirectory() as directory:
            packet = self.bundle(Path(directory))
            (packet.parent / "trace-check.json").unlink()
            self.refused(packet, "2 of 2")
            for programs in (dict(step=True), dict(step=True, short=False)):
                self.checked(packet, **programs)
                self.refused(packet, "1 of 2 NEFF(s) without a passed trace check, short.neff first")
            self.checked(packet, step=True, short=True)
            self.assertEqual(self.sh('pb_check_neuron_files "$1"', packet).returncode, 0)
            (packet.parent / "step.neff").write_text("another emission")
            self.refused(packet, "step.neff first")

    def refused(self, packet, why):
        result = self.sh('pb_check_neuron_files "$1"', packet)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(why, result.stdout)
        self.assertEqual(self.sh('pb_check_neuron_files "$1" block', packet).returncode, 0)

    def test_plowrt_must_be_built_for_trainium(self):
        with tempfile.TemporaryDirectory() as directory:
            plowrt = Path(directory) / "plowrt"
            for text, code in (("cuInit", 1), ("nrt_init", 0)):
                plowrt.write_text(text)
                plowrt.chmod(0o755)
                self.assertEqual(self.sh('pb_check_plowrt "$1" trn2', plowrt).returncode, code)


class BenchClientTests(unittest.TestCase):
    def test_console_script_and_python_launcher(self):
        for name, prefix in (("vllm", ["bench", "serve"]),
                             ("vllm-python", ["-m", "vllm.entrypoints.cli.main", "bench", "serve"])):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                client = root / name
                client.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                                  "open(os.environ['TEST_ARGV'], 'w').write(json.dumps(sys.argv[1:]))\n")
                client.chmod(0o755)
                subprocess.run(["bash", "-c", 'source "$1"; PB_SERVER_PORT=1 pb_bench "$2" t m 1 1 8 8',
                                "test", str(HELPERS), str(root / "res")], check=True,
                               env=dict(os.environ, PB_VLLM=str(client), TEST_ARGV=str(root / "argv")))
                argv = json.loads((root / "argv").read_text())
                self.assertEqual(argv[:len(prefix)], prefix)


class HostSamplerTests(unittest.TestCase):
    def test_host_start_stop_writes_session_summary(self):
        server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with tempfile.TemporaryDirectory() as directory:
                subprocess.run(["bash", "-c", 'source "$1"; pb_host_start "$2" "$3"; sleep 1; pb_host_stop',
                                "test", str(HELPERS), directory, str(server.pid)],
                               check=True, env=dict(os.environ, PB_HOST_MS="200"), timeout=20)
                summary = json.loads((Path(directory) / "host.json").read_text())
                self.assertEqual(summary["procs"]["peak"], 1)
                self.assertGreater(summary["rss_mib"]["peak"], 0)
                self.assertNotIn("pss_mib", summary)
                self.assertEqual(summary["processes"][0]["pid"], server.pid)
                self.assertTrue((Path(directory) / "host.tsv").read_text().startswith("t\tprocs"))
        finally:
            server.kill()
            server.wait()


if __name__ == "__main__":
    unittest.main()
