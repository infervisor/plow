import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location("gpuq", Path(__file__).with_name("gpuq.py"))
gpuq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpuq)


class QueueTests(unittest.TestCase):
    def test_submit_can_leave_the_queued_job_for_a_host_runner(self):
        for enqueue_only in (False, True):
            with self.subTest(enqueue_only=enqueue_only), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve() / "queue"
                root.mkdir()
                alias = Path(directory) / "queue-link"
                alias.symlink_to(root, target_is_directory=True)
                argv = ["gpuq", "--root", str(alias), "--vendor", "nvidia", "submit"]
                if enqueue_only:
                    argv.append("--enqueue-only")
                argv.extend(["m2s-test", "1", "printf", "%s", "hello world"])
                with patch.object(gpuq.sys, "argv", argv), \
                     patch.object(gpuq.platform, "system", return_value="Linux"), \
                     patch.dict(gpuq.os.environ, {"PLOW_CAMPAIGN_NO_NIX": "1", "GPU_LEASE_TIMEOUT": "777"}), \
                     patch.object(gpuq.subprocess, "Popen") as launch, \
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    gpuq.main()
                job = json.loads((root / (output.getvalue().strip() + ".json")).read_text())
                self.assertEqual(job["state"], "queued")
                self.assertEqual(job["label"], "m2s-test")
                self.assertEqual(job["ngpu"], 1)
                self.assertEqual(job["command"], ["printf", "%s", "hello world"])
                self.assertEqual(job["cwd"], gpuq.os.getcwd())
                self.assertEqual(job["lease_timeout"], 777)
                self.assertEqual(job["vendor"], "nvidia")
                if enqueue_only:
                    launch.assert_not_called()
                    self.assertFalse((root / "runner.log").exists())
                else:
                    launch.assert_called_once()
                    self.assertEqual(launch.call_args.args[0],
                                     [gpuq.sys.executable, str(Path(gpuq.__file__).resolve()),
                                      "--root", str(root), "run"])

    def test_cancelled_queued_job_never_takes_a_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpuq.save(root / "1.json", dict(state="queued", ngpu=1))
            (root / "1.cancel").touch()
            with patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=[0, 1, 1, 2001]), \
                 patch.object(gpuq.subprocess, "run") as audit, \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                gpuq.work(root)
            audit.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(json.loads((root / "1.json").read_text())["state"], "cancelled")

    def test_running_cancellation_terminates_lease_once(self):
        with tempfile.TemporaryDirectory() as directory:
            cancellation = Path(directory) / "1.cancel"
            child = Mock()
            calls = 0
            def wait(timeout):
                nonlocal calls
                calls += 1
                if calls == 1:
                    cancellation.touch()
                    raise subprocess.TimeoutExpired("lease", timeout)
                return -15
            child.wait.side_effect = wait
            self.assertEqual(gpuq.wait_process(child, cancellation), -15)
            child.terminate.assert_called_once_with()

    def test_foreground_returns_job_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1.json"
            gpuq.save(path, dict(state="failed", rc=7))
            with patch.object(gpuq.signal, "signal"):
                self.assertEqual(gpuq.wait_job(path, Mock()), 7)

    def test_foreground_signal_cancels_and_waits_for_terminal_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1.json"
            gpuq.save(path, dict(state="running", pid=123))
            handlers = {}
            def register(sig, handler):
                handlers[sig] = handler
            def finish(delay):
                handlers[gpuq.signal.SIGTERM](gpuq.signal.SIGTERM, None)
                self.assertTrue(path.with_suffix(".cancel").exists())
                gpuq.save(path, dict(state="cancelled", rc=-15))
            with patch.object(gpuq.signal, "signal", side_effect=register), \
                 patch.object(gpuq.time, "sleep", side_effect=finish):
                self.assertEqual(gpuq.wait_job(path, Mock(poll=Mock(return_value=None))), 143)

    def test_waits_on_foreign_process_without_starting_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpuq.save(root / "1.json", dict(state="queued", ngpu=1))
            with patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq, "gpu_count", return_value=1), \
                 patch.object(gpuq.time, "monotonic", side_effect=[0, 1, 1, 2000]), \
                 patch.object(gpuq.time, "sleep"), \
                 patch.object(gpuq.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "FOREIGN GPU PROCS:\ngpu0:123")), \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                gpuq.work(root)
                launch.assert_not_called()
            self.assertEqual(json.loads((root / "1.json").read_text())["state"], "queued")

    def test_long_jobs_drain_fifo_and_record_failed_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpuq.save(root / "2.json", dict(state="queued", ngpu=1, label="2", command=["true"], cwd=directory))
            gpuq.save(root / "1.json", dict(state="queued", ngpu=1, label="1", command=["true"], cwd=directory, lease_timeout=600))
            with patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=[0, 1, 1, 2001, 2002, 2002, 4002, 6003]), \
                 patch.object(gpuq.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "GPU: no foreign compute procs\n")), \
                 patch.dict(gpuq.os.environ, {"PLOW_MULTISTEP": "8", "PATH": "/nix/bin", "GPU_LEASE_TIMEOUT": "1800"}), \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                launch.return_value.pid = 123
                launch.return_value.wait.side_effect = [76, 0]
                gpuq.work(root)
                self.assertEqual([call.args[0][3] for call in launch.call_args_list], ["1", "2"])
                self.assertTrue(all("PLOW_MULTISTEP" not in call.kwargs["env"]
                                    and call.kwargs["env"]["PATH"] == "/nix/bin"
                                    for call in launch.call_args_list))
                # Per-job submitter value wins; a job without one gets the queue default, not the runner's inherited env.
                self.assertEqual([call.kwargs["env"]["GPU_LEASE_TIMEOUT"] for call in launch.call_args_list], ["600", "14400"])
            self.assertEqual(json.loads((root / "1.json").read_text())["state"], "failed")
            self.assertEqual(json.loads((root / "2.json").read_text())["state"], "done")

    def test_vendor_job_leases_and_audits_its_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpuq.save(root / "1.json", dict(state="queued", ngpu=1, label="a", command=["true"], cwd=directory, vendor="amd"))
            with patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=[0, 1, 1, 2, 2002]), \
                 patch.object(gpuq.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "GPU: no foreign compute procs\n")) as audit, \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                launch.return_value.pid = 123
                launch.return_value.wait.return_value = 0
                gpuq.work(root)
                self.assertEqual(audit.call_args.args[0][1:], ["--vendor", "amd", "--audit"])
                self.assertEqual(launch.call_args.args[0][1:5], ["--vendor", "amd", "-n", "1"])

    def test_device_job_leases_named_cards_without_pool_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gpuq.save(root / "1.json", dict(state="queued", ngpu=2, label="x", command=["true"], cwd=directory,
                                            devices="nvidia:0,amd:1"))
            with patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=[0, 1, 1, 2, 2002]), \
                 patch.object(gpuq.subprocess, "run") as audit, \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                launch.return_value.pid = 123
                launch.return_value.wait.return_value = 0
                gpuq.work(root)
                audit.assert_not_called()
                self.assertEqual(launch.call_args.args[0][1:4], ["--devices", "nvidia:0,amd:1", "x"])

    def test_a_job_that_cannot_start_fails_and_the_next_one_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n in (1, 2):
                gpuq.save(root / f"{n}.json", dict(state="queued", ngpu=1, label=str(n), command=["true"],
                                                   cwd=directory, vendor="aws", devices=f"aws:{n}"))
            clock = iter(range(0, 100000, 600))
            launch = lambda command, **_: Mock(pid=123, wait=lambda: 0) if command[3] == "2" else self.gone()
            with patch.object(gpuq, "gpu_count", return_value=2), \
                 patch.object(gpuq.platform, "system", return_value="Linux"), \
                 patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=lambda: next(clock)), \
                 patch.object(gpuq.time, "sleep", side_effect=lambda s: threading.Event().wait(0.01)), \
                 patch.object(gpuq.subprocess, "Popen", side_effect=launch):
                gpuq.work(root)
            self.assertEqual([json.loads((root / f"{n}.json").read_text())["state"] for n in (1, 2)], ["failed", "done"])
            self.assertIn("did not start", (root / "1.log").read_text())

    def gone(self):
        raise FileNotFoundError("the job's directory")

    def test_aws_jobs_run_side_by_side_on_their_own_chips(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n in (1, 2):
                gpuq.save(root / f"{n}.json", dict(state="queued", ngpu=1, label=str(n), command=["true"],
                                                   cwd=directory, vendor="aws", devices="aws:3" if n == 2 else None))
            both = threading.Barrier(2, timeout=10)
            clock = iter(range(0, 100000, 600))
            with patch.object(gpuq, "gpu_count", return_value=16), \
                 patch.object(gpuq.platform, "system", return_value="Linux"), \
                 patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=lambda: next(clock)), \
                 patch.object(gpuq.time, "sleep", side_effect=lambda s: threading.Event().wait(0.01)), \
                 patch.object(gpuq.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "GPU: no foreign compute procs\n")), \
                 patch.object(gpuq.subprocess, "Popen") as launch:
                launch.return_value.pid = 123
                launch.return_value.wait.side_effect = lambda: both.wait() * 0
                gpuq.work(root)
            leases = sorted(call.args[0][1:-1] for call in launch.call_args_list)
            self.assertEqual(leases, [["--devices", "aws:3", "2"], ["--vendor", "aws", "-n", "1", "1"]])
            self.assertTrue(all(json.loads((root / f"{n}.json").read_text())["state"] == "done" for n in (1, 2)))

    def test_a_job_for_a_taken_chip_does_not_hold_back_one_for_a_free_chip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n, chip in ((1, 3), (2, 3), (3, 4)):
                gpuq.save(root / f"{n}.json", dict(state="queued", ngpu=1, label=str(n), command=["true"],
                                                   cwd=directory, vendor="aws", devices=f"aws:{chip}"))
            state = lambda n: json.loads((root / f"{n}.json").read_text())["state"]
            other_chip, second = threading.Event(), []

            def launch(command, **_):
                label = command[3]
                def wait():
                    if label == "1":
                        self.assertTrue(other_chip.wait(10), "the job for the free chip never started")
                        second.append(state(2))
                    elif label == "3":
                        other_chip.set()
                    return 0
                return Mock(pid=123, wait=wait)
            clock = iter(range(0, 10000000, 60))
            with patch.object(gpuq, "gpu_count", return_value=2), \
                 patch.object(gpuq.platform, "system", return_value="Linux"), \
                 patch.object(gpuq.os, "access", return_value=True), \
                 patch.object(gpuq.time, "monotonic", side_effect=lambda: next(clock)), \
                 patch.object(gpuq.time, "sleep", side_effect=lambda s: threading.Event().wait(0.01)), \
                 patch.object(gpuq.subprocess, "Popen", side_effect=launch):
                gpuq.work(root)
            self.assertEqual(second, ["queued"])
            self.assertEqual([state(n) for n in (1, 2, 3)], ["done"] * 3)


if __name__ == "__main__":
    unittest.main()
