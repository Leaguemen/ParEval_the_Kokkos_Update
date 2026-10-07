"""Exercise orchestration with a fake runner; never compile or run generated code."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rerun_kokkos", ROOT / "scripts/rerun_kokkos.py")
rerun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerun)

FAKE_RUNNER = '''
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--input_json')
p.add_argument('--output')
p.add_argument('--kokkos-build')
p.add_argument('--overwrite', action='store_true')
a, rest = p.parse_known_args()
assert a.overwrite
assert os.environ['CMAKE_BUILD_PARALLEL_LEVEL'] == '1'
assert '--problem-sizes' in rest and '--include-models' in rest
events = Path(os.environ['RERUN_TEST_EVENTS'])
def event(kind):
    with events.open('a') as f:
        f.write(json.dumps([kind, a.kokkos_build, Path(a.input_json).name]) + '\\n')
event('start')
print('[INFO] fake runner started', flush=True)
print('build/run diagnostic from stderr', file=sys.stderr, flush=True)
if os.environ.get('RERUN_TEST_READY'):
    import subprocess
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    Path(os.environ['RERUN_TEST_READY']).write_text(json.dumps([os.getpid(), child.pid]))
    time.sleep(60)
time.sleep(0.1)
if a.kokkos_build != os.environ.get('RERUN_TEST_FAIL_BACKEND'):
    # A failed generated sample is still a completed evaluation job.
    Path(a.output).write_text(json.dumps({'did_build': False}))
event('finish')
sys.exit(7 if a.kokkos_build == os.environ.get('RERUN_TEST_FAIL_BACKEND') else 0)
'''


class RerunKokkosTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fake = self.root / "fake_runner.py"
        self.fake.write_text(FAKE_RUNNER)
        self.sources = [self.root / "first model.json", self.root / "second.json"]
        for source in self.sources:
            source.write_text(json.dumps([{"name": "test", "parallelism_model": "kokkos",
                                           "outputs": [{"generated_output": "original code"}]}]))
        self.original = {p: p.read_bytes() for p in self.sources}
        self.events = self.root / "events.jsonl"
        self.args = rerun.get_args([
            "--input-json", *map(str, self.sources),
            "--backends", "Serial", "openMP", "CUDA",
            "--output-root", str(self.root / "results"),
            "--log-root", str(self.root / "logs"), "--log-interval", "1",
        ])

    def execute(self, **environment):
        with mock.patch.dict(os.environ, {"RERUN_TEST_EVENTS": str(self.events), **environment}):
            with contextlib.redirect_stdout(io.StringIO()):
                return rerun.run_batch(self.args, runner=self.fake)

    def manifests(self):
        return sorted((self.root / "results").glob("*/manifest.json"))

    def test_sequential_runs_capture_both_logs_and_preserve_inputs_and_prior_results(self):
        self.assertEqual(self.execute(), 0)
        manifest = json.loads(self.manifests()[0].read_text())
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        expected = []
        for backend in ("Serial", "openMP", "CUDA"):
            for source in self.sources:
                expected.extend([["start", backend, source.name], ["finish", backend, source.name]])
        self.assertEqual(events, expected)
        self.assertEqual(manifest["status"], "completed")
        for job in manifest["jobs"]:
            self.assertEqual(job["status"], "completed")
            log = Path(job["console_log"]).read_text()
            self.assertIn("fake runner started", log)
            self.assertIn("build/run diagnostic from stderr", log)
            self.assertIn("runner_exit_code=0", log)
            processes = Path(job["process_log"]).read_text()
            self.assertRegex(processes, r"\A=== \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{9} === "
                             r"Waiting for drivers/run-all\.py to start\.\.\.\n")
            self.assertIn("Detected drivers/run-all.py, starting logging.\n", processes)
            self.assertRegex(processes, r"\n\s*PID\s+PPID\s+USER\s+%CPU\s+%MEM\s+CMD\n")
            self.assertTrue(processes.endswith("drivers/run-all.py finished, exiting.\n"))
        # A second invocation must create a separate destination.
        first_files = {p: p.read_bytes() for p in self.manifests()[0].parent.iterdir()}
        self.args.backends = ["CUDA"]
        self.assertEqual(self.execute(), 0)
        self.assertEqual(len(self.manifests()), 2)
        for path, content in {**self.original, **first_files}.items():
            self.assertEqual(path.read_bytes(), content)

    def test_process_log_matches_shell_logger_with_the_same_process_snapshot(self):
        # Execute the original shell logger as the format reference. Supply more
        # than 30 lines so this also checks row limits and preserved ps spacing.
        snapshot = "    PID    PPID USER     %CPU %MEM CMD\n" + "".join(
            f"{10000 + i:7}   10000 testuser {99 - i:4}.0  0.1 /tmp/program --arg {i}\n"
            for i in range(40)
        )
        commands = self.root / "bin"
        commands.mkdir()
        ps = commands / "ps"
        ps.write_text(f"#!{sys.executable}\nimport sys\n"
                      "assert sys.argv[1:] == ['-eo', 'pid,ppid,user,%cpu,%mem,cmd', '--sort=-%cpu']\n"
                      f"sys.stdout.write({snapshot!r})\n")
        ps.chmod(0o755)
        pgrep = commands / "pgrep"
        pgrep.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
                         f"state = Path({str(self.root / 'detected')!r})\n"
                         "if state.exists(): sys.exit(1)\nstate.touch()\n")
        pgrep.chmod(0o755)
        environment = dict(os.environ, PATH=str(commands) + os.pathsep + os.environ["PATH"])
        subprocess.run(["bash", str(ROOT / "scripts/process_logger.sh")],
                       cwd=self.root, env=environment, check=True, timeout=5,
                       capture_output=True, text=True)
        reference = next(self.root.glob("process_log_*.log")).read_text()
        process_log = self.root / "new.process.log"
        with mock.patch.dict(os.environ, environment):
            code = rerun.run_job([sys.executable, "-c", "pass"],
                                 self.root / "new.console.log", process_log, 60)
        self.assertEqual(code, 0)
        actual = process_log.read_text()
        self.assertIn("".join(snapshot.splitlines(keepends=True)[:30]), actual)
        self.assertNotIn("/tmp/program --arg 29\n", actual)
        timestamp = r"=== \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{9} ==="
        self.assertEqual(len(re.findall(timestamp, actual)), 4)
        self.assertEqual(re.sub(timestamp, "=== TIMESTAMP ===", actual),
                         re.sub(timestamp, "=== TIMESTAMP ===", reference))

    def test_runner_failure_is_recorded_and_later_jobs_still_run(self):
        self.args.input_json = self.sources[:1]
        self.assertEqual(self.execute(RERUN_TEST_FAIL_BACKEND="Serial"), 1)
        manifest = json.loads(self.manifests()[0].read_text())
        self.assertEqual(manifest["status"], "completed_with_runner_errors")
        self.assertEqual([j["runner_exit_code"] for j in manifest["jobs"]], [7, 0, 0])
        self.assertEqual([j["status"] for j in manifest["jobs"]],
                         ["runner_failed", "completed", "completed"])

    def test_plan_creates_no_artifacts_and_launches_nothing(self):
        self.args.plan = True
        with mock.patch.object(rerun.subprocess, "Popen") as launch:
            self.assertEqual(self.execute(), 0)
        launch.assert_not_called()
        self.assertFalse((self.root / "results").exists())
        self.assertFalse((self.root / "logs").exists())

    def test_interruption_stops_the_active_process_group_and_saves_status(self):
        ready = self.root / "ready.json"
        argv = ["--input-json", str(self.sources[0]),
                "--output-root", str(self.root / "results"),
                "--log-root", str(self.root / "logs")]
        launcher = f'''
import importlib.util, signal, sys
spec = importlib.util.spec_from_file_location('rerun', {str(ROOT / 'scripts/rerun_kokkos.py')!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def stop(*args):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM, stop)
sys.exit(module.run_batch(module.get_args({argv!r}), runner={str(self.fake)!r}))
'''
        env = dict(os.environ, RERUN_TEST_READY=str(ready), RERUN_TEST_EVENTS=str(self.events))
        process = subprocess.Popen([sys.executable, "-u", "-c", launcher], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(ready.exists(), "Fake runner did not start")
            process.terminate()
            output, _ = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 130, output)
            manifest = json.loads(self.manifests()[0].read_text())
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["jobs"][0]["status"], "interrupted")
            for pid in json.loads(ready.read_text()):
                state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                                       capture_output=True, text=True).stdout.strip()
                self.assertTrue(not state or state.startswith("Z"), (pid, state))
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
