"""Runner selection, failure and cancellation contracts. No Torch or NPU imports."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch


spec = importlib.util.spec_from_file_location("quick_check_runner", Path(__file__).with_name("quick_check.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class QuickCheckTests(unittest.TestCase):
    def invoke(self, argv, codes=None):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with patch.object(runner, "run_command", side_effect=codes) as run, redirect_stdout(io.StringIO()):
                code = runner.main([*argv, "--log-dir", str(out)])
            return code, run.call_args_list, json.loads((out / "result.json").read_text())

    def test_default_does_not_run_regression_list(self):
        code, calls, result = self.invoke([], [0] * 4)
        self.assertEqual(code, 0)
        self.assertEqual(result["selected"], ["training", *runner.SMOKE_SCRIPTS])
        self.assertEqual(len(calls), 4)
        self.assertEqual(result["budget_seconds"], 300)
        self.assertTrue(result["complete"])

    def test_full_preserves_regression_selection(self):
        code, calls, result = self.invoke(["--full"], [0] * (1 + len(runner.FULL_SCRIPTS)))
        self.assertEqual(code, 0)
        self.assertEqual(result["selected"], ["training", *runner.FULL_SCRIPTS])
        self.assertEqual(len(calls), len(result["selected"]))
        self.assertIsNone(result["budget_seconds"])

    def test_focused_failure_stops_without_retry_or_smoke(self):
        names = ["test_quick_check.py", "run_view_safety.py"]
        code, calls, result = self.invoke(["--case", names[0], "--case", names[1]], [7])
        self.assertEqual(code, 7)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0], [runner.sys.executable, str(runner.HERE / names[0])])
        self.assertEqual(result["results"][0]["returncode"], 7)
        self.assertFalse(result["complete"])

    def test_single_case_forwards_its_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "run_command", return_value=0) as run, redirect_stdout(io.StringIO()):
                code = runner.main(["--log-dir", str(Path(directory) / "run"), "--case",
                                    "test_quick_check.py", "--", "--help"])
            self.assertEqual(code, 0)
            self.assertEqual(run.call_args.args[0][-2:], [str(runner.HERE / "test_quick_check.py"), "--help"])

    def test_list_and_invalid_inputs_do_not_start_children(self):
        with patch.object(runner, "run_command") as run, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(runner.main(["--case", "test_quick_check.py", "--list"]), 0)
            for argv in (["--case", "../quick_check.py"], ["--case", "missing_test.py"],
                         ["--timeout", "nan"], ["--timeout", "0"], ["--timeout", "601"],
                         ["--case", "test_quick_check.py", "--case", "run_view_safety.py", "--", "--help"]):
                with self.assertRaises(SystemExit) as error:
                    runner.main(argv)
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_expired_total_budget_starts_no_case(self):
        with patch.object(runner.time, "monotonic", side_effect=[0, 301, 301]):
            code, calls, result = self.invoke(["--case", "test_quick_check.py"], [])
        self.assertEqual(code, 124)
        self.assertEqual(calls, [])
        self.assertFalse(result["complete"])

    def test_native_build_and_profile_order_share_test_budget(self):
        with patch.object(runner.subprocess, "run") as restore:
            code, calls, result = self.invoke(["--build-native", "--case", "test_quick_check.py"], [0] * 4)
        self.assertEqual(code, 0)
        self.assertEqual([call.args[0] for call in calls[:3]], [
            ["powerprofilesctl", "set", "performance"],
            [runner.sys.executable, "-m", "xdna_train._build"],
            ["powerprofilesctl", "set", "power-saver"],
        ])
        self.assertTrue(all(0 < call.args[2] <= 300 for call in calls))
        restore.assert_called_once()
        self.assertTrue(result["complete"])

    def test_failed_profile_restore_cannot_leave_a_pass_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with patch.object(runner, "run_command", return_value=0), redirect_stdout(io.StringIO()):
                with patch.object(runner.subprocess, "run", side_effect=OSError("profile service unavailable")):
                    with self.assertRaises(OSError):
                        runner.main(["--build-native", "--case", "test_quick_check.py", "--log-dir", str(out)])
            result = json.loads((out / "result.json").read_text())
            self.assertFalse(result["complete"])
            self.assertIn("profile service unavailable", result["power_restore_error"])

    def test_interrupt_does_not_continue(self):
        code, calls, result = self.invoke(["--case", "test_quick_check.py", "--case", "run_view_safety.py"], [KeyboardInterrupt()])
        self.assertEqual(code, 130)
        self.assertEqual(len(calls), 1)
        self.assertFalse(result["complete"])

    def test_timeout_terminates_owned_process_group_and_keeps_log(self):
        child = Mock(pid=1234)
        child.wait.side_effect = [subprocess.TimeoutExpired(["test"], 1), 0, 0]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "test.log"
            with patch.object(runner.subprocess, "Popen", return_value=child) as spawn, patch.object(runner.os, "killpg") as kill:
                self.assertEqual(runner.run_command(["test"], log, 1, {}), 124)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            self.assertEqual([call.args for call in kill.call_args_list], [(1234, signal.SIGTERM), (1234, signal.SIGKILL)])
            self.assertIn("RUNNER TIMEOUT", log.read_text())


if __name__ == "__main__":
    unittest.main()
