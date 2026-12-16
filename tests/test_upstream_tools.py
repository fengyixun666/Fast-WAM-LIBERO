"""Offline contract tests for the portable FastWAM adapters."""

import contextlib
import csv
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from tools import plan_libero as planner
from tools import profile_latency as profiler


ROOT = Path(__file__).resolve().parents[1]


def render(*args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        planner.main(args)
    return [shlex.split(line) for line in output.getvalue().splitlines()]


class PlanningTests(unittest.TestCase):
    def test_default_commands_need_no_site_packages(self):
        for name in ("plan_libero", "profile_latency"):
            for flags in ([], ["--help"]):
                result = subprocess.run(
                    [sys.executable, "-B", "-S", f"tools/{name}.py", *flags],
                    cwd=ROOT, text=True, capture_output=True, check=True,
                )
                if flags:
                    self.assertIn("usage:", result.stdout)
                elif name == "profile_latency":
                    self.assertTrue(json.loads(result.stdout)["dry_run"])
                else:
                    self.assertIn("EVALUATION.num_trials=1", result.stdout)

    def test_matrix_and_unique_evaluation_directories(self):
        counts = {}
        keys = set()
        for preset, spec in planner.RECIPES.items():
            if preset == "smoke":
                continue
            commands = render("--preset", preset, "--all-tasks")
            counts[preset] = len(commands) * spec.trials
            for argv in commands:
                self.assertIn("experiments/libero/eval_libero_single.py", argv)
                self.assertIn("DIFFSYNTH_SKIP_DOWNLOAD=true", argv)
                self.assertIn("HF_HUB_OFFLINE=1", argv)
                self.assertIn("LIBERO_WORKER_MODE=0", argv)
                self.assertIn(f"EVALUATION.num_trials={spec.trials}", argv)
                self.assertIn(f"ckpt=checkpoints/fastwam_release/{spec.weights}.pt", argv)
                self.assertIn(f"EVALUATION.dataset_stats_path=checkpoints/fastwam_release/{spec.weights}_dataset_stats.json", argv)
                params = dict(v.split("=", 1) for v in argv if v.startswith("EVALUATION."))
                key = tuple(params["EVALUATION." + k] for k in ("output_dir", "task_suite_name", "task_id"))
                self.assertNotIn(key, keys)
                keys.add(key)
        self.assertEqual(counts.pop("main"), 2000)
        self.assertEqual(counts.pop("pilot"), 400)
        self.assertEqual(list(counts.values()), [200] * 9)

    def test_run_and_task_coverage_matches_public_table(self):
        with (ROOT / "data" / "tasks.csv").open(encoding="utf-8-sig", newline="") as handle:
            recorded = [(r["run"], r["suite"], int(r["task_id"]), int(r["trials"]))
                        for r in csv.DictReader(handle)]
        planned = [(name.replace("-", "_"), suite, task, recipe.trials)
                   for name, recipe in planner.RECIPES.items() if name != "smoke"
                   for suite in recipe.suites for task in range(10)]
        self.assertCountEqual(planned, recorded)

    def test_single_task_indices_and_step_controls(self):
        args = render("--preset", "replan-32", "--suite", "libero_10", "--task", "7")[0]
        self.assertIn("EVALUATION.task_id=7", args)
        self.assertIn("EVALUATION.replan_steps=32", args)
        self.assertIn("EVALUATION.num_inference_steps=10", args)
        self.assertIn("EVALUATION.sigma_shift=5.0", args)
        self.assertNotIn("+EVALUATION.action_infer_mode=first_frame", args)
        args = render("--preset", "steps-5")[0]
        self.assertIn("EVALUATION.replan_steps=10", args)
        self.assertIn("EVALUATION.num_inference_steps=5", args)
        self.assertIn("EVALUATION.sigma_shift=1.0", render("--preset", "shift-1")[0])

    def test_optional_pair(self):
        for preset, branch, viz in (("optional-first", "first_frame", "false"), ("optional-idm", "idm", "true")):
            command = render("--preset", preset)[0]
            self.assertIn("task=libero_optional_idm_2cam224_1e-4", command)
            self.assertIn("EVALUATION.sigma_shift=1.0", command)
            self.assertIn("+EVALUATION.action_infer_mode=" + branch, command)
            self.assertIn("EVALUATION.visualize_future_video=" + viz, command)

    def test_bad_scopes(self):
        for args in (["--preset", "steps-2", "--suite", "libero_spatial"],
                     ["--task", "10"], ["--task", "0", "--all-tasks"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                planner.main(args)


class ProfilerTests(unittest.TestCase):
    def test_preview_does_not_run(self):
        out = io.StringIO()
        with patch.object(profiler, "benchmark") as benchmark, contextlib.redirect_stdout(out):
            profiler.main(["--variant", "optional-first", "--mode", "eager"])
            benchmark.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["config"]["modes"], ["eager"])

    def test_argument_guards(self):
        for args in (["--run"], ["--warmup", "0"], ["--steps", "-1"], ["--iterations", "0"],
                     ["--run", "--upstream", ".", "--output", str(Path(__file__))]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                profiler.main(args)

    def test_local_inputs_required_before_loading_model(self):
        spec = profiler.plan("fastwam", 10, "eager", 5, 20)
        with self.assertRaises(FileNotFoundError):
            profiler.local_checkpoint(ROOT / "tests", spec)

    def test_input_contract(self):
        for variant, branch in (("fastwam", None), ("optional-first", "first_frame"), ("optional-idm", "idm")):
            spec = profiler.plan(variant, 5, "both", 2, 4)
            full = profiler.inputs(spec, False, "image", "state")
            cached = profiler.inputs(spec, True, "image", "state", ("features", "mask"))
            self.assertTrue(full["prompt"])
            self.assertNotIn("context", full)
            self.assertIsNone(cached["prompt"])
            self.assertEqual((cached["context"], cached["context_mask"]), ("features", "mask"))
            self.assertTrue(cached["compile_action_infer"])
            self.assertEqual(cached["sigma_shift"], 1 if branch else 5)
            self.assertEqual(cached["action_horizon"], 32)
            self.assertEqual(cached["num_inference_steps"], 5)
            self.assertEqual(cached.get("action_infer_mode"), branch)
            self.assertEqual(cached.get("num_video_frames"), 9 if branch == "idm" else None)

    def test_counter_and_units_with_fake_events(self):
        cuda, fn = Mock(), Mock()
        events = [Mock() for _ in range(6)]
        for event, ms in zip(events[::2], (4, 1, 1)):
            event.elapsed_time.return_value = ms
        cuda.Event.side_effect = events
        result = profiler.measure(cuda, fn, warmup=2, iterations=3)
        self.assertEqual(fn.call_count, 5)
        self.assertEqual(cuda.synchronize.call_count, 4)
        self.assertEqual(result["samples_ms"], [4, 1, 1])
        self.assertEqual((result["mean_ms"], result["median_ms"]), (2, 1))
        for event in events:
            event.record.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
