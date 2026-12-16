"""Regression checks for the export, its pairing semantics and timing denominators."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from fastwam_eval import analyze
from fastwam_eval.metrics import compare, wilson95

ROOT = Path(__file__).resolve().parents[1]


class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyze()

    def test_rollout_accounting(self):
        r = self.report
        self.assertEqual((r["task_rows"], r["rollout_records"]), (260, 4200))
        self.assertEqual(len(r["runs"]), 11)
        main = r["runs"]["main"]
        self.assertEqual((main["successes"], main["trials"], main["failures"]), (1943, 2000, 57))
        self.assertAlmostEqual(main["success_pct"], 97.15)
        self.assertEqual(
            {s: v["successes"] for s, v in main["suites"].items()},
            {"libero_spatial": 487, "libero_object": 499, "libero_goal": 483, "libero_10": 474},
        )
        self.assertEqual([round(x, 2) for x in r["main_wilson95_pct"]], [96.33, 97.79])

    def test_denominators_and_reused_initial_indices(self):
        pilot = self.report["runs"]["pilot"]
        shared = self.report["ablations"]["pilot"]
        self.assertEqual((pilot["successes"], pilot["trials"]), (389, 400))
        self.assertEqual((shared["successes"], shared["trials"]), (191, 200))
        self.assertAlmostEqual(pilot["mean_task_seconds"], 81.543, places=3)
        self.assertAlmostEqual(shared["mean_task_seconds"], 92.911, places=3)
        self.assertEqual(self.report["main_first_10_vs_pilot"],
                         {"trials": 400, "gained": 2, "lost": 2, "net": 0})

    def test_matched_arms(self):
        # Each tuple is Goal wins, Long wins, gains and losses vs. the pilot.
        expected = {
            "pilot": (97, 94, 0, 0),
            "steps_2": (95, 95, 3, 4),
            "steps_5": (96, 96, 5, 4),
            "steps_20": (98, 93, 5, 5),
            "replan_5": (90, 92, 3, 12),
            "replan_16": (95, 91, 5, 10),
            "replan_32": (91, 87, 4, 17),
            "shift_1": (97, 93, 4, 5),
            "optional_first": (97, 95, 9, 8),
            "optional_idm": (97, 96, 9, 7),
        }
        arms = self.report["ablations"]
        self.assertEqual(set(arms), set(expected))
        for name, totals in expected.items():
            with self.subTest(name=name):
                row = arms[name]
                pair = row["vs_pilot"]
                self.assertEqual(pair["trials"], 200)
                self.assertEqual((row["goal_successes"], row["long_successes"],
                                  pair["gained"], pair["lost"]), totals)
                self.assertEqual(pair["net"], row["successes"] - 191)

    def test_same_checkpoint_comparison(self):
        self.assertEqual(self.report["optional_idm_vs_first"],
                         {"trials": 200, "gained": 6, "lost": 5, "net": 1})
        self.assertAlmostEqual(self.report["timing"]["optional_idm_over_first_latency"], 3.21, 2)
        self.assertAlmostEqual(self.report["runs"]["optional_idm"]["clip_psnr_db"], 30.552585, 5)
        self.assertIsNone(self.report["runs"]["optional_first"]["clip_psnr_db"])

    def test_distinct_timing_baselines(self):
        timing = self.report["timing"]
        self.assertEqual(len(timing["rows"]), 9)
        self.assertAlmostEqual(timing["core_ms"]["eager_no_kv"], 850.685, 3)
        self.assertAlmostEqual(timing["core_ms"]["eager_kv"], 468.337, 3)
        self.assertAlmostEqual(timing["core_ms"]["compiled_kv"], 75.781, 3)
        ratios = timing["speedups"]
        self.assertAlmostEqual(ratios["kv_eager_core"], 1.8164, 4)
        self.assertAlmostEqual(ratios["compile_action_only"], 7.1551, 4)
        self.assertAlmostEqual(ratios["combined_core"], 11.2256, 4)
        self.assertAlmostEqual(ratios["compile_cached_text_call"], 5.2484, 4)
        self.assertAlmostEqual(ratios["kv_eager_core"] * ratios["compile_cached_core"],
                               ratios["combined_core"])

    def test_no_pairing_by_position(self):
        i, j = ("libero_goal", 0, 0), ("libero_10", 0, 0)
        self.assertEqual(compare({i: True, j: False}, {j: True, i: False}),
                         {"trials": 2, "gained": 1, "lost": 1, "net": 0})
        for a, b in [({}, {}), ({i: True}, {j: True}), ({i: True, j: False}, {i: False})]:
            with self.assertRaises(ValueError):
                compare(a, b)

    def test_interval_limits(self):
        self.assertAlmostEqual(wilson95(0, 5)[0], 0)
        self.assertAlmostEqual(wilson95(5, 5)[1], 100)
        for args in [(0, 0), (-1, 4), (5, 4)]:
            with self.assertRaises(ValueError):
                wilson95(*args)

    def test_cli(self):
        for flags in ([], ["--json", "--data-dir", "data"]):
            run = subprocess.run([sys.executable, "-B", "-m", "fastwam_eval", *flags],
                                 cwd=ROOT, text=True, capture_output=True, check=True)
            self.assertEqual(run.stderr, "")
            if flags:
                self.assertEqual(json.loads(run.stdout), self.report)
            else:
                self.assertIn("1,943/2,000 (97.15%)", run.stdout)
                self.assertIn("6 gained, 5 lost", run.stdout)
                self.assertIn("cached-text model call 5.25x", run.stdout)
