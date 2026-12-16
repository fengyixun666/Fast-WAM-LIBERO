"""Mutate private test copies to verify invalid exports fail closed."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastwam_eval import analyze
from fastwam_eval.metrics import DEFAULT_DATA


class ValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tables = {}
        for kind in ("tasks", "timing"):
            with (DEFAULT_DATA / f"{kind}.csv").open(newline="", encoding="ascii") as f:
                self.tables[kind] = list(csv.reader(f))
            self.write(kind, self.tables[kind])

    def write(self, kind, rows):
        with (self.root / f"{kind}.csv").open("w", newline="", encoding="ascii") as f:
            csv.writer(f).writerows(rows)

    def patch(self, kind, row_number, field, value):
        rows = self.tables[kind]
        row_number %= len(rows)
        row = rows[row_number].copy()
        row[rows[0].index(field)] = value
        self.write(kind, rows[:row_number] + [row] + rows[row_number + 1:])

    def test_reordered_external_export(self):
        for kind, rows in self.tables.items():
            self.write(kind, [rows[0], *reversed(rows[1:])])
        self.assertEqual(analyze(self.root), analyze())

    def test_external_measurements_are_used(self):
        self.patch("timing", 1, "no_kv_core_ms", "600")
        report = analyze(self.root)
        self.assertEqual(report["timing"]["core_ms"]["eager_no_kv"], 600)
        self.assertAlmostEqual(report["timing"]["speedups"]["combined_core"],
                               600 / report["timing"]["core_ms"]["compiled_kv"])

    def test_missing_or_duplicate_keys_and_bad_csv(self):
        for kind, rows in self.tables.items():
            for malformed, message in [
                (rows[:-1], "missing 1 row"),
                (rows + [rows[1]], "duplicate key"),
                ([rows[0][:-1], *rows[1:]], "expected header"),
                ([rows[0], [*rows[1], "extra"]], "fields"),
                ([rows[0], rows[1][:-1]], "fields"),
                ([], "expected header"),
            ]:
                with self.subTest(kind=kind, issue=message):
                    self.write(kind, malformed)
                    with self.assertRaisesRegex(ValueError, message):
                        analyze(self.root)
            self.write(kind, rows)

    def test_bad_trial_lists_and_task_fields(self):
        # Main task 0 in Spatial has one failed trial.
        for name, value, message in [
            ("run", "unknown", "trial count"),
            ("suite", "libero_long", "unexpected key"),
            ("task_id", "10", "unexpected key"),
            ("trials", "10", "trial count"),
            ("successes", "48", "sum"),
            ("successes", "49.0", "integer"),
            ("failed_trials", "", "sum"),
            ("failed_trials", "2 2", "duplicate failed"),
            ("failed_trials", "50", "out of range"),
            ("failed_trials", "-1", "integer"),
            ("task_seconds", "nan", "finite"),
            ("task_seconds", "0", "positive"),
            ("clip_psnr_db", "34.55", "required only"),
        ]:
            with self.subTest(field=name, value=value):
                self.patch("tasks", 1, name, value)
                with self.assertRaisesRegex(ValueError, "tasks.csv:2: .*" + message):
                    analyze(self.root)

    def test_missing_idm_quality(self):
        self.patch("tasks", -1, "clip_psnr_db", "")
        with self.assertRaisesRegex(ValueError, "clip_psnr_db"):
            analyze(self.root)

    def test_incompatible_profile_rows(self):
        for row, field, bad in [
            (1, "no_kv_core_ms", ""),
            (2, "no_kv_core_ms", "20"),
            (1, "action_ms", "0"),
            (1, "video_ms", "1"),
            (-1, "video_ms", "0"),
            (1, "full_ms", "Inf"),
            (1, "prefill_ms", "-1"),
            (2, "text_ms", "bad"),
            (2, "execution", "unknown"),
            (2, "steps", "7"),
        ]:
            with self.subTest(field=field, value=bad):
                self.patch("timing", row, field, bad)
                with self.assertRaisesRegex(ValueError, "timing.csv:"):
                    analyze(self.root)

    def test_failed_cli_has_no_partial_output(self):
        self.write("tasks", self.tables["tasks"][:-1])
        run = subprocess.run(
            [sys.executable, "-B", "-m", "fastwam_eval", "--data-dir", str(self.root), "--json"],
            cwd=DEFAULT_DATA.parent, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertEqual(run.stdout, "")
        self.assertIn("tasks.csv: missing", run.stderr)
        self.assertNotIn("Traceback", run.stderr)
