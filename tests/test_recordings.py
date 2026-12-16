"""Check recording coverage, repeated keys and label consistency."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recordings import RECORDINGS, audit, render


class RecordingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with RECORDINGS.open(encoding="ascii", newline="") as f:
            cls.header, *cls.rows = csv.reader(f)
        cls.report = audit()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "index.csv"

    def write(self, rows, header=None):
        with self.path.open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.header if header is None else header)
            writer.writerows(rows)
        return self.path

    def test_published_inventory(self):
        self.assertEqual(self.header, ["suite", "task_id", "trial_id", "success", "frames"])
        self.assertEqual(len(self.rows), 2019)
        self.assertEqual(self.report["recording_rows"]["successes"], 1962)
        self.assertAlmostEqual(self.report["recording_rows"]["success_pct"], 97.176820208)
        self.assertEqual(self.report["main_trials"],
                         {"successes": 1943, "total": 2000, "success_pct": 97.15})
        self.assertEqual(self.report["extra_rows"], 19)
        self.assertEqual(self.report["duplicate_keys"], 19)
        self.assertEqual(self.report["different_frame_counts"], 11)
        repeats = self.report["duplicates"]
        self.assertEqual([(r["suite"], r["task_id"], r["trial_id"], r["success"]) for r in repeats],
                         [("libero_spatial", 4, trial, 1) for trial in range(19)])
        self.assertEqual(repeats[16]["frame_counts"], [120, 131])
        self.assertEqual(repeats[1]["frame_counts"], [122, 122])

    def test_order_invariance(self):
        self.assertEqual(audit(self.write(reversed(self.rows))), self.report)

    def test_unique_inventory(self):
        unique = {tuple(r[:3]): r for r in self.rows}
        result = audit(self.write(unique.values()))
        self.assertEqual(result["recording_rows"], result["main_trials"])
        self.assertEqual(result["duplicate_keys"], 0)
        self.assertEqual(result["duplicates"], [])

    def test_three_copies_of_a_failed_trial_do_not_change_the_task_score(self):
        failed = next(row for row in self.rows if row[3] == "0")
        extra = [failed[:4] + ["1"], failed[:4] + ["2"]]
        result = audit(self.write(self.rows + extra))
        self.assertEqual(result["main_trials"], self.report["main_trials"])
        self.assertEqual(result["recording_rows"]["total"], 2021)
        self.assertEqual(result["recording_rows"]["successes"], 1962)
        self.assertEqual((result["extra_rows"], result["duplicate_keys"]), (21, 20))
        self.assertEqual(result["different_frame_counts"], 12)

    def test_no_inference_from_frame_counts(self):
        result = audit(self.write([r[:4] + ["100"] for r in self.rows]))
        self.assertEqual(result["main_trials"], self.report["main_trials"])
        self.assertEqual(result["duplicate_keys"], 19)
        self.assertEqual(result["different_frame_counts"], 0)

    def test_missing_and_contradictory_labels(self):
        conflict = self.rows[0][:]
        conflict[3] = str(1 - int(conflict[3]))
        for rows, pattern in [
            (self.rows[1:] + [self.rows[1]], "missing"),
            ([conflict] + self.rows[1:], "label disagrees"),
            (self.rows + [conflict], "label disagrees"),
        ]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                audit(self.write(rows))

    def test_bad_header_width_fields_and_ranges(self):
        with self.assertRaisesRegex(ValueError, "header"):
            audit(self.write([], self.header + ["filename"]))
        for row in [
            ["libero_goal", "1", "2", "1"],
            ["libero_goal", "1", "2", "1", "8", "extra"],
            ["libero_90", "1", "2", "1", "8"],
            ["libero_goal", "10", "2", "1", "8"],
            ["libero_goal", "1", "50", "1", "8"],
            ["libero_goal", "-1", "2", "1", "8"],
            ["libero_goal", "1", "2", "2", "8"],
            ["libero_goal", "1", "2", "1", "0"],
            ["libero_goal", "1", "2", "1", "1.5"],
            ["libero_goal", "1", "2", "1", "=1+1"],
        ]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "index.csv:2:"):
                audit(self.write([row]))

    def test_cli(self):
        args = [sys.executable, "-B", "-m", "tools.audit_recordings"]
        opts = dict(cwd=RECORDINGS.parent.parent, capture_output=True, text=True)
        plain = subprocess.run(args, **opts, check=True)
        self.assertEqual(plain.stdout.strip(), render(self.report))
        data = subprocess.run(args + ["--json"], **opts, check=True)
        self.assertEqual(json.loads(data.stdout), self.report)
        bad = subprocess.run(args + ["--json", "--recordings", str(self.write([]))], **opts)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, "")
        self.assertIn("missing", bad.stderr)
        self.assertNotIn("Traceback", bad.stderr)
