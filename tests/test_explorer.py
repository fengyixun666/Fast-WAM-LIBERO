"""Data, isolation and command-line checks for the standalone report."""

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from fastwam_eval import analyze
from fastwam_eval.metrics import DEFAULT_DATA
from tools import explore


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.payload = []
        self.ids = []
        self.external = []
        self.reading = False

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if "id" in props:
            self.ids.append(props["id"])
        if "src" in props or "href" in props:
            self.external.append(tag)
        self.reading = tag == "script" and props.get("type") == "application/json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False

    def handle_data(self, data):
        if self.reading:
            self.payload.append(json.loads(data))


class ExplorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = explore.build_payload(DEFAULT_DATA)

    def test_default_is_same_checkpoint_and_preserves_trial_identity(self):
        pair = self.payload["pairs"][0]
        self.assertEqual((pair["left"], pair["right"]), ("optional_first", "optional_idm"))
        goal = pair["matrices"]["libero_goal"]
        long = pair["matrices"]["libero_10"]
        self.assertEqual(Counter(goal), {3: 95, 1: 2, 2: 2, 0: 1})
        self.assertEqual(Counter(long), {3: 92, 1: 4, 2: 3, 0: 1})
        self.assertEqual(goal[1 * 10 + 5], 1)  # Goal task 1, trial 5 gained
        self.assertEqual(goal[3 * 10 + 1], 2)  # Goal task 3, trial 1 lost
        self.assertEqual(long[6 * 10 + 9], 1)
        self.assertEqual(long[8 * 10 + 8], 2)
        self.assertEqual(self.payload["main"], {"wins": 1943, "trials": 2000})

    def test_all_pairs_match_cli_summary(self):
        audit = analyze()
        pairs = self.payload["pairs"]
        self.assertEqual(len(pairs), 10)
        self.assertEqual({p["right"] for p in pairs[1:]}, set(audit["ablations"]) - {"pilot"})
        for key, names in self.payload["tasks"].items():
            self.assertEqual(len(names), 10, key)
        for p in pairs:
            with self.subTest(left=p["left"], right=p["right"]):
                totals = Counter()
                for key, cells in p["matrices"].items():
                    self.assertEqual(len(cells), 100)
                    counts = Counter(cells)
                    totals.update(counts)
                    for run, wins in ((p["left"], counts[3] + counts[2]),
                                      (p["right"], counts[3] + counts[1])):
                        suite = audit["runs"][run]["suites"][key]
                        self.assertEqual(suite["successes"], wins)
                expected = (audit["optional_idm_vs_first"] if p["left"] == "optional_first"
                            else audit["ablations"][p["right"]]["vs_pilot"])
                self.assertEqual((totals[1], totals[2]), (expected["gained"], expected["lost"]))

    def test_timings_require_a_measured_configuration(self):
        runs = self.payload["runs"]
        self.assertAlmostEqual(runs["optional_first"]["ms"], 132.19, 2)
        self.assertAlmostEqual(runs["optional_idm"]["ms"], 424.31, 2)
        self.assertAlmostEqual(runs["steps_5"]["ms"], 62.69, 2)
        self.assertEqual({k for k, r in runs.items() if r["ms"] is None},
                         {"shift_1", "replan_5", "replan_16", "replan_32"})

    def test_page_is_self_contained(self):
        page = explore.render()
        parsed = ReportParser()
        parsed.feed(page)
        self.assertEqual(parsed.payload, [json.loads(json.dumps(self.payload))])
        self.assertEqual(len(parsed.ids), len(set(parsed.ids)))
        self.assertTrue({"experiment", "direction", "matrices", "changes"} <= set(parsed.ids))
        self.assertFalse(parsed.external)
        self.assertNotIn(explore.MARKER, page)
        for text in ("innerHTML", "fetch(", "eval(", "document.write(", "https://", "@import"):
            self.assertNotIn(text, page)

    def test_script_end_tag_cannot_escape_payload(self):
        payload = {"label": "</script><script>alert(1)</script>"}
        with patch.object(explore, "build_payload", return_value=payload):
            page = explore.render()
        self.assertNotIn(payload["label"], page)
        parser = ReportParser()
        parser.feed(page)
        self.assertEqual(parser.payload, [payload])

    def test_cli_build_and_invalid_input_leave_existing_report_intact(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "reports" / "test.html"
            args = [sys.executable, "-B", "-m", "tools.explore", "--output", str(output)]
            subprocess.run(args, check=True, capture_output=True, cwd=DEFAULT_DATA.parent)
            self.assertEqual(output.read_text(encoding="utf-8"), explore.render())
            bad = subprocess.run(args + ["--data-dir", root], capture_output=True,
                                 cwd=DEFAULT_DATA.parent)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), explore.render())
