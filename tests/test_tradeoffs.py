"""Check the two independent scales and the matched pilot in the ablation figure."""

import unittest
from xml.etree import ElementTree

from fastwam_eval import analyze
from tools import tradeoffs


class TradeoffTests(unittest.TestCase):
    def test_original_checkpoint_sweeps(self):
        denoise, replan = tradeoffs.series(analyze())
        self.assertEqual([(n, w, round(t, 2)) for n, w, t in denoise],
                         [(2, 190, 45.26), (5, 192, 62.69), (10, 191, 92.38), (20, 191, 151.64)])
        self.assertEqual(replan, [(5, 182), (10, 191), (16, 186), (32, 178)])

    def test_different_denominator_rejected(self):
        report = analyze()
        report["ablations"]["pilot"] = report["runs"]["main"]
        with self.assertRaises(ValueError):
            tradeoffs.series(report)

    def test_xml_labels_scales_and_regeneration(self):
        data = tradeoffs.render()
        self.assertEqual(data.encode("utf-8"), tradeoffs.TARGET.read_bytes())
        root = ElementTree.fromstring(data)
        text = root.findall("{*}text")
        labels = [el.text for el in text]
        self.assertTrue(all(int(el.get("font-size")) >= 17 for el in text))
        self.assertIn("Five denoising steps used 32.1% less model time than ten", labels)
        self.assertIn("32 vs 10 actions   •   13 fewer wins", labels)
        self.assertEqual(labels.count("95.5%"), 3)
        for needle in ("45.26", "62.69", "92.38", "151.64", "96.0%", "89.0%"):
            self.assertIn(needle, labels)
        rects = root.findall("{*}rect")
        for x, values, maximum in (("118", (45.25848, 62.68944, 92.38063, 151.64277), 160),
                                   ("668", (182, 191, 186, 178), 200)):
            widths = [float(r.get("width")) for r in rects if r.get("x") == x]
            self.assertEqual(widths[::2], [tradeoffs.TRACK]*4)
            for width, value in zip(widths[1::2], values):
                self.assertAlmostEqual(width, tradeoffs.TRACK*value/maximum, delta=.001)


if __name__ == "__main__":
    unittest.main()
