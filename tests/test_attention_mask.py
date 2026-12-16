"""Connectivity checks for the symbolic mask tool. No upstream installation needed."""

import contextlib
import io
import json
import unittest

from tools import attention_mask as mask


class AttentionMaskTests(unittest.TestCase):
    def test_native_training_and_residuals(self):
        report = mask.describe("fastwam", "train")
        self.assertEqual(report["groups"], ["C", "F", "A"])
        self.assertEqual(report["tokens"], [98, 196, 32])
        self.assertEqual(report["one_layer_mask"], [[1,0,0], [1,1,0], [1,0,1]])
        graph = mask.read_graph("fastwam", "train")
        self.assertEqual(set(mask.paths(graph, 30)), {"A", "C"})
        self.assertEqual(set(mask.paths(graph, 30, query="C")), {"C"})
        self.assertEqual(mask.paths(graph, 0), {"A": ["A"]})

    def test_indirect_leak_needs_two_layers(self):
        for variant, first, future in (("fastwam", "C", "F"), ("optional-first", "T0", "T+")):
            with self.subTest(variant=variant):
                graph = mask.read_graph(variant, "train", open_current=True)
                self.assertNotIn(future, graph["A"])
                self.assertNotIn(future, mask.paths(graph, 1))
                self.assertEqual(mask.paths(graph, 2)[future], ["A", first, future])
                self.assertEqual(mask.paths(graph, 30), mask.paths(graph, 2))

    def test_teacher_streams_are_isolated(self):
        first = mask.read_graph("optional-first", "train")
        full = mask.read_graph("optional-idm", "train")
        self.assertEqual(list(first), ["N0", "N+", "T0", "T+", "A"])
        self.assertEqual(sum(mask.TOKENS[k] for k in first), 620)
        self.assertEqual(set(mask.paths(first, 30)), {"T0", "A"})
        self.assertEqual(set(mask.paths(full, 30)), {"T0", "T+", "A"})
        self.assertEqual(mask.paths(full, 1)["T+"], ["A", "T+"])
        for g in (first, full):
            for prefix in ("N", "T"):
                self.assertEqual(set(mask.paths(g, 30, prefix+"0")), {prefix+"0"})
                self.assertEqual(set(mask.paths(g, 30, prefix+"+")), {prefix+"0", prefix+"+"})

    def test_first_frame_inference_and_generated_video(self):
        direct = mask.read_graph("fastwam", "infer")
        self.assertEqual(direct, mask.read_graph("optional-first", "infer"))
        self.assertEqual(set(direct), {"C", "A"})
        self.assertEqual(sum(mask.TOKENS[k] for k in direct), 130)
        generated = mask.read_graph("optional-idm", "infer")
        self.assertEqual(set(mask.paths(generated, 1)), {"C", "G", "A"})
        self.assertEqual(set(mask.paths(generated, 30, "C")), {"C"})
        self.assertEqual(sum(mask.TOKENS[k] for k in generated), 326)

    def test_cli_and_guards(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mask.main(["--json", "--layers", "2", "--open-current"])
        result = json.loads(buf.getvalue())
        self.assertTrue(result["counterfactual"])
        self.assertEqual(result["action_read_paths"]["F"], ["A","C","F"])
        for flags in (["--layers", "-1"], ["--open-current", "--stage", "infer"],
                      ["--variant", "optional-idm", "--open-current"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                mask.main(flags)


if __name__ == "__main__":
    unittest.main()
