import unittest

from majorana_ocr.agreement import evaluate_label

LONG = "The quick brown fox jumps over the lazy dog near the river bank. " * 4


class TestEvaluateLabel(unittest.TestCase):
    def test_synthetic_gt_tier(self):
        r = evaluate_label({"eng1": LONG}, synthetic_gt=LONG)
        self.assertEqual(r["tier"], "render_verified")
        self.assertEqual(r["chosen"], LONG)
        self.assertEqual(r["receipt"]["edit_vs_synthetic_gt"]["eng1"], 0.0)

    def test_agreement_cluster(self):
        near = LONG.replace("quick", "quick")  # identical
        r = evaluate_label({"a": LONG, "b": near, "c": "totally different text here"})
        self.assertEqual(r["tier"], "agreement")
        self.assertEqual(r["chosen"], LONG)

    def test_no_agreement_routes_to_judge(self):
        r = evaluate_label({
            "a": "alpha bravo charlie delta echo foxtrot golf hotel india",
            "b": "one two three four five six seven eight nine ten eleven",
        })
        self.assertEqual(r["tier"], "judge_repaired")
        self.assertIsNone(r["chosen"])

    def test_render_passed_tier(self):
        r = evaluate_label({"a": LONG}, render_passed=True)
        self.assertEqual(r["tier"], "render_verified")

    def test_small_edit_within_tolerance(self):
        tweaked = LONG[:-1] + "!"  # 1-char diff on long text -> edit ~0.004
        r = evaluate_label({"a": LONG, "b": tweaked})
        self.assertEqual(r["tier"], "agreement")


if __name__ == "__main__":
    unittest.main()
