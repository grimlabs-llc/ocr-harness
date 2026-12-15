import unittest

from majorana_ocr.harness_policy import Candidate, select_formula, select_table, select_text

SIGMA_WK = r"\sigma_{wk}=\frac{6mw_{k}b^{2}}{t^{2}}\eta"
SIGMA_ZHOU = r"\sigma_{轴}=\frac{6mw_{k}b^{2}}{t^{2}}\eta"

T2 = (
    "<table><tr><td>A</td><td>B</td></tr>"
    "<tr><td>1</td><td>2</td></tr></table>"
)
T4 = (
    "<table><tr><td>A</td><td>B</td><td>C</td><td>D</td></tr>"
    "<tr><td>1</td><td>2</td><td>3</td><td>4</td></tr></table>"
)


class TestFormulaPolicy(unittest.TestCase):
    def test_baseline_only_kept(self):
        d = select_formula([Candidate("page_md", "x^2 + 1")])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["chosen_inner"], "x^2 + 1")
        self.assertTrue(d["baseline_valid"])

    def test_single_crop_cannot_overturn_two_page_views(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("page_struct", "$$ x^2 $$"),
            Candidate("crop_formula", "$$ y^2 $$"),
        ])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["reason"], "baseline_has_majority_or_margin")

    def test_crop_cannot_overturn_agreeing_page_views(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("page_struct", "$$ x^2 $$"),
            Candidate("crop_formula", "$$ y^2 $$"),
            Candidate("crop_markdown", "$$ y^2 $$"),
        ])
        self.assertEqual(d["action"], "keep")

    def test_crop_consensus_replaces_when_struct_disagrees(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("page_struct", "$$ z^2 $$"),
            Candidate("crop_formula", "$$ y^2 $$"),
            Candidate("crop_markdown", "$$ y^2 $$"),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_inner"], "y^2")
        self.assertEqual(d["chosen_source"], "crop_formula")

    def test_crop_corroborates_structured_against_baseline(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("page_struct", "$$ y^2 $$"),
            Candidate("crop_formula", "$$ y^2 $$"),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_inner"], "y^2")

    def test_region_fix_of_cjk_hallucination(self):
        # Real harness-mini case: page+structured read wk as a CJK character;
        # native-res crop reads the true subscript.  Keep the new consensus
        # rule: a third structured view disagreeing lets the crop win.
        d = select_formula([
            Candidate("page_md", SIGMA_ZHOU),
            Candidate("page_struct", "$$ \\sigma_{ak}=1 $$"),
            Candidate("crop_formula", f"$$ {SIGMA_WK} $$"),
            Candidate("crop_markdown", f"$$ {SIGMA_WK} $$"),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertIn("wk", d["chosen_inner"])

    def test_invalid_crop_cannot_win(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("crop_formula", r"\frac{a}{b"),
        ])
        self.assertEqual(d["action"], "keep")
        invalid = next(c for c in d["candidates"] if c["source"] == "crop_formula")
        self.assertFalse(invalid["valid"])

    def test_invalid_baseline_repaired_by_valid_crop(self):
        d = select_formula([
            Candidate("page_md", r"\frac{a}{b"),
            Candidate("crop_formula", r"$$ \frac{a}{b} $$"),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_inner"], r"\frac{a}{b}")
        self.assertEqual(d["reason"], "baseline_invalid_repaired")

    def test_canonical_noop_keeps_baseline(self):
        d = select_formula([
            Candidate("page_md", r"\text{热工} = \dfrac{a}{b}"),
            Candidate("page_struct", r"\text{热工} = \dfrac{a}{b}"),
            Candidate("crop_formula", r"热工 = \frac{a}{b}"),
            Candidate("crop_markdown", r"热工 = \frac{a}{b}"),
        ])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["chosen_inner"], r"\text{热工} = \dfrac{a}{b}")

    def test_nested_script_crop_variants_cluster_and_win(self):
        # f3-style case: crop formula/markdown differ only by an empty nested
        # script group; canonicalization must cluster them so they beat the
        # lone wrong baseline view.
        d = select_formula([
            Candidate("page_md", r"\sigma_{R_{k}}=\frac{6m q_{k}b^{2}}{t^{2}}\eta"),
            Candidate("page_struct", r"\sigma_{\mathrm{f s}}=\frac{6m q_{\mathrm{f k}}b^{2}}{t^{2}}\eta"),
            Candidate("crop_formula", r"\sigma _ { \mathrm { E k } } = \frac { 6 m q _ { \mathrm { E k } } b ^ { 2 } } { t ^ { 2 } } \eta"),
            Candidate("crop_markdown", r"\sigma_{_{\mathrm{E k}}}=\frac{6m q_{_{\mathrm{E k}}}b^{2}}{t^{2}}\eta"),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertIn("E k", d["chosen_inner"])
        self.assertIn(r"\mathrm", d["chosen_inner"])

    def test_multi_block_crop_aligned_by_reference(self):
        d = select_formula([
            Candidate("page_md", "x^2"),
            Candidate("crop_formula", "$$ y^2 $$ $$ x^2 $$"),
        ])
        self.assertEqual(d["action"], "keep")
        crop = next(c for c in d["candidates"] if c["source"] == "crop_formula")
        self.assertEqual(crop["inner"], "x^2")


class TestTablePolicy(unittest.TestCase):
    def test_baseline_only_kept(self):
        d = select_table([Candidate("page_md", T2)])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["chosen_html"], T2)

    def test_single_crop_cannot_overturn_two_page_views(self):
        d = select_table([
            Candidate("page_md", T2),
            Candidate("page_struct", T2),
            Candidate("crop_markdown", T4),
        ])
        self.assertEqual(d["action"], "keep")

    def test_two_agreeing_crop_views_beat_two_page_views(self):
        d = select_table([
            Candidate("page_md", T2),
            Candidate("page_struct", T2),
            Candidate("crop_markdown", "Here is the table:\n" + T4),
            Candidate("crop_structured", T4),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_html"], T4)
        self.assertEqual(d["chosen_source"], "crop_markdown")

    def test_shrink_guard_rejects_truncated_crop(self):
        d = select_table([
            Candidate("page_md", T4),
            Candidate("page_struct", T4),
            Candidate("crop_markdown", T2),
            Candidate("crop_structured", T2),
        ])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["reason"], "challenger_rejected_shrink_guard")
        self.assertIsNotNone(d["shrink_guard"])

    def test_invalid_baseline_repaired(self):
        d = select_table([
            Candidate("page_md", "plain text, no table"),
            Candidate("crop_markdown", T2),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_html"], T2)
        self.assertEqual(d["reason"], "baseline_invalid_repaired")

    def test_similar_struct_and_crop_beat_baseline(self):
        changed = T2.replace("<td>2</td>", "<td>9</td>")
        d = select_table([
            Candidate("page_md", T2),
            Candidate("page_struct", changed),
            Candidate("crop_markdown", changed),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertEqual(d["chosen_html"], changed)

    def test_cosmetic_attribute_change_keeps_baseline(self):
        alt = T2.replace("<table>", '<table border="1">')
        d = select_table([
            Candidate("page_md", T2),
            Candidate("crop_markdown", alt),
            Candidate("crop_structured", alt),
        ])
        self.assertEqual(d["action"], "keep")
        self.assertEqual(d["chosen_html"], T2)


class TestTextPolicy(unittest.TestCase):
    def test_page_consensus_not_overturned_by_crops(self):
        wrong = "8.1.2 采用厚头式连接件的幕墙玻璃厚度不应小于6mm；采用沉头式连接件的幕墙玻璃厚度不应小于8mm。"
        right = wrong.replace("厚头式", "浮头式")
        d = select_text([
            Candidate("page_md", wrong),
            Candidate("page_struct", wrong),
            Candidate("crop_markdown", right),
            Candidate("crop_plain", right),
        ])
        self.assertEqual(d["action"], "keep")

    def test_crop_consensus_replaces_when_struct_disagrees(self):
        base = "8.1.2 采用厚头式连接件的幕墙玻璃厚度不应小于6mm；采用沉头式连接件的幕墙玻璃厚度不应小于8mm。"
        right = base.replace("厚头式", "浮头式")
        d = select_text([
            Candidate("page_md", base),
            Candidate("page_struct", "8.1.2 采用厚头式连接件。"),
            Candidate("crop_markdown", right),
            Candidate("crop_plain", right),
        ])
        self.assertEqual(d["action"], "replace")
        self.assertIn("浮头式", d["chosen_text"])

    def test_math_text_replacement_skipped(self):
        base = "已知函数 $f(x)=x^2$ 求导。"
        changed = "已知函数 $f(x)=x^2$ 求导数。"
        d = select_text([
            Candidate("page_md", base),
            Candidate("page_struct", "已知函数求导。"),
            Candidate("crop_markdown", changed),
            Candidate("crop_plain", changed),
        ])
        self.assertEqual(d["action"], "keep")


if __name__ == "__main__":
    unittest.main()
