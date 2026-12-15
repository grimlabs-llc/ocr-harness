import unittest

from majorana_ocr import textrecon


class TestTextRecon(unittest.TestCase):
    def test_normalize_inline_math_style(self):
        raw = r"Use $\sin(x)$ and $f'$ and $[a,b]$ and $\triangle ABC$"
        out = textrecon.normalize_text_block_latex(raw)
        self.assertIn(r"\operatorname{sin}", out)
        self.assertIn(r"\left(", out)
        self.assertIn(r"\right)", out)
        self.assertIn(r"^{\prime}", out)
        self.assertIn(r"\left[", out)
        self.assertIn(r"\right]", out)
        self.assertIn(r"\Delta", out)

    def test_normalize_skips_display_formula_blocks(self):
        md = "text $\\sin x$\n\n$$ \\sin x $$\n"
        out, n = textrecon.normalize_markdown_text_blocks(md)
        self.assertEqual(n, 1)
        self.assertIn(r"\operatorname{sin}", out.split("\n\n")[0])
        self.assertEqual(out.split("\n\n")[1].strip(), "$$ \\sin x $$")

    def test_plain_text_unchanged(self):
        raw = "plain text without math"
        self.assertEqual(textrecon.normalize_text_block_latex(raw), raw)
        out, n = textrecon.normalize_markdown_text_blocks(raw)
        self.assertEqual((out, n), (raw, 0))

    def test_fragmented_list_reflow_requires_page_gate(self):
        md = "\n\n".join(f"entry {i}" for i in range(10)) + "\n"
        out, rec = textrecon.reflow_fragmented_lists(md, page_min_run=20)
        self.assertFalse(rec["applied"])
        self.assertEqual(out, md)
        out2, rec2 = textrecon.reflow_fragmented_lists(md, page_min_run=10)
        self.assertTrue(rec2["applied"])
        self.assertEqual(len(out2.split("\n\n")), 1)
        self.assertEqual(rec2["max_run"], 10)

    def test_fragmented_reflow_leaves_headings_and_formulas(self):
        lines = [f"entry {i}" for i in range(6)]
        md = "## head\n\n" + "\n\n".join(lines) + "\n\n$$ x^2 $$\n"
        out, rec = textrecon.reflow_fragmented_lists(md, page_min_run=6)
        self.assertTrue(rec["applied"])
        self.assertTrue(out.startswith("## head\n\n"))
        self.assertIn("entry 0\nentry 1\nentry 2", out)
        self.assertTrue(out.endswith("$$ x^2 $$\n"))

    def test_alt_page_candidate_gate(self):
        base = "\n\n".join(f"short entry {i}" for i in range(5))
        alt = "\n\n".join(f"short entry {i}" for i in range(5)) + "\n\nextra complete text " * 4
        rec = textrecon.select_alt_page_candidate(base, alt)
        self.assertTrue(rec["applied"])
        rec2 = textrecon.select_alt_page_candidate(base, base)
        self.assertFalse(rec2["applied"])
        # Formula/table pages are never swapped.
        rec3 = textrecon.select_alt_page_candidate(
            base + "\n\n$$ x^2 $$", alt
        )
        self.assertFalse(rec3["applied"])
        self.assertEqual(rec3["reason"], "base_has_formula_or_table")

    def test_alt_page_massive_disagreement_branch(self):
        # Same failure mode, but the variant's page is slightly shorter than
        # the alternate (ratio > 0.95 cap): the very-low-jaccard branch still
        # rescues the page.
        base = "\n\n".join(f"alpha beta gamma line {i}" for i in range(12))
        alt = "\n\n".join(f"entirely other content appears {i}" for i in range(7))
        rec = textrecon.select_alt_page_candidate(base, alt)
        self.assertTrue(rec["applied"])
        self.assertEqual(rec["reason"], "alt_candidate_massive_disagreement")
        # Much-shorter alternates (partial/degraded reads) stay rejected even
        # at low jaccard.
        alt_small = "\n\n".join(f"entirely other content {i}" for i in range(2))
        rec2 = textrecon.select_alt_page_candidate(base, alt_small)
        self.assertFalse(rec2["applied"])

    def test_alt_page_prose_rescue_ratio_floor(self):
        # Prose-in-display-formula page; the alternate signature length may
        # now fall to 0.65 of the base (floor widened from 0.75) and the
        # rescue still fires.
        prose = "这是一段较长的中文正文内容，用于构造签名长度。" * 3
        base = "\n\n".join(f"$$ {prose} 段落 {i} $$" for i in range(3))
        alt = "\n\n".join(f"{prose} 段落 {i}" for i in range(3))
        rec = textrecon.select_alt_page_candidate(base, alt)
        self.assertTrue(rec["applied"])
        self.assertEqual(rec["reason"], "alt_candidate_rescues_prose_in_display_formula")


if __name__ == "__main__":
    unittest.main()
