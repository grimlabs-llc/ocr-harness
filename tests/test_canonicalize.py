import unittest

from majorana_ocr.canonicalize import (
    canonicalize,
    canonicalize_formulas,
    pipe_table_to_html,
    space_block_to_html,
)

# Real PaddleOCR-VL space-aligned output shape (synthetic pilot, G1)
SPACE_TABLE = [
    "Total                                                                 Control",
    "Value                                                                 103.6",
    "Beta                                                                 45.1",
    "243.9                                                                 Period                                      260.8",
]


class TestSpaceTable(unittest.TestCase):
    def test_paddle_sample_converts(self):
        html_out = space_block_to_html(SPACE_TABLE)
        self.assertIsNotNone(html_out)
        self.assertIn("<table>", html_out)
        self.assertIn("<th>Total</th>", html_out)
        self.assertIn("<td>103.6</td>", html_out)
        self.assertIn("<td>Period</td>", html_out)

    def test_prose_not_table(self):
        prose = [
            "The experimental results confirm the hypothesis under all tested conditions today.",
            "Measurements were repeated three times to reduce statistical uncertainty again.",
        ]
        self.assertIsNone(space_block_to_html(prose))


class TestPipeTable(unittest.TestCase):
    def test_pipe_converts(self):
        html_out = pipe_table_to_html(["| A | B |", "|---|---|", "| 1 | 2 |"])
        self.assertIsNotNone(html_out)
        self.assertIn("<th>A</th>", html_out)
        self.assertIn("<td>2</td>", html_out)


class TestFormulas(unittest.TestCase):
    def test_inline_math_stays_inline(self):
        out, n = canonicalize_formulas(r"Result \(\Gamma(7 + \frac{1}{2})\) done")
        self.assertEqual(n, 1)
        self.assertIn(r"$\Gamma(7 + \frac{1}{2})$", out)
        self.assertNotIn("$$", out)

    def test_block_math_to_display(self):
        out, n = canonicalize_formulas("Before\n" + r"\(\frac{a}{b}\)" + "\nAfter")
        self.assertEqual(n, 1)
        self.assertIn(r"$$ \frac{a}{b} $$", out)

    def test_bracket_display(self):
        out, n = canonicalize_formulas(r"\[ x^2 + y^2 = z^2 \]")
        self.assertEqual(n, 1)
        self.assertIn("$$ x^2 + y^2 = z^2 $$", out)

    def test_existing_display_normalized(self):
        out, n = canonicalize_formulas("$$x^2+y^2$$")
        self.assertIn("$$ x^2+y^2 $$", out)


class TestFullCanonicalize(unittest.TestCase):
    def test_mixed_page(self):
        text = (
            "Intro paragraph here.\n\n"
            + "\n".join(SPACE_TABLE)
            + "\n\n"
            + r"\(\frac{a}{b}\)"
            + "\n\nFormula follows."
        )
        out, receipt = canonicalize(text)
        self.assertIn("<table>", out)
        self.assertIn("$$ \\frac{a}{b} $$", out)
        self.assertGreaterEqual(receipt["tables"]["space_converted"], 1)
        self.assertGreaterEqual(receipt["formulas_converted"], 1)
        self.assertTrue(receipt["spans_unknown_for_space_tables"])

    def test_html_passthrough(self):
        text = "Before\n\n<table><tr><th>A</th></tr><tr><td>1</td></tr></table>\n\nAfter"
        out, _ = canonicalize(text)
        self.assertIn("<table><tr><th>A</th></tr>", out)


if __name__ == "__main__":
    unittest.main()
