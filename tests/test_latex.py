import unittest

from majorana_ocr import latex


class TestExtraction(unittest.TestCase):
    def test_display_and_wrapped_delimiters(self):
        self.assertEqual(latex.extract_formula_blocks("$$ a+b $$"), ["a+b"])
        self.assertEqual(latex.extract_formula_blocks(r"\[ a+b \]"), ["a+b"])
        self.assertEqual(latex.extract_formula_blocks(r"\(a+b\)"), ["a+b"])
        self.assertEqual(latex.extract_formula_blocks(r"$a+b$"), ["a+b"])

    def test_multiple_blocks_pick_reference_closest(self):
        raw = "$$ a = 1 $$ then $$ b = 2 $$"
        self.assertEqual(latex.extract_formula_candidate(raw, reference="b=2"), "b = 2")
        self.assertIsNone(latex.extract_formula_candidate(raw, reference=None))

    def test_bare_latex_only_with_reference(self):
        self.assertEqual(
            latex.extract_formula_candidate("x^2 + 1", reference="x^2"), "x^2 + 1"
        )
        self.assertIsNone(latex.extract_formula_candidate("x^2 + 1", reference=None))

    def test_prose_rejected(self):
        self.assertIsNone(
            latex.extract_formula_candidate(
                "The formula is x=1 and y=2", reference="x=1"
            )
        )

    def test_fenced_block(self):
        self.assertEqual(
            latex.extract_formula_candidate("```latex\n$$ x=1 $$\n```", reference="x"),
            "x=1",
        )


class TestCanonical(unittest.TestCase):
    def test_whitespace_delimiters_and_subscript_braces(self):
        self.assertEqual(
            latex.canonical_formula(r"$$ x_{1} = \dfrac{a}{b} $$"),
            latex.canonical_formula(r"x_1 = \frac{a}{b}"),
        )

    def test_left_right_and_spacing_commands(self):
        self.assertEqual(
            latex.canonical_formula(r"\left( x \right) \, + \quad y"),
            latex.canonical_formula("(x)+y"),
        )

    def test_text_wrapper_and_percent_escape(self):
        self.assertEqual(
            latex.canonical_formula(r"\text{热工} = \frac{a}{b} \times 100 \%"),
            latex.canonical_formula(r"热工 = \frac{a}{b} \times 100%"),
        )

    def test_content_difference_is_preserved(self):
        self.assertNotEqual(
            latex.canonical_formula(r"\sigma_{wk}"),
            latex.canonical_formula(r"\sigma_{轴}"),
        )

    def test_nested_empty_script_group_collapses(self):
        self.assertEqual(
            latex.canonical_formula(r"\sigma_{_{\mathrm{E k}}}"),
            latex.canonical_formula(r"\sigma_{\mathrm{E k}}"),
        )

    def test_style_and_operator_equivalences(self):
        self.assertEqual(
            latex.canonical_formula(r"\lim_{m\to\infty} x"),
            latex.canonical_formula(r"\operatorname* { l i m } _ { m \to \infty } x"),
        )
        self.assertEqual(
            latex.canonical_formula(r"\min(a,b)"),
            latex.canonical_formula(r"\operatorname*{m i n}(a,b)"),
        )
        self.assertEqual(
            latex.canonical_formula(r"\varepsilon\colon\sum_x"),
            latex.canonical_formula(r"\varepsilon : \sum_x"),
        )
        self.assertEqual(
            latex.canonical_formula(r"\mathrm{ implies }"),
            latex.canonical_formula(r"\text{ implies }"),
        )
        self.assertEqual(
            latex.canonical_formula(r"\overline{{\partial}}"),
            latex.canonical_formula(r"\overline{\partial}"),
        )

    def test_braces_on_command_args_are_preserved(self):
        # Guards against a canonicalizer that mangles \frac{a}{b} into \fracab.
        self.assertIn(r"\frac{a}{b}", latex.canonical_formula(r"\frac{a}{b}"))

    def test_canonical_edit_distance(self):
        self.assertEqual(latex.canonical_edit_distance("x_1", "x_{1}"), 0.0)
        self.assertGreater(latex.canonical_edit_distance("x_1", "x_2"), 0.0)


class TestStructuralValidity(unittest.TestCase):
    def test_valid(self):
        for s in (
            r"\frac{a}{b}",
            r"\begin{aligned} x &= 1 \\ y &= 2 \end{aligned}",
            r"\left( \frac{a}{b} \right)",
            r"\sigma_{ 轴 } = \frac{6 m w_k b^2}{t^2}",
            r"x < y",
        ):
            ok, reason = latex.structural_validity(s)
            self.assertTrue(ok, f"{s!r} rejected: {reason}")

    def test_invalid(self):
        cases = {
            "": "empty",
            r"\frac{a}{b": "unbalanced_brace",
            r"x }": "unbalanced_brace",
            r"\begin{aligned} x \end{array}": "mismatch",
            r"\begin{aligned} x": "unclosed",
            r"\left( x": "unbalanced_left_right",
            "<table><tr><td>x</td></tr></table>": "html_markup",
            "```latex x=1```": "empty",  # fence stripping leaves no formula body
            "# heading": "markdown_heading",
        }
        for s, expected in cases.items():
            ok, reason = latex.structural_validity(s)
            self.assertFalse(ok, f"{s!r} accepted")
            self.assertIn(expected, reason)


if __name__ == "__main__":
    unittest.main()
