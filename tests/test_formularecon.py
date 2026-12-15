import unittest

from majorana_ocr import formularecon


def _decision(baseline, candidates, action="keep", chosen_source="page_md", chosen_inner=None):
    records = []
    for idx, (source, inner) in enumerate(candidates):
        records.append({
            "index": idx,
            "source": source,
            "inner": inner,
            "valid": True,
            "canonical": inner,
        })
    return {
        "action": action,
        "reason": "unit",
        "baseline_inner": baseline,
        "chosen_source": chosen_source,
        "chosen_inner": baseline if chosen_inner is None else chosen_inner,
        "candidates": records,
    }


class TestFormulaRecon(unittest.TestCase):
    def test_normalized_key_unwraps_nested_style_and_aliases(self):
        a = r"\mathrm{\frac{q l}{2t_{1}}}\leq f_{1}"
        b = r"\frac{ql}{2t_1}\leqslant f_1"
        self.assertEqual(
            formularecon.normalized_formula_key(a),
            formularecon.normalized_formula_key(b),
        )

    def test_verifier_crop_consensus_overrides_page(self):
        base = r"\frac{gl}{2t_1}\leqslant f_1"
        crop = r"\frac{ql}{2t_1}\leqslant f_1"
        dec = _decision(base, [
            ("page_md", base),
            ("page_struct", base),
            ("crop_formula", crop),
            ("crop_markdown", crop),
        ])
        verifier = r"\[\mathrm{\frac{q l}{2t_1}}\leq f_1\]"
        ov = formularecon.evaluate_formula_override(dec, verifier_raw=verifier)
        self.assertTrue(ov["applied"])
        self.assertEqual(ov["reason"], "verifier_crop_consensus")
        self.assertEqual(ov["source"], "crop_formula")
        self.assertEqual(ov["inner"], crop)

    def test_verifier_crop_consensus_rejects_disagreeing_verifier(self):
        base = r"u_r(V)=\frac{x}{V}"
        crop = r"u_c(V)=\frac{x}{V}"
        dec = _decision(base, [
            ("page_md", base),
            ("page_struct", base),
            ("crop_formula", crop),
            ("crop_markdown", crop),
        ])
        ov = formularecon.evaluate_formula_override(
            dec, verifier_raw=r"\[u_t(V)=\frac{x}{V}\]",
        )
        self.assertFalse(ov["applied"])

    def test_verifier_crop_consensus_rejects_truncated(self):
        base = r"a+b"
        crop = r"a+c"
        dec = _decision(base, [
            ("page_md", base),
            ("crop_markdown", crop),
        ])
        ov = formularecon.evaluate_formula_override(
            dec, verifier_raw=r"\[a+c\]", verifier_truncated=True,
        )
        self.assertFalse(ov["applied"])

    def test_verifier_crop_consensus_noop_when_current_matches(self):
        base = r"a+c"
        dec = _decision(base, [
            ("page_md", base),
            ("crop_markdown", base),
        ])
        ov = formularecon.evaluate_formula_override(
            dec, verifier_raw=r"\[a+c\]",
        )
        self.assertFalse(ov["applied"])

    def test_render_safe_formula_single_token_arrow(self):
        res = formularecon.render_safe_formula(
            r"\prod_{i=1}^{\overrightarrow{N}} x_i + \overrightarrow{AB}"
        )
        self.assertTrue(res["applied"])
        self.assertIn(r"\vec{N}", res["inner"])
        self.assertIn(r"\overrightarrow{AB}", res["inner"])
        self.assertNotIn(r"\overrightarrow{N}", res["inner"])
        self.assertEqual(len(res["changes"]), 1)

    def test_render_safe_formula_noop(self):
        res = formularecon.render_safe_formula(r"\vec{N}+1")
        self.assertFalse(res["applied"])
        self.assertEqual(res["inner"], r"\vec{N}+1")

    def test_array_overflow_detection(self):
        ok = r"\begin{array}{cc}1&2\\3&4\end{array}"
        bad = r"\begin{array}{cc}1&2&3\\4&5\end{array}"
        self.assertEqual(formularecon.array_overflow_issues(ok), [])
        issues = formularecon.array_overflow_issues(bad)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["ncols"], 2)
        self.assertEqual(issues[0]["max_cells"], 3)

    def test_array_overflow_ignores_nested_braces_and_escaped_amp(self):
        s = r"\begin{array}{cc}\frac{1}{2}&\text{a&b}\\3&4\end{array}"
        self.assertEqual(formularecon.array_overflow_issues(s), [])

    def test_array_overflow_repair_prefers_similar_clean_candidate(self):
        rows = "\\".join(f"{i}&{i + 1}&{i + 2}&{i + 3}&{i + 4}" for i in range(6))
        base = r"\left(\begin{array}{cc}" + rows + r"\end{array}\right)"
        pmatrix = r"\begin{pmatrix}" + rows + r"\end{pmatrix}"
        dec = _decision(base, [
            ("page_md", base),
            ("page_struct", base),
            ("crop_markdown", pmatrix),
        ])
        ov = formularecon.evaluate_formula_override(dec)
        self.assertTrue(ov["applied"])
        self.assertEqual(ov["reason"], "array_overflow_repair")
        self.assertEqual(ov["source"], "crop_markdown")
        self.assertEqual(ov["inner"], pmatrix)

    def test_slotless_repair_splits_numbered_lines(self):
        md = (
            "1280\n\n"
            "Answer Key\n\n"
            "31.  $-17x^{6}$\n\n"
            "37.  $11y^{2}+4y+11$\n\n"
            "43. 5a+3\n\n"
            "73. ☐ -104 ☐ 4 ☐ 40\n\n"
            "91.  $\\textcircled{a}$ 512  $\\textcircled{b}$ 8\n\n"
            "165. 1,000,000\n"
        )
        elements = [
            {"category": "text", "content": "31. -17x^{6}"},
            {"category": "text", "content": "37."},
            {"category": "display_formula", "content": "$$ 11y^{2}+4y+11 $$"},
            {"category": "text", "content": "43. 5a+3"},
            {"category": "text", "content": "73. ☐ -104 ☐ 4 ☐ 40"},
            {"category": "text", "content": "91.  $\\textcircled{a}$ 512  $\\textcircled{b}$ 8"},
            {"category": "text", "content": "165."},
            {"category": "display_formula", "content": "$$ 1,000,000 $$"},
        ]
        new, rec = formularecon.repair_slotless_formula_lines(md, elements)
        self.assertTrue(rec["applied"])
        self.assertEqual(rec["n_converted"], 2)
        self.assertIn("31.\n\n$-17x^{6}$", new)
        self.assertIn("37.\n\n$11y^{2}+4y+11$", new)
        self.assertIn("43. 5a+3", new)
        self.assertIn("73. ☐ -104 ☐ 4 ☐ 40", new)
        self.assertIn("$\\textcircled{a}$", new)
        self.assertIn("165. 1,000,000", new)

    def test_slotless_repair_skips_page_with_display_blocks(self):
        md = "37.\n\n$$ 11y^{2}+4y+11 $$\n"
        elements = [
            {"category": "text", "content": "37."},
            {"category": "display_formula", "content": "$$ 11y^{2}+4y+11 $$"},
        ]
        new, rec = formularecon.repair_slotless_formula_lines(md, elements)
        self.assertFalse(rec["applied"])
        self.assertEqual(new, md)

    def test_slotless_repair_rejects_prose_numbered_line(self):
        md = "45.  $1.67 \\times 10^{3}$ s; 20% remains\n"
        elements = [
            {"category": "text", "content": "45.  $1.67 \\times 10^{3}$ s; 20% remains"},
        ]
        new, rec = formularecon.repair_slotless_formula_lines(md, elements)
        self.assertFalse(rec["applied"])
        self.assertEqual(new, md)

    def test_slotless_repair_rejects_cjk_prose_numbered_line(self):
        md = "6. 在四边形ABCD中，AD∥BC，则 $\\triangle MBC$ 的周长为___。\n"
        elements = [
            {"category": "text", "content": "6. 在四边形ABCD中，AD∥BC，则 $\\triangle MBC$ 的周长为___。"},
            {"category": "display_formula", "content": "$$ \\triangle MBC $$"},
        ]
        new, rec = formularecon.repair_slotless_formula_lines(md, elements)
        self.assertFalse(rec["applied"])
        self.assertEqual(new, md)


if __name__ == "__main__":
    unittest.main()
