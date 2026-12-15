import unittest

from majorana_ocr import tablerecon, tablecheck


def _table(rows, attrs=None):
    """Build HTML from list of row strings with optional cell attrs."""
    out = ["<table>"]
    for r, cells in enumerate(rows):
        out.append("<tr>")
        for c, text in enumerate(cells):
            a = ""
            if attrs and (r, c) in attrs:
                a = attrs[(r, c)]
            out.append(f"<td{a}>{text}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


class TestReconHelpers(unittest.TestCase):
    def test_strip_caption_row(self):
        html = _table([
            ["Table 1 | Chemical yields"],
            ["A", "B"],
            ["1", "2"],
        ], attrs={(0, 0): ' colspan="2"'})
        info = tablecheck.analyze_table_html(html)
        cleaned = tablerecon.strip_leading_caption_rows(info)
        self.assertEqual((cleaned.n_rows, cleaned.n_cols), (2, 2))
        self.assertEqual(cleaned.cells[0].text, "A")

    def test_section_header_row_not_stripped(self):
        html = _table([
            ["Cl dominance sites"],
            ["A", "B"],
        ], attrs={(0, 0): ' colspan="2"'})
        info = tablecheck.analyze_table_html(html)
        cleaned = tablerecon.strip_leading_caption_rows(info)
        self.assertEqual(cleaned.n_rows, 2)

    def test_structural_refinement(self):
        base = tablecheck.analyze_table_html(_table([
            ["畜种", "三河牛内蒙古", "牦牛青海"],
            ["特色", "细毛羊新疆", "藏绵羊西藏"],
            ["农业类型", "灌溉农业", "绿洲农业"],
        ]))
        refined = tablecheck.analyze_table_html(_table([
            ["畜种特色", "三河牛内蒙古细毛羊新疆", "牦牛青海藏绵羊西藏"],
            ["农业类型", "灌溉农业", "绿洲农业"],
        ]))
        self.assertTrue(tablerecon.is_structural_refinement(base, refined))

    def test_empty_cell_shape_change_is_not_refinement(self):
        base = tablecheck.analyze_table_html(_table([
            ["A", "B"], ["C", "D"],
        ], attrs={(0, 0): ' rowspan="2"'}))
        other = tablecheck.analyze_table_html(_table([
            ["A", "B"], ["", "D"],
        ], attrs={(0, 0): ' rowspan="2"'}))
        # Same nonempty count/text; different shape from an empty-cell merge.
        self.assertFalse(tablerecon.is_structural_refinement(base, other))

    def test_reconstruct_votes_same_skeleton_cells(self):
        cands = [
            tablerecon.TableCandidate("page_md", _table([["a", "x"], ["b", "y"]]), 1.0),
            tablerecon.TableCandidate("page_struct", _table([["a", "x"], ["b", "y"]]), 1.0),
            tablerecon.TableCandidate("crop_markdown", _table([["a", "z"], ["b", "y"]]), 1.2),
            tablerecon.TableCandidate("crop_structured", _table([["a", "z"], ["b", "y"]]), 1.2),
        ]
        res = tablerecon.reconstruct_table(cands)
        self.assertIsNotNone(res)
        self.assertEqual(res.method, "base_consensus")
        cells = {
            (c.row, c.col): c.text
            for c in tablecheck.analyze_table_html(res.html).cells
        }
        # 2.4 weight for z beats 2.0 for x.
        self.assertEqual(cells[(0, 1)], "z")
        self.assertEqual(cells[(1, 1)], "y")


class TestVerifierOverride(unittest.TestCase):
    def test_refinement_override(self):
        current = _table([
            ["地形", "北部", "喜马拉雅山地"],
            ["", "中部", "恒河印度河平原"],
            ["", "南部", "德干高原"],
        ])
        # Rowspan in current; verifier splits text into a new column.
        current = _table([
            ["地形", "北部", "喜马拉雅山"],
            ["", "中部", "恒河印度河平原"],
            ["", "南部", "德干高原"],
        ], attrs={(0, 0): ' rowspan="3"'})
        verifier = _table([
            ["地形", "北部", "喜马拉雅山", ""],
            ["", "中部", "恒河", "印度河平原"],
            ["", "南部", "德干", "高原"],
        ], attrs={(0, 0): ' rowspan="3"', (0, 2): ' colspan="2"'})
        receipt = tablerecon.evaluate_verifier_override(current, {"page_md": current}, verifier)
        self.assertTrue(receipt["applied"])
        self.assertEqual(receipt["reason"], "verifier_refinement")

    def test_truncated_and_unusable_rejected(self):
        current = _table([["a", "b"], ["c", "d"]])
        good = _table([["a", "b"], ["c", "d"]])
        r1 = tablerecon.evaluate_verifier_override(
            current, {"page_md": current}, good, verifier_truncated=True
        )
        self.assertFalse(r1["applied"])
        self.assertEqual(r1["reason"], "verifier_truncated")
        r2 = tablerecon.evaluate_verifier_override(
            current, {"page_md": current}, "not a table"
        )
        self.assertFalse(r2["applied"])
        self.assertEqual(r2["reason"], "verifier_unusable")

    def test_equal_verifier_keeps_current(self):
        current = _table([["a", "b"], ["c", "d"]])
        r = tablerecon.evaluate_verifier_override(current, {"page_md": current}, current)
        self.assertFalse(r["applied"])
        self.assertEqual(r["reason"], "verifier_not_selected")

    def test_low_similarity_text_override(self):
        current = _table([["alpha", "beta"], ["gamma", "delta"]])
        verifier = _table([["omega", "sigma"], ["gamma", "delta"]])
        # Same skeleton; most cell text differs so base similarity is low.
        r = tablerecon.evaluate_verifier_override(
            current, {"page_md": current}, verifier
        )
        self.assertTrue(r["applied"])
        self.assertEqual(r["reason"], "verifier_low_similarity_text")

    def test_low_similarity_text_gate_rejects_near_miss(self):
        current = _table([["alpha", "beta"], ["gamma", "delta"]])
        verifier = _table([["alpha", "beta"], ["gamma", "omega"]])
        r = tablerecon.evaluate_verifier_override(
            current, {"page_md": current}, verifier
        )
        self.assertFalse(r["applied"])
        self.assertEqual(r["reason"], "verifier_not_selected")

    def test_low_overlap_consensus_gate_requires_base_shape_disagreement(self):
        current = _table([["a", "b"], ["c", "d"]])
        verifier = _table([["a", "b"], ["c", "e"], ["f", "g"]])
        r = tablerecon.evaluate_verifier_override(
            current, {"page_md": current}, verifier
        )
        self.assertFalse(r["applied"])
        self.assertEqual(r["reason"], "verifier_not_selected")

    def test_region_agreement_override(self):
        current = _table([["a", "b", "c"], ["d", "e", "f"]])
        crop = _table([["a", "b"], ["c", "d"], ["e", "g"]])
        page2 = _table([["a", "b", "c"], ["d", "e", "f"]])
        verifier = _table([["a", "b"], ["c", "d"], ["e", "g"]])
        r = tablerecon.evaluate_verifier_override(
            current,
            {"page_md": current, "page_struct": page2,
             "crop_markdown": crop, "crop_structured": page2},
            verifier,
        )
        self.assertTrue(r["applied"])
        self.assertEqual(r["reason"], "verifier_region_agreement")


if __name__ == "__main__":
    unittest.main()
