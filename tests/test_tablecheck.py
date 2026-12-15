import unittest

from majorana_ocr import tablecheck


SIMPLE = (
    "<table><tr><td>A</td><td>B</td></tr>"
    "<tr><td>1</td><td>2</td></tr></table>"
)
SPANNED = (
    "<table><tr><td rowspan='2'>A</td><td colspan='2'>B</td></tr>"
    "<tr><td>C</td><td>D</td></tr></table>"
)
RAGGED = (
    "<table><tr><td>A</td><td>B</td></tr>"
    "<tr><td>C</td></tr></table>"
)
CONFLICT = (
    "<table><tr><td>X</td><td rowspan='2'>A</td><td>B</td></tr>"
    "<tr><td colspan='2'>Y</td></tr></table>"
)


class TestExtraction(unittest.TestCase):
    def test_extracts_largest_table_from_prose(self):
        raw = (
            "some prose\n<table><tr><td>a</td></tr></table>\n"
            + SIMPLE
            + "\nmore prose"
        )
        self.assertIn("<td>1</td>", tablecheck.extract_table_html(raw))

    def test_none_when_no_table(self):
        self.assertIsNone(tablecheck.extract_table_html("just text"))


class TestAnalyze(unittest.TestCase):
    def test_simple_grid(self):
        info = tablecheck.analyze_table_raw(SIMPLE)
        self.assertTrue(info.usable)
        self.assertTrue(info.rectangular)
        self.assertEqual((info.n_rows, info.n_cols, info.n_origins), (2, 2, 4))
        self.assertFalse(info.has_spans)
        self.assertEqual(info.holes, 0)
        self.assertEqual(info.conflicts, 0)

    def test_spans_expand_to_rectangular_grid(self):
        info = tablecheck.analyze_table_raw(SPANNED)
        self.assertTrue(info.usable)
        self.assertTrue(info.rectangular)
        self.assertEqual((info.n_rows, info.n_cols, info.n_origins), (2, 3, 4))
        self.assertTrue(info.has_spans)

    def test_ragged_table_has_holes(self):
        info = tablecheck.analyze_table_raw(RAGGED)
        self.assertTrue(info.usable)
        self.assertFalse(info.rectangular)
        self.assertEqual(info.holes, 1)
        self.assertIn("grid_holes:1", info.issues)

    def test_span_conflict_detected(self):
        info = tablecheck.analyze_table_raw(CONFLICT)
        self.assertGreaterEqual(info.conflicts, 1)
        self.assertFalse(info.rectangular)

    def test_not_a_table(self):
        info = tablecheck.analyze_table_raw("no table here")
        self.assertFalse(info.usable)
        self.assertIn("no_table_tag", info.issues)


class TestSimilarity(unittest.TestCase):
    def test_identical_ignoring_attributes(self):
        alt = SIMPLE.replace("<table>", '<table border="1" style="width:100%">')
        self.assertEqual(tablecheck.table_similarity(SIMPLE, alt), 1.0)

    def test_changed_cell_between_zero_and_one(self):
        changed = SIMPLE.replace("<td>2</td>", "<td>3</td>")
        sim = tablecheck.table_similarity(SIMPLE, changed)
        self.assertGreater(sim, 0.0)
        self.assertLess(sim, 1.0)
        self.assertEqual(tablecheck.shape_similarity(
            tablecheck.analyze_table_raw(SIMPLE),
            tablecheck.analyze_table_raw(changed),
        ), 1.0)

    def test_structure_change_lowers_similarity(self):
        other = "<table><tr><td>A</td><td>B</td><td>C</td></tr></table>"
        self.assertLess(tablecheck.table_similarity(SIMPLE, other), 0.7)

    def test_invalid_similarity_is_zero(self):
        self.assertEqual(tablecheck.table_similarity("nope", SIMPLE), 0.0)

    def test_validity_helper(self):
        self.assertTrue(tablecheck.table_is_valid(SIMPLE))
        self.assertFalse(tablecheck.table_is_valid("nope"))


if __name__ == "__main__":
    unittest.main()
