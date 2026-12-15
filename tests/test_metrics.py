import unittest

from majorana_ocr.metrics import (
    box_iou,
    box_match_f1,
    cell_f1,
    cell_grid,
    edit_distance,
    has_spans,
    normalized_edit_distance,
    text_edit,
)

TABLE = (
    "<table><tr><th>A</th><th>B</th></tr>"
    "<tr><td colspan='2'>wide</td></tr></table>"
)
TABLE_SIMPLE = "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>"


class TestEdit(unittest.TestCase):
    def test_known_distances(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_normalized(self):
        self.assertAlmostEqual(normalized_edit_distance("abc", "axc"), 1 / 3)
        self.assertEqual(normalized_edit_distance("", ""), 0.0)

    def test_text_edit_collapses_whitespace(self):
        self.assertEqual(text_edit("a  b\n c", "a b c"), 0.0)


class TestBox(unittest.TestCase):
    def test_iou_identical(self):
        self.assertEqual(box_iou([0, 0, 100, 100], [0, 0, 100, 100]), 1.0)

    def test_iou_half_overlap(self):
        # intersection 50x100=5000, union 10000+10000-5000=15000
        self.assertAlmostEqual(box_iou([0, 0, 100, 100], [50, 0, 150, 100]), 1 / 3)

    def test_iou_disjoint(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_match_f1(self):
        ref = [[0, 0, 100, 100], [200, 200, 300, 300]]
        hyp = [[0, 0, 100, 100]]
        m = box_match_f1(ref, hyp)
        self.assertEqual(m["tp"], 1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 2 / 3)


class TestTable(unittest.TestCase):
    def test_cell_grid(self):
        self.assertEqual(cell_grid(TABLE_SIMPLE), [["A", "B"], ["1", "2"]])

    def test_spans_detected(self):
        self.assertTrue(has_spans(TABLE))
        self.assertFalse(has_spans(TABLE_SIMPLE))

    def test_cell_f1_identical(self):
        self.assertEqual(cell_f1(TABLE_SIMPLE, TABLE_SIMPLE), 1.0)

    def test_cell_f1_disjoint(self):
        other = "<table><tr><td>X</td></tr></table>"
        self.assertEqual(cell_f1(TABLE_SIMPLE, other), 0.0)


if __name__ == "__main__":
    unittest.main()
