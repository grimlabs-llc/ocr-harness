import unittest

from majorana_ocr import tablecheck, tableotsl


class TestOTSLConverter(unittest.TestCase):
    def test_plain_grid(self):
        otsl = "<fcel>A<fcel>B<ecel><nl><fcel>1<fcel>2<fcel>3<nl>"
        cells = tableotsl.otsl_to_cells(otsl)
        self.assertEqual(cells, [
            (0, 0, 1, 1, "A"),
            (0, 1, 1, 1, "B"),
            (0, 2, 1, 1, ""),
            (1, 0, 1, 1, "1"),
            (1, 1, 1, 1, "2"),
            (1, 2, 1, 1, "3"),
        ])
        html = tableotsl.otsl_to_html(otsl)
        info = tablecheck.analyze_table_html(html)
        self.assertEqual((info.n_rows, info.n_cols), (2, 3))
        self.assertTrue(info.rectangular)

    def test_spans(self):
        otsl = (
            "<fcel>地形<fcel>北部<fcel>山地<lcel><nl>"
            "<ucel><fcel>中部<fcel>平原<lcel><nl>"
            "<ucel><fcel>南部<fcel>高原<lcel><nl>"
        )
        cells = tableotsl.otsl_to_cells(otsl)
        self.assertIn((0, 0, 3, 1, "地形"), cells)
        self.assertIn((0, 2, 1, 2, "山地"), cells)
        self.assertIn((1, 2, 1, 2, "平原"), cells)
        html = tableotsl.otsl_to_html(otsl)
        info = tablecheck.analyze_table_html(html)
        self.assertEqual((info.n_rows, info.n_cols), (3, 4))
        self.assertTrue(info.rectangular)
        self.assertTrue(info.has_spans)

    def test_leading_text_implicit_cell(self):
        # TeleOCR occasionally omits the first <fcel> token.
        otsl = "地形<fcel>北部<fcel>山地<lcel><nl><ucel><fcel>中部<fcel>平原<lcel><nl>"
        cells = tableotsl.otsl_to_cells(otsl)
        self.assertEqual(cells[0], (0, 0, 2, 1, "地形"))
        self.assertIn((0, 2, 1, 2, "山地"), cells)

    def test_multiline_cell_text_collapses(self):
        otsl = "<fcel>第一行\n第二行<fcel>B<nl>"
        cells = tableotsl.otsl_to_cells(otsl)
        self.assertEqual(cells[0][4], "第一行 第二行")

    def test_ragged_rows_are_padded(self):
        otsl = "<fcel>A<fcel>B<fcel>C<nl><fcel>1<nl>"
        html = tableotsl.otsl_to_html(otsl)
        info = tablecheck.analyze_table_html(html)
        self.assertEqual((info.n_rows, info.n_cols), (2, 3))
        self.assertTrue(info.rectangular)

    def test_no_tokens_returns_empty(self):
        self.assertEqual(tableotsl.otsl_to_html("plain text without table"), "")


if __name__ == "__main__":
    unittest.main()
