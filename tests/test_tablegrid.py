import unittest

from PIL import Image, ImageDraw

from majorana_ocr import tablegrid


def _make_table(rows, cols, missing_h=(), missing_v=(), cell=60, text=True):
    width = cols * cell + 40
    height = rows * cell + 40
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    x0 = y0 = 20
    for r in range(rows + 1):
        y = y0 + r * cell
        for c in range(cols):
            if (r, c) in missing_h:
                continue
            d.line([(x0 + c * cell, y), (x0 + (c + 1) * cell, y)], fill="black", width=2)
    for c in range(cols + 1):
        x = x0 + c * cell
        for r in range(rows):
            if (r, c) in missing_v:
                continue
            d.line([(x, y0 + r * cell), (x, y0 + (r + 1) * cell)], fill="black", width=2)
    if text:
        for r in range(rows):
            for c in range(cols):
                d.text((x0 + c * cell + 15, y0 + r * cell + 20), f"R{r}C{c}", fill="black")
    return im


class TestRulingGrid(unittest.TestCase):
    def test_plain_grid(self):
        ev = tablegrid.detect_ruling_grid(_make_table(3, 3))
        self.assertIsNotNone(ev)
        self.assertEqual((ev.n_rows, ev.n_cols), (3, 3))
        self.assertEqual(len(ev.cells), 9)
        self.assertTrue(ev.ruled)
        self.assertTrue(all(c.rowspan == 1 and c.colspan == 1 for c in ev.cells))

    def test_rowspan_detected_from_missing_rule(self):
        ev = tablegrid.detect_ruling_grid(_make_table(3, 3, missing_h=[(1, 0)]))
        self.assertIsNotNone(ev)
        cell = next(c for c in ev.cells if c.row == 0 and c.col == 0)
        self.assertEqual((cell.rowspan, cell.colspan), (2, 1))

    def test_colspan_detected_from_missing_rule(self):
        ev = tablegrid.detect_ruling_grid(_make_table(3, 3, missing_v=[(0, 1)]))
        self.assertIsNotNone(ev)
        cell = next(c for c in ev.cells if c.row == 0 and c.col == 0)
        self.assertEqual((cell.rowspan, cell.colspan), (1, 2))


class TestWhitespaceGrid(unittest.TestCase):
    def test_borderless_columns_and_rows(self):
        im = Image.new("RGB", (520, 220), "white")
        d = ImageDraw.Draw(im)
        for r, y in enumerate((40, 120)):
            for c, x in enumerate((30, 200, 370)):
                d.rectangle([x, y, x + 90, y + 35], outline="black", width=2)
                d.text((x + 20, y + 10), f"{r}{c}", fill="black")
        ge = tablegrid.detect_table_grid(im)
        self.assertIsNotNone(ge)
        self.assertGreaterEqual(ge.n_rows, 2)
        self.assertGreaterEqual(ge.n_cols, 3)


class TestTiling(unittest.TestCase):
    def test_overlapping_tiles_cover_image(self):
        im = Image.new("RGB", (400, 300), "white")
        tiles = tablegrid.make_overlapping_tiles(im, rows=2, cols=2, overlap=0.1)
        self.assertEqual(len(tiles), 4)
        specs = [spec for spec, _ in tiles]
        self.assertEqual([(s.row, s.col) for s in specs],
                         [(0, 0), (0, 1), (1, 0), (1, 1)])
        # Horizontal bands overlap, vertical bands overlap.
        row0_r = specs[0].bbox[2]
        row1_l = specs[1].bbox[0]
        self.assertLess(row1_l, row0_r - 1)
        col0_b = specs[0].bbox[3]
        col2_t = specs[2].bbox[1]
        self.assertLess(col2_t, col0_b - 1)
        # Tile sizes match crop boxes.
        for spec, tile in tiles:
            l, t, r, b = spec.bbox
            self.assertEqual(tile.size, (r - l, b - t))

    def test_invalid_tiling_args(self):
        im = Image.new("RGB", (100, 100), "white")
        with self.assertRaises(ValueError):
            tablegrid.make_overlapping_tiles(im, rows=0)
        with self.assertRaises(ValueError):
            tablegrid.make_overlapping_tiles(im, overlap=0.95)


if __name__ == "__main__":
    unittest.main()
