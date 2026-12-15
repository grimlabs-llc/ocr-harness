import tempfile
import unittest
from pathlib import Path

from PIL import Image

from majorana_ocr.figures import (
    bbox1000_to_pixels,
    clean_truncated_repeats,
    crop_figures,
    filter_image_blocks,
    parse_bboxes,
    parse_structured,
)


class TestParseBboxes(unittest.TestCase):
    MD = (
        'Hello <img src="images/bbox_100_200_300_400.jpg" /> world\n\n'
        '<img src="images/bbox_100_200_300_400.jpg" />\n\n'
        '<img src="images/bbox_0_0_999_999.jpg" />'
    )

    def test_dedup_and_order(self):
        self.assertEqual(
            parse_bboxes(self.MD), [[100, 200, 300, 400], [0, 0, 999, 999]]
        )

    def test_no_boxes(self):
        self.assertEqual(parse_bboxes("plain text"), [])

    def test_filter_image_blocks(self):
        out = filter_image_blocks(self.MD)
        self.assertIn("Hello", out)
        self.assertNotIn("bbox_0_0_999_999", out)


class TestPixels(unittest.TestCase):
    def test_conversion(self):
        self.assertEqual(
            bbox1000_to_pixels([100, 200, 300, 400], 2000, 1000), (200, 200, 600, 400)
        )


class TestCrop(unittest.TestCase):
    def test_crop_writes_files_and_manifest(self):
        page = Image.new("RGB", (1000, 1000), "white")
        with tempfile.TemporaryDirectory() as d:
            manifest = crop_figures(
                page, '<img src="images/bbox_100_100_500_500.jpg" />', Path(d)
            )
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["bbox"], [100, 100, 500, 500])
            self.assertTrue(Path(manifest[0]["path"]).exists())


class TestStructured(unittest.TestCase):
    def test_parse_valid(self):
        els = parse_structured(
            '[{"bbox":[0,0,999,200],"category":"doc_title","content":"T"}]'
        )
        self.assertEqual(els[0]["category"], "doc_title")

    def test_parse_rejects_bad_json(self):
        with self.assertRaises(ValueError):
            parse_structured("not json")

    def test_parse_rejects_bad_box(self):
        with self.assertRaises(ValueError):
            parse_structured(
                '[{"bbox":[0,0,1000,2],"category":"text","content":"x"}]'
            )


class TestCleanRepeats(unittest.TestCase):
    def test_short_text_untouched(self):
        self.assertEqual(clean_truncated_repeats("abcabc"), "abcabc")

    def test_long_repeat_tail_cleaned(self):
        text = "x" * 9000 + "ab" * 300
        out = clean_truncated_repeats(text)
        self.assertLess(len(out), len(text))


if __name__ == "__main__":
    unittest.main()
