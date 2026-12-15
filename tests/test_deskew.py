import unittest

from PIL import Image, ImageDraw

from majorana_ocr.deskew import deskew_image, estimate_skew
import numpy as np


def _text_page(angle_deg: float = 0.0) -> Image.Image:
    img = Image.new("RGB", (900, 1200), "white")
    d = ImageDraw.Draw(img)
    for i in range(14):
        y = 120 + i * 70
        d.line([(110, y), (700, y)], fill="black", width=5)
    if angle_deg:
        img = img.rotate(angle_deg, expand=False, fillcolor="white")
    return img


class TestDeskew(unittest.TestCase):
    def test_upright_no_correction(self):
        img = _text_page(0.0)
        out, receipt = deskew_image(img)
        self.assertFalse(receipt["applied"])
        self.assertIs(out, img)

    def test_rotated_page_corrected(self):
        # PIL rotate(+a) rotates counter-clockwise; deskew must apply ~-a
        img = _text_page(3.0)
        out, receipt = deskew_image(img)
        self.assertTrue(receipt["applied"], receipt)
        self.assertAlmostEqual(receipt["angle_deg"], -3.0, delta=1.0)

    def test_blank_page_untouched(self):
        img = Image.new("RGB", (400, 400), "white")
        out, receipt = deskew_image(img)
        self.assertFalse(receipt["applied"])
        self.assertEqual(receipt["reason"], "blank")

    def test_estimate_sign(self):
        img = _text_page(-4.0)
        angle, gain = estimate_skew(np.array(img.convert("L")))
        self.assertAlmostEqual(angle, 4.0, delta=1.25)
        self.assertGreater(gain, 0.05)

    def test_sparse_graphics_no_false_positive(self):
        # Random rectangles (no text lines): projection variance can be
        # spuriously maximized at extreme angles — boundary rejection must
        # prevent correction on this upright graphics page.
        import random as _random

        rng = _random.Random(3)
        img = Image.new("RGB", (900, 1200), "white")
        d = ImageDraw.Draw(img)
        for _ in range(40):
            x, y = rng.randint(50, 700), rng.randint(50, 1000)
            w, h = rng.randint(40, 180), rng.randint(30, 120)
            d.rectangle([x, y, x + w, y + h], outline="black", width=3)
        out, receipt = deskew_image(img)
        self.assertFalse(receipt["applied"], receipt)


if __name__ == "__main__":
    unittest.main()
