import tempfile
import unittest
from pathlib import Path

from PIL import Image

from majorana_ocr.decontam import (
    BenchmarkIndex,
    ahash,
    dhash16,
    hamming,
    text_shingles,
)


def _img(draw_fn, size=(400, 500)):
    img = Image.new("L", size, 255)
    draw_fn(img)
    return img


class TestAHash(unittest.TestCase):
    def test_identical_images_zero_hamming(self):
        a = _img(lambda im: im.paste(0, (100, 100, 200, 200)))
        b = _img(lambda im: im.paste(0, (100, 100, 200, 200)))
        self.assertEqual(hamming(ahash(a), ahash(b)), 0)

    def test_blank_vs_half_black_far(self):
        a = _img(lambda im: None)
        b = _img(lambda im: im.paste(0, (0, 0, 200, 500)))
        self.assertGreater(hamming(ahash(a), ahash(b)), 10)


class TestShingles(unittest.TestCase):
    def test_word_shingles(self):
        text = " ".join(f"w{i}" for i in range(30))
        sh = text_shingles(text)
        self.assertTrue(any(s.startswith("w:") for s in sh))
        self.assertGreater(len(sh), 5)

    def test_cjk_char_shingles(self):
        text = "这是一个用于测试的中文段落内容包含足够长的字符序列" * 3
        sh = text_shingles(text)
        self.assertTrue(any(s.startswith("c:") for s in sh))

    def test_short_text_no_shingles(self):
        self.assertEqual(text_shingles("too short"), set())


class TestIndex(unittest.TestCase):
    def _index(self):
        idx = BenchmarkIndex("bench")
        img = _img(lambda im: im.paste(0, (50, 50, 150, 150)))
        text = " ".join(f"word{i}" for i in range(40))
        idx.add_page("p1", dhash16(img), None, text)
        return idx, img, text

    def test_exact_image_contaminated(self):
        idx, img, _ = self._index()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            img.save(p)
            r = idx.check(image_path=p)
            self.assertTrue(r["contaminated"])
            self.assertEqual(r["min_hamming"], 0)

    def test_text_hit_contaminated(self):
        idx, _, text = self._index()
        r = idx.check(text=text)
        self.assertTrue(r["contaminated"])
        self.assertGreaterEqual(r["n_shingle_hits"], 1)

    def test_clean_page_passes(self):
        idx, _, _ = self._index()
        img = _img(lambda im: im.paste(0, (300, 300, 390, 400)))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "y.png"
            img.save(p)
            r = idx.check(image_path=p, text="完全不同的全新文本内容用于测试通过情况")
            self.assertFalse(r["contaminated"])

    def test_no_evidence_fail_closed(self):
        idx, _, _ = self._index()
        r = idx.check()
        self.assertTrue(r["contaminated"])

    def test_perturbed_copy_blocked(self):
        idx, img, _ = self._index()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "copy.jpg"
            img.resize((300, 375), Image.LANCZOS).convert("RGB").save(p, quality=70)
            r = idx.check(image_path=p)
            self.assertTrue(r["contaminated"], r)

    def test_generic_phrase_passes(self):
        # A shared boilerplate phrase ("standard deviations in parentheses")
        # occurs in both texts but must not block: only repeated hits
        # against the SAME bench page block (calibrated 2026-12-14).
        idx = BenchmarkIndex("bench")
        bench_text = (
            "group values with standard deviations in parentheses table "
            "two shows reaction time results by diagnostic group"
        )
        idx.add_page("p1", None, None, bench_text)
        cand = "Results are reported as means with standard deviations in parentheses."
        r = idx.check(text=cand)
        self.assertFalse(r["contaminated"], r)

    def test_copied_passage_blocked(self):
        idx = BenchmarkIndex("bench")
        bench_text = " ".join(f"term{i}" for i in range(60))
        idx.add_page("p1", None, None, bench_text)
        r = idx.check(text=bench_text)
        self.assertTrue(r["contaminated"], r)


if __name__ == "__main__":
    unittest.main()
