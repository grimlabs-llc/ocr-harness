import json
import tempfile
import unittest
from pathlib import Path

from majorana_ocr.eval_suite import compare_to_baseline, score_files

GT = [
    {
        "page_id": "p1", "lang": "en", "text": "Hello world",
        "formulas": ["$$x^2 + y^2 = z^2$$"],
        "tables": ["<table><tr><td>A</td></tr></table>"],
        "boxes": [[0, 0, 500, 500]],
    },
    {
        "page_id": "p2", "lang": "zh", "text": "你好世界",
        "formulas": [], "tables": [], "boxes": [],
    },
]


def _write_jsonl(path: Path, records) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )


class TestScoreFiles(unittest.TestCase):
    def test_perfect_prediction_scores(self):
        with tempfile.TemporaryDirectory() as d:
            gt, pred = Path(d) / "gt.jsonl", Path(d) / "pred.jsonl"
            _write_jsonl(gt, GT)
            _write_jsonl(pred, GT)
            report = score_files(pred, gt)
            self.assertEqual(report["overall"]["n"], 2)
            self.assertAlmostEqual(report["overall"]["overall_proxy"], 100.0)
            self.assertEqual(report["by_lang"]["zh"]["n"], 1)

    def test_missing_page_raises(self):
        with tempfile.TemporaryDirectory() as d:
            gt, pred = Path(d) / "gt.jsonl", Path(d) / "pred.jsonl"
            _write_jsonl(gt, GT)
            _write_jsonl(pred, GT[:1])
            with self.assertRaises(ValueError):
                score_files(pred, gt)

    def test_gate_detects_regression(self):
        with tempfile.TemporaryDirectory() as d:
            gt, pred = Path(d) / "gt.jsonl", Path(d) / "pred.jsonl"
            bad = [dict(r) for r in GT]
            bad[0] = {**GT[0], "text": "completely different", "formulas": ["$$a+b$$"]}
            _write_jsonl(gt, GT)
            _write_jsonl(pred, GT)
            good = score_files(pred, gt)
            _write_jsonl(pred, bad)
            worse = score_files(pred, gt)
            violations = compare_to_baseline(worse, good)
            self.assertTrue(violations)
            self.assertTrue(any("overall_proxy" in v for v in violations))

    def test_gate_passes_identical(self):
        with tempfile.TemporaryDirectory() as d:
            gt, pred = Path(d) / "gt.jsonl", Path(d) / "pred.jsonl"
            _write_jsonl(gt, GT)
            _write_jsonl(pred, GT)
            report = score_files(pred, gt)
            self.assertEqual(compare_to_baseline(report, report), [])


if __name__ == "__main__":
    unittest.main()
