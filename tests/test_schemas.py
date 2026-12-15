import unittest

from majorana_ocr.schemas import (
    LabelRecord,
    canonical_dumps,
    content_sha256,
    validate_bbox1000,
)


class TestCanonical(unittest.TestCase):
    def test_sorted_keys(self):
        self.assertEqual(canonical_dumps({"b": 1, "a": 2}), '{"a":2,"b":1}')

    def test_sha_stable_across_key_order(self):
        self.assertEqual(
            content_sha256({"a": 1, "b": 2}), content_sha256({"b": 2, "a": 1})
        )


class TestBBox(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_bbox1000([0, 0, 999, 500]), [0, 0, 999, 500])

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_bbox1000([0, 0, 1000, 500])

    def test_rejects_degenerate(self):
        with self.assertRaises(ValueError):
            validate_bbox1000([500, 0, 500, 500])

    def test_rejects_floats(self):
        with self.assertRaises(ValueError):
            validate_bbox1000([0, 0, 999.0, 500])


class TestLabelRecord(unittest.TestCase):
    def test_tier_validation(self):
        with self.assertRaises(ValueError):
            LabelRecord(page_id="p1", content="x", task="document_markdown", tier="verified")

    def test_figures_validated(self):
        rec = LabelRecord(
            page_id="p1", content="x", task="document_markdown",
            tier="agreement", figures=[[10, 10, 500, 400]],
        )
        self.assertEqual(rec.to_dict()["figures"], [[10, 10, 500, 400]])
        self.assertIn("label_sha256", rec.to_dict())


if __name__ == "__main__":
    unittest.main()
