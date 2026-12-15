import unittest

from majorana_ocr import textcheck


class TestTextCheck(unittest.TestCase):
    def test_signature_strips_punctuation_marks_and_whitespace(self):
        self.assertEqual(
            textcheck.signature("## 8.1.2 采用厚头式连接件；采用\n沉头式连接件。"),
            "812采用厚头式连接件采用沉头式连接件",
        )
        self.assertEqual(textcheck.signature("$0.2N/mm^{2}$"), textcheck.signature("0.2Nmm2"))

    def test_similarity_ignores_formatting_but_detects_char_error(self):
        a = "8.1.3 玻璃之间的空隙宽度不应小于10mm，且应采用硅酮建筑密封胶接缝。"
        b = "8.1.3 玻璃之间的空隙宽度不应小于 10mm, 且应采用硅酮建筑密封胶接缝。"
        c = "8.1.3 玻璃之间的空隙宽度不应小于10mm，且应采用硅酮建筑密封胶嵌缝。"
        self.assertEqual(textcheck.text_similarity(a, b), 1.0)
        self.assertLess(textcheck.text_similarity(a, c), 1.0)
        self.assertGreater(textcheck.text_similarity(a, c), 0.9)

    def test_usable_rejects_markup_and_empty(self):
        self.assertTrue(textcheck.looks_usable("普通文本")[0])
        self.assertFalse(textcheck.looks_usable("")[0])
        self.assertFalse(textcheck.looks_usable("<table><tr><td>x</td></tr></table>")[0])
        self.assertFalse(textcheck.looks_usable('<img src="x.jpg" />')[0])
        self.assertFalse(textcheck.looks_usable("。。。")[0])


if __name__ == "__main__":
    unittest.main()
