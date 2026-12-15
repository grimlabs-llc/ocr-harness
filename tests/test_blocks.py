import unittest

from majorana_ocr import blocks


class TestParseMarkdownBlocks(unittest.TestCase):
    def test_kinds_spans_and_content(self):
        md = (
            "Intro text\n\n"
            "$$ x_{1} = 1 $$\n\n"
            "Middle\n"
            "<table><tr><td>A</td><td>B</td></tr></table>\n\n"
            '<img src="images/bbox_10_20_30_40.jpg" />\n'
            "\\[ y = 2 \\]"
        )
        parsed = blocks.parse_markdown_blocks(md)
        kinds = [b.kind for b in parsed]
        self.assertEqual(
            kinds,
            ["text", "display_formula", "text", "table", "image", "display_formula"],
        )
        for b in parsed:
            self.assertEqual(md[b.start:b.end], b.raw)
        f1 = next(b for b in parsed if b.kind == "display_formula" and "x_" in b.content)
        self.assertEqual(f1.content, "x_{1} = 1")
        self.assertEqual(f1.raw, "$$ x_{1} = 1 $$")
        t = next(b for b in parsed if b.kind == "table")
        self.assertIn("<table>", t.content)
        f2 = parsed[-1]
        self.assertEqual(f2.content, "y = 2")

    def test_formula_inside_table_is_not_a_formula_block(self):
        md = "<table><tr><td>$$ x $$</td></tr></table>"
        parsed = blocks.parse_markdown_blocks(md)
        self.assertEqual([b.kind for b in parsed], ["table"])


class TestApplyReplacements(unittest.TestCase):
    def test_splice_preserves_everything_else(self):
        md = "A\n\n$$ x = 1 $$\n\nB\n<table><tr><td>1</td></tr></table>\nC"
        parsed = blocks.parse_markdown_blocks(md)
        f = next(b for b in parsed if b.kind == "display_formula")
        t = next(b for b in parsed if b.kind == "table")
        out = blocks.apply_replacements(
            md,
            [
                (f.start, f.end, "$$ y = 2 $$"),
                (t.start, t.end, "<table><tr><td>2</td></tr></table>"),
            ],
        )
        self.assertEqual(
            out,
            "A\n\n$$ y = 2 $$\n\nB\n<table><tr><td>2</td></tr></table>\nC",
        )

    def test_overlapping_replacement_raises(self):
        with self.assertRaises(ValueError):
            blocks.apply_replacements("abcdef", [(0, 3, "x"), (2, 5, "y")])

    def test_bad_span_raises(self):
        with self.assertRaises(ValueError):
            blocks.apply_replacements("abc", [(0, 99, "x")])

    def test_render_formula_block_single_wrapper(self):
        self.assertEqual(blocks.render_formula_block("  x = 1  "), "$$ x = 1 $$")


class TestStructuredOutput(unittest.TestCase):
    def test_parses_fenced_json_with_prose(self):
        raw = (
            "Here you go:\n```json\n"
            '[{"bbox": [10, 10, 50, 50], "category": "text", "content": "hi"}]'
            "\n```\nDone."
        )
        els = blocks.parse_structured_output(raw)
        self.assertEqual(len(els), 1)
        self.assertEqual(els[0]["content"], "hi")

    def test_repairs_trailing_commas_outside_strings(self):
        raw = (
            '[{"bbox": [10, 10, 50, 50], "category": "text", '
            '"content": "a, ] not a comma before bracket"},]'
        )
        els = blocks.parse_structured_output(raw)
        self.assertEqual(els[0]["content"], "a, ] not a comma before bracket")

    def test_rejects_invalid_json(self):
        with self.assertRaises(ValueError):
            blocks.parse_structured_output("not json at all")

    def test_rejects_non_list(self):
        with self.assertRaises(ValueError):
            blocks.parse_structured_output('{"bbox": [1, 2, 3, 4]}')


class TestAlignment(unittest.TestCase):
    def _el(self, category, content, bbox=(10, 10, 50, 50)):
        return {"bbox": list(bbox), "category": category, "content": content}

    def test_pairs_differing_content_in_order(self):
        md = "$$ x = 1 $$\n\n$$ y = 2 $$"
        parsed = blocks.parse_markdown_blocks(md)
        els = [
            self._el("display_formula", "$$ completely wrong $$"),
            self._el("display_formula", "$$ y = 2 $$"),
        ]
        res = blocks.align_block_elements(parsed, els)
        self.assertEqual(len(res.slots), 2)
        self.assertEqual(res.slots[0].element["content"], "$$ completely wrong $$")
        self.assertEqual(res.slots[1].element["content"], "$$ y = 2 $$")
        self.assertGreater(res.slots[1].similarity, 0.99)
        self.assertEqual(res.unmatched_elements, [])

    def test_extra_element_pairs_by_similarity(self):
        md = "$$ x = 1 $$\n\n$$ y = 2 $$"
        parsed = blocks.parse_markdown_blocks(md)
        els = [self._el("display_formula", "$$ y = 2 $$")]
        res = blocks.align_block_elements(parsed, els)
        self.assertIsNone(res.slots[0].element)
        self.assertIsNotNone(res.slots[1].element)
        self.assertEqual(res.slots[1].element["content"], "$$ y = 2 $$")

    def test_unmatched_block_gets_no_element(self):
        md = "$$ x = 1 $$"
        parsed = blocks.parse_markdown_blocks(md)
        res = blocks.align_block_elements(parsed, [])
        self.assertEqual(len(res.slots), 1)
        self.assertIsNone(res.slots[0].element)

    def test_table_alignment(self):
        md = (
            "<table><tr><td>A</td><td>B</td></tr>"
            "<tr><td>1</td><td>2</td></tr></table>"
        )
        parsed = blocks.parse_markdown_blocks(md)
        els = [self._el("table", md)]
        res = blocks.align_block_elements(parsed, els)
        self.assertEqual(len(res.slots), 1)
        self.assertEqual(res.slots[0].kind, "table")
        self.assertIsNotNone(res.slots[0].element)
        self.assertAlmostEqual(res.slots[0].similarity, 1.0)

    def test_text_paragraphs_align_and_split_on_blank_lines(self):
        md = "7.4.2 全玻幕墙\n\n8.1.2 采用厚头式\n"
        parsed = blocks.parse_markdown_blocks(md)
        text_blocks = [b for b in parsed if b.kind == "text"]
        self.assertEqual([b.content for b in text_blocks], ["7.4.2 全玻幕墙", "8.1.2 采用厚头式"])
        for b in parsed:
            self.assertEqual(md[b.start:b.end], b.raw)
        els = [
            self._el("text", "7.4.2 全玻幕墙"),
            self._el("text", "8.1.2 采用浮头式"),
        ]
        res = blocks.align_block_elements(parsed, els)
        text_slots = [s for s in res.slots if s.kind == "text"]
        self.assertEqual(len(text_slots), 2)
        self.assertIsNotNone(text_slots[0].element)
        self.assertIsNotNone(text_slots[1].element)
        self.assertGreater(text_slots[1].similarity, 0.6)

    def test_formula_block_ignores_non_formula_categories(self):
        md = "$$ x = 1 $$"
        parsed = blocks.parse_markdown_blocks(md)
        els = [self._el("inline_formula", "$$ x = 1 $$")]
        res = blocks.align_block_elements(parsed, els)
        self.assertIsNone(res.slots[0].element)


if __name__ == "__main__":
    unittest.main()
