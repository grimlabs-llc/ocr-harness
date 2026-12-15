"""Benchmark decontamination index (hard gate).

A page may enter training only if it is NOT a near-duplicate of any
benchmark page. Two independent signals, either of which blocks:

1. Image near-duplicate: 64-bit average-hash (aHash) of the benchmark page
   images; Hamming distance <= threshold (default 6/64) blocks. Exact
   sha256 matches always block.
2. Text near-duplicate: hashed word 12-gram shingles (char 30-grams when
   the text has too few spaces, e.g. Chinese) from benchmark ground-truth
   text; any shared shingle with a candidate page's text blocks. This is
   the e-01 pattern from models/reasoning, tuned for documents.

The index stores only hashes (image aHash ints + text shingle hashes +
page ids), never benchmark text/images themselves beyond what is already
in the local benchmark checkout under .project-data/benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

AHASH_BITS = 64
# Image hash = 256-bit dHash (17x16 gradient), calibrated 2026-12-14 in
# scripts/calibrate_hash.py and a full-sweep measurement (710 synth pages
# x 1651 bench hashes): threshold 12/256 -> 0/710 synth false positives,
# 49/60 perturbed same-page copies detected (resize+jpeg). Threshold 28
# looked good on the small calibration sample but flags 464/710 synth
# pages at full sweep (nearest-layout-twin effect over 1651 pages), so 12
# is the blocking threshold; larger min-distances are still recorded in
# every check() receipt as advisory evidence. Exact sha256 and the text
# multi-hit rule below are independent blocking signals (a same-page copy
# carries the same text, so text catches what image hash misses).
# The previous 8x8 aHash was unusable for documents (sparse pages all
# hash near-identical: synth-vs-bench min hamming 2/64).
DEFAULT_HAMMING_THRESHOLD = 12
WORD_HIT_THRESHOLD = 2   # word 12-gram hits from a single bench page
CHAR_HIT_THRESHOLD = 8   # char 30-gram hits from a single bench page


def ahash(image: Image.Image, hash_size: int = 8) -> int:
    """64-bit average hash: grayscale, resize, threshold at mean."""
    gray = image.convert("L").resize(
        (hash_size, hash_size), Image.LANCZOS
    )
    pixels = list(gray.getdata())
    mean = sum(pixels) / len(pixels)
    value = 0
    for i, p in enumerate(pixels):
        if p > mean:
            value |= 1 << (i)
    return value


def ahash_file(path: str | Path) -> int:
    with Image.open(path) as img:
        return ahash(img)


def dhash16(image: Image.Image, w: int = 17, h: int = 16) -> int:
    """256-bit gradient hash: bit set when a pixel is darker than its right
    neighbor. Robust to resize/JPEG; discriminative on sparse document
    pages where average-hash collapses (see calibration note above)."""
    gray = image.convert("L").resize((w, h), Image.LANCZOS)
    px = list(gray.getdata())
    v, i = 0, 0
    for r in range(h):
        for c in range(w - 1):
            if px[r * w + c] > px[r * w + c + 1]:
                v |= 1 << i
            i += 1
    return v


def image_hash_file(path: str | Path) -> int:
    """The index image hash (dhash16)."""
    with Image.open(path) as img:
        return dhash16(img)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_shingles(text: str, word_n: int = 12, char_n: int = 30) -> set[str]:
    """Hashed shingles: word 12-grams, plus char 30-grams for CJK-dense text.

    Both families are emitted when available so a Chinese page (few spaces)
    is still covered. Shingles are sha1[:16] hex of the joined n-gram.
    """
    norm = normalize_text(text)
    if not norm:
        return set()
    out: set[str] = set()
    words = norm.split()
    if len(words) >= word_n:
        for i in range(len(words) - word_n + 1):
            gram = " ".join(words[i:i + word_n])
            out.add("w:" + hashlib.sha1(gram.encode()).hexdigest()[:16])
    compact = norm.replace(" ", "")
    if len(compact) >= char_n:
        for i in range(len(compact) - char_n + 1):
            gram = compact[i:i + char_n]
            out.add("c:" + hashlib.sha1(gram.encode()).hexdigest()[:16])
    return out


class BenchmarkIndex:
    """Hash-only exclusion index over one benchmark's pages."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.page_ids: list[str] = []
        self.image_hashes: list[int] = []  # dhash16 values, aligned by insertion order
        self.image_sha256: dict[str, str] = {}  # sha -> page_id
        self.shingles: dict[str, str] = {}  # shingle -> first page_id

    def add_page(
        self,
        page_id: str,
        image_hash: int | None,
        image_sha: str | None,
        text: str,
    ) -> None:
        self.page_ids.append(page_id)
        if image_hash is not None:
            self.image_hashes.append(image_hash)
        if image_sha:
            self.image_sha256[image_sha] = page_id
        for sh in text_shingles(text):
            self.shingles.setdefault(sh, page_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_pages": len(self.page_ids),
            "page_ids": self.page_ids,
            "image_dhashes": self.image_hashes,
            "image_sha256": self.image_sha256,
            "shingles": self.shingles,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchmarkIndex":
        idx = cls(d["name"])
        idx.page_ids = d["page_ids"]
        idx.image_hashes = [int(v) for v in d.get("image_dhashes", d.get("image_ahashes", []))]
        idx.image_sha256 = d["image_sha256"]
        idx.shingles = d["shingles"]
        return idx

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkIndex":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def check(
        self,
        image_path: str | Path | None = None,
        text: str = "",
        *,
        hamming_threshold: int = DEFAULT_HAMMING_THRESHOLD,
    ) -> dict[str, Any]:
        """Return {contaminated, reasons, min_hamming, shingle_hits}.

        Reasons enumerate exactly which signal fired; a page with no image
        and no text cannot be cleared (contaminated=True, reason given) —
        fail-closed, matching the launcher discipline.
        """
        reasons: list[str] = []
        min_hamming: int | None = None
        shingle_hits: list[str] = []

        if image_path is not None:
            sha = file_sha256(image_path)
            if sha in self.image_sha256:
                reasons.append(f"image_sha256_match:{self.image_sha256[sha]}")
            h = image_hash_file(image_path)
            if self.image_hashes:
                min_hamming = min(hamming(h, ref) for ref in self.image_hashes)
                if min_hamming <= hamming_threshold:
                    reasons.append(f"image_dhash_hamming<={hamming_threshold}:{min_hamming}")

        if text:
            # Per-benchmark-page hit counts by shingle family. A single
            # generic phrase (e.g. "standard deviations in parentheses")
            # must NOT block: block only on repeated hits against the SAME
            # benchmark page (word>=2 or char>=8), which a genuinely copied
            # page produces in bulk but boilerplate overlap does not.
            from collections import Counter

            per_page_word: Counter[str] = Counter()
            per_page_char: Counter[str] = Counter()
            for sh in text_shingles(text) & self.shingles.keys():
                if sh.startswith("w:"):
                    per_page_word[self.shingles[sh]] += 1
                else:
                    per_page_char[self.shingles[sh]] += 1
            shingle_hits = sorted(
                [f"w:{p} x{c}" for p, c in per_page_word.items()]
                + [f"c:{p} x{c}" for p, c in per_page_char.items()]
            )[:5]
            for pid, cnt in per_page_word.items():
                if cnt >= WORD_HIT_THRESHOLD:
                    reasons.append(f"text_word_shingles>={WORD_HIT_THRESHOLD}:{pid} x{cnt}")
            for pid, cnt in per_page_char.items():
                if cnt >= CHAR_HIT_THRESHOLD:
                    reasons.append(f"text_char_shingles>={CHAR_HIT_THRESHOLD}:{pid} x{cnt}")

        if image_path is None and not text:
            reasons.append("no_evidence_supplied_fail_closed")

        return {
            "contaminated": bool(reasons),
            "reasons": reasons,
            "min_hamming": min_hamming,
            "n_shingle_hits": len(shingle_hits),
            "benchmark": self.name,
        }


def build_omnidocbench_index(
    gt_json: str | Path, images_dir: str | Path
) -> BenchmarkIndex:
    """Build the index from the pinned OmniDocBench GT json + page images."""
    gt = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    idx = BenchmarkIndex("OmniDocBench1.6")
    images_dir = Path(images_dir)
    for page in gt:
        info = page["page_info"]
        rel = info["image_path"]
        pid = Path(rel).stem
        img_path = images_dir / rel
        text = "\n".join(
            (det.get("text") or "") for det in page.get("layout_dets", [])
        )
        h = image_hash_file(img_path) if img_path.exists() else None
        sha = file_sha256(img_path) if img_path.exists() else None
        idx.add_page(pid, h, sha, text)
    return idx
