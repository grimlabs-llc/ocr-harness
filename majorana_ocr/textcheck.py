"""Text-block normalization and similarity for the inference harness.

The official OmniDocBench text metric (``normalized_text`` /
``clean_string``) strips all punctuation/whitespace and compares the
remaining CJK/alphanumeric characters with Levenshtein distance.  Voting on
text candidates uses the same signature so two views that differ only in
markdown headings, punctuation or line wrapping are treated as agreeing,
while a real character substitution (接缝 vs 嵌缝) remains a disagreement.
"""

from __future__ import annotations

import re
import unicodedata

from . import metrics

_SIGNATURE_DROP = re.compile(r"[^\w\u4e00-\u9fff]", re.UNICODE)
_BAD_MARKUP = re.compile(r"<table\b|<img\b|```", re.I)


def clean_text(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def signature(text: str) -> str:
    """Official-metric-like content signature (CJK/alnum/_ only)."""
    s = unicodedata.normalize("NFKC", text or "")
    s = s.replace("\\t", "").replace("\\n", "").replace("\t", "").replace("\n", "")
    return _SIGNATURE_DROP.sub("", s)


def looks_usable(raw: str) -> tuple[bool, str]:
    s = clean_text(raw)
    if not s:
        return False, "empty"
    if _BAD_MARKUP.search(s):
        return False, "non_text_markup"
    if not signature(s):
        return False, "no_content"
    return True, "ok"


def _bigrams(sig: str) -> set[str]:
    if len(sig) < 2:
        return {sig} if sig else set()
    return {sig[i:i + 2] for i in range(len(sig) - 1)}


def signature_jaccard(sig_a: str, sig_b: str) -> float:
    """Fast O(n) similarity for alignment DP (exact Levenshtein afterwards)."""
    if sig_a == sig_b:
        return 1.0
    if not sig_a or not sig_b:
        return 0.0
    ga, gb = _bigrams(sig_a), _bigrams(sig_b)
    union = len(ga | gb)
    return len(ga & gb) / union if union else 0.0


def text_similarity(a: str, b: str) -> float:
    sa, sb = signature(a), signature(b)
    if sa == sb:
        return 1.0
    denom = max(len(sa), len(sb))
    if denom == 0:
        return 0.0
    return max(0.0, 1.0 - metrics.edit_distance(sa, sb) / denom)


def text_edit(a: str, b: str) -> float:
    sa, sb = signature(a), signature(b)
    denom = max(len(sa), len(sb))
    if denom == 0:
        return 0.0
    return metrics.edit_distance(sa, sb) / denom
