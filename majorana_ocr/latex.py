"""LaTeX candidate extraction, canonicalization and structural validation.

Used by the test-time harness to compare formula views without asking the
same model to re-read its own rendering (the v1 self-confirmation bug).
Canonicalization removes only presentation-level differences (delimiters,
whitespace, sizing/spacing commands, single-token braces) so two views agree
iff they carry the same formula content; structural validation rejects
broken LaTeX before a candidate can win a vote.
"""

from __future__ import annotations

import re

from . import metrics

FENCE_LINE_RE = re.compile(r"^\s*```")
DISPLAY_RES = (
    re.compile(r"\$\$(.*?)\$\$", re.S),
    re.compile(r"\\\[(.*?)\\\]", re.S),
    re.compile(r"\\\((.*?)\\\)", re.S),
)
SINGLE_DOLLAR_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)")
HTML_TAG_RE = re.compile(
    r"</?(?:table|html|body|tr|td|th|div|span|br|img|p|thead|tbody)\b[^>]*>", re.I
)
HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s")
ENV_RE = re.compile(r"\\(begin|end)\s*\{([^{}]+)\}")
LEFT_RE = re.compile(r"\\left(?![A-Za-z])")
RIGHT_RE = re.compile(r"\\right(?![A-Za-z])")


def _strip_fences(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and FENCE_LINE_RE.match(lines[0]):
        lines = lines[1:]
    if lines and FENCE_LINE_RE.match(lines[-1]):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def strip_math_delimiters(text: str) -> str:
    """Remove math delimiters anywhere in the string (presentation only)."""
    s = text.replace("$$", " ")
    s = re.sub(r"\\\(|\\\)|\\\[|\\\]", " ", s)
    s = s.replace("$", " ")
    return s


def clean_formula_inner(text: str) -> str:
    """Strip fences/delimiters/outer whitespace from one formula candidate."""
    s = _strip_fences(text or "").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2]
    elif s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2]
    elif s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1]
    s = strip_math_delimiters(s)
    return s.strip()


def extract_formula_blocks(text: str) -> list[str]:
    """All top-level formula blocks (display delimiters first, then inline)."""
    s = _strip_fences(text or "")
    for rx in DISPLAY_RES:
        found = [m.group(1).strip() for m in rx.finditer(s) if m.group(1).strip()]
        if found:
            return found
    found = [m.group(1).strip() for m in SINGLE_DOLLAR_RE.finditer(s) if m.group(1).strip()]
    return found


def _looks_like_bare_formula(text: str) -> bool:
    s = clean_formula_inner(text)
    if not s or len(s) > 4000:
        return False
    if HTML_TAG_RE.search(s) or HEADING_RE.search(s):
        return False
    indicators = ("\\", "^", "_", "{", "}", "=", "+", "-", "/", "<", ">")
    if not any(tok in s for tok in indicators):
        return False
    # Prose with an "=" (e.g. "the formula is x=1") is not bare LaTeX.
    words = re.findall(r"[A-Za-z]{2,}", s)
    if "\\" not in s and len(words) >= 3:
        return False
    return True


def extract_formula_candidate(text: str, reference: str | None = None) -> str | None:
    """Pick the formula in a raw model response.

    - one block -> it;
    - multiple blocks -> block closest to ``reference`` (if supplied), else
      ``None`` (ambiguous, never guess);
    - no delimiters -> accept bare LaTeX-ish text when reference supplies the
      target; reject prose-like responses.
    """
    raw = text or ""
    blocks = extract_formula_blocks(raw)
    if not blocks:
        if reference is not None and _looks_like_bare_formula(raw):
            return clean_formula_inner(raw)
        return None
    if len(blocks) == 1:
        return clean_formula_inner(blocks[0])
    if reference is not None:
        ref_c = canonical_formula(reference)
        if ref_c:
            return clean_formula_inner(
                min(blocks, key=lambda b: metrics.edit_distance(ref_c, canonical_formula(b)))
            )
    return None


def canonical_formula(text: str) -> str:
    """Whitespace/dialect-insensitive canonical form for view comparison."""
    s = clean_formula_inner(text)
    # Presentation-level command equivalences (passes that render the same).
    # \text{CJK} vs bare CJK and \% vs % are visual no-ops under the CDM renderer.
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|textrm|textnormal|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\%", "%")
    s = re.sub(r"\\[dt]frac(?![A-Za-z])", r"\\frac", s)
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|scriptstyle|scriptscriptstyle)(?![A-Za-z])", "", s)
    s = re.sub(r"\\(?:big|Big|bigg|Bigg)[lr]?(?![A-Za-z])", "", s)
    s = re.sub(r"\\[,;:!]", "", s)
    s = re.sub(r"\\(?:quad|qquad|enspace|thinspace|medspace|thickspace)(?![A-Za-z])", "", s)
    s = s.replace("~", "")
    s = re.sub(r"\s+", "", s)
    # Additional presentation-only normalizations after whitespace removal:
    # style wrappers, operatorname equivalents, colon command, duplicated
    # braces.  These prevent cosmetic crop rewrites (\lim -> \operatorname*{lim},
    # \mathrm{ implies } -> \text{ implies }, \overline{{\partial}} -> ...).
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|bm)\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\operatorname\*?\{(lim|min|max|sup|inf|det|gcd|exp|log|ln|sin|cos|tan)\}", r"\\\1", s)
        s = re.sub(r"\{\{([^{}]*)\}\}", r"{\1}", s)
    s = s.replace(r"\colon", ":")
    # Nested empty script groups (e.g. \sigma_{_{\mathrm{Ek}}}) render the
    # same as a single script and are a common structured-prompt artifact.
    prev = None
    while prev != s:
        prev = s
        s = re.sub(
            r"([_^])\{([_^])\{((?:[^{}]|\{[^{}]*\})*)\}\}",
            r"\1{\3}",
            s,
        )
    # x_{1} == x_1 and a^{2} == a^2 (single-token sub/superscripts only;
    # never strip braces from command arguments like \frac{a}{b}).
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", s)
    return s


def canonical_edit_distance(a: str, b: str) -> float:
    ca, cb = canonical_formula(a), canonical_formula(b)
    if ca == cb:
        return 0.0
    denom = max(len(ca), len(cb))
    if denom == 0:
        return 0.0
    return metrics.edit_distance(ca, cb) / denom


def structural_validity(candidate: str) -> tuple[bool, str]:
    """Cheap mechanical LaTeX validity check (never proves correctness)."""
    s = clean_formula_inner(candidate)
    if not s:
        return False, "empty"
    if "```" in s:
        return False, "code_fence"
    if HTML_TAG_RE.search(s):
        return False, "html_markup"
    if HEADING_RE.search(s):
        return False, "markdown_heading"
    if len(s) > 20000:
        return False, "too_long"

    stack: list[int] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            # Skip the escaped character (handles \{ \} \\ \) without miscounting.
            i += 2
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if not stack:
                return False, "unbalanced_brace"
            stack.pop()
        i += 1
    if stack:
        return False, "unbalanced_brace"

    env_stack: list[str] = []
    for m in ENV_RE.finditer(s):
        action, name = m.group(1), m.group(2).strip()
        if action == "begin":
            env_stack.append(name)
        else:
            if not env_stack or env_stack[-1] != name:
                return False, f"mismatched_environment:{name}"
            env_stack.pop()
    if env_stack:
        return False, f"unclosed_environment:{env_stack[-1]}"

    if len(LEFT_RE.findall(s)) != len(RIGHT_RE.findall(s)):
        return False, "unbalanced_left_right"
    return True, "ok"
