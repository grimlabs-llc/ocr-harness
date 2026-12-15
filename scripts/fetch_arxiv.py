"""Fetch a license-ledgered real-page corpus from arXiv (G1 mined slice).

Queries the arXiv API for recent papers in math/physics/CS/stat (table- and
formula-rich), downloads PDFs, renders pages to PNG at 200 dpi with
pdftoppm, and writes a provenance ledger (arXiv id, categories, license
URI when arXiv provides one, PDF sha256, page count). Pages are images for
ensemble labeling; no labels are taken from the PDFs themselves.

Polite rate limiting: >=1s between requests (arXiv asks 1 req/3s for API;
PDFs sequential with delay). Resumable: existing PDFs/renders are skipped.

Usage: ./run.sh python3 scripts/fetch_arxiv.py --max-papers 450
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

CATEGORIES = [
    "math.NA", "math.OC", "math.ST", "math.PR", "math.GT", "math.CO",
    "physics.comp-ph", "cond-mat.stat-mech", "quant-ph",
    "cs.LG", "cs.CL", "cs.CV", "cs.IR", "stat.ML", "stat.ME",
    "econ.EM", "q-fin.ST",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: int = 180, retries: int = 6) -> bytes:
    """GET with exponential backoff on 429/5xx (arXiv throttles aggressively)."""
    req = urllib.request.Request(url, headers={"User-Agent": "MajoranaOCR-G1/0.1 (research corpus fetch; contact: local research)"})
    delay = 5.0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            print(f"HTTP {e.code} on {url[:80]}... retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def api_query(categories: list[str], max_results: int) -> list[dict]:
    # Per-category queries (a single 17-category OR query invites 429s and
    # skews to whichever category dominates recency ordering).
    per_cat = max(10, max_results // max(1, len(categories)) + 10)
    papers: list[dict] = []
    seen: set[str] = set()
    for cat in categories:
        query = urllib.parse.quote(f"cat:{cat}", safe="")
        url = (
            "https://export.arxiv.org/api/query?"
            f"search_query={query}&start=0&max_results={per_cat}"
            "&sortBy=submittedDate&sortOrder=descending"
        )
        xml = http_get(url)
        time.sleep(3.0)
        root = ET.fromstring(xml)
        for entry in root.findall("atom:entry", NS):
            arxiv_id = entry.findtext("atom:id", namespaces=NS, default="").rsplit("/", 1)[-1]
            if not arxiv_id or arxiv_id in seen:
                continue
            seen.add(arxiv_id)
            title = " ".join((entry.findtext("atom:title", namespaces=NS, default="") or "").split())
            cats = [c.get("term") for c in entry.findall("atom:category", NS)]
            license_uri = entry.findtext("arxiv:license", namespaces=NS, default="") or ""
            pdf_url = ""
            for link in entry.findall("atom:link", NS):
                if link.get("rel") == "related" and link.get("type") == "application/pdf":
                    pdf_url = link.get("href", "")
            if pdf_url:
                papers.append({
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "categories": cats,
                    "license": license_uri,
                    "pdf_url": pdf_url,
                })
    return papers[:max_results]


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "MajoranaOCR-G1/0.1 (research corpus fetch; contact: local research)"})
    delay = 5.0
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            print(f"PDF HTTP {e.code} {url[-40:]} retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay *= 2


def render_pages(pdf: Path, out_dir: Path, dpi: int, max_pages: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.png"))
    if existing:
        return len(existing)
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), str(pdf), str(out_dir / "page")],
        capture_output=True, timeout=600, check=True,
    )
    pages = sorted(out_dir.glob("*.png"))
    if len(pages) > max_pages:
        # evenly spaced subsample, rename sequentially
        keep = [pages[round(i * (len(pages) - 1) / (max_pages - 1))] for i in range(max_pages)] if max_pages > 1 else pages[:1]
        keep_set = set(keep)
        for p in pages:
            if p not in keep_set:
                p.unlink()
        for i, p in enumerate(sorted(out_dir.glob("*.png"))):
            p.rename(out_dir / f"page-{i:04d}.png")
        pages = sorted(out_dir.glob("*.png"))
    else:
        for i, p in enumerate(pages):
            p.rename(out_dir / f"page-{i:04d}.png")
        pages = sorted(out_dir.glob("*.png"))
    return len(pages)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".project-data" / "datasets" / "arxiv-v0"))
    ap.add_argument("--max-papers", type=int, default=450)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-pages-per-paper", type=int, default=20)
    ap.add_argument("--delay-s", type=float, default=3.0)
    args = ap.parse_args()

    out = Path(args.out)
    pdf_dir = out / "pdfs"
    pages_dir = out / "pages"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.jsonl"
    done: dict[str, dict] = {}
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["arxiv_id"]] = rec

    print(f"querying arXiv API for up to {args.max_papers} papers...")
    papers = api_query(CATEGORIES, args.max_papers)
    print(f"api returned {len(papers)} papers")
    time.sleep(args.delay_s)

    n_ok = n_fail = n_pages_total = 0
    with open(ledger_path, "a", encoding="utf-8") as ledger:
        for i, paper in enumerate(papers):
            aid = paper["arxiv_id"]
            if aid in done:
                n_ok += 1
                n_pages_total += done[aid].get("n_pages", 0)
                continue
            pdf = pdf_dir / f"{aid}.pdf"
            try:
                if not pdf.exists():
                    download(paper["pdf_url"], pdf)
                    time.sleep(1.0)
                n_pages = render_pages(pdf, pages_dir / aid, args.dpi, args.max_pages_per_paper)
                rec = {
                    **paper,
                    "pdf_sha256": sha256_file(pdf),
                    "n_pages": n_pages,
                    "pages_dir": f"pages/{aid}",
                    "source_kind": "arxiv_pdf_render",
                }
                ledger.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ledger.flush()
                n_ok += 1
                n_pages_total += n_pages
            except Exception as e:
                n_fail += 1
                print(f"FAIL {aid}: {type(e).__name__}: {e}", flush=True)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(papers)} ok={n_ok} fail={n_fail} pages={n_pages_total}", flush=True)
            time.sleep(args.delay_s)

    print(json.dumps({"papers_ok": n_ok, "papers_failed": n_fail, "total_pages": n_pages_total}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
