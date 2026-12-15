"""Real-page corpus via arXiv list pages + PDF rendering (G1 mined slice v2).

The export.arxiv.org API rate-limits this egress IP (HTTP 429), while the
www list/abs/pdf endpoints respond normally. Per category we fetch
/list/<cat>/new and /list/<cat>/recent pages, parse paper ids+titles,
then per paper: fetch abs page for the license URI, download the PDF,
render <=N pages at 200dpi. Ledger appends per paper (resumable) with
arXiv id, title, categories, license URI, PDF sha256, page count.

Politeness: single-threaded, delays between requests, exponential backoff
on 429/503 (skip paper after retries, never abort the whole run).

Usage: ./run.sh python3 scripts/fetch_arxiv_list.py --max-papers 450
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = [
    "math.NA", "math.OC", "math.ST", "math.PR", "math.GT", "math.CO",
    "physics.comp-ph", "cond-mat.stat-mech", "quant-ph",
    "cs.LG", "cs.CL", "cs.CV", "cs.IR", "stat.ML", "stat.ME",
    "econ.EM", "q-fin.ST",
]
UA = {"User-Agent": "MajoranaOCR-G1/0.1 (local research corpus fetch)"}


def http_get(url: str, timeout: int = 120, retries: int = 4) -> bytes | None:
    delay = 20.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                print(f"HTTP {e.code} {url[:90]} (giving up)", flush=True)
                return None
            print(f"HTTP {e.code} {url[:90]} retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 300)
        except Exception as e:
            print(f"GET fail {url[:90]}: {type(e).__name__} (giving up)", flush=True)
            return None
    return None


def http_download(url: str, dest: Path) -> bool:
    delay = 20.0
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return dest.exists() and dest.stat().st_size > 10000
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                print(f"PDF HTTP {e.code} {url} (giving up)", flush=True)
                return False
            time.sleep(delay)
            delay = min(delay * 2, 300)
        except Exception as e:
            print(f"PDF fail {url}: {type(e).__name__}", flush=True)
            return False
    return False


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_list_page(html: str) -> list[tuple[str, str]]:
    """(arxiv_id, title) pairs from an arXiv listing page, in order."""
    out = []
    # Each entry: <dt>...href="/abs/ID"...</dt> <dd>...list-title...Title:</span> TITLE</div>
    chunks = re.split(r"<dt>", html)
    for chunk in chunks[1:]:
        m = re.search(r'href\s*=\s*"/abs/(\d{4}\.\d{4,5})"', chunk)
        if not m:
            continue
        t = re.search(r"list-title[^>]*>.*?</span>(.*?)</div>", chunk, re.S)
        title = ""
        if t:
            title = re.sub(r"<[^>]+>", " ", t.group(1))
            title = " ".join(title.split())
        out.append((m.group(1), title))
    return out


def fetch_license(arxiv_id: str) -> str:
    data = http_get(f"https://arxiv.org/abs/{arxiv_id}")
    if not data:
        return ""
    m = re.search(rb'abs-license"><a href="([^"]+)"', data, re.S)
    uri = m.group(1).decode() if m else ""
    return uri if uri.startswith("http") else ""


def render_pages(pdf: Path, out_dir: Path, dpi: int, max_pages: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("page-*.png"))
    if existing:
        return len(existing)
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), str(pdf), str(out_dir / "raw")],
        capture_output=True, timeout=600, check=True,
    )
    pages = sorted(out_dir.glob("raw-*.png"))
    if len(pages) > max_pages:
        idx = sorted({round(i * (len(pages) - 1) / (max_pages - 1)) for i in range(max_pages)})
        keep = [pages[i] for i in idx]
        for p in pages:
            if p not in keep:
                p.unlink()
    for i, p in enumerate(sorted(out_dir.glob("raw-*.png"))):
        p.rename(out_dir / f"page-{i:04d}.png")
    return len(sorted(out_dir.glob("page-*.png")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".project-data" / "datasets" / "arxiv-v0"))
    ap.add_argument("--max-papers", type=int, default=450)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-pages-per-paper", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.out)
    pdf_dir, pages_dir = out / "pdfs", out / "pages"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.jsonl"
    done: dict[str, dict] = {}
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["arxiv_id"]] = rec

    # Collect candidates category by category.
    candidates: list[tuple[str, str, str]] = []  # (id, title, category)
    seen: set[str] = set(done)
    for cat in CATEGORIES:
        # NOTE: arXiv list `show` only accepts preset sizes (25/50/100/250/...);
        # show=200 returns HTTP 400. Use 100.
        urls = [f"https://arxiv.org/list/{cat}/new?show=100"]
        urls += [f"https://arxiv.org/list/{cat}/recent?skip={s}&show=100" for s in (0, 100, 200)]
        for url in urls:
            data = http_get(url)
            time.sleep(2.0)
            if not data:
                continue
            for aid, title in parse_list_page(data.decode("utf-8", "replace")):
                if aid not in seen:
                    seen.add(aid)
                    candidates.append((aid, title, cat))
        print(f"[{cat}] candidates so far: {len(candidates)}", flush=True)
        if len(candidates) >= args.max_papers * 2:
            break
    candidates = candidates[: args.max_papers]
    print(f"fetching {len(candidates)} papers...", flush=True)

    n_ok = n_fail = n_pages = 0
    with open(ledger_path, "a", encoding="utf-8") as ledger:
        for aid, title, cat in candidates:
            if aid in done:
                n_ok += 1
                n_pages += done[aid].get("n_pages", 0)
                continue
            try:
                license_uri = fetch_license(aid)
                time.sleep(1.5)
                pdf = pdf_dir / f"{aid}.pdf"
                if not pdf.exists():
                    if not http_download(f"https://arxiv.org/pdf/{aid}", pdf):
                        n_fail += 1
                        print(f"SKIP {aid} pdf download failed", flush=True)
                        continue
                    time.sleep(1.0)
                n = render_pages(pdf, pages_dir / aid, args.dpi, args.max_pages_per_paper)
                rec = {
                    "arxiv_id": aid, "title": title, "categories": [cat],
                    "license": license_uri, "pdf_sha256": sha256_file(pdf),
                    "n_pages": n, "pages_dir": f"pages/{aid}",
                    "source_kind": "arxiv_pdf_render",
                }
                ledger.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ledger.flush()
                done[aid] = rec
                n_ok += 1
                n_pages += n
            except Exception as e:
                n_fail += 1
                print(f"FAIL {aid}: {type(e).__name__}: {e}", flush=True)
            if n_ok % 25 == 0 and n_ok:
                print(f"ok={n_ok} fail={n_fail} pages={n_pages}", flush=True)

    print(json.dumps({"papers_ok": n_ok, "papers_failed": n_fail, "total_pages": n_pages}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
