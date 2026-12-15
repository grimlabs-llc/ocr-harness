"""OvisOCR3 harness v0.5 — evidence-gated test-time repair.

The base model alone stays untouched unless independent views agree on a
repair.  Pipeline (each stage receipted; the pass-1 markdown is always the
baseline and every splice is an exact block-span replacement):

  S0 deskew      conservative skew rescue (majorana_ocr.deskew v2)
  S1 markdown    full-page document_markdown pass (vLLM, base recipe)
  S2 structured  full-page document_structured pass -> elements with boxes
  S3 model       parse markdown blocks + structured elements, align them in
                 reading order, crop disputed formulas/tables at native res
  S4 evidence    dual crop views per element (formulas: formula_recognition
                 + document_markdown; tables: document_markdown +
                 document_structured), optional independent verifier model;
                 candidates voted by content clusters with source weights
                 (harness_policy).  Same-model render-cycle guessing is gone.
  S5 finalize    apply accepted replacements in place + baseline-identical
                 postprocessing -> predictions/*.md

Replacement gates (harness_policy):
  - invalid LaTeX / unparseable HTML candidates can never win;
  - a challenger cluster must beat the baseline cluster by margin 0.25 and
    contain region-view support (a single crop view cannot overturn two
    agreeing full-page views; two agreeing crop views can);
  - table challengers that shrink columns/cells relative to a valid baseline
    are rejected (truncated-crop guard);
  - canonical no-op differences (delimiters/whitespace/dialect) never splice.

Gate protocol: same 331-page subset + official scorer vs base 96.2362.
All model calls go through scripts/label_pages.py (vLLM, .venv python).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from PIL import Image, ImageOps  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

from majorana_ocr import (  # noqa: E402
    blocks,
    deskew,
    figures,
    formularecon,
    harness_policy,
    tablecheck,
    tableotsl,
    tablerecon,
    textcheck,
    textrecon,
)
from majorana_ocr.harness_policy import Candidate  # noqa: E402

HARNESS_VERSION = "0.5.1"
BASE_MODEL = ROOT / ".project-data/models/OvisOCR3-5836ee09"
VENV_PY = ROOT / ".venv/bin/python"
MAX_PIXELS_PAGE = 2880 * 2880
MAX_PIXELS_CROP = 2880 * 2880
MAX_TOKENS_MARKDOWN = 16384
MAX_TOKENS_FORMULA = 1024
MAX_TOKENS_TABLE = 8192
MAX_TOKENS_TEXT = 2048
FORMULA_ALIGN_MIN = 0.80


# --------------------------------------------------------------------------
# Stage helpers
# --------------------------------------------------------------------------

def run_label(
    name: str,
    manifest: Path,
    out_dir: Path,
    prompt_file: Path | None,
    max_pixels: int,
    max_tokens: int,
    log_path: Path,
    *,
    model_dir: Path = BASE_MODEL,
    prompt: str | None = None,
    dry_run: bool = False,
    engine: str = "vllm",
    device: str = "auto",
    dtype: str = "auto",
    threads: int = 0,
    min_pixels: int = 448 * 448,
    worker_python: str | None = None,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int | None = None,
    trust_remote_code: bool = False,
) -> dict:
    """Run scripts/label_pages.py (vLLM) for one stage; skip if complete."""
    if dry_run:
        print(
            f"[dry-run][{name}] model={model_dir.name} manifest={manifest} "
            f"out={out_dir} prompt={prompt_file or prompt!r}",
            flush=True,
        )
        return {"dry_run": True}

    if _outputs_complete(manifest, out_dir):
        print(f"[{name}] outputs complete; skipping", flush=True)
        receipt_path = out_dir / "receipt.json"
        if receipt_path.exists():
            return json.loads(receipt_path.read_text(encoding="utf-8"))
        return {"skipped": True, "out": str(out_dir)}

    if worker_python:
        py = worker_python
    elif engine == "transformers":
        # Qwen3.5 needs the host transformers 5.x runtime (the vLLM venv pins
        # transformers 4.57, which cannot load qwen3_5).
        py = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    else:
        py = str(VENV_PY)
    cmd = [
        str(py), str(ROOT / "scripts/label_pages.py"),
        "--model-dir", str(model_dir),
        "--manifest", str(manifest), "--images-root", str(ROOT),
        "--out", str(out_dir), "--engine", engine,
        "--enable-thinking",
        "--min-pixels", str(min_pixels),
        "--max-pixels", str(max_pixels), "--max-tokens", str(max_tokens),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
    ]
    if max_model_len:
        cmd += ["--max-model-len", str(max_model_len)]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if engine == "vllm":
        cmd += ["--chunk-size", "16", "--max-num-batched-tokens", "4096", "--max-num-seqs", "8"]
    else:
        cmd += ["--device", device, "--dtype", dtype, "--threads", str(threads)]
    if prompt_file is not None:
        cmd += ["--prompt-file", str(prompt_file)]
    elif prompt is not None:
        cmd += ["--prompt", str(prompt)]
    print(f"[{name}] {' '.join(cmd[2:5])} engine={engine} prompts={prompt_file or prompt!r}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"label stage {name} failed (see {log_path})")
    receipt_path = out_dir / "receipt.json"
    return json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}


def _outputs_complete(manifest: Path, out_dir: Path) -> bool:
    if not manifest.exists() or not out_dir.exists():
        return False
    ids = [
        json.loads(line)["page_id"]
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not ids:
        return True
    raw = out_dir / "raw"
    return all((raw / f"{pid}.md").exists() for pid in ids)


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_pages(gt_json: Path, images_dir: Path, limit: int | None = None) -> list[dict]:
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    pages = []
    for p in gt:
        rel = p["page_info"]["image_path"]
        pages.append({"page_id": Path(rel).stem, "image_path": str((images_dir / rel).resolve())})
    return pages[:limit] if limit else pages


def stage_deskew(pages: list[dict], work: Path) -> tuple[list[dict], list[dict]]:
    pre_dir = work / "pre"
    pre_dir.mkdir(parents=True, exist_ok=True)

    def one(page):
        img = Image.open(page["image_path"]).convert("RGB")
        out, receipt = deskew.deskew_image(img)
        if receipt["applied"]:
            dest = pre_dir / f"{page['page_id']}.png"
            out.save(dest)
            return {"page_id": page["page_id"], "image_path": str(dest.resolve())}, receipt
        return page, receipt

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for page_out, receipt in ex.map(one, pages):
            results.append((page_out, receipt))
    receipts = [r for _, r in results]
    return [p for p, _ in results], receipts


def crop_element(
    img: Image.Image,
    bbox: list[int],
    pad: int | None = None,
    upscale_to: int = 1200,
    *,
    pad_frac: float = 0.05,
    pad_y_frac: float | None = None,
    white_border: int = 8,
) -> Image.Image:
    """Crop a [0,1000) element box with proportional padding + white border.

    ``pad`` preserves the original API (explicit pixels in both axes).  When
    omitted, padding is proportional to the element box so a small formula
    does not drag in neighbouring text lines while tall tables still get
    breathing room.  Crops are upscaled only when narrower than
    ``upscale_to`` (never downscaled).
    """
    x1, y1, x2, y2 = figures.bbox1000_to_pixels(bbox, img.width, img.height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"degenerate bbox {bbox}")
    bw, bh = x2 - x1, y2 - y1
    if pad is not None:
        px = py = int(pad)
    else:
        px = max(4, int(round(pad_frac * bw)))
        py_frac = pad_y_frac if pad_y_frac is not None else pad_frac
        py = max(4, int(round(py_frac * bh)))
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(img.width, x2 + px), min(img.height, y2 + py)
    crop = img.crop((cx1, cy1, cx2, cy2))
    if white_border:
        crop = ImageOps.expand(crop, border=white_border, fill="white")
    if crop.width > 0 and crop.width < upscale_to:
        f = min(3.0, upscale_to / crop.width)
        if f > 1.05:
            crop = crop.resize(
                (int(crop.width * f), int(crop.height * f)), Image.LANCZOS
            )
    return crop


def table_is_valid(html_text: str) -> bool:
    """Compatibility helper for diagnostic scripts (coarse validity)."""
    return tablecheck.table_is_valid(html_text)


def _safe_crop(img: Image.Image, bbox: list[int], **kwargs) -> Image.Image | None:
    try:
        return crop_element(img, bbox, **kwargs)
    except Exception:
        return None


def _safe_masked_crop(img: Image.Image, bbox: list[int]) -> Image.Image | None:
    """Exact bbox crop: pixels outside the structured box are painted white."""
    try:
        x1, y1, x2, y2 = figures.bbox1000_to_pixels(bbox, img.width, img.height)
        if x2 <= x1 or y2 <= y1:
            return None
        px = max(1, int(round(0.01 * (x2 - x1))))
        py = max(1, int(round(0.01 * (y2 - y1))))
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(img.width, x2 + px), min(img.height, y2 + py)
        crop = img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
        mask = Image.new("L", crop.size, 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mask).rectangle(
            [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], fill=255
        )
        white = Image.new("RGB", crop.size, (255, 255, 255))
        crop = Image.composite(crop, white, mask)
        return ImageOps.expand(crop, border=8, fill="white")
    except Exception:
        return None


def _structured_table_candidate(raw: str) -> str:
    """From a structured JSON crop response, return the table HTML content."""
    try:
        els = blocks.parse_structured_output(raw)
        tables = [
            str(e.get("content") or "")
            for e in els
            if str(e.get("category")) == "table"
        ]
        tables = [t for t in tables if t.strip()]
        if tables:
            return max(tables, key=len)
    except Exception:
        pass
    return raw


def _table_html_from_raw(raw: str | None) -> str | None:
    """Extract table HTML from a raw model response (HTML or OTSL)."""
    if raw is None:
        return None
    html = tablecheck.extract_table_html(raw)
    if html:
        return html
    if "<fcel>" in raw or "<nl>" in raw:
        html = tableotsl.otsl_to_html(raw)
        return html or None
    return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None



def _prompt_arg(prompt_literal: str | None, prompt_file: Path) -> tuple[Path | None, str | None]:
    """Return (prompt_file, prompt) for run_label from an override or file."""
    if prompt_literal is not None:
        return None, prompt_literal
    return prompt_file, None

# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt-json", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--skip-deskew", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="optional page limit for smoke runs")
    ap.add_argument("--engine", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--worker-python", default=None,
                    help="override python for label_pages (default: .venv for vllm, /usr/bin/python3 for transformers)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--min-pixels", type=int, default=448 * 448,
                    help="minimum image tokens budget for full-page passes")
    ap.add_argument("--crop-min-pixels", type=int, default=256 * 256,
                    help="minimum image budget for crop passes (smaller avoids over-upscaling tiny formula crops)")
    ap.add_argument("--page-max-pixels", type=int, default=MAX_PIXELS_PAGE)
    ap.add_argument("--crop-max-pixels", type=int, default=MAX_PIXELS_CROP)
    ap.add_argument("--dry-run", action="store_true",
                    help="print full-page stages and exit without touching the model")
    ap.add_argument("--prepare-only", action="store_true",
                    help="reuse existing pass1/structured raw outputs, build crops+manifests, skip model stages")
    ap.add_argument("--selection-only", action="store_true",
                    help="offline replay: reuse cached pass1/structured/crop raw outputs, skip all model stages, rerun only S5 selection")
    ap.add_argument("--replay-out", default=None,
                    help="output directory for selection-only artifacts (default: --work)")
    ap.add_argument("--enable-text-repair", action="store_true",
                    help="enable legacy text-paragraph crop repair (disabled by default: full-suite eval showed text regressions)")
    ap.add_argument("--enable-text-harness", action="store_true",
                    help="enable harness v0.5 text postprocessing (style normalization, fragmented-list reflow, alt-page candidate, masked text verifier)")
    ap.add_argument("--alt-pred-dir", default=None,
                    help="directory of alternate-base full-page markdown predictions for the completeness gate")
    ap.add_argument("--text-verifier-model-dir", default=None,
                    help="optional independent model dir for masked text-crop verification")
    ap.add_argument("--text-verifier-prompt", default="OCR:",
                    help="literal prompt for the masked text verifier (default: OCR:)")
    ap.add_argument("--verifier-model-dir", default=None,
                    help="optional independent local model dir for crop verification")
    ap.add_argument("--verifier-prompt-file", default=None)
    ap.add_argument("--verifier-prompt", default=None)
    ap.add_argument("--base-model-dir", default=None,
                    help="override the base model directory used by page/crop stages")
    ap.add_argument("--formula-crop-prompt", default=None,
                    help="literal prompt for the first formula crop view (default: prompt file)")
    ap.add_argument("--formula-crop-md-prompt", default=None,
                    help="literal prompt for the second formula crop view (default: document_markdown prompt file)")
    ap.add_argument("--table-crop-prompt", default=None,
                    help="literal prompt for the first table crop view (default: document_markdown prompt file)")
    ap.add_argument("--table-crop-struct-prompt", default=None,
                    help="literal prompt for the second table crop view (default: document_structured prompt file)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="pass trust_remote_code to label_pages (e.g. PaddleOCR-VL base)")
    args = ap.parse_args()
    if args.selection_only and args.prepare_only:
        ap.error("--selection-only and --prepare-only are mutually exclusive")
    label_opts = dict(
        engine=args.engine, device=args.device, dtype=args.dtype,
        threads=args.threads, min_pixels=args.min_pixels,
        worker_python=args.worker_python,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code,
    )
    crop_label_opts = dict(label_opts, min_pixels=args.crop_min_pixels)
    base_model = Path(args.base_model_dir) if args.base_model_dir else BASE_MODEL

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.replay_out) if (args.selection_only and args.replay_out) else work
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = load_pages(Path(args.gt_json), Path(args.images_dir), args.limit)
    print(f"pages: {len(pages)}", flush=True)
    summary: dict = {"harness": f"v{HARNESS_VERSION}", "pages": len(pages),
                     "base_model": str(base_model)}
    if args.selection_only:
        summary["selection_only"] = True
        summary["replay_out"] = str(out_dir.resolve())
    page_errors: list[dict] = []

    # S0 deskew (prepare-only/selection-only reuse existing raws, which match the original images)
    if args.skip_deskew or args.dry_run or args.prepare_only or args.selection_only:
        eff_pages = pages
        summary["deskew_applied"] = 0
        if args.skip_deskew:
            (work / "deskew-receipts.json").write_text("[]\n", encoding="utf-8")
    else:
        eff_pages, receipts = stage_deskew(pages, work)
        summary["deskew_applied"] = sum(1 for r in receipts if r["applied"])
        (work / "deskew-receipts.json").write_text(
            json.dumps(receipts, indent=2), encoding="utf-8"
        )
    if not args.dry_run and not args.prepare_only and not args.selection_only:
        print(f"S0 deskew applied: {summary['deskew_applied']}", flush=True)

    eff_manifest = work / "eff-pages.jsonl"
    if not args.selection_only:
        write_manifest(eff_manifest, eff_pages)

    # S1 + S2 full-page passes
    if args.dry_run:
        run_label(
            "pass1-markdown", eff_manifest, work / "pass1",
            ROOT / "prompts/document_markdown.txt",
            args.page_max_pixels, MAX_TOKENS_MARKDOWN, work / "pass1.log",
            dry_run=True,
        **label_opts,
        )
        run_label(
            "structured", eff_manifest, work / "structured",
            ROOT / "prompts/document_structured.txt",
            args.page_max_pixels, MAX_TOKENS_MARKDOWN, work / "structured.log",
            dry_run=True,
        **label_opts,
        )
        print("[dry-run] crop OCR stages will run after full-page passes exist", flush=True)
        summary["dry_run"] = True
        (work / "harness-receipt.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return 0
    if not args.prepare_only and not args.selection_only:
        run_label(
            "pass1-markdown", eff_manifest, work / "pass1",
            ROOT / "prompts/document_markdown.txt",
            args.page_max_pixels, MAX_TOKENS_MARKDOWN, work / "pass1.log",
            model_dir=base_model,
        **label_opts,
        )
        run_label(
            "structured", eff_manifest, work / "structured",
            ROOT / "prompts/document_structured.txt",
            args.page_max_pixels, MAX_TOKENS_MARKDOWN, work / "structured.log",
            model_dir=base_model,
        **label_opts,
        )

    # S3 build aligned slots + crops
    crops_dir = work / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    masked_dir = work / "text-crops-masked"
    masked_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    items_reused = False
    if args.selection_only and (work / "items.json").exists():
        try:
            cached_items = json.loads(
                (work / "items.json").read_text(encoding="utf-8")
            )
        except Exception:
            cached_items = []
        has_text = any(i.get("kind") == "text" for i in cached_items)
        enable_text = args.enable_text_repair or args.enable_text_harness
        if cached_items and (not enable_text or has_text):
            # Fast replay: reuse slot metadata verbatim; filter text slots when
            # text harnesses are disabled so a replay mirrors the original mode.
            items = [
                i for i in cached_items
                if enable_text or i.get("kind") != "text"
            ]
            items_reused = True
            summary["reused_items_json"] = True
    formula_rows: list[dict] = []
    table_rows: list[dict] = []
    text_rows: list[dict] = []
    text_masked_rows: list[dict] = []

    for p in ([] if items_reused else eff_pages):
        pid = p["page_id"]
        md = _read_text(work / "pass1/raw" / f"{pid}.md")
        if md is None:
            page_errors.append({"page_id": pid, "stage": "pass1", "error": "missing raw output"})
            continue
        st_raw = _read_text(work / "structured/raw" / f"{pid}.md")
        elements: list[dict] = []
        if st_raw is None:
            page_errors.append({"page_id": pid, "stage": "structured", "error": "missing raw output"})
        else:
            try:
                elements = blocks.parse_structured_output(st_raw)
            except Exception as e:  # malformed JSON is a receipted skip, not a silent fix
                page_errors.append({"page_id": pid, "stage": "structured", "error": str(e)})
        md_blocks = blocks.parse_markdown_blocks(md)
        aligned = blocks.align_block_elements(md_blocks, elements)
        if not aligned.slots:
            continue
        img: Image.Image | None = None
        f_idx = 0
        t_idx = 0
        x_idx = 0
        for slot in aligned.slots:
            if slot.kind == blocks.FORMULA_KIND:
                item_id = f"{pid}__f{f_idx}"
                f_idx += 1
                item = {
                    "item_id": item_id,
                    "page_id": pid,
                    "kind": "formula",
                    "block_start": slot.block.start,
                    "block_end": slot.block.end,
                    "block_raw": slot.block.raw,
                    "block_inner": slot.block.content,
                    "struct_content": (
                        str(slot.element.get("content") or "")
                        if slot.element is not None else None
                    ),
                    "bbox": slot.element.get("bbox") if slot.element else None,
                    "align_similarity": slot.similarity,
                    "has_crop": False,
                }
                formula_eligible = (
                    slot.element is not None
                    and item["bbox"] is not None
                    and (slot.similarity is None or slot.similarity >= FORMULA_ALIGN_MIN)
                )
                item["eligible"] = formula_eligible
                if formula_eligible:
                    dest = crops_dir / f"{item_id}.png"
                    if args.selection_only and dest.exists():
                        formula_rows.append(
                            {"page_id": item_id, "image_path": str(dest.resolve())}
                        )
                        item["has_crop"] = True
                        item["crop_path"] = str(dest.resolve())
                    else:
                        if img is None:
                            img = Image.open(p["image_path"]).convert("RGB")
                        crop = _safe_crop(
                            img, item["bbox"], upscale_to=1200,
                            pad_frac=0.06, pad_y_frac=0.16,
                        )
                        if crop is not None:
                            crop.save(dest)
                            formula_rows.append(
                                {"page_id": item_id, "image_path": str(dest.resolve())}
                            )
                            item["has_crop"] = True
                            item["crop_path"] = str(dest.resolve())
                items.append(item)
            elif slot.kind == blocks.TABLE_KIND:
                item_id = f"{pid}__t{t_idx}"
                t_idx += 1
                item = {
                    "item_id": item_id,
                    "page_id": pid,
                    "kind": "table",
                    "block_start": slot.block.start,
                    "block_end": slot.block.end,
                    "block_raw": slot.block.raw,
                    "block_inner": slot.block.content,
                    "struct_content": (
                        str(slot.element.get("content") or "")
                        if slot.element is not None else None
                    ),
                    "bbox": slot.element.get("bbox") if slot.element else None,
                    "align_similarity": slot.similarity,
                    "has_crop": False,
                }
                if slot.element is not None and item["bbox"] is not None:
                    dest = crops_dir / f"{item_id}.png"
                    if args.selection_only and dest.exists():
                        table_rows.append(
                            {"page_id": item_id, "image_path": str(dest.resolve())}
                        )
                        item["has_crop"] = True
                        item["crop_path"] = str(dest.resolve())
                    else:
                        if img is None:
                            img = Image.open(p["image_path"]).convert("RGB")
                        crop = _safe_crop(
                            img, item["bbox"], upscale_to=1400,
                            pad_frac=0.025, pad_y_frac=0.045,
                        )
                        if crop is not None:
                            crop.save(dest)
                            table_rows.append(
                                {"page_id": item_id, "image_path": str(dest.resolve())}
                            )
                            item["has_crop"] = True
                            item["crop_path"] = str(dest.resolve())
                items.append(item)
            elif slot.kind == blocks.TEXT_KIND and (args.enable_text_repair or args.enable_text_harness):
                item_id = f"{pid}__x{x_idx}"
                x_idx += 1
                base_sig = textcheck.signature(slot.block.content)
                eligible = (
                    slot.element is not None
                    and slot.similarity is not None
                    and slot.similarity >= 0.55
                    and len(base_sig) >= 4
                    and not slot.block.content.lstrip().startswith("#")
                )
                item = {
                    "item_id": item_id,
                    "page_id": pid,
                    "kind": "text",
                    "block_start": slot.block.start,
                    "block_end": slot.block.end,
                    "block_raw": slot.block.raw,
                    "block_inner": slot.block.content,
                    "struct_content": (
                        str(slot.element.get("content") or "")
                        if slot.element is not None else None
                    ),
                    "bbox": slot.element.get("bbox") if slot.element else None,
                    "align_similarity": slot.similarity,
                    "eligible": eligible,
                    "has_crop": False,
                }
                if eligible and item["bbox"] is not None:
                    dest = crops_dir / f"{item_id}.png"
                    if args.selection_only and dest.exists():
                        text_rows.append(
                            {"page_id": item_id, "image_path": str(dest.resolve())}
                        )
                        item["has_crop"] = True
                        item["crop_path"] = str(dest.resolve())
                    elif args.enable_text_repair and not args.enable_text_harness:
                        if img is None:
                            img = Image.open(p["image_path"]).convert("RGB")
                        crop = _safe_crop(
                            img, item["bbox"], upscale_to=0,
                            pad_frac=0.03, pad_y_frac=0.12, white_border=8,
                        )
                        if crop is not None:
                            crop.save(dest)
                            text_rows.append(
                                {"page_id": item_id, "image_path": str(dest.resolve())}
                            )
                            item["has_crop"] = True
                            item["crop_path"] = str(dest.resolve())
                    if args.enable_text_harness:
                        masked_dest = masked_dir / f"{item_id}.png"
                        if not (args.selection_only and masked_dest.exists()):
                            if img is None:
                                img = Image.open(p["image_path"]).convert("RGB")
                            crop = _safe_masked_crop(img, item["bbox"])
                            if crop is not None:
                                crop.save(masked_dest)
                        if masked_dest.exists():
                            text_masked_rows.append(
                                {"page_id": item_id, "image_path": str(masked_dest.resolve())}
                            )
                            item["has_masked_crop"] = True
                            item["masked_crop_path"] = str(masked_dest.resolve())
                items.append(item)

    summary["formula_slots"] = sum(1 for i in items if i["kind"] == "formula")
    summary["table_slots"] = sum(1 for i in items if i["kind"] == "table")
    summary["text_slots"] = sum(1 for i in items if i["kind"] == "text")
    summary["formula_crops"] = len(formula_rows)
    summary["table_crops"] = len(table_rows)
    summary["text_crops"] = len(text_rows)
    summary["text_masked_crops"] = len(text_masked_rows)
    print(
        f"S3 slots: formulas={summary['formula_slots']} "
        f"(crops {len(formula_rows)}), tables={summary['table_slots']} "
        f"(crops {len(table_rows)}), texts={summary['text_slots']} "
        f"(crops {len(text_rows)})",
        flush=True,
    )

    if args.selection_only:
        fm = tm = xm = None
        (out_dir / "items.json").write_text(
            json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        fm = work / "formula-crops.jsonl" if formula_rows else None
        tm = work / "table-crops.jsonl" if table_rows else None
        xm = work / "text-crops.jsonl" if text_rows else None
        if fm is not None:
            write_manifest(fm, formula_rows)
        if tm is not None:
            write_manifest(tm, table_rows)
        if xm is not None:
            write_manifest(xm, text_rows)
        if text_masked_rows:
            write_manifest(work / "text-crops-masked.jsonl", text_masked_rows)
        # Save prepared item metadata for audit / resumption.
        (work / "items.json").write_text(
            json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    summary["page_errors"] = page_errors

    if args.prepare_only:
        if fm is not None:
            run_label(
                "formula-crops-formula", fm, work / "formula-crops-label",
                ROOT / "prompts/formula_recognition.txt",
                args.crop_max_pixels, MAX_TOKENS_FORMULA, work / "formula-crops.log",
                dry_run=True,
        **crop_label_opts,
            )
            run_label(
                "formula-crops-markdown", fm, work / "formula-crops-md-label",
                ROOT / "prompts/document_markdown.txt",
                args.crop_max_pixels, MAX_TOKENS_FORMULA, work / "formula-crops-md.log",
                dry_run=True,
        **crop_label_opts,
            )
        if tm is not None:
            run_label(
                "table-crops-markdown", tm, work / "table-crops-label",
                ROOT / "prompts/document_markdown.txt",
                args.crop_max_pixels, MAX_TOKENS_TABLE, work / "table-crops.log",
                dry_run=True,
        **crop_label_opts,
            )
            run_label(
                "table-crops-structured", tm, work / "table-crops-struct-label",
                ROOT / "prompts/document_structured.txt",
                args.crop_max_pixels, MAX_TOKENS_TABLE, work / "table-crops-struct.log",
                dry_run=True,
        **crop_label_opts,
            )
        if xm is not None:
            run_label(
                "text-crops-markdown", xm, work / "text-crops-label",
                ROOT / "prompts/document_markdown.txt",
                args.crop_max_pixels, MAX_TOKENS_TEXT, work / "text-crops.log",
                dry_run=True,
        **crop_label_opts,
            )
            run_label(
                "text-crops-plain", xm, work / "text-crops-plain-label",
                ROOT / "prompts/plain_ocr.txt",
                args.crop_max_pixels, MAX_TOKENS_TEXT, work / "text-crops-plain.log",
                dry_run=True,
        **crop_label_opts,
            )
        if text_masked_rows and args.text_verifier_model_dir:
            tm2 = work / "text-crops-masked.jsonl"
            run_label(
                "verifier-text-masked", tm2,
                work / "verifier-text-masked-crops-label",
                None, args.crop_max_pixels, MAX_TOKENS_TEXT,
                work / "verifier-text-masked.log",
                prompt=str(args.text_verifier_prompt),
                dry_run=True,
            )
        summary["prepare_only"] = True
        (work / "harness-receipt.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    # S4 crop evidence stages
    if fm is not None:
        pf, pt = _prompt_arg(args.formula_crop_prompt, ROOT / "prompts/formula_recognition.txt")
        run_label(
            "formula-crops-formula", fm, work / "formula-crops-label",
            pf,
            args.crop_max_pixels, MAX_TOKENS_FORMULA, work / "formula-crops.log",
            model_dir=base_model, prompt=pt,
        **crop_label_opts,
        )
        pf, pt = _prompt_arg(args.formula_crop_md_prompt, ROOT / "prompts/document_markdown.txt")
        run_label(
            "formula-crops-markdown", fm, work / "formula-crops-md-label",
            pf,
            args.crop_max_pixels, MAX_TOKENS_FORMULA, work / "formula-crops-md.log",
            model_dir=base_model, prompt=pt,
        **crop_label_opts,
        )
    if tm is not None:
        pf, pt = _prompt_arg(args.table_crop_prompt, ROOT / "prompts/document_markdown.txt")
        run_label(
            "table-crops-markdown", tm, work / "table-crops-label",
            pf,
            args.crop_max_pixels, MAX_TOKENS_TABLE, work / "table-crops.log",
            model_dir=base_model, prompt=pt,
        **crop_label_opts,
        )
        pf, pt = _prompt_arg(args.table_crop_struct_prompt, ROOT / "prompts/document_structured.txt")
        run_label(
            "table-crops-structured", tm, work / "table-crops-struct-label",
            pf,
            args.crop_max_pixels, MAX_TOKENS_TABLE, work / "table-crops-struct.log",
            model_dir=base_model, prompt=pt,
        **crop_label_opts,
        )

    if xm is not None:
        run_label(
            "text-crops-markdown", xm, work / "text-crops-label",
            ROOT / "prompts/document_markdown.txt",
            args.crop_max_pixels, MAX_TOKENS_TEXT, work / "text-crops.log",
            model_dir=base_model,
            **crop_label_opts,
        )
        # Cascade: run the second (plain_ocr) view only for slots where the
        # first crop view disagrees with the baseline signature.  If the
        # first view already agrees with page_md, a lone differing second
        # view can never win (baseline cluster = page_md+crop_markdown).
        item_by_id = {it["item_id"]: it for it in items if it["kind"] == "text"}
        followup_rows = []
        for row in text_rows:
            iid = row["page_id"]
            raw = _read_text(work / "text-crops-label" / "raw" / f"{iid}.md")
            if raw is None:
                followup_rows.append(row)
                continue
            ok, _ = textcheck.looks_usable(raw)
            if not ok:
                followup_rows.append(row)
                continue
            base_sig = textcheck.signature(item_by_id[iid]["block_inner"])
            crop_sig = textcheck.signature(textcheck.clean_text(raw))
            if crop_sig != base_sig:
                followup_rows.append(row)
        summary["text_followup_crops"] = len(followup_rows)
        print(
            f"S4 text cascade: {len(text_rows)} first views -> "
            f"{len(followup_rows)} second views",
            flush=True,
        )
        if followup_rows:
            xm2 = work / "text-crops-followup.jsonl"
            write_manifest(xm2, followup_rows)
            run_label(
                "text-crops-plain", xm2, work / "text-crops-plain-label",
                ROOT / "prompts/plain_ocr.txt",
                args.crop_max_pixels, MAX_TOKENS_TEXT, work / "text-crops-plain.log",
                model_dir=base_model,
                **crop_label_opts,
            )

    if (
        args.enable_text_harness
        and args.text_verifier_model_dir
        and not args.selection_only
    ):
        tm2 = work / "text-crops-masked.jsonl"
        if tm2.exists() and text_masked_rows:
            run_label(
                "verifier-text-masked", tm2,
                work / "verifier-text-masked-crops-label",
                None, args.crop_max_pixels, MAX_TOKENS_TEXT,
                work / "verifier-text-masked.log",
                model_dir=Path(args.text_verifier_model_dir),
                prompt=str(args.text_verifier_prompt),
                **crop_label_opts,
            )

    verifier_model = (
        None if args.selection_only
        else (Path(args.verifier_model_dir) if args.verifier_model_dir else None)
    )
    if verifier_model is not None:
        if not (args.verifier_prompt_file or args.verifier_prompt):
            raise SystemExit(
                "--verifier-model-dir requires --verifier-prompt-file or --verifier-prompt"
            )
        vp_file = Path(args.verifier_prompt_file) if args.verifier_prompt_file else None
        if formula_rows:
            run_label(
                "verifier-formula", fm,
                work / "verifier-formula-crops-label",
                vp_file, args.crop_max_pixels, MAX_TOKENS_FORMULA,
                work / "verifier-formula.log",
                model_dir=verifier_model, prompt=args.verifier_prompt,
        **crop_label_opts,
            )
        if table_rows:
            run_label(
                "verifier-table", tm,
                work / "verifier-table-crops-label",
                vp_file, args.crop_max_pixels, MAX_TOKENS_TABLE,
                work / "verifier-table.log",
                model_dir=verifier_model, prompt=args.verifier_prompt,
        **crop_label_opts,
            )
        if text_rows:
            run_label(
                "verifier-text", xm,
                work / "verifier-text-crops-label",
                vp_file, args.crop_max_pixels, MAX_TOKENS_TEXT,
                work / "verifier-text.log",
                model_dir=verifier_model, prompt=args.verifier_prompt,
        **crop_label_opts,
            )

    # S5 evidence-gated selection + in-place splice
    decisions: dict[str, dict] = {"formulas": {}, "tables": {}, "texts": {}}
    replacements_by_page: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    action_counts: dict[str, Counter] = {"formula": Counter(), "table": Counter(), "text": Counter()}
    reason_counts: dict[str, Counter] = {"formula": Counter(), "table": Counter(), "text": Counter()}
    n_formula_replaced = 0
    n_table_replaced = 0
    n_text_replaced = 0
    verifier_finish: dict[str, str] = {}
    for subdir in ("verifier-table-crops-label", "verifier-formula-crops-label"):
        verifier_receipt_path = work / subdir / "receipt.json"
        if not verifier_receipt_path.exists():
            continue
        try:
            vrec = json.loads(verifier_receipt_path.read_text(encoding="utf-8"))
            for p in vrec.get("pages", []):
                verifier_finish[str(p.get("page_id"))] = str(p.get("finish_reason"))
        except Exception:
            continue

    for item in items:
        iid = item["item_id"]
        if item["kind"] == "formula":
            if item.get("eligible", True) is False and not item.get("has_crop", False):
                pass  # still record keep below via normal policy (page views only)
            cands = [Candidate("page_md", item["block_inner"])]
            if item.get("struct_content") is not None:
                cands.append(Candidate("page_struct", item["struct_content"]))
            if item["has_crop"]:
                for src, outdir in (
                    ("crop_formula", work / "formula-crops-label" / "raw" / f"{iid}.md"),
                    ("crop_markdown", work / "formula-crops-md-label" / "raw" / f"{iid}.md"),
                ):
                    text = _read_text(outdir)
                    if text is not None:
                        cands.append(Candidate(src, text))
            decision = harness_policy.select_formula(cands)
            # Independent verifier stays out of the base v3 cluster vote; it can
            # only replace content through the evidence-gated override rules.
            verifier_raw = (
                _read_text(work / "verifier-formula-crops-label" / "raw" / f"{iid}.md")
                if item["has_crop"] else None
            )
            if verifier_raw is not None:
                override = formularecon.evaluate_formula_override(
                    decision,
                    verifier_raw=verifier_raw,
                    verifier_truncated=(verifier_finish.get(iid) == "length"),
                )
                if override.get("applied"):
                    decision["base_action"] = decision.get("action")
                    decision["base_reason"] = decision.get("reason")
                    decision["base_chosen_source"] = decision.get("chosen_source")
                    decision["action"] = "replace"
                    decision["reason"] = override["reason"]
                    decision["chosen_source"] = override["source"]
                    decision["chosen_inner"] = override["inner"]
                decision["formula_override"] = {
                    k: v for k, v in override.items() if k != "inner"
                }
            render_safe = formularecon.render_safe_formula(
                str(decision.get("chosen_inner") or "")
            )
            if render_safe.get("applied"):
                decision["render_safe"] = {
                    "applied": True,
                    "reason": render_safe["reason"],
                    "changes": render_safe["changes"],
                }
                if decision.get("action") != "replace":
                    decision["base_action"] = decision.get("action")
                    decision["base_reason"] = decision.get("reason")
                    decision["base_chosen_source"] = decision.get("chosen_source")
                    decision["action"] = "replace"
                    decision["reason"] = "render_safe_formula_rewrite"
                    decision["chosen_source"] = "render_safe"
                decision["chosen_inner"] = render_safe["inner"]
            decisions["formulas"][iid] = decision
            action_counts["formula"][decision["action"]] += 1
            reason_counts["formula"][decision["reason"]] += 1
            if decision["action"] == "replace" and decision["chosen_inner"]:
                replacements_by_page[item["page_id"]].append(
                    (
                        item["block_start"], item["block_end"],
                        blocks.render_formula_block(decision["chosen_inner"]),
                    )
                )
                n_formula_replaced += 1
        elif item["kind"] == "table":
            cands = [Candidate("page_md", item["block_raw"])]
            if item.get("struct_content") is not None:
                cands.append(Candidate("page_struct", item["struct_content"]))
            verifier_raw = None
            if item["has_crop"]:
                text = _read_text(work / "table-crops-label" / "raw" / f"{iid}.md")
                if text is not None:
                    cands.append(Candidate("crop_markdown", _table_html_from_raw(text) or text))
                raw_struct = _read_text(work / "table-crops-struct-label" / "raw" / f"{iid}.md")
                if raw_struct is not None:
                    struct_text = _structured_table_candidate(raw_struct)
                    cands.append(
                        Candidate("crop_structured", _table_html_from_raw(struct_text) or struct_text)
                    )
                verifier_raw = _read_text(
                    work / "verifier-table-crops-label" / "raw" / f"{iid}.md"
                )
            decision = harness_policy.select_table(cands)
            verifier_html = _table_html_from_raw(verifier_raw)
            if verifier_html is not None:
                stripped_raw = (verifier_raw or "").strip()
                verifier_truncated = (
                    verifier_finish.get(iid) == "length"
                    or (
                        ("<nl>" in stripped_raw or "<fcel>" in stripped_raw)
                        and not stripped_raw.endswith(("<nl>", "</table>"))
                    )
                )
                current_html = (
                    decision.get("chosen_html")
                    if decision.get("action") == "replace"
                    and decision.get("chosen_html")
                    else _table_html_from_raw(item["block_raw"])
                )
                base_htmls = {
                    c.source: _table_html_from_raw(c.raw) for c in cands
                }
                override = tablerecon.evaluate_verifier_override(
                    current_html,
                    base_htmls,
                    verifier_html,
                    verifier_truncated=verifier_truncated,
                )
                if override.get("applied"):
                    decision["base_action"] = decision.get("action")
                    decision["base_reason"] = decision.get("reason")
                    decision["base_chosen_source"] = decision.get("chosen_source")
                    decision["action"] = "replace"
                    decision["reason"] = override["reason"]
                    decision["chosen_source"] = "verifier"
                    decision["chosen_html"] = override["html"]
                decision["verifier_override"] = {
                    k: v for k, v in override.items() if k != "html"
                }
            decisions["tables"][iid] = decision
            action_counts["table"][decision["action"]] += 1
            reason_counts["table"][decision["reason"]] += 1
            if decision["action"] == "replace" and decision["chosen_html"]:
                replacements_by_page[item["page_id"]].append(
                    (item["block_start"], item["block_end"], decision["chosen_html"])
                )
                n_table_replaced += 1
        elif item["kind"] == "text":
            if not item.get("eligible", False):
                continue
            if args.enable_text_harness and not args.enable_text_repair:
                # v0.5 text harness: masked-crop verifier + strict override
                # rules are evaluated below when implemented; base text is
                # never replaced by legacy unguarded crop voting.
                decisions["texts"][iid] = {
                    "kind": "text",
                    "action": "keep",
                    "reason": "text_harness_base_kept",
                    "chosen_text": item.get("block_inner", ""),
                    "chosen_source": "page_md",
                    "candidates": [],
                }
                action_counts["text"]["keep"] += 1
                reason_counts["text"]["text_harness_base_kept"] += 1
                continue
            cands = [Candidate("page_md", item["block_inner"])]
            if item.get("struct_content") is not None:
                cands.append(Candidate("page_struct", item["struct_content"]))
            if item["has_crop"]:
                for src, outdir in (
                    ("crop_markdown", work / "text-crops-label" / "raw" / f"{iid}.md"),
                    ("crop_plain", work / "text-crops-plain-label" / "raw" / f"{iid}.md"),
                    ("verifier", work / "verifier-text-crops-label" / "raw" / f"{iid}.md"),
                ):
                    text = _read_text(outdir)
                    if text is not None:
                        cands.append(Candidate(src, text))
            decision = harness_policy.select_text(cands)
            decisions["texts"][iid] = decision
            action_counts["text"][decision["action"]] += 1
            reason_counts["text"][decision["reason"]] += 1
            if decision["action"] == "replace" and decision["chosen_text"]:
                replacements_by_page[item["page_id"]].append(
                    (item["block_start"], item["block_end"], decision["chosen_text"])
                )
                n_text_replaced += 1

    final_dir = out_dir / "predictions"
    final_dir.mkdir(parents=True, exist_ok=True)
    page_repairs: dict[str, dict] = {}
    text_postprocess: dict[str, dict] = {}
    alt_pages_swapped = 0
    text_norm_pages = 0
    text_reflow_pages = 0
    text_reflow_gaps = 0
    for p in eff_pages:
        pid = p["page_id"]
        md = _read_text(work / "pass1/raw" / f"{pid}.md")
        if md is None:
            continue
        repls = replacements_by_page.get(pid, [])
        if repls:
            md = blocks.apply_replacements(md, repls)
        st_raw = _read_text(work / "structured/raw" / f"{pid}.md")
        if st_raw is not None:
            try:
                st_elements = blocks.parse_structured_output(st_raw)
            except Exception:
                st_elements = []
            md, repair_rec = formularecon.repair_slotless_formula_lines(md, st_elements)
            if repair_rec.get("applied"):
                page_repairs[pid] = repair_rec
        if args.enable_text_harness:
            post_rec: dict = {}
            if args.alt_pred_dir:
                alt_md = _read_text(Path(args.alt_pred_dir) / f"{pid}.md")
                alt_rec = textrecon.select_alt_page_candidate(md, alt_md)
                if alt_rec.get("applied") and alt_md is not None:
                    md = alt_md
                    alt_pages_swapped += 1
                post_rec["alt_candidate"] = alt_rec
            md, n_norm = textrecon.normalize_markdown_text_blocks(md)
            if n_norm:
                text_norm_pages += 1
            md, reflow_rec = textrecon.reflow_fragmented_lists(md)
            if reflow_rec.get("applied"):
                text_reflow_pages += 1
                text_reflow_gaps += int(reflow_rec.get("gaps_joined", 0))
            post_rec["style_normalized_blocks"] = n_norm
            post_rec["reflow"] = reflow_rec
            text_postprocess[pid] = post_rec
        cleaned = figures.clean_truncated_repeats(figures.filter_image_blocks(md.strip()))
        (final_dir / f"{pid}.md").write_text(cleaned, encoding="utf-8")

    decisions["page_repairs"] = page_repairs
    decisions["text_postprocess"] = text_postprocess
    decisions_path = out_dir / "decisions.json"
    decisions_path.write_text(
        json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary["alt_pages_swapped"] = alt_pages_swapped
    summary["text_norm_pages"] = text_norm_pages
    summary["text_reflow_pages"] = text_reflow_pages
    summary["text_reflow_gaps"] = text_reflow_gaps
    summary["pages_formula_lines_repaired"] = len(page_repairs)
    summary["formula_lines_repaired"] = sum(
        int(r.get("n_converted", 0)) for r in page_repairs.values()
    )
    summary["formulas_replaced"] = n_formula_replaced
    summary["tables_replaced"] = n_table_replaced
    summary["texts_replaced"] = n_text_replaced
    summary["formula_actions"] = dict(action_counts["formula"])
    summary["table_actions"] = dict(action_counts["table"])
    summary["text_actions"] = dict(action_counts["text"])
    summary["formula_reasons"] = dict(reason_counts["formula"])
    summary["table_reasons"] = dict(reason_counts["table"])
    summary["text_reasons"] = dict(reason_counts["text"])
    summary["decisions_path"] = str(decisions_path.resolve())
    (out_dir / "harness-receipt.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
