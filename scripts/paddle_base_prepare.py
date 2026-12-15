#!/usr/bin/env python3
"""Prepare PaddleOCR-VL-1.8 base outputs (layout + region OCR) for the harness.

PaddleOCR-VL-1.8's HF checkpoint is an element-level recognizer; the official
page pipeline pairs it with PP-DocLayoutV4 (layout) and task prompts.  This
script reproduces that base pass into a harness work tree:

  stage layout   PP-DocLayoutV4 ONNX -> ordered layout JSON + per-task crop manifests
  stage ocr      PaddleOCR-VL-1.8 vLLM on crops: Formula Recognition:, Table Recognition:, OCR:
  stage assemble write work/pass1/raw/{pid}.md and work/structured/raw/{pid}.md
                 (JSON array of {bbox, category, content} like Ovis structured pass)

Run all (or one stage) through ./run.sh:

  ./run.sh python3 scripts/paddle_base_prepare.py \
    --gt-json .project-data/runs/g4-eval/subset_gt.json \
    --images-dir .project-data/datasets/omnidocbench/images \
    --work .project-data/runs/harness-v4-paddle18-base/work \
    --model-dir .project-data/models/PaddleOCR-VL-1.8-104b2c07 \
    --layout-model .project-data/models/PP-DocLayoutV4-onnx-70eac533/inference.onnx
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from majorana_ocr import latex, tablecheck, tableotsl  # noqa: E402
from paddle_layout import LayoutDetector, QUAD_CATEGORIES_SKIP  # noqa: E402

DEFAULT_MODEL = ROOT / ".project-data/models/PaddleOCR-VL-1.8-104b2c07"
DEFAULT_LAYOUT = ROOT / ".project-data/models/PP-DocLayoutV4-onnx-70eac533/inference.onnx"
TASK_PROMPTS = {
    "ocr": "OCR:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
}
TASK_MAX_TOKENS = {"ocr": 2048, "formula": 1024, "table": 4096}
TASK_CHUNK = {"ocr": 16, "formula": 8, "table": 4}
TASK_SEQS = {"ocr": 16, "formula": 8, "table": 4}


def load_pages(gt_json: Path, images_dir: Path, limit: int | None = None) -> list[dict]:
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    pages = []
    for p in gt:
        rel = p["page_info"]["image_path"]
        pages.append(json.loads(json.dumps({
            "page_id": Path(rel).stem,
            "image_path": str((images_dir / rel).resolve()),
            "width": p["page_info"].get("width"),
            "height": p["page_info"].get("height"),
        })))
    return pages[:limit] if limit else pages


def map_category(cat: str) -> str:
    if cat == "reference":
        return "reference_content"
    return cat


def task_for_category(cat: str) -> str:
    if cat == "display_formula":
        return "formula"
    if cat == "table":
        return "table"
    return "ocr"


def format_formula(raw: str) -> str:
    inner = latex.clean_formula_inner(raw)
    if not inner:
        return ""
    return f"$$ {inner} $$"


def format_table(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    if "<fcel>" in raw or "<nl>" in raw or "<ecel>" in raw or "<lcel>" in raw or "<ucel>" in raw:
        html = tableotsl.otsl_to_html(raw)
        if html:
            return html
    html = tablecheck.extract_table_html(raw)
    if html:
        return html
    return ""


def stage_layout(args, pages: list[dict]) -> None:
    work = Path(args.work)
    layout_dir = work / "base-layout"
    crops_dir = work / "base-crops"
    manifest_dir = work / "base-manifests"
    for d in (layout_dir, crops_dir, manifest_dir):
        d.mkdir(parents=True, exist_ok=True)
    detector = LayoutDetector(args.layout_model)
    manifests = {task: [] for task in TASK_PROMPTS}
    t0 = time.time()
    done = 0
    for pi, page in enumerate(pages):
        pid = page["page_id"]
        layout_path = layout_dir / f"{pid}.json"
        img = Image.open(page["image_path"]).convert("RGB")
        elements = detector.detect(img, threshold=args.threshold)
        kept = []
        for el in elements:
            cat = el["category"]
            if cat in QUAD_CATEGORIES_SKIP:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in el["bbox_px"]]
            x1 = max(0, min(img.width - 1, x1))
            y1 = max(0, min(img.height - 1, y1))
            x2 = max(x1 + 1, min(img.width, x2))
            y2 = max(y1 + 1, min(img.height, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            item_id = f"{pid}__e{el['rank']}"
            crop_path = crops_dir / f"{item_id}.png"
            if not crop_path.exists():
                img.crop((x1, y1, x2, y2)).save(crop_path)
            task = task_for_category(cat)
            manifests[task].append({
                "page_id": item_id,
                "image_path": str(crop_path.resolve()),
            })
            kept.append({
                "item_id": item_id,
                "rank": el["rank"],
                "category": cat,
                "score": el["score"],
                "bbox_px": [x1, y1, x2, y2],
                "bbox1000": el["bbox1000"],
                "task": task,
            })
        layout_path.write_text(
            json.dumps({"page_id": pid, "elements": kept}, ensure_ascii=False),
            encoding="utf-8",
        )
        done += 1
        if done % 25 == 0 or done == len(pages):
            print(f"[layout] {done}/{len(pages)} {time.time() - t0:.1f}s", flush=True)
    for task, rows in manifests.items():
        path = manifest_dir / f"{task}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[layout] manifest {task}: {len(rows)} crops -> {path}", flush=True)


def stage_ocr(args, pages: list[dict]) -> None:
    work = Path(args.work)
    manifest_dir = work / "base-manifests"
    rec_root = work / "base-rec"
    rec_root.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)
    for task in ("formula", "table", "ocr"):
        manifest = manifest_dir / f"{task}.jsonl"
        if not manifest.exists():
            continue
        ids = [
            json.loads(line)["page_id"]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        raw_dir = rec_root / task / "raw"
        if ids and all((raw_dir / f"{iid}.md").exists() for iid in ids):
            print(f"[ocr] {task}: complete ({len(ids)})", flush=True)
            continue
        out = rec_root / task
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/label_pages.py"),
            "--model-dir", str(model_dir),
            "--manifest", str(manifest), "--images-root", str(ROOT),
            "--out", str(out), "--engine", "vllm",
            "--trust-remote-code", "--enable-thinking",
            "--prompt", TASK_PROMPTS[task],
            "--max-pixels", str(args.max_pixels),
            "--max-tokens", str(TASK_MAX_TOKENS[task]),
            "--chunk-size", str(TASK_CHUNK[task]),
            "--max-num-seqs", str(TASK_SEQS[task]),
            "--max-num-batched-tokens", "16384",
            "--gpu-memory-utilization", "0.55",
            "--min-pixels", "448",
        ]
        log_path = rec_root / f"{task}.log"
        print(f"[ocr] {task}: {len(ids)} crops -> {out}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise SystemExit(f"[ocr] {task} failed (see {log_path})")
        print(f"[ocr] {task}: done", flush=True)


def stage_assemble(args, pages: list[dict]) -> None:
    work = Path(args.work)
    layout_dir = work / "base-layout"
    rec_root = work / "base-rec"
    pass1_dir = work / "pass1" / "raw"
    struct_dir = work / "structured" / "raw"
    pass1_dir.mkdir(parents=True, exist_ok=True)
    struct_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for page in pages:
        pid = page["page_id"]
        layout_path = layout_dir / f"{pid}.json"
        if not layout_path.exists():
            continue
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        elements_out = []
        chunks = []
        for el in sorted(layout["elements"], key=lambda e: (e["rank"], e["item_id"])):
            raw_path = rec_root / el["task"] / "raw" / f"{el['item_id']}.md"
            raw = raw_path.read_text(encoding="utf-8", errors="replace") if raw_path.exists() else ""
            cat = map_category(el["category"])
            if el["category"] == "display_formula":
                content = format_formula(raw)
            elif el["category"] == "table":
                content = format_table(raw)
            else:
                content = raw.strip()
            if not content:
                continue
            elements_out.append({
                "bbox": el["bbox1000"],
                "category": cat,
                "content": content,
            })
            chunks.append(content)
        (pass1_dir / f"{pid}.md").write_text("\n\n".join(chunks), encoding="utf-8")
        (struct_dir / f"{pid}.md").write_text(
            json.dumps(elements_out, ensure_ascii=False), encoding="utf-8"
        )
        summary.append({"page_id": pid, "elements": len(elements_out)})
    (work / "base-assemble-summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[assemble] wrote {len(summary)} pages", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt-json", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--layout-model", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-pixels", type=int, default=1003520)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stage", choices=["all", "layout", "ocr", "assemble"], default="all")
    args = ap.parse_args()
    pages = load_pages(Path(args.gt_json), Path(args.images_dir), args.limit)
    Path(args.work).mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "layout"):
        stage_layout(args, pages)
    if args.stage in ("all", "ocr"):
        stage_ocr(args, pages)
    if args.stage in ("all", "assemble"):
        stage_assemble(args, pages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
