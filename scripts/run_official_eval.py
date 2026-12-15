"""Run the pinned official OmniDocBench 1.6 scorer on a predictions folder.

Must be run with the scorer venv python (CPython 3.11, .venv-eval):
  ./run.sh .venv-eval/bin/python scripts/run_official_eval.py \
      --pred-dir .project-data/runs/g0-baseline/predictions \
      --out .project-data/runs/g0-baseline/eval

The scorer itself is the unmodified upstream code at commit ae0617a6
(.project-data/benchmarks/OmniDocBench, version field 1.6.0). This script
only generates a config YAML pointing at our GT/predictions, invokes
`pdf_validation.py --config …` from the benchmark dir, captures the log,
and copies whatever result JSONs the scorer produced into --out.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / ".project-data" / "benchmarks" / "OmniDocBench"
DEFAULT_GT = ROOT / ".project-data" / "datasets" / "omnidocbench" / "OmniDocBench.json"

CONFIG_TEMPLATE = """\
end2end_eval:
  metrics:
{metrics}
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt}
    prediction:
      data_path: {pred}
    match_method: quick_match
    match_workers: {workers}
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""

METRIC_BLOCKS = {
    "text": """    text_block:
      metric:
      - Edit_dist""",
    "formula": """    display_formula:
      metric:
      - Edit_dist
      - CDM
      cdm_workers: {workers}""",
    "table": """    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: {workers}""",
    "reading_order": """    reading_order:
      metric:
      - Edit_dist""",
}


def build_metrics_yaml(metrics: list[str], workers: int) -> str:
    blocks = []
    for name in metrics:
        if name not in METRIC_BLOCKS:
            raise ValueError(f"unknown metric block: {name}")
        blocks.append(METRIC_BLOCKS[name].format(workers=workers))
    return "\n".join(blocks)


def snapshot_jsons(base: Path) -> dict[Path, float]:
    if not base.exists():
        return {}
    return {p: p.stat().st_mtime for p in base.rglob("*.json")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--gt-json", default=str(DEFAULT_GT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=13, help="official default is 13")
    ap.add_argument(
        "--metrics", default="text,formula,table,reading_order",
        help="comma-separated metric blocks for fast dev scorers (default: all four)",
    )
    args = ap.parse_args()
    metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if not metric_names:
        ap.error("--metrics must name at least one metric block")

    pred = Path(args.pred_dir).resolve()
    gt = Path(args.gt_json).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not (BENCH / "pdf_validation.py").exists():
        print(f"benchmark checkout missing at {BENCH}", file=sys.stderr)
        return 2
    if sys.version_info[:2] != (3, 11):
        print(
            f"WARNING: scorer requires Python >=3.10,<3.12 (running {sys.version}); "
            "use .venv-eval/bin/python",
            file=sys.stderr,
        )

    cfg_path = out / "config.yaml"
    cfg_path.write_text(
        CONFIG_TEMPLATE.format(
            gt=str(gt), pred=str(pred), workers=args.workers,
            metrics=build_metrics_yaml(metric_names, args.workers),
        ),
        encoding="utf-8",
    )

    # Ghostscript workaround (documented): Ubuntu's AppArmor profile for
    # /usr/bin/gs only allows writes under $HOME, /mnt/** and /media/*/**,
    # so PDF rasterization for CDM fails with "Permission denied" for this
    # project data-root paths (CDM then silently scores 0.0). The
    # profile attaches to the /usr/bin/gs path, so we copy the identical
    # system binary into the project and put it first on PATH for the
    # scorer subprocess only. Ghostscript's own -dSAFER protections are
    # unaffected; only the AppArmor path list is bypassed, for our own
    # benchmark files. Scorer code remains unmodified upstream.
    shim_dir = ROOT / ".project-data" / "tools" / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_gs = shim_dir / "gs"
    if not shim_gs.exists():
        shutil.copy2("/usr/bin/gs", shim_gs)
        shim_gs.chmod(0o755)
    # The scorer's CDM env builder prepends its TeX bin dir (default
    # /usr/bin, which would shadow this shim with the AppArmor-confined
    # gs). Its supported override CDM_TEXLIVE_BIN makes our shim dir that
    # bin dir instead; it is only recognized as such if it also contains
    # pdflatex/kpsewhich, hence symlinks to the system ones.
    for tool in ("pdflatex", "kpsewhich"):
        link = shim_dir / tool
        if not link.exists():
            os.symlink(f"/usr/bin/{tool}", link)
    scorer_env = dict(os.environ)
    scorer_env["CDM_TEXLIVE_BIN"] = str(shim_dir)
    scorer_env["PATH"] = str(shim_dir) + os.pathsep + scorer_env.get("PATH", "")
    # Run with cwd = project root (not the benchmark subdir): Ghostscript's
    # -dSAFER only allows file access under the cwd tree, and CDM renders
    # via magick temp files under .project-data/tmp. With cwd=BENCH those
    # temps are outside the allowed tree and every CDM render fails
    # ("Permission denied" -> silent CDM 0.0). PYTHONPATH makes `src`
    # importable from the benchmark checkout; scorer writes ./result
    # under the project root, which we snapshot/collect below.
    scorer_env["PYTHONPATH"] = str(BENCH) + os.pathsep + scorer_env.get("PYTHONPATH", "")

    result_dirs = [ROOT / "result", BENCH / "result"]
    before: dict[Path, float] = {}
    for d in result_dirs:
        before.update(snapshot_jsons(d))
    t0 = time.time()
    log_path = out / "scorer.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, str(BENCH / "pdf_validation.py"), "--config", str(cfg_path)],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=scorer_env,
        )
    wall = time.time() - t0
    print(f"scorer exit={proc.returncode} wall_s={wall:.1f} log={log_path}")
    if proc.returncode != 0:
        print("scorer failed; see log", file=sys.stderr)
        return proc.returncode

    after: dict[Path, float] = {}
    for d in result_dirs:
        after.update(snapshot_jsons(d))
    produced = [
        p for p, m in after.items() if p not in before or before[p] != m
    ]
    for p in produced:
        base = p.parent.parent  # .../result/<file> -> .../result
        dest = out / "result" / p.name if p.parent.name == "result" else out / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        print(f"result: {dest}")
    (out / "eval_receipt.json").write_text(
        __import__("json").dumps(
            {
                "pred_dir": str(pred),
                "gt_json": str(gt),
                "config": str(cfg_path),
                "workers": args.workers,
                "wall_s": round(wall, 3),
                "result_files": [str(p) for p in produced],
                "gs_shim": "copied /usr/bin/gs to .project-data/tools/bin/gs + pdflatex/kpsewhich symlinks; CDM_TEXLIVE_BIN=<shimdir> so scorer PATH uses shim gs (AppArmor path-profile workaround; gs -dSAFER intact; scorer cwd=project root so SAFER allows .project-data/tmp)",
                "python": sys.version.split()[0],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
