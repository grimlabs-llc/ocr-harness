"""Pinned OvisOCR3 download into .project-data/models/.

Dry-run by default: prints the plan. Pass --execute (via ./run.sh, so caches
land on the XS1000) to download ATH-MaaS/OvisOCR3 at the exact revision pinned
in config/pipeline.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config" / "pipeline.json").read_text(encoding="utf-8"))
BASE = CONFIG["base_model"]
DEST = ROOT / ".project-data" / "models" / f"OvisOCR3-{BASE['revision'][:8]}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="actually download (default: dry-run)")
    args = ap.parse_args()

    print(f"repo:     {BASE['hf_repo']}")
    print(f"revision: {BASE['revision']}")
    print(f"license:  {BASE['license']}")
    print(f"dest:     {DEST}")
    print(f"expected model.safetensors bytes: {BASE['params_total_bf16_bytes']}")

    weights = DEST / "model.safetensors"
    if weights.exists():
        print(f"already present: {weights.stat().st_size} bytes sha256={sha256_file(weights)}")
        return 0
    if not args.execute:
        print("dry-run only; re-run via ./run.sh python3 scripts/download_base.py --execute")
        return 0

    hf_home = Path(__import__("os").environ.get("HF_HOME", ""))
    if "models/ocr/.project-data" not in str(hf_home):
        print(
            f"WARNING: HF_HOME={hf_home} is not inside this project; "
            "run via ./run.sh so caches stay on the XS1000",
            file=sys.stderr,
        )

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=BASE["hf_repo"],
        revision=BASE["revision"],
        local_dir=str(DEST),
    )
    if weights.exists():
        print(f"downloaded: {weights.stat().st_size} bytes sha256={sha256_file(weights)}")
    else:
        print("ERROR: model.safetensors missing after download", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
