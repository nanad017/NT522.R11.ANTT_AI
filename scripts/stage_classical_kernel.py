#!/usr/bin/env python3
"""Stage a Kaggle CPU notebook that rebuilds the classical matrix and trains classical baselines.

The notebook embeds ``src/android_models`` plus ``scripts/train_classical_fixed.py`` and the
model configs as a checksummed zip, attaches only the processed dataset, and fails unless the
rebuilt matrix matches the original runs' hashes and every seed wrote its checkpoint and
predictions.

    python scripts/stage_classical_kernel.py --id owner/apkdetect-xgb-fixed-s13-x \
        --title "apkdetect xgb fixed s13 x" --model xgboost --seeds 13 --out <dir>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "minhgia2026/apkdetect-androzoo-10k-processed"
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
FILES = ("scripts/train_classical_fixed.py", "configs/models/full_ml_fcg.yaml")


def _overlay() -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted((ROOT / "src/android_models").rglob("*.py")):
            zf.write(path, str(path.relative_to(ROOT)))
        for rel in FILES:
            zf.write(ROOT / rel, rel)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


def _cell(kind: str, src: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True, help="owner/slug")
    parser.add_argument("--title", required=True)
    parser.add_argument("--model", default="xgboost", choices=("xgboost", "random_forest", "linear_svm"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    owner, slug = args.id.split("/")
    if re.sub(r"[^a-z0-9]+", "-", args.title.lower()).strip("-") != slug:
        raise SystemExit("title does not produce the slug (LESSON_OP: ghost refs)")
    b64, sha = _overlay()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())

    setup = f'''import base64, hashlib, io, json, os, shutil, subprocess, sys, time
from pathlib import Path
from zipfile import ZipFile

raw = base64.b64decode("{b64}")
CODE_SHA = "{sha}"
if hashlib.sha256(raw).hexdigest() != CODE_SHA:
    raise ValueError("code overlay checksum mismatch")
source = Path("/tmp/apkdetect-src")
shutil.rmtree(source, ignore_errors=True)
with ZipFile(io.BytesIO(raw)) as zf:
    zf.extractall(source)
for mount in (Path("/kaggle/input/datasets/minhgia2026/apkdetect-androzoo-10k-processed"),
              Path("/kaggle/input/apkdetect-androzoo-10k-processed")):
    if mount.is_dir():
        data = mount / "dataset" / "ml-fcg-by-split"
        break
else:
    raise FileNotFoundError("processed dataset is not attached")
work = Path("/kaggle/working/apkdetect")
work.mkdir(parents=True, exist_ok=True)
import xgboost, sklearn
provenance = {{"code_overlay_sha256": CODE_SHA, "staged_from_git_commit": "{commit}", "working_tree_dirty": {dirty},
              "model": "{args.model}", "seeds": {json.dumps(args.seeds)},
              "xgboost": xgboost.__version__, "sklearn": sklearn.__version__}}
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
print(json.dumps(provenance, indent=1))
print(subprocess.run("nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout)
'''
    run = f'''t0 = time.time()
cmd = [sys.executable, str(source / "scripts/train_classical_fixed.py"), "--data", str(data),
       "--matrix", "/tmp/classical-matrix", "--output", str(work),
       "--config", str(source / "configs/models/full_ml_fcg.yaml"),
       "--model", "{args.model}", "--seeds", *{json.dumps([str(s) for s in args.seeds])}]
subprocess.run(cmd, cwd=source, check=True, env={{**os.environ, "PYTHONPATH": str(source / "src")}})
print(f"finished in {{(time.time() - t0) / 60:.1f}} min")
print(subprocess.run("free -g", shell=True, capture_output=True, text=True).stdout)
for seed in {json.dumps(args.seeds)}:
    run_dir = work / "{args.model}" / f"seed_{{seed}}"
    for req in ("checkpoints/checkpoint.json", "metrics/predictions.parquet", "metrics/threshold.json",
                "logs/fit.json", "logs/data.json"):
        if not (run_dir / req).is_file():
            raise FileNotFoundError(run_dir / req)
    print("Verified", run_dir)
'''
    md = f"# {args.title}\n\nClassical baseline `{args.model}` · seeds `{args.seeds}` · fixed rounds, validation sets only the threshold · code `{sha[:12]}`."
    nb = {
        "cells": [_cell("markdown", md), _cell("code", setup), _cell("code", run)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    meta = {
        "id": args.id,
        "title": args.title,
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "docker_image": DOCKER_IMAGE,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    size = (args.out / "run.ipynb").stat().st_size
    print(f"staged {args.id} -> {args.out} (code {sha[:12]}, notebook {size / 1024:.0f} KB, dirty={dirty})")


if __name__ == "__main__":
    main()
