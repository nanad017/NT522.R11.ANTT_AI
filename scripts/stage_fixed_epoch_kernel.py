#!/usr/bin/env python3
"""Stage a Kaggle T4 x2 notebook for the uniform fixed-epoch GNN recipe.

The notebook carries one code snapshot (all of ``src/android_models`` plus the scripts and the
config it runs, ~120 KB as base64), so every kernel trains with identical code. It reads only
the processed dataset, builds the lossless graph cache in ``/tmp`` once (~337 M nodes, ~15 GiB;
Kaggle has no API to share a private kernel's output with other accounts, and uploading the cache
from the local link is far too slow), then runs ``scripts/train_fixed_gnn.py``.

    python scripts/stage_fixed_epoch_kernel.py --id owner/apkdetect-fixed-gnn-amber-reef \\
        --title "APKDetect Fixed GNN Amber Reef" --jobs gcn:13 gat:13 --xai-splits validation test \\
        --out /run/media/odixe/ORICO/apkdetect/kaggle/fixed-epoch/amber-reef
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
FILES = (
    "scripts/train_fixed_gnn.py",
    "scripts/score_fixed_gnn_epochs.py",
    "scripts/benchmark_detector_cost.py",
    "scripts/build_graph_cache.py",
    "scripts/explain_v2.py",
    "configs/models/fixed_epoch.yaml",
)


def _overlay(recall_groups: Path | None = None) -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted((ROOT / "src/android_models").rglob("*.py")):
            zf.write(path, str(path.relative_to(ROOT)))
        if recall_groups:
            zf.write(recall_groups, "src/android_models/training/recall_groups.json")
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
    parser.add_argument("--jobs", nargs="+", required=True, help="kind:seed[:key=val;key=val]")
    parser.add_argument("--xai-splits", nargs="*", default=[], choices=("validation", "test"))
    parser.add_argument("--score-epochs", action="store_true", help="Score validation 1–15 after final XAI")
    parser.add_argument("--epoch-source", help="Same-owner completed kernel supplying fixed-epoch checkpoints; jobs are model:seed:epoch (one-based)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recall-groups", type=Path)
    args = parser.parse_args()
    if any(j.startswith("late_b2_") for j in args.jobs) and args.xai_splits != ["validation"]:
        parser.error("Late B2 requires --xai-splits validation")
    owner, slug = args.id.split("/")
    if re.sub(r"[^a-z0-9]+", "-", args.title.lower()).strip("-") != slug:
        raise SystemExit("title does not produce the slug (LESSON_OP: ghost refs)")
    if any(j.startswith(("gcn_s02_", "gcn_s035_", "gcn_fpr_", "transfer_", "hc18_")) for j in args.jobs) and not args.epoch_source and not args.recall_groups:
        parser.error("Recall training needs --recall-groups from build_recall_groups.py")
    b64, sha = _overlay(args.recall_groups)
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
cache = Path("/tmp/fcg-cache")
os.environ["PYTHONPATH"] = str(source / "src")
provenance = {{"code_overlay_sha256": CODE_SHA, "staged_from_git_commit": "{commit}", "working_tree_dirty": {dirty},
              "jobs": {json.dumps(args.jobs)}, "xai_splits": {json.dumps(args.xai_splits)}}}
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
print(subprocess.run("nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout)
print("Source", source, "| data", data)
'''
    check = '''import importlib.util, torch
packages = {"torch_geometric": "torch-geometric==2.8.0", "safetensors": "safetensors==0.6.2"}
missing = [pkg for mod, pkg in packages.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", *missing], check=True)
import torch_geometric
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(devices) != 2 or any("T4" not in d for d in devices):
    raise RuntimeError(f"Expected Kaggle GPU T4 x2, got: {devices}")
print("Devices:", devices, "| PyTorch:", torch.__version__, "| PyG:", torch_geometric.__version__)
'''
    build = '''t0 = time.time()
subprocess.run([sys.executable, str(source / "scripts/build_graph_cache.py"), "--data", str(data), "--out", str(cache),
                "--workers", str(os.cpu_count())], check=True, cwd=source)
shutil.copy(cache / "meta.json", work / "graph-cache-meta.json")
print(f"cache ready in {time.time() - t0:.0f}s")
print(subprocess.run("du -sh /tmp/fcg-cache; free -g; df -h /tmp", shell=True, capture_output=True, text=True).stdout)
'''
    run = f'''cmd = [sys.executable, str(source / "scripts/train_fixed_gnn.py"), "--cache", str(cache), "--data", str(data),
       "--output", str(work), "--config", str(source / "configs/models/fixed_epoch.yaml"),
       "--jobs", *{json.dumps(args.jobs)}]
xai = {json.dumps(args.xai_splits)}
if xai:
    cmd += ["--xai-splits", *xai]
proc = subprocess.run(cmd, cwd=source)
for log in sorted((work / "logs").glob("*.log")):
    text = log.read_text()
    print("=" * 20, log.name, "\\n", "\\n".join(l for l in text.splitlines() if "warn" not in l.lower())[-3000:])
if proc.returncode:
    raise RuntimeError(f"train_fixed_gnn.py failed: {{proc.returncode}}")
for run_dir in sorted(work.glob("*/seed_*")):
    for req in ("checkpoints/checkpoint.safetensors", "checkpoints/checkpoint.json", "metrics/predictions.parquet", "history.json"):
        if not (run_dir / req).is_file():
            raise FileNotFoundError(run_dir / req)
    epochs = len(json.loads((run_dir / "history.json").read_text()))
    for e in range(epochs):
        for req in ("checkpoint.safetensors", "checkpoint.json", "training_state.pt"):
            if not (run_dir / f"checkpoints/epochs/epoch_{{e:02d}}" / req).is_file():
                raise FileNotFoundError(run_dir / f"checkpoints/epochs/epoch_{{e:02d}}" / req)
    print("Verified", run_dir, f"({{epochs}} epoch checkpoints)")
'''
    if args.score_epochs:
        if args.epoch_source or "validation" not in args.xai_splits or any(j.count(":") != 1 for j in args.jobs):
            parser.error("--score-epochs requires plain training jobs and final validation XAI")
        epoch_jobs = [f"{j}:{e}" for e in range(1, 16) for j in args.jobs]
        run += f'''if len(list(work.glob("*/seed_*/history.json"))) != {len(args.jobs)}:
    raise ValueError("Missing training run")
subprocess.run([sys.executable, str(source / "scripts/score_fixed_gnn_epochs.py"),
                "--cache", str(cache), "--data", str(data), "--source", str(work),
                "--output", str(work), "--device", "auto", "--jobs", *{json.dumps(epoch_jobs)}],
               check=True, cwd=source)
'''
    if args.epoch_source:
        if args.epoch_source.split("/")[0] != owner or len(args.epoch_source.split("/")) != 2:
            parser.error("--epoch-source must be an owner/slug from the same account")
        run = f'''checkpoint_source = {args.epoch_source!r}
owner, slug = checkpoint_source.split("/")
paths = [Path("/kaggle/input/notebooks") / owner / slug / "apkdetect",
         Path("/kaggle/input") / slug / "apkdetect"]
original = next((p for p in paths if (p / "provenance.json").is_file()), None)
if original is None:
    raise FileNotFoundError(f"Missing attached fixed-epoch output for {{checkpoint_source}}")
shutil.copy(original / "provenance.json", work / "training-provenance.json")
subprocess.run([sys.executable, str(source / "scripts/score_fixed_gnn_epochs.py"),
                "--cache", str(cache), "--data", str(data), "--source", str(original),
                "--output", str(work), "--device", "auto", "--jobs", *{json.dumps(args.jobs)}],
               check=True, cwd=source)
'''

    md = f"# {args.title}\n\nUniform fixed-epoch GNN recipe · jobs `{' '.join(args.jobs)}` · XAI `{args.xai_splits}` · code `{sha[:12]}`."
    nb = {
        "cells": [_cell("markdown", md), _cell("code", setup), _cell("code", check), _cell("code", build), _cell("code", run)],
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
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "machine_shape": "NvidiaTeslaT4",
        # Same image as the earlier apkdetect GPU kernels, so every fixed-epoch kernel runs one environment.
        "docker_image": DOCKER_IMAGE,
    }
    if args.epoch_source:
        meta["kernel_sources"] = [args.epoch_source]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    size = (args.out / "run.ipynb").stat().st_size
    print(f"staged {args.id} -> {args.out} (code {sha[:12]}, notebook {size / 1024:.0f} KB, dirty={dirty})")


if __name__ == "__main__":
    main()
