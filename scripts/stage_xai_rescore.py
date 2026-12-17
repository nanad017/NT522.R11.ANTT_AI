#!/usr/bin/env python3
"""Stage a Kaggle T4 x2 notebook that re-scores XAI v2 for saved GNN checkpoints.

Use it when a training kernel kept a seed's checkpoint but lost its XAI report (12 h cut,
OOM). The notebook reuses the exact code overlay of a reference training notebook, so the
scoring code and configuration match the seeds already scored, and embeds the small run
folders (<model>/seed_<seed>/, ~2.5 MB each) as ``runs.zip`` in a private dataset owned by the
pushing account (Kaggle rejects a ~2 MB notebook source with a non-JSON reply, so the runs
cannot be inlined; owning the dataset avoids a READER grant). Runs are spread over
the two GPUs, one ``explain_v2.py`` process per GPU at a time, with the same arguments
``train_xai_gnn.py`` uses (``--mask-batch-size 1``, ``--cpu-threads 2``).

Example::

    python scripts/stage_xai_rescore.py \\
        --code-from /run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-train/concept-gine-s2026/train.ipynb \\
        --run concept_gine:42:/path/to/concept_gine/seed_42 \\
        --run mbft_gat:42:/path/to/mbft_gat/seed_42 \\
        --split test --id trietbackup/apkdetect-xai-rescore-hazel-ford \\
        --title "APKDetect XAI Rescore Hazel Ford" --out /path/to/staging

Then create the dataset (``kaggle datasets create -p <out>/dataset``, private by default) and
push ``<out>`` through the shared guard once the dataset is ready.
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

DATASETS = ["minhgia2026/apkdetect-androzoo-10k-processed", "minhgia2026/apkdetect-xai-run-artifacts"]
REQUIRED = ("checkpoints/checkpoint.safetensors", "checkpoints/checkpoint.json", "metrics/predictions.parquet")


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _code_overlay(notebook: Path) -> tuple[str, str]:
    cells = json.loads(notebook.read_text())["cells"]
    for cell in cells:
        src = "".join(cell["source"])
        found = re.search(r"""b64decode\(['"]([A-Za-z0-9+/=]+)['"]\)""", src)
        if found:
            sha = hashlib.sha256(base64.b64decode(found.group(1))).hexdigest()
            return found.group(1), sha
    raise ValueError(f"no code overlay in {notebook}")


def _runs_zip(runs: list[tuple[str, int, Path]]) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for model, seed, run_dir in runs:
            for req in REQUIRED:
                if not (run_dir / req).is_file():
                    raise FileNotFoundError(run_dir / req)
            for path in sorted(run_dir.rglob("*")):
                if path.is_file():
                    zf.write(path, f"{model}/seed_{seed}/{path.relative_to(run_dir)}")
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def _cell(kind: str, src: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-from", type=Path, required=True, help="Training notebook whose code overlay to reuse")
    parser.add_argument("--run", action="append", required=True, help="model:seed:/path/to/seed_dir")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--id", required=True, help="owner/slug")
    parser.add_argument("--title", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    owner, slug = args.id.split("/")
    if _slug(args.title) != slug:
        raise SystemExit(f"title gives slug {_slug(args.title)!r}, not {slug!r} (LESSON_OP: ghost refs)")
    runs = []
    for item in args.run:
        model, seed, path = item.split(":", 2)
        runs.append((model, int(seed), Path(path)))

    code_b64, code_sha = _code_overlay(args.code_from)
    runs_raw, runs_sha = _runs_zip(runs)
    runs_dataset = f"{owner}/{slug}-runs"
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    jobs = [{"model": m, "seed": s} for m, s, _ in runs]

    setup = f'''import base64, hashlib, io, json, os, subprocess, sys, time
from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

def find_dataset(slug, owner="minhgia2026"):
    for mount in (Path("/kaggle/input/datasets") / owner / slug, Path("/kaggle/input") / slug):
        if mount.is_dir():
            return mount
    raise FileNotFoundError(f"Dataset is missing: {{slug}}")

def unpack(raw, sha, dest):
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Overlay checksum mismatch for {{dest}}")
    with ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(dest)

artifact_mount = find_dataset("apkdetect-xai-run-artifacts")
if (artifact_mount / "xai-run-artifacts.zip").is_file():
    unpacked = Path("/tmp/apkdetect-official-input")
    with ZipFile(artifact_mount / "xai-run-artifacts.zip") as bundle:
        bundle.extractall(unpacked)
    artifact_mount = unpacked
source = Path("/tmp/apkdetect-train-source")
copytree(artifact_mount / "apkdetect", source, dirs_exist_ok=True)
CODE_SHA = "{code_sha}"
RUNS_SHA = "{runs_sha}"
unpack(base64.b64decode("{code_b64}"), CODE_SHA, source)
work = Path("/kaggle/working/apkdetect")
work.mkdir(parents=True, exist_ok=True)
runs_mount = find_dataset("{runs_dataset.split('/')[1]}", owner="{owner}")
unpack((runs_mount / "runs.zip").read_bytes(), RUNS_SHA, work)
data = find_dataset("apkdetect-androzoo-10k-processed") / "dataset" / "ml-fcg-by-split"
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source / "src"), os.environ.get("PYTHONPATH"))))
print("Source ready:", source, "| Data:", data, "| Runs:", sorted(str(p.relative_to(work)) for p in work.glob("*/seed_*")))
'''
    check = '''import importlib.util, torch

packages = {"torch_geometric": "torch-geometric==2.8.0", "safetensors": "safetensors==0.6.2"}
missing = [pkg for mod, pkg in packages.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", *missing], check=True)

import torch_geometric
devices = [(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
if len(devices) != 2 or any("T4" not in name for name, _ in devices):
    raise RuntimeError(f"Expected Kaggle GPU T4 x2, got: {devices}")
print("Devices:", devices, "| PyTorch:", torch.__version__, "| PyG:", torch_geometric.__version__)
'''
    run = f'''JOBS = {json.dumps(jobs)}
SPLIT = "{args.split}"
out_dir = work / "xai_v2"
out_dir.mkdir(parents=True, exist_ok=True)

def launch(job, gpu):
    out = out_dir / f"{{job['model']}}-{{job['seed']}}-{{SPLIT}}-v2.json"
    cmd = [sys.executable, str(source / "scripts/explain_v2.py"), "--data", str(data), "--experiments", str(work),
           "--model", job["model"], "--seed", str(job["seed"]), "--split", SPLIT, "--device", "cuda:0",
           "--mask-batch-size", "1", "--cpu-threads", "2", "--output", str(out)]
    log = open(out.with_suffix(".log"), "w")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return subprocess.Popen(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT), out, time.time()

pending, running, results = list(JOBS), {{}}, []
while pending or running:
    for gpu in (0, 1):
        if gpu not in running and pending:
            job = pending.pop(0)
            running[gpu] = (job, *launch(job, gpu))
    time.sleep(20)
    for gpu, (job, proc, out, t0) in list(running.items()):
        if proc.poll() is not None:
            rows = None
            if out.is_file():
                report = json.loads(out.read_text())
                rows = next((len(report[k]) for k in ("apks", "rows", "per_apk", "samples") if k in report), None)
            results.append({{**job, "gpu": gpu, "returncode": proc.returncode, "rows": rows,
                            "seconds": round(time.time() - t0, 1), "output": out.name}})
            print(results[-1], flush=True)
            del running[gpu]

summary = {{"split": SPLIT, "code_overlay_sha256": CODE_SHA, "runs_overlay_sha256": RUNS_SHA,
           "staged_from_git_commit": "{commit}", "results": results}}
(work / "rescore-summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
failed = [r for r in results if r["returncode"] != 0]
if failed:
    for r in failed:
        print(open(out_dir / r["output"].replace(".json", ".log")).read()[-4000:])
    raise RuntimeError(f"XAI rescore failed: {{failed}}")
print("Done:", summary)
'''
    title_md = f"# {args.title}\n\nRe-score XAI v2 (`{args.split}`) for saved checkpoints: " + ", ".join(
        f"`{m}` seed {s}" for m, s, _ in runs
    ) + f". Code overlay `{code_sha[:12]}` from `{args.code_from.parent.name}`."
    nb = {
        "cells": [_cell("markdown", title_md), _cell("code", setup), _cell("code", check), _cell("code", run)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    ref_meta = json.loads((args.code_from.parent / "kernel-metadata.json").read_text())
    meta = {
        "id": args.id,
        "title": args.title,
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [*DATASETS, runs_dataset],
        "machine_shape": "NvidiaTeslaT4",
    }
    if "docker_image" in ref_meta:
        meta["docker_image"] = ref_meta["docker_image"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    ds = args.out / "dataset"
    ds.mkdir(exist_ok=True)
    (ds / "runs.zip").write_bytes(runs_raw)
    ds_meta = {"title": f"{args.title} runs", "id": runs_dataset, "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n")
    print(f"staged {args.id} -> {args.out} (code {code_sha[:12]}, runs {runs_sha[:12]}, {len(runs)} jobs);"
          f" create dataset {runs_dataset} from {ds} first")


if __name__ == "__main__":
    main()
