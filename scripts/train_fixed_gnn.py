#!/usr/bin/env python3
"""Train GNNs with the uniform fixed-epoch recipe (training/fast_gnn.py) on Kaggle T4 x2.

Jobs ``kind:seed`` are spread over the GPUs; each GPU runs its jobs one after another, every
job (and its optional XAI v2 scoring) in a fresh subprocess so GPU memory is released between
jobs. Kinds: gcn, gat, graphsage, gin, gine (CommonGNN), gsat_gine, and concept_gine, concept_gine_pg (training/concept_fixed.py,
options under ``methods:`` in the config). Outputs: ``<output>/<kind>/seed_<seed>/`` and ``<output>/xai_v2/<kind>-<seed>-<split>-v2.json``.

    python scripts/train_fixed_gnn.py --cache <cache> --data <ml-fcg-by-split> --output <out> \\
        --jobs gcn:13 gat:13 gcn:42 gat:42 --config configs/models/fixed_epoch.yaml \\
        --xai-splits validation test
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_job(job: str) -> tuple[str, int, list[str], str]:
    """``kind:seed`` or ``kind:seed:key=val;key=val`` (per-job overrides, e.g. for a speed pilot)."""
    kind, seed, *rest = job.split(":", 2)
    overrides = [item for item in (rest[0].split(";") if rest else []) if item]
    tag = "-".join(o.replace("=", "_").replace("[", "").replace("]", "").replace(",", "+") for o in overrides)
    return kind, int(seed), overrides, (f"seed_{seed}-{tag}" if tag else f"seed_{seed}")


def run_job(args: argparse.Namespace, job: str, gpu: int | None) -> dict:
    kind, seed, overrides, run_name = parse_job(job)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH")))))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = "cuda:0" if gpu is not None else "cpu"
    log_dir = args.output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    result = {"job": job, "kind": kind, "seed": seed, "run": run_name, "gpu": gpu}
    t0 = time.time()
    cmd = [sys.executable, __file__, "--worker", job, "--cache", str(args.cache), "--output", str(args.output),
           "--config", str(args.config), "--device", device, "--override", *args.override, *overrides]
    with open(log_dir / f"{kind}-{run_name}-train.log", "w") as log:
        result["train_returncode"] = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    result["train_seconds"] = round(time.time() - t0)
    for split in args.xai_splits if result["train_returncode"] == 0 and run_name == f"seed_{seed}" else []:
        out = args.output / "xai_v2" / f"{kind}-{seed}-{split}-v2.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        xcmd = [sys.executable, str(ROOT / "scripts/explain_v2.py"), "--data", str(args.data), "--experiments", str(args.output),
                "--model", kind, "--seed", str(seed), "--split", split, "--device", device, "--mask-batch-size", "1",
                "--cpu-threads", "2", "--output", str(out)]
        t1 = time.time()
        with open(log_dir / f"{kind}-{seed}-xai-{split}.log", "w") as log:
            result[f"xai_{split}_returncode"] = subprocess.run(xcmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        result[f"xai_{split}_seconds"] = round(time.time() - t1)
    print(json.dumps(result), flush=True)
    return result


def worker(args: argparse.Namespace) -> None:
    import torch

    from android_models.training.concept_fixed import METHOD_DEFAULTS as METHOD_KEYS
    from android_models.training.concept_fixed import ConceptHooks
    from android_models.training.fast_gnn import train_fixed_epoch_gnn
    from android_models.training.evidence_fixed import VARIANTS, evidence_hooks
    from android_models.training.residual_fixed import VARIANTS as RESIDUALS, residual_hooks

    kind, seed, _, run_name = parse_job(args.worker)
    full = yaml.safe_load(args.config.read_text())
    cfg = dict(full["fixed_epoch"])
    # Method-specific options (ConceptGINE family): base section + variant section; a per-job or
    # global override goes to the method when the key belongs to it, otherwise to the recipe.
    methods = full.get("methods", {})
    method = {**methods.get("concept_gine", {}), **methods.get(kind, {})} if kind.startswith("concept_gine") else None
    for item in args.override:
        key, val = item.split("=", 1)
        if method is not None and key in METHOD_KEYS:
            method[key] = yaml.safe_load(val)
        else:
            cfg[key] = yaml.safe_load(val)
    cfg["device"] = args.device
    torch.set_num_threads(int(cfg.get("torch_num_threads", 2)))
    hooks = ConceptHooks(method).hooks() if method is not None else {}
    if kind.startswith("transfer_"):
        from android_models.training.transfer_fixed import transfer_hooks

        hooks = transfer_hooks(kind, cfg)
    elif kind.startswith("late_b2_"):
        from android_models.training.late_b2 import late_hooks

        hooks = late_hooks(kind, cfg, methods["gcn_res64_s02"])
        cfg["resume_from"] = str(args.output / kind / run_name / "checkpoints/epochs/epoch_11")
    elif kind.startswith("hc18_"):
        from android_models.training.hardcons_fixed import hardcons_hooks

        hooks = hardcons_hooks(kind, cfg)
    elif kind in {"gsat_gine", "gsat_gine_sc", "dual_channel_gine"}:
        from android_models.training.gsat_fixed import gsat_hooks

        hooks = gsat_hooks(int(cfg["epochs"]), self_consistency=(kind == "gsat_gine_sc"),
                          dual_channel=(kind == "dual_channel_gine"))
    elif kind in RESIDUALS:
        hooks = residual_hooks(kind, cfg, methods[kind])
    elif kind in VARIANTS:
        hooks = evidence_hooks(kind, cfg, methods[kind])
    elif kind == "gnamrff":
        from android_models.training.gnam_fixed import gnam_hooks

        hooks = gnam_hooks()
    fit = train_fixed_epoch_gnn(args.cache, kind, args.output / kind / run_name, cfg, int(seed), **hooks)
    print(f"[DONE] {kind} {run_name}: train={fit['train_seconds'] / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="ml-fcg-by-split root (needed for XAI scoring)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models/fixed_epoch.yaml")
    parser.add_argument("--jobs", nargs="+", default=[], help="kind:seed")
    parser.add_argument("--xai-splits", nargs="*", default=[], choices=("validation", "test"))
    parser.add_argument("--override", nargs="*", default=[], help="key=value")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.xai_splits and not args.data:
        parser.error("--xai-splits needs --data")
    import torch

    n_gpu = torch.cuda.device_count() if args.device == "auto" else 0
    lanes: list[list[str]] = [[] for _ in range(max(n_gpu, 1))]
    for i, job in enumerate(args.jobs):
        parse_job(job)
        lanes[i % len(lanes)].append(job)
    results: list[dict] = []

    def lane(gpu: int | None, jobs: list[str]) -> None:
        for job in jobs:
            results.append(run_job(args, job, gpu))

    threads = [threading.Thread(target=lane, args=(g if n_gpu else None, jobs)) for g, jobs in enumerate(lanes) if jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run-summary.json").write_text(json.dumps({"jobs": args.jobs, "results": results}, indent=2) + "\n")
    failed = [r for r in results if any(v != 0 for k, v in r.items() if k.endswith("returncode"))]
    if failed:
        raise SystemExit(f"failed jobs: {failed}")


if __name__ == "__main__":
    main()
