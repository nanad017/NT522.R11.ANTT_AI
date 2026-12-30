#!/usr/bin/env python3
"""Verify status and pull completed Kaggle XAI v2 baseline & training runs (including full checkpoints)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE_AS = HERE / "kaggle_as.py"
REFS = json.loads((HERE / "kernel_refs.json").read_text())


def query_status(ref: str) -> str:
    owner, slug, _ = ref.split("/")
    try:
        proc = subprocess.run(
            [sys.executable, str(KAGGLE_AS), owner, "--", "kaggle", "kernels", "status", f"{owner}/{slug}"],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        out = proc.stdout + " " + proc.stderr
        for st in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCEL_ACKNOWLEDGED"):
            if st in out:
                return st
        return "UNKNOWN"
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def pull_output(name: str, ref: str, out: Path) -> bool:
    owner, _, version = ref.split("/")
    dest = out / name / f"v{version}"
    marker = dest / ".collected.json"
    if marker.exists():
        print(f"  [SKIP] {name} ({ref}) already collected at {dest}")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(KAGGLE_AS),
            owner,
            "--",
            "kaggle",
            "kernels",
            "output",
            ref,
            "-p",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"  [ERR] Failed to pull {ref}: {proc.stderr.strip()}")
        return False
    # Verify checkpoints for training runs!
    ckpts = list(dest.rglob("checkpoint.safetensors"))
    jsons = list(dest.rglob("*-v2.json"))
    marker.write_text(
        json.dumps(
            {
                "ref": ref,
                "checkpoints": [str(p.relative_to(dest)) for p in ckpts],
                "xai_v2_reports": [str(p.relative_to(dest)) for p in jsons],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  [PULLED] {name} ({ref}): {len(ckpts)} checkpoints, {len(jsons)} XAI v2 JSONs -> {dest}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="names in kernel_refs.json, default all")
    parser.add_argument("--root", type=Path, default=os.environ.get("APKDETECT_ROOT"),
                        help="artifact root holding kaggle/, default $APKDETECT_ROOT")
    args = parser.parse_args()
    if not args.root or not Path(args.root).is_dir():
        parser.error("set APKDETECT_ROOT or --root to an existing artifact root")
    if unknown := set(args.names) - REFS.keys():
        parser.error(f"not in kernel_refs.json: {', '.join(sorted(unknown))}")
    out = Path(args.root) / "kaggle/xai-v2-collected"
    for name in args.names or REFS:
        ref = REFS[name]
        st = query_status(ref)
        print(f"{name:24s} {ref:48s} {st}", flush=True)
        # CANCEL_ACKNOWLEDGED (e.g. the 12 h limit) still leaves the seeds finished before the cut.
        if st in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}:
            pull_output(name, ref, out)


if __name__ == "__main__":
    main()
