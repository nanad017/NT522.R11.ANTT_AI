"""Verify recovered B3 or recall explanations against the original training run and saved weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(original, extra, seed, epoch, model="gcn_res64_s035", *, final_test=False):
    final = epoch == 16
    test = final and (final_test or model == "gcn_res64_s035")
    split = "test" if test else "validation"
    run = original / model / f"seed_{seed}"
    folder = extra / "xai_v2" if final else extra / f"epoch_{epoch:02d}" / model / f"seed_{seed}"
    checkpoint = run / "checkpoints"
    if not final:
        checkpoint = checkpoint / "epochs" / f"epoch_{epoch - 1:02d}"
    predictions = (run if final else folder) / "metrics/predictions.parquet"
    path = folder / f"{model}-{seed}-{split}-v2.json"
    report = json.loads(path.read_text())
    if (report["model"], report["seed"], report["split"]) != (model, seed, split):
        raise ValueError(f"Wrong run in {path}")
    if report["predictions_sha256"] != digest(predictions):
        raise ValueError(f"Prediction hash mismatch in {path}")
    for key in ("checkpoint.safetensors", "checkpoint.json"):
        if report["checkpoints_sha256"][key] != digest(checkpoint / key):
            raise ValueError(f"{key} mismatch in {path}")
    saved = pd.read_parquet(predictions).query("split == @split").set_index("apk_sha256")
    rows = pd.DataFrame(report["rows"]).set_index("apk_sha256")
    if (
        not rows.index.is_unique
        or not saved.index.is_unique
        or set(rows.index) != set(saved.index)
        or len(saved) != (903 if test else 584)
    ):
        raise ValueError(f"Invalid cohort in {path}")
    saved = saved.loc[rows.index]
    if not rows.label.eq(saved.label).all() or not rows.year.eq(saved.year).all():
        raise ValueError(f"Cohort labels or years differ in {path}")
    raw = rows.tier1.map(lambda t: t["raw_score"])
    diff = (raw - saved.logit).abs()
    cal = report["calibration"]
    mask = diff > 1e-4 + saved.logit.abs() * 1e-4
    same_label = (raw >= cal["raw_threshold"]) == (saved.logit >= cal["raw_threshold"])
    # The largest derivative of sigmoid is 1/4, giving a conservative Platt error bound.
    if (
        not np.isfinite(diff).all()
        or not same_label[mask].all()
        or (diff[mask] > 2e-4).any()
        or (diff[mask] * abs(cal["coef"]) / 4 > 1e-4).any()
    ):
        raise ValueError(f"Logit parity failed in {path}")
    return {
        "seed": seed,
        "epoch": epoch,
        "split": split,
        "n": len(saved),
        "max_logit_error": diff.max(),
        "fallback_count": mask.sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recall", action="store_true")
    args = parser.parse_args()
    extra = args.collected / "bounded-rescore/v1/apkdetect"
    original = args.collected / "bounded-gcn_res64_s035/v1/apkdetect"
    model = "gcn_res64_s035"
    if args.recall:
        model = "gcn_s035_sqrt_memory"
        original = args.collected / f"recall-{model}/v1/apkdetect"
        extra = args.collected / "recall-repair/v1/apkdetect"
    if (extra / "training-provenance.json").read_bytes() != (
        original / "provenance.json"
    ).read_bytes():
        raise ValueError("Training provenance mismatch")
    jobs = [(2026 if args.recall else 13, 16)] + [(s, e) for s in (13, 42, 2026) for e in range(1, 16)]
    verified = []
    errors = []
    for seed, epoch in jobs:
        try:
            folder = extra
            if args.recall and seed == 2026 and epoch in (13, 15, 16):
                folder = args.collected / "recall-replay/v1/apkdetect"
                marker = json.loads((folder.parent / ".collected.json").read_text())
                if marker["ref"] != "buidinh0303/apkdetect-recall-river-pine/1":
                    raise ValueError("Wrong replay version")
                if digest(folder / "training-provenance.json") != digest(original / "provenance.json"):
                    raise ValueError("Replay training provenance mismatch")
            verified.append(audit(original, folder, seed, epoch, model))
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{model} seed {seed} epoch {epoch}: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if errors:
        partial = args.output.with_suffix(".partial.csv")
        pd.DataFrame(verified).to_csv(partial, index=False)
        raise ValueError(f"Verified {len(verified)}/{len(jobs)} reports. See {partial}\n" + "\n".join(errors))
    pd.DataFrame(verified).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
