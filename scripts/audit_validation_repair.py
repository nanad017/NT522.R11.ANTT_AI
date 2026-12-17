"""Verify repair provenance and expose only missing validation epochs to the rebuild."""

import json
import sys
from pathlib import Path

from audit_bounded_rescore import audit, digest
from stage_validation_repair import plan


def repair_root(k, model):
    stage = k / "repair-17"
    exact = (stage / f"{model}.accepted").read_text().strip()
    meta = json.loads((stage / model / "kernel-metadata.json").read_text())
    ref, version = exact.rsplit("/", 1)
    folder = k / "xai-v2-collected" / f"repair17-{model}" / f"v{version}"
    if meta["id"] != ref or json.loads((folder / ".collected.json").read_text())["ref"] != exact:
        raise ValueError(f"Wrong repair version for {model}")
    return folder / "apkdetect"


def verify(k, model, pairs):
    family = model.split("_")[1]
    exact = (k / f"{family}-17" / f"{model}.accepted").read_text().strip()
    version = exact.split("/")[-1]
    folder = k / "xai-v2-collected" / f"{family}17-{model}" / f"v{version}"
    original = folder / "apkdetect"
    extra = repair_root(k, model)
    meta = json.loads((extra / "provenance.json").read_text())
    expected = json.loads((original / "provenance.json").read_text())
    if (
        json.loads((folder / ".collected.json").read_text())["ref"] != exact
        or meta["training_ref"] != exact
        or meta["code_overlay_sha256"] != expected["code_overlay_sha256"]
        or meta["jobs"] != [f"{model}:{s}:{e}" for s, e in pairs]
    ):
        raise ValueError(f"Repair provenance mismatch for {model}")
    for seed, epoch in pairs:
        relative = Path(model) / f"seed_{seed}"
        ck = relative / "checkpoints/epochs" / f"epoch_{epoch - 1:02d}"
        for key in (
            relative / "metrics/predictions.parquet",
            ck / "checkpoint.json",
            ck / "checkpoint.safetensors",
        ):
            if meta["saved_hashes"][str(key)] != digest(original / key):
                raise ValueError(f"Repair input differs: {key}")
        unit = Path(f"epoch_{epoch:02d}") / relative
        if (original / unit / f"{model}-{seed}-validation-v2.json").exists():
            raise ValueError(f"Duplicate original report: {unit}")
        if json.loads((extra / unit / "status.json").read_text())["status"] != "complete":
            raise ValueError(f"Unfinished repair: {unit}")
        audit(original, extra, seed, epoch, model)
    return extra


if __name__ == "__main__":
    for name, tasks in plan().items():
        if name == sys.argv[2] or name.startswith(f"gcn_{sys.argv[2]}_"):
            print(verify(Path(sys.argv[1]), name, tasks))
