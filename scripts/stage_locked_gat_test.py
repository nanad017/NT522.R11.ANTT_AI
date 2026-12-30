"""One frozen Transfer-17 GAT Hard Consistent candidate. Reuse training overlay and frozen validation thresholds."""

import csv
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from report_tpr_budget import recall_threshold
from stage_locked_test import evaluate
from stage_recall_recovery import prepare_saved
from stage_xai_rescore import _code_overlay

MODEL = "transfer_gat_hard_consistent"
SEEDS = (13, 42, 2026)


def stage(k: Path, owner: str = "heykewtiie", slug: str = "apkdetect-locked-gat-birch-cove",
          title: str = "APKDetect Locked GAT Birch Cove") -> None:
    if re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") != slug:
        raise SystemExit("title does not produce the slug (LESSON_OP: ghost refs)")
    with Path("archive/results/transfer-17/jobs.csv").open() as stream:
        rows = {
            int(r["seed"]): r
            for r in csv.DictReader(stream)
            if r["model"] == MODEL
        }
    assert set(rows) == set(SEEDS), rows
    # Use seed 13's training notebook as template; verify all 3 seeds share identical code overlay.
    first_name = rows[13]["collector"].removeprefix("transfer17-")
    original_nb_dir = k / "transfer-17" / first_name
    nb = json.loads((original_nb_dir / "run.ipynb").read_text())
    meta = json.loads((original_nb_dir / "kernel-metadata.json").read_text())
    template_sha = _code_overlay(original_nb_dir / "run.ipynb")[1]

    out = k / "locked-gat-18" / MODEL
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    kernel_id = f"{owner}/{slug}"
    meta.update(id=kernel_id, title=title)
    dataset_id = kernel_id + "-runs"
    meta["dataset_sources"] = [meta["dataset_sources"][0], dataset_id]
    (dataset / "dataset-metadata.json").write_text(
        json.dumps(
            {"id": dataset_id, "title": title + " Runs", "licenses": [{"name": "other"}]}
        )
    )

    lock = {}
    manifest = {}
    training_refs = {}
    zip_path = dataset / "saved.zip"
    if zip_path.exists():
        zip_path.unlink()
    with ZipFile(zip_path, "x", ZIP_DEFLATED) as bundle:
        for seed in SEEDS:
            row = rows[seed]
            collector = row["collector"]
            name = collector.removeprefix("transfer17-")
            ref = (k / "transfer-17" / f"{name}.accepted").read_text().strip()
            assert ref == row["ref"]
            version = k / "xai-v2-collected" / collector / ("v" + ref.split("/")[-1])
            assert json.loads((version / ".collected.json").read_text())["ref"] == ref
            root = version / "apkdetect"
            assert (
                template_sha
                == _code_overlay(k / "transfer-17" / name / "run.ipynb")[1]
                == json.loads((root / "provenance.json").read_text())["code_overlay_sha256"]
                == row["overlay_sha256"]
            )
            training_refs[str(seed)] = ref
            run = root / MODEL / f"seed_{seed}"
            frame = pd.read_parquet(run / "metrics/predictions.parquet")
            (cutoff,) = frame.threshold.unique()
            val = frame.query("split == 'validation'")
            benign = val.query("label == 0")
            assert len(val) == 584 and len(benign) == 300
            caps = {}
            for cap in (1, 3, 5):
                thr = float(
                    recall_threshold(
                        {"score": val.logit.to_numpy(float), "y": val.label.to_numpy(int)}, cap
                    )
                )
                assert (benign.logit.to_numpy(float) >= thr).sum() <= 3 * cap
                caps[str(cap)] = thr
            lock[str(seed)] = {
                "max_f1_probability": float(cutoff),
                "logit_caps": caps,
            }
            for key in (
                "metrics/predictions.parquet",
                "checkpoints/checkpoint.json",
                "checkpoints/checkpoint.safetensors",
            ):
                path = run / key
                rel_name = str(path.relative_to(root))
                raw = path.read_bytes()
                manifest[rel_name] = hashlib.sha256(raw).hexdigest()
                bundle.writestr(rel_name, raw)

    protocol = {
        "model": MODEL,
        "epoch": 16,
        "training_refs": training_refs,
        "thresholds": lock,
        "saved_hashes": manifest,
    }
    (out / "lock.json").write_text(json.dumps(protocol, indent=2) + "\n")
    res_dir = Path("archive/results/locked-gat-18")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "lock.json").write_text(json.dumps(protocol, indent=2) + "\n")

    nb["cells"][0]["source"] = ["# Locked evaluation of GAT Hard Consistent, epoch 16\n"]
    pre = f"""from contextlib import nullcontext
{inspect.getsource(prepare_saved)}
saved = prepare_saved(Path("/kaggle/input"), {dataset_id!r}, Path("/tmp/locked-saved"), {manifest!r})
provenance.update({protocol!r}, xai_splits=["test"])
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
sys.path.insert(0, str(source / "src"))
"""
    nb["cells"][-2]["source"] = pre.splitlines(True) + nb["cells"][-2]["source"]
    nb["cells"][-1]["source"] = (
        inspect.getsource(evaluate) + f"\nevaluate(saved, work, data, cache, source, {MODEL!r})\n"
    ).splitlines(True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "locked-gat", "exec")
    (out / "run.ipynb").write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Staged {kernel_id} -> {out} (overlay={template_sha[:12]})")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
