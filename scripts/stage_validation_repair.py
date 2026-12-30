"""Rescore missing Node-17 and FPR-17 validation epochs with their original notebook code."""

import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from stage_recall_recovery import prepare_saved
from stage_xai_rescore import _code_overlay


def plan():
    groups = {}
    for family in ("node", "fpr"):
        with open(f"archive/results/{family}-17/missing-validation.csv") as stream:
            for row in csv.DictReader(stream):
                model = row["model"]
                seed, epoch = int(row["seed"]), int(row["epoch"])
                if (
                    not model.startswith(f"gcn_{family}_")
                    or seed not in (13, 42, 2026)
                    or not 1 <= epoch <= 15
                ):
                    raise ValueError(row)
                groups.setdefault(model, []).append((seed, epoch))
    if len(groups) != 6 or sum(map(len, groups.values())) != 110:
        raise ValueError("Unexpected recovery plan")
    return groups


def stage(k, model, pairs):
    family = model.split("_")[1]
    source = k / f"{family}-17" / model
    out = k / "repair-17" / model
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    meta = json.loads((source / "kernel-metadata.json").read_text())
    ref = source.with_suffix(".accepted").read_text().strip()
    version = k / "xai-v2-collected" / f"{family}17-{model}" / "v1"
    root = version / "apkdetect"
    notebook = source / "run.ipynb"
    assert ref == meta["id"] + "/1" == json.loads((version / ".collected.json").read_text())["ref"]
    assert (
        _code_overlay(notebook)[1]
        == json.loads((root / "provenance.json").read_text())["code_overlay_sha256"]
    )
    assert (
        len(set(pairs)) == len(pairs)
        and meta["is_private"]
        and meta["machine_shape"] == "NvidiaTeslaT4"
    )
    title = "APKDetect Repair17 " + model.replace("_", " ").title()
    meta.update(id=ref.split("/")[0] + "/" + title.lower().replace(" ", "-"), title=title)
    dataset_id = meta["id"] + "-runs"
    meta["dataset_sources"].append(dataset_id)
    files = set()
    jobs = []
    for seed, epoch in pairs:
        run = root / model / f"seed_{seed}"
        assert not (
            root / f"epoch_{epoch:02d}" / model / run.name / f"{model}-{seed}-validation-v2.json"
        ).exists()
        files.add(run / "metrics/predictions.parquet")
        for filename in ("checkpoint.json", "checkpoint.safetensors"):
            files.add(run / "checkpoints/epochs" / f"epoch_{epoch - 1:02d}" / filename)
        jobs.append(f"{model}:{seed}:{epoch}")
    bundle = dataset / "saved.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(root))
    with ZipFile(bundle) as archive:
        manifest = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
        assert len(manifest) == 2 * len(jobs) + 3
    (dataset / "dataset-metadata.json").write_text(
        json.dumps({"id": dataset_id, "title": title + " Runs", "licenses": [{"name": "other"}]})
    )
    nb = json.loads(notebook.read_text())
    nb["cells"][0]["source"] = [f"# {title} — validation epochs from {ref}"]
    preflight = f"""from contextlib import nullcontext
{inspect.getsource(prepare_saved)}
saved = prepare_saved(Path("/kaggle/input"), {dataset_id!r}, Path("/tmp/repair-saved"), {manifest!r})
provenance.update(training_ref={ref!r}, jobs={jobs!r}, xai_splits=["validation"], saved_hashes={manifest!r})
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
"""
    nb["cells"][-2]["source"] = preflight.splitlines(True) + nb["cells"][-2]["source"]
    nb["cells"][-1][
        "source"
    ] = """subprocess.run([sys.executable, str(source / "scripts/score_fixed_gnn_epochs.py"),
    "--cache", str(cache), "--data", str(data), "--source", str(saved),
    "--output", str(work), "--device", "auto", "--jobs", *provenance["jobs"]], check=True, cwd=source)
""".splitlines(True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "repair", "exec")
    (out / "run.ipynb").write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(meta["id"], len(jobs), bundle.stat().st_size)


if __name__ == "__main__":
    for name, tasks in plan().items():
        stage(Path(sys.argv[1]), name, tasks)
