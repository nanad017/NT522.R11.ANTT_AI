"""Stage recovery of recall-16 sqrt_memory v1, retaining the training overlay."""
import hashlib
import inspect
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
from stage_xai_rescore import _code_overlay

MODEL = "gcn_s035_sqrt_memory"
SLUG = "apkdetect-recall-cedar-brook"
TITLE = "APKDetect Recall Cedar Brook"
SHA = "594628cf5ae73f4feda443ea64e4d9e3211bb477c448603bdbf63302689ffa64"


def prepare_saved(inputs, dataset_id, target, manifest):
    owner, slug = dataset_id.split("/")
    for base in (inputs / "datasets" / owner / slug, inputs / slug):
        if base.is_dir():
            break
    else:
        raise FileNotFoundError(dataset_id)
    archive = base / "saved.zip"
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) if archive.is_file() else nullcontext() as bundle:
        for name, digest in manifest.items():
            raw = bundle.read(name) if bundle else (base / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Recovery input mismatch: {name}")
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    return target


def stage(kaggle):
    root = kaggle / "recall-16"
    original = root / MODEL
    version = kaggle / "xai-v2-collected" / f"recall-{MODEL}" / "v1"
    ref = (root / f"{MODEL}.accepted").read_text().strip()
    meta = json.loads((original / "kernel-metadata.json").read_text())
    if ref != meta["id"] + "/1" or json.loads((version / ".collected.json").read_text())["ref"] != ref:
        raise ValueError("Unexpected training version")
    owner = ref.split("/")[0]
    output = root / "recovery2"
    dataset = output / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    source = version / "apkdetect"
    _, digest = _code_overlay(original / "run.ipynb")
    if digest != json.loads((source / "provenance.json").read_text())["code_overlay_sha256"]:
        raise ValueError("Training code mismatch")
    jobs = []
    bundle = dataset / "saved.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        archive.write(source / "provenance.json", "training-provenance.json")
        archive.write(Path(__file__).with_name("probe_validation_batch.py"), "probe.py")
        stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet")
        archive.writestr("stats.parquet", stats.loc[stats.split == "validation",
                         ["apk_sha256", "split", "nodes", "edges"]].to_parquet(index=False))
        for seed in (13, 42, 2026):
            run = source / MODEL / f"seed_{seed}"
            archive.write(run / "metrics/predictions.parquet", f"{MODEL}/seed_{seed}/metrics/predictions.parquet")
            for epoch in range(1, 17):
                directory = run / "checkpoints"
                if epoch < 16:
                    jobs.append(f"{MODEL}:{seed}:{epoch}")
                    directory = directory / "epochs" / f"epoch_{epoch-1:02d}"
                for name in ("checkpoint.json", "checkpoint.safetensors"):
                    archive.write(directory / name, (directory / name).relative_to(source))
    with ZipFile(bundle) as archive:
        manifest = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    checksum = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    dataset_id = f"{owner}/apkdetect-recall-maple-creek-runs"
    (dataset / "dataset-metadata.json").write_text(json.dumps(dict(
        id=dataset_id, title="APKDetect Recall Maple Creek Runs", licenses=[dict(name="other")])))
    meta.update(id=f"{owner}/{SLUG}", title=TITLE, is_private=True)
    meta["dataset_sources"].append(dataset_id)
    nb = json.loads((original / "run.ipynb").read_text())
    nb["cells"][0]["source"] = [f"# {TITLE} — validation recovery from {ref}"]
    preflight = f'''from contextlib import nullcontext
{inspect.getsource(prepare_saved)}
saved = prepare_saved(Path("/kaggle/input"), "{dataset_id}", Path("/tmp/recall-saved"), {manifest!r})
print("Verified {len(manifest)} recovery files")
'''
    nb["cells"][-2]["source"] = preflight.splitlines(keepends=True) + nb["cells"][-2]["source"]
    run_code = f'''shutil.copy(saved / "training-provenance.json", work)
provenance.update(training_ref="{ref}", saved_manifest_sha256="{checksum}", jobs={jobs!r},
                  final_validation="{MODEL}:2026", xai_splits=["validation"])
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
with (work / "batch-replay.json").open("w") as log:
    probe = subprocess.run([sys.executable, str(saved / "probe.py"), "--data", str(data),
        "--run", str(saved / "{MODEL}/seed_2026"), "--sha", "{SHA}", "--device", "cuda:0",
        "--stats", str(saved / "stats.parquet")], stdout=log)
reports = work / "xai_v2"
reports.mkdir(exist_ok=True)
with (work / "validation-2026.log").open("w") as log:
    final = subprocess.run([sys.executable, str(source / "scripts/explain_v2.py"), "--data", str(data),
        "--experiments", str(saved), "--model", "{MODEL}", "--seed", "2026", "--split", "validation",
        "--device", "cuda:0", "--output", str(reports / "{MODEL}-2026-validation-v2.json")],
        stdout=log, stderr=subprocess.STDOUT)
(work / "status.json").write_text(json.dumps(dict(probe=probe.returncode, final=final.returncode)))
subprocess.run([sys.executable, str(source / "scripts/score_fixed_gnn_epochs.py"),
    "--cache", str(cache), "--data", str(data), "--source", str(saved),
    "--output", str(work), "--device", "auto", "--jobs", *provenance["jobs"]], check=True, cwd=source)
print("Final validation return code", final.returncode)
'''
    nb["cells"][-1]["source"] = run_code.splitlines(keepends=True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "recovery", "exec")
    (output / "run.ipynb").write_text(json.dumps(nb))
    (output / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(output, checksum)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
