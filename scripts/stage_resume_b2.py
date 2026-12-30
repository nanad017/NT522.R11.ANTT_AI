"""Attach the verified B2 kernel and inherit its first 12 epochs for each late branch."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from stage_fixed_epoch_kernel import _cell
from stage_xai_rescore import _code_overlay

SOURCE = "hiulhuy/apkdetect-bounded-birch-ridge/1"
STEM = "silver-orchard"
SEEDS = (13, 42, 2026)
MODELS = ("late_b2_control", "late_b2_consistent")


def stage(k):
    folder = k / "xai-v2-collected/bounded-gcn_res64_s02/v1"
    assert json.loads((folder / ".collected.json").read_text())["ref"] == SOURCE
    base = folder / "apkdetect/gcn_res64_s02"
    campaign = k / "resume-b2-20"
    out = campaign / STEM
    jobs = [f"{model}:{seed}" for seed in SEEDS for model in MODELS]
    hashes = {}
    for seed in SEEDS:
        for i in range(12):
            for name in ("checkpoint.json", "checkpoint.safetensors", "training_state.pt"):
                rel = f"seed_{seed}/checkpoints/epochs/epoch_{i:02d}/{name}"
                hashes[rel] = hashlib.sha256((base / rel).read_bytes()).hexdigest()
    subprocess.run([sys.executable, "scripts/stage_fixed_epoch_kernel.py",
                    "--id", f"hiulhuy/apkdetect-{STEM}", "--title", "APKDetect Silver Orchard",
                    "--jobs", *jobs, "--xai-splits", "validation", "--out", out], check=True)
    path = out / "run.ipynb"
    nb = json.loads(path.read_text())
    inherit = f"""parent_ref = {SOURCE!r}
owner, slug, version = parent_ref.split("/")
roots = [Path("/kaggle/input/notebooks") / owner / slug, Path("/kaggle/input") / slug]
base = next(root / "apkdetect/gcn_res64_s02" for root in roots if (root / "apkdetect/gcn_res64_s02").is_dir())
hashes = {hashes!r}
for rel, expected in hashes.items():
    if hashlib.sha256((base / rel).read_bytes()).hexdigest() != expected:
        raise ValueError(rel)
    for kind in {MODELS!r}:
        dst = work / kind / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(base / rel, dst)
provenance.update(parent_ref=parent_ref, inherited_sha256=hashes, resume_epoch_index=12)
(work / "provenance.json").write_text(json.dumps(provenance, indent=2))
"""
    nb["cells"].insert(2, _cell("code", inherit))
    for cell in nb["cells"][1:]:
        compile("".join(cell["source"]), "notebook", "exec")
    path.write_text(json.dumps(nb, indent=1))
    meta_path = out / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["kernel_sources"] = [SOURCE.rsplit("/", 1)[0]]
    meta_path.write_text(json.dumps(meta, indent=2))
    sha = _code_overlay(path)[1]
    rows = [dict(model=m, seed=s, collector="resume20-" + STEM, gpu=gpu,
                 order_on_gpu=i, overlay_sha256=sha)
            for i, s in enumerate(SEEDS, 1) for gpu, m in enumerate(MODELS)]
    (campaign / "plan.json").write_text(json.dumps(dict(rows=rows), indent=2))


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
