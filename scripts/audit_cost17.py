"""Audit Cost-17 against its staged predictions and summarize complete passing models."""

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from stage_detector_cost_kernel import SEEDS


def audit(stage, output):
    exact = (stage / "accepted").read_text().strip()
    _, slug, version = exact.split("/")
    root = (
        stage.parent
        / "xai-v2-collected"
        / slug.replace("apkdetect-cost-", "cost17-")
        / f"v{version}"
    )
    if json.loads((root / ".collected.json").read_text())["ref"] != exact:
        raise ValueError("Wrong collector version")
    rows, differences, paths = [], [], {}
    with ZipFile(stage / "kernel/dataset/detector-runs.zip") as bundle:
        models = sorted(
            {p.split("/")[1] for p in bundle.namelist() if p.endswith("predictions.parquet")}
        )
        for model in models:
            for seed in SEEDS:
                path = root / "apkdetect" / f"{model}-{seed}-cost.json"
                report = json.loads(path.read_text())
                data = pd.DataFrame(report["rows"]).set_index("apk_sha256")
                key = f"detector-runs/{model}/seed_{seed}/metrics/predictions.parquet"
                ref = pd.read_parquet(io.BytesIO(bundle.read(key))).query("split == 'validation'")
                ref = ref.set_index("apk_sha256").sort_index()
                data = data.sort_index()
                if (
                    not data.index.is_unique
                    or len(data) != 584
                    or not data.index.equals(ref.index)
                    or not (data[["year", "label"]] == ref[["year", "label"]]).all().all()
                    or not (data.reference_verdict == ref.prediction).all()
                    or (report["model"], report["seed"], report["split"])
                    != (model, seed, "validation")
                ):
                    raise ValueError(f"Invalid validation reference for {path}")
                mismatch = data.verdict != data.reference_verdict
                for sha in data.index[mismatch]:
                    differences.append(
                        {
                            "model": model,
                            "seed": seed,
                            "apk_sha256": sha,
                            "probability": ref.at[sha, "probability"],
                            "threshold": ref.at[sha, "threshold"],
                            "reference": data.at[sha, "reference_verdict"],
                            "verdict": data.at[sha, "verdict"],
                            "error": data.at[sha, "score_error"],
                        }
                    )
                rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "apks": len(data),
                        "changed": mismatch.sum(),
                        "max_error": data.score_error.max(),
                        "p95_ms": np.percentile(data.latency_ms, 95),
                        "peak_mib": data.peak_rss_mib.max(),
                        "parity": not mismatch.any() and data.score_error.between(0, 1e-4).all(),
                    }
                )
                paths[model, seed] = path
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "diagnostics.csv", index=False)
    pd.DataFrame(differences).to_csv(output / "differences.csv", index=False)
    passed = [m for m in models if frame.loc[frame.model == m, "parity"].all()]
    if not passed:
        raise ValueError("No model passed all seeds")
    with tempfile.TemporaryDirectory() as folder:
        for (model, seed), path in paths.items():
            if model in passed:
                (Path(folder) / path.name).symlink_to(path.resolve())
        subprocess.run(
            [
                sys.executable,
                "scripts/summarize_detector_cost.py",
                "--input",
                folder,
                "--output",
                output,
                "--graph-stats",
                "results/size-shortcut/graph-stats.parquet",
                "--split",
                "validation",
                "--gnn-only",
                "--gnns",
                *passed,
            ],
            check=True,
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
