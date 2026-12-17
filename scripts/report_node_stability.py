"""Diagnose ties and repeated feature vectors on locked validation graphs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.catalog import load_catalog
from android_models.xai.metrics import cross_seed_stability


def profile(root, model, data):
    records = {r["apk_sha256"]: r for r in load_catalog(data / "metadata/catalog.parquet", artifact_root=data)
               if r["split"] == "validation" and r.get("fcg_path")}
    keys = sorted(records)
    if len(keys) != 584:
        raise ValueError("Wrong cohort")
    runs = []
    for seed in (13, 42, 2026):
        report = json.loads((root / "xai_v2" / f"{model}-{seed}-validation-v2.json").read_text())
        rows = report["rows"]
        if (report["model"], report["seed"], report["split"]) != (model, seed, "validation"):
            raise ValueError("Wrong run")
        if [r["apk_sha256"] for r in rows] != keys:
            raise ValueError("Wrong order")
        runs.append(rows)
    sizes = [r["nodes"] for r in runs[0]]
    features = []
    for sha, n in zip(keys, sizes, strict=True):
        with np.load(records[sha]["fcg_path"], allow_pickle=False) as graph:
            x = np.ascontiguousarray(graph["x"], dtype=np.float32)
        if len(x) != n or not np.isfinite(x).all():
            raise ValueError(sha)
        x[x == 0] = 0
        _, counts = np.unique(x.view(np.dtype((np.void, x.strides[0]))), return_counts=True)
        features.append(counts[counts > 1].sum() / n)
    out = []
    for key in ("tier2", "tier2_intrinsic"):
        ids = [[np.asarray(r[key]["top_unit_ids"]) for r in rows] for rows in runs]
        scores = [[np.asarray(r[key]["top_unit_scores"]) for r in rows] for rows in runs]
        stability = cross_seed_stability(ids, scores, sizes, (10, 50))
        for i, sha in enumerate(keys):
            ranked = [np.sort(s[i])[::-1] for s in scores]
            tie = any(len(v) > 10 and v[9] == v[10] for v in ranked)
            out.append(dict(model=model, method=key, apk_sha256=sha, nodes=sizes[i],
                            repeated_fraction=features[i], boundary_tie=tie,
                            kappa10=stability["per_apk"]["kappa"][10][i]))
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="gcn_res64_s02")
    args = parser.parse_args()
    df = profile(args.root, args.model, args.data)
    df["size"] = pd.cut(df.nodes, [0, 10, 100, 1000, 10000, np.inf])
    correlations = []
    for (method, size), group in df.groupby(["method", "size"], observed=True):
        correlations.append(dict(method=method, size=size, n=len(group),
                                 rho=group.repeated_fraction.corr(group.kappa10, method="spearman")
                                 if len(group) >= 20 else None))
    df["majority_repeated"] = df.repeated_fraction > .5
    summary = df.groupby(["model", "method", "size", "majority_repeated", "boundary_tie"],
                         observed=True).agg(n=("nodes", "size"), kappa10=("kappa10", "mean"),
                                            repeated_fraction=("repeated_fraction", "mean"))
    args.output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(correlations).to_csv(args.output / f"{args.model}-correlation.csv", index=False)
    summary.to_csv(args.output / f"{args.model}-stability.csv")
    print(summary.to_string())
