#!/usr/bin/env python3
"""Diagnose the graph-size shortcut: detection and XAI v2 metrics split by FCG size.

Three parts, all light enough for the local machine (~2 min with 10 processes):

1. ``stats``: per-APK node/edge counts and security-concept presence for every
   validation/test APK and a fixed sample of train APKs (seed 0), written to parquet.
2. ``detection``: test PR-AUC per year and per size stratum (small < ``--cut`` nodes,
   large >= ``--cut``) for each model's seed-averaged rank score, next to a size-only score
   (-log nodes).
3. ``xai``: per-APK T1 ΔC, T2 ΔC, T1 κ@3 and T2 κ@10 from ``rank_xai_v2`` averaged
   inside each size stratum.

Runs are given as ``name=glob`` where the glob matches the seed folders
(``.../<model>/seed_*``) for detection, or the XAI v2 test reports for ``xai``.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _graph_row(row: dict) -> dict:
    path = Path(row["fcg_path"])
    names = json.loads((path.parent / "mapping.json").read_text()).get("feature_names", [])
    with np.load(path, allow_pickle=False) as raw:
        x = raw["x"]
        n_edges = raw["edge_index"].shape[1]
    sec = [i for i, n in enumerate(names) if n.startswith("security.")]
    present = x[:, sec] > 0
    out = {
        "apk_sha256": row["apk_sha256"],
        "split": row["split"],
        "year": row["year"],
        "label": row["label"],
        "nodes": x.shape[0],
        "edges": n_edges,
        "sec_any_frac": float(present.any(1).mean()),
    }
    for j, i in enumerate(sec):
        out["has:" + names[i].removeprefix("security.")] = int(present[:, j].any())
    # Packing indicators from the APK folder (<sha>/views/fcg/<sha>/graph.npz -> <sha>/).
    apk_dir = path.parents[3]
    counts = json.loads((apk_dir / "quality-report.json").read_text())["samples"][0]["counts"]
    out.update(
        dex_classes=counts.get("classes", 0),
        dex_methods=counts.get("methods", 0),
        components=counts.get("components", 0),
        native_libraries=counts.get("native_libraries", 0),
        apk_mb=float(pd.read_parquet(apk_dir / "samples.parquet").apk_size.iloc[0]) / 2**20,
    )
    # A manifest component must be a class; more components than dex classes means the code is hidden.
    out["packed_stub"] = int(out["components"] > out["dex_classes"] or out["dex_classes"] < 100)
    return out


def cmd_stats(args: argparse.Namespace) -> None:
    from android_models.catalog import load_catalog

    rows = [
        r
        for r in load_catalog(args.data / "metadata/catalog.parquet", artifact_root=args.data)
        if r["analysis_status"] == "usable" and r.get("fcg_path")
    ]
    train = [r for r in rows if r["split"] == "train"]
    keep = [r for r in rows if r["split"] != "train"] + random.Random(0).sample(train, args.train_sample)
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(ex.map(_graph_row, keep, chunksize=8))
    df.to_parquet(args.out)
    bins = [0, 1_000, 5_000, 20_000, 50_000, np.inf]
    df["bin"] = pd.cut(df.nodes, bins, labels=["<1k", "1-5k", "5-20k", "20-50k", ">50k"])
    print(df.groupby(["split", "bin"], observed=False).label.agg(["size", "mean"]).unstack(0).round(2).to_string())
    print(df.groupby("bin", observed=False)[["dex_classes", "components", "native_libraries", "apk_mb"]].median().to_string())
    print(pd.crosstab(df.nodes < 1_000, df.packed_stub, rownames=["nodes<1k"], colnames=["packed_stub"]))
    print(df.groupby(["split", "packed_stub"]).label.agg(["size", "mean"]).round(2).to_string())
    for (split, year), g in df.groupby(["split", "year"]):
        print(f"{split} {year}: AUC(-log nodes) = {roc_auc_score(g.label, -np.log(g.nodes)):.3f}")


def _seed_scores(pattern: str) -> pd.DataFrame:
    frames = []
    # Cut kernels leave empty seed folders; the completing kernel holds that seed instead.
    found = sorted(p for p in glob.glob(f"{pattern}/metrics/predictions.parquet"))
    for path in found:
        seed_dir = Path(path).parents[1]
        pred = pd.read_parquet(path)
        test = pred[pred.split == "test"].set_index("apk_sha256")
        # Ranks only need order: raw score (ML), logit (GNN), else probability; LinearSVC has no probability.
        column = next(c for c in ("score", "logit", "probability") if c in test and test[c].notna().all())
        frames.append(test[column].rank(pct=True).rename(seed_dir.name))
        base = test[["year", "label"]]
    if len(frames) != 3:
        raise SystemExit(f"{pattern}: expected 3 seeds, found {len(frames)}")
    return base.join(pd.concat(frames, axis=1).mean(axis=1).rename("score"))


def cmd_detection(args: argparse.Namespace) -> None:
    stats = pd.read_parquet(args.stats).set_index("apk_sha256")
    table = {}
    for item in args.run:
        name, pattern = item.split("=", 1)
        df = _seed_scores(pattern).join(stats["nodes"])
        if "size_only" not in table:
            table["size_only"] = df.assign(score=-np.log(df.nodes))
        table[name] = df
    out = {}
    for name, df in table.items():
        masks = {"all": df.nodes > 0, f"small<{args.cut}": df.nodes < args.cut, f"large>={args.cut}": df.nodes >= args.cut}
        masks.update({str(y): df.year == y for y in sorted(df.year.unique())})
        out[name] = {k: average_precision_score(df.label[m], df.score[m]) for k, m in masks.items()}
    first = next(iter(table.values()))
    print({k: (int(m.sum()), int(first.label[m].sum())) for k, m in {"large": first.nodes >= args.cut, "small": first.nodes < args.cut}.items()})
    print(pd.DataFrame(out).T.round(3).to_string())


def cmd_xai(args: argparse.Namespace) -> None:
    import rank_xai_v2 as rank

    print(f"{'model':24s} seeds | T1 ΔC s/l | T2 ΔC s/l | T1 κ@3 s/l | T2 κ@10 s/l   (s < {args.cut} <= l nodes)")
    for item in args.run:
        name, pattern = item.split("=", 1)
        reports = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(pattern))]
        order = {r["apk_sha256"]: i for i, r in enumerate(reports[0]["rows"])}
        for rep in reports:
            rep["rows"].sort(key=lambda r: order[r["apk_sha256"]])
        large = np.array([r["nodes"] for r in reports[0]["rows"]]) >= args.cut
        _, t1 = rank.summarize_tier1(reports)
        _, t2 = rank.summarize_tier2(reports)
        cells = []
        for arr in (t1["t1_delta_c"], t2["t2_delta_c"], t1["t1_kappa3"], t2["t2_kappa10"]):
            a = np.asarray(arr, dtype=float)
            cells.append(f"{a[~large].mean():.3f} {a[large].mean():.3f}")
        print(f"{name:24s} {len(reports)}     | " + " | ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stats")
    p.add_argument("--data", type=Path, required=True, help="ml-fcg-by-split root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-sample", type=int, default=1200)
    p.add_argument("--workers", type=int, default=10)
    for name in ("detection", "xai"):
        p = sub.add_parser(name)
        p.add_argument("--run", action="append", required=True, help="name=glob")
        p.add_argument("--cut", type=int, default=5000)
        if name == "detection":
            p.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args()
    {"stats": cmd_stats, "detection": cmd_detection, "xai": cmd_xai}[args.cmd](args)


if __name__ == "__main__":
    main()
