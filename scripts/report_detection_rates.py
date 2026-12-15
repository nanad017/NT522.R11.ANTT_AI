"""Report frozen-threshold test rates on the locked cohort and its subgroups."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rank_detection import SEEDS, discover, load_run


def counts(y, positive):
    tp = int((positive & (y == 1)).sum())
    fp = int((positive & (y == 0)).sum())
    p, n = int((y == 1).sum()), int((y == 0).sum())
    return dict(tp=tp, fn=p-tp, fp=fp, tn=n-fp, tpr=tp/p if p else None, fpr=fp/n if n else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/detection-rates"))
    args = parser.parse_args()
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet")
    stats = stats[stats.split == "test"].sort_values("apk_sha256")
    if len(stats) != 903 or stats.apk_sha256.nunique() != 903 or not stats.packed_stub.isin([0, 1]).all():
        raise ValueError("Invalid test cohort")
    rows = []
    for model, paths in sorted(discover(args.roots).items()):
        if sorted(paths) != list(SEEDS):
            raise ValueError(f"Incomplete model {model}")
        for seed, path in sorted(paths.items()):
            run = load_run(path)
            test = run["splits"]["test"]
            y = test["y"]
            if (not run["threshold_reproduced"] or test["sha"] != stats.apk_sha256.tolist()
                    or not np.array_equal(y, stats.label)):
                raise ValueError(path)
            positive = test["score"] >= run["threshold"]
            for year in ["all", *sorted(stats.year.unique())]:
                mask = np.ones(len(y), bool) if year == "all" else stats.year.eq(year).to_numpy()
                for group, flag in (("all", None), ("code", 0), ("packed_stub", 1)):
                    sub = mask if flag is None else mask & stats.packed_stub.eq(flag).to_numpy()
                    rows.append(dict(model=model, seed=seed, threshold=run["threshold"], year=year,
                                     group=group, **counts(y[sub], positive[sub])))
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["model", "year", "group"], sort=False)[["tpr", "fpr"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    args.output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output/"per-seed.csv", index=False)
    summary.to_csv(args.output/"summary.csv", index=False)
    lines = ["# TPR và FPR trên test theo thời gian", "",
             "Malware là lớp dương. TPR = TP/(TP+FN), FPR = FP/(FP+TN). "
             "Mỗi seed giữ nguyên ngưỡng max-F1 của validation 2022 cho mọi nhóm. "
             "Báo trung bình ± SD mẫu qua ba seed. Dấu — khi mẫu số bằng 0. "
             "ConceptGINE và ConceptGINE-PG là thử nghiệm lịch sử.", ""]
    for (year, group), block in summary.groupby(["year", "group"], sort=False):
        lines.extend([f"## {year} · {group}", "", "| Model | TPR ↑ | FPR ↓ |", "|---|---:|---:|"])
        for row in block.itertuples():
            def fmt(mean, sd):
                return "—" if pd.isna(mean) else f"{mean:.4f} ± {sd:.4f}"
            lines.append(f"| {row.model} | {fmt(row.tpr_mean,row.tpr_std)} | {fmt(row.fpr_mean,row.fpr_std)} |")
        lines.append("")
    (args.output/"README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
