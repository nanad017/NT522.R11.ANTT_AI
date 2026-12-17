"""Check how often ranking is active and measure the residual's share on test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.training.residual_fixed import BOUNDED_VARIANTS, FPR_VARIANTS, NODE_VARIANTS, RECALL_VARIANTS, VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collected", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    family = p.add_mutually_exclusive_group()
    family.add_argument("--bounded", dest="group", action="store_const", const="bounded")
    family.add_argument("--recall", dest="group", action="store_const", const="recall")
    p.set_defaults(group="residual")
    args = p.parse_args()
    rows = []
    for kind in VARIANTS:
        if kind in NODE_VARIANTS + FPR_VARIANTS:
            continue
        group = "residual"
        if kind in BOUNDED_VARIANTS:
            group = "bounded"
        elif kind in RECALL_VARIANTS:
            group = "recall"
        if group != args.group:
            continue
        version = "v2" if kind == "gcn_res32" else "v1"
        if group == "recall":
            receipt = args.collected.parent / "recall-16" / f"{kind}.accepted"
            version = "v" + receipt.read_text().strip().split("/")[-1]
        root = args.collected / f"{group}-{kind}/{version}/apkdetect"
        for seed in [13, 42, 2026]:
            run = root / kind / f"seed_{seed}"
            history = json.loads((run / "history.json").read_text())
            row = dict(model=kind, seed=seed)
            if not kind.startswith("gcn_res"):
                for field in ("rank_pairs", "rank_batches", "total_batches"):
                    row[field] = sum(h[field] for h in history)
                row["ranking_batch_fraction"] = row["rank_batches"] / row["total_batches"]
            if not kind.startswith("gcn_rank"):
                report = root / "xai_v2" / f"{kind}-{seed}-test-v2.json"
                if not report.exists() and (kind, seed) == ("gcn_res64_s035", 13):
                    report = args.collected / "bounded-rescore/v1/apkdetect/xai_v2" / report.name
                    if not report.exists():
                        print(f"Missing {report}, skipping incomplete seed")
                        continue
                records = json.loads(report.read_text())["rows"]
                base = np.array([r["base_logit"] for r in records])
                residual = np.array([r["residual_logit"] for r in records])
                table = pd.read_parquet(run / "metrics/predictions.parquet").set_index("apk_sha256")
                saved = table.loc[[r["apk_sha256"] for r in records], "logit"].to_numpy()
                row["max_logit_error"] = float(np.max(np.abs(saved - base - residual)))
                if not np.isfinite(row["max_logit_error"]) or len(records) != 903:
                    raise ValueError(run)
                row["mean_abs_residual"] = float(np.abs(residual).mean())
                row["residual_abs_share"] = np.abs(residual).sum() / max(
                    1e-12, np.abs(base).sum() + np.abs(residual).sum())
            rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "diagnostics-per-seed.csv", index=False)


if __name__ == "__main__":
    main()
