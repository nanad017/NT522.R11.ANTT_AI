"""Check partial evidence cost reports against the exact saved test predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted((args.collected / "evidence-cost/v2/apkdetect").glob("*-cost.json")):
        report = json.loads(path.read_text())
        model, seed = report["model"], report["seed"]
        name = f"fixed-gnn-s{seed}" if model in ("gcn", "gat") else f"evidence-{model}"
        root = args.collected / name / "v1/apkdetect" / model / f"seed_{seed}"
        saved = pd.read_parquet(root / "metrics/predictions.parquet").query("split == 'test'").set_index("apk_sha256")
        measured = pd.DataFrame(report["rows"]).set_index("apk_sha256")
        if len(measured) != 903 or not measured.index.is_unique or set(saved.index) != set(measured.index):
            raise ValueError(path)
        saved = saved.loc[measured.index]
        for key in ("label", "year"):
            if not saved[key].eq(measured[key]).all():
                raise ValueError(f"{path}: {key}")
        logits = saved.logit.to_numpy(dtype=np.float64)
        correct = 1 / (1 + np.exp(-logits)) >= saved.threshold
        if not correct.eq(saved.prediction).all():
            raise ValueError(f"{path}: locked verdict")
        rounded = torch.tensor(logits, dtype=torch.float32).sigmoid().double().numpy() >= saved.threshold
        changed = measured.verdict.ne(correct)
        gap = (saved.probability - saved.threshold).abs()
        rows.append(dict(model=model, seed=seed, n=len(measured),
                         max_score_error=measured.score_error.max(),
                         over_1e_minus_4=(measured.score_error > 1e-4).sum(),
                         verdict_changes=changed.sum(), max_changed_margin=gap.where(changed, 0).max(),
                         reproduced_by_float32=(changed & rounded.ne(correct)).sum()))
    if not rows:
        raise ValueError("No v2 cost reports")
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
