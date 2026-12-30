"""Screen paired validation results. Keep operating points separate from XAI and AP."""
import sys
from pathlib import Path

import pandas as pd

KEY = ["model", "compared_to"]
PRIMARY = {"t1_delta_c", "t2_delta_c", "t1_kappa3", "t2_kappa10"}


def screen(folder: Path):
    ap = pd.read_csv(folder / "paired-pr-auc.csv").rename(columns={"reference": "compared_to"})
    xai = pd.read_csv(folder / "paired-xai.csv")
    rates = pd.read_csv(folder / "paired-rates.csv")
    rows = []
    for pair in ap.itertuples():
        name, ref = pair.model, pair.compared_to
        metrics = xai.query("model == @name and compared_to == @ref")
        budgets = rates.query("model == @name and compared_to == @ref")
        row = dict(model=name, compared_to=ref, delta_ap=pair.delta, lower_ap=pair.ci95_low)
        for group, prefix in (("all", ""), ("code", "code_")):
            part = metrics[metrics.group == group]
            if len(part) != 4 or set(part.metric) != PRIMARY:
                raise ValueError(f"Incomplete primary XAI metrics for {name}/{ref}/{group}")
            row[prefix + "gains"] = int((part.low > 0).sum())
            row[prefix + "losses"] = int((part.high < 0).sum())
        row["passes_ap_xai"] = (pair.ci95_low > -0.01 and row["gains"] > 0
                                and row["losses"] == 0)
        for cap in (1, 3, 5):
            point = budgets[budgets.cap == cap].set_index("metric")
            if not point.index.is_unique:
                raise ValueError("Duplicate rate")
            for metric in ("tpr", "fpr", "code_tpr", "code_fpr"):
                row[f"delta_{metric}_{cap}"] = point.loc[metric, "delta"]
        rows.append(row)
    result = pd.DataFrame(rows).set_index(KEY)
    if not result.index.is_unique:
        raise ValueError("Duplicate comparison")
    return result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        folder = Path(arg)
        screen(folder).to_csv(folder / "screen.csv")
