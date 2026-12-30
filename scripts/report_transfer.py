"""Validation only. Compare the Transfer-17 losses with their unmodified backbone, seed by seed.

Each model/seed may live in a different notebook, so the report links every audited run into one
local view (<view>/<model>/seed_<seed>, <view>/xai_v2/<model>-<seed>-validation-v2.json) and reuses
the panel tools of FPR-17: rank_xai_v2 (four primary metrics, paired CI), compare (max-F1 and FPR
caps per seed, paired PR-AUC) and the stratified paired bootstrap of report_balanced_validation.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from android_models.training.transfer_fixed import BACKBONES, TREATMENTS, VARIANTS
from audit_transfer import baseline, collected
from rank_detection import SEEDS
from rank_xai_v2 import PRIMARY, summarize_tier1, summarize_tier2
from report_balanced_validation import matched_rates, resample, xai_result
from report_node_validation import compare


def pairs(backbones=BACKBONES):
    """Each treatment against the backbone, then the node term and the ranking term in isolation."""
    out = []
    for b in backbones:
        name = {t: f"transfer_{b}_{t}" for t in TREATMENTS}
        out += [(name[t], b) for t in TREATMENTS]
        out += [(name["consistent"], name["double"]), (name["hard_consistent"], name["hard_double"]),
                (name["hard_double"], name["double"])]
    return out


def root(k, model, seed):
    return baseline(k, model, seed) if model in BACKBONES else collected(k, model, seed)


def link_view(k, models, view):
    for model in models:
        for seed in SEEDS:
            source = root(k, model, seed)
            run = view / model / f"seed_{seed}"
            run.parent.mkdir(parents=True, exist_ok=True)
            run.symlink_to(source / model / f"seed_{seed}", target_is_directory=True)
            report = f"{model}-{seed}-validation-v2.json"
            (view / "xai_v2").mkdir(exist_ok=True)
            (view / "xai_v2" / report).symlink_to(source / "xai_v2" / report)


def paired(view, models, contrasts, out):
    stats = pd.read_parquet("results/size-shortcut/graph-stats.parquet",
                            filters=[("split", "=", "validation")]).sort_values("apk_sha256")
    y = stats.label.to_numpy()
    code = stats.packed_stub.eq(0).to_numpy()
    if len(y) != 584 or sum(y[code]) != 21 or not stats.apk_sha256.is_unique:
        raise ValueError("Wrong validation cohort")
    ids = resample(y, code)
    values, rates = {}, {}
    for model in models:
        logits, reports = [], []
        for seed in SEEDS:
            frame = pd.read_parquet(view / model / f"seed_{seed}/metrics/predictions.parquet",
                                    filters=[("split", "=", "validation")]).sort_values("apk_sha256")
            rep = json.loads((view / "xai_v2" / f"{model}-{seed}-validation-v2.json").read_text())
            if (frame.apk_sha256.tolist() != stats.apk_sha256.tolist()
                    or [r["apk_sha256"] for r in rep["rows"]] != stats.apk_sha256.tolist()
                    or not np.array_equal(frame.label, y) or not np.isfinite(frame.logit).all()):
                raise ValueError(f"{model} seed {seed}")
            logits.append(frame.logit.to_numpy(float))
            reports.append(rep)
        _, first = summarize_tier1(reports)
        _, second = summarize_tier2(reports)
        values[model] = {m: v for m, v in {**first, **second}.items() if m in PRIMARY}
        rates[model] = {cap: matched_rates(logits, ids, y, code, cap) for cap in (1, 3, 5)}
    xai, budget = [], []
    for new, ref in contrasts:
        for group, mask in (("all", np.ones(len(y), bool)), ("code", code)):
            for metric in PRIMARY:
                xai.append(dict(model=new, compared_to=ref, group=group, metric=metric,
                                **xai_result(values[new][metric][mask], values[ref][metric][mask], y[mask])))
        for cap in (1, 3, 5):
            for col, metric in enumerate(("tpr", "fpr", "code_tpr", "code_fpr")):
                a, b = rates[new][cap][:, col], rates[ref][cap][:, col]
                lo, hi = np.quantile(a[1:] - b[1:], [.025, .975])
                budget.append(dict(model=new, compared_to=ref, cap=cap, metric=metric, value=a[0],
                                   reference=b[0], delta=a[0] - b[0], low=lo, high=hi))
    pd.DataFrame(xai).to_csv(out / "paired-xai.csv", index=False)
    pd.DataFrame(budget).to_csv(out / "paired-rates.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kaggle", type=Path)
    parser.add_argument("--output", type=Path, default=Path("archive/results/transfer-17"))
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES),
                        help="Subset for smoke checks only; the published panel uses all five")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    models = [*args.backbones, *(m for m, (b, _) in VARIANTS.items() if b in args.backbones)]
    contrasts = pairs(args.backbones)
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        link_view(args.kaggle, models, view)
        subprocess.run([sys.executable, "scripts/rank_xai_v2.py", "--split", "validation",
                        "--reports-dir", view / "xai_v2", "--predictions-roots", view,
                        "--pair", *(f"{m}={r}" for m, r in contrasts), "--output", out], check=True)
        board = json.loads((out / "leaderboard_v2.json").read_text())
        if board["apks"] != 584 or {e["model"] for e in board["models"] if e["complete"]} != set(models):
            raise ValueError("Incomplete validation panel")
        compare({m: view for m in models}, out, contrasts)
        paired(view, models, contrasts, out)
    summary = pd.DataFrame([dict(model=e["model"], pr_auc=e["pr_auc"], pr_auc_seed_sd=e["pr_auc_seed_sd"],
                                 **e["primary"]) for e in board["models"]]).set_index("model")
    rates = pd.read_csv(out / "validation-rates.csv")
    for group in ("all", "code"):
        part = rates[rates.group == group].groupby(["model", "budget"])[["tpr", "fpr"]].mean().unstack()
        part.columns = [f"{group}_{m}_{b}" for m, b in part.columns]
        summary = summary.join(part)
    summary.insert(0, "treatment", [VARIANTS[m][1] if m in VARIANTS else "baseline" for m in summary.index])
    summary.insert(0, "backbone", [VARIANTS[m][0] if m in VARIANTS else m for m in summary.index])
    if summary.isna().any().any() or len(summary) != len(models):
        raise ValueError("Missing metrics")
    summary.sort_values(["backbone", "treatment"]).to_csv(out / "summary.csv")
    print("TRANSFER_PANEL", len(summary), len(contrasts), flush=True)


if __name__ == "__main__":
    main()
