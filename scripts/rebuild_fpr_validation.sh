#!/usr/bin/env bash
# Collectors must be finished before this validation-only aggregation.
set -euo pipefail
K=${1:-/run/media/odixe/ORICO/apkdetect/kaggle}
out=archive/results/fpr-17/final
export PYTHONPATH="$PWD/src:$PWD/scripts"
repair_paths=$(python scripts/audit_validation_repair.py "$K" fpr)
mapfile -t repairs <<< "$repair_paths"
[[ ${#repairs[@]} == 4 ]]
mapfile -t models < <(python -c 'from android_models.training.residual_fixed import FPR_VARIANTS; print(*FPR_VARIANTS, sep="\n")')
[[ ${#models[@]} == 6 ]]
roots=()
for model in "${models[@]}"; do
    exact=$(<"$K/fpr-17/$model.accepted")
    folder="$K/xai-v2-collected/fpr17-$model/v${exact##*/}"
    roots+=("$folder/apkdetect")
    python scripts/run_artifact_audit.py "$K" fpr-17 "fpr17-$model"
done
mkdir -p "$out"
python - "$K" "$out" <<'PY'
import json,sys
from pathlib import Path

import pandas as pd
from audit_bounded_rescore import audit
from audit_validation_repair import plan, repair_root
missing = plan()
from report_fpr_ablation import FPR_VARIANTS, SEEDS, resolve
rows = []
for model in FPR_VARIANTS:
    root = resolve(Path(sys.argv[1]), model)
    for seed in SEEDS:
        history = json.loads((root / model / f"seed_{seed}/history.json").read_text())
        for epoch, h in enumerate(history, 1):
            source = repair_root(Path(sys.argv[1]), model) if (seed, epoch) in missing.get(model, []) else root
            row = audit(root, source, seed, epoch, model)
            rows.append(dict(model=model, **row, **{k:h[k] for k in (
                "rank_pairs", "rank_mean", "total_batches", "negative_pool", "pair_digest",
                "train_loss", "train_extra_loss")}))
df = pd.DataFrame(rows)
assert len(df) == 288 and df.n.eq(584).all()
assert df.groupby(["seed", "epoch"]).total_batches.nunique().eq(1).all()
random = df[df.model.str.contains("_random_")]
assert random.groupby(["seed", "epoch"]).pair_digest.nunique().eq(1).all()
df.to_csv(Path(sys.argv[2]) / "audit.csv", index=False)
PY
python scripts/report_fpr_ablation.py "$K" --output "$out"
python scripts/report_balanced_validation.py "$K" "$out"
python scripts/summarize_fixed_epoch_curves.py --roots "${repairs[@]}" "${roots[@]}" --final-roots "${roots[@]}" \
    --models "${models[@]}" --output "$out/epochs"
python - "$out" <<'PY'
import sys
from pathlib import Path
import pandas as pd
p = Path(sys.argv[1])
d = pd.read_csv(p / "epochs/validation-per-seed.csv")
b = pd.read_csv(p / "epochs/validation-by-epoch.csv")
assert len(d) == 288 and d.n.eq(584).all() and d.xai_available.all()
assert len(b) == 96 and b.xai_seeds.eq(3).all() and b.detection_seeds.eq(3).all()
assert len(pd.read_csv(p / "summary.csv")) == 12
assert len(pd.read_csv(p / "interactions.csv")) == 5
PY
