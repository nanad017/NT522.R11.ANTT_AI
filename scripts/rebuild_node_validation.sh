#!/usr/bin/env bash
set -euo pipefail
K=${1:-/run/media/odixe/ORICO/apkdetect/kaggle}
C=$K/xai-v2-collected
out=archive/results/node-17
export PYTHONPATH="$PWD/src:$PWD/scripts"
repair_paths=$(python scripts/audit_validation_repair.py "$K" node)
mapfile -t repairs <<< "$repair_paths"
[[ ${#repairs[@]} == 2 ]]
models=(gcn_res64_s02 gcn_node_control gcn_node_consistency)
roots=("$C/bounded-gcn_res64_s02/v1/apkdetect")
for model in "${models[@]:1}"; do
    exact=$(<"$K/node-17/$model.accepted")
    folder="$C/node17-$model/v${exact##*/}"
    python - "$folder" "$exact" "$model" "$K" <<'PY'
import json, sys
from pathlib import Path
from audit_bounded_rescore import audit
from audit_validation_repair import plan, repair_root
missing = plan()
folder = Path(sys.argv[1])
if json.loads((folder / ".collected.json").read_text())["ref"] != sys.argv[2]:
    raise ValueError("Wrong kernel version")
root = folder / "apkdetect"
for seed in (13, 42, 2026):
    for epoch in range(1, 17):
        source = repair_root(Path(sys.argv[4]), sys.argv[3]) if (seed, epoch) in missing[sys.argv[3]] else root
        print(sys.argv[3], audit(root, source, seed, epoch, sys.argv[3]), flush=True)
PY
    roots+=("$folder/apkdetect")
done
python scripts/rank_xai_v2.py --split validation --reports-dir "${roots[@]/%//xai_v2}" \
    --predictions-roots "${roots[@]}" --pair gcn_node_consistency=gcn_node_control \
    gcn_node_consistency=gcn_res64_s02 gcn_node_control=gcn_res64_s02 --output "$out"
python scripts/report_node_validation.py "${roots[@]}" "$out"
python scripts/summarize_fixed_epoch_curves.py --roots "${repairs[@]}" "${roots[@]}" --final-roots "${roots[@]}" \
    --models "${models[@]}" --output "$out/epochs"
python - "$out" <<'PY'
import pandas as pd, sys
from pathlib import Path
p = Path(sys.argv[1]) / "epochs"
d = pd.read_csv(p / "validation-per-seed.csv")
b = pd.read_csv(p / "validation-by-epoch.csv")
assert len(d) == 144 and d.n.eq(584).all() and d.xai_available.all()
assert len(b) == 48 and b.xai_seeds.eq(3).all() and b.detection_seeds.eq(3).all()
PY
