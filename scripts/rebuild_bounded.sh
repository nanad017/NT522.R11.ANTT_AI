#!/usr/bin/env bash
# Rebuild local reports from exact versions. No Kaggle writes.
set -euo pipefail
K=${1:-/run/media/odixe/ORICO/apkdetect/kaggle}
C=$K/xai-v2-collected
out=results/bounded-16
export PYTHONPATH="$PWD/src:$PWD/scripts"
if [[ ${2:-} == --recall ]]; then
    out=archive/results/recall-16
    if [[ ${3:-} == --locked-test ]]; then
        out=results/locked-17
    fi
    models=(gcn_res64_s02 gcn_res64_s035)
else
    mapfile -t models < <(awk 'NF{print $2}' "$K/bounded-16/all-plan")
    [[ ${#models[@]} == 6 ]]
fi
roots=("$C"/fixed-gnn-s{13,42,2026}/v1/apkdetect "$C"/{graphsage-fixed,dual-fixed,gsat-sc-fixed,residual-gcn_res64}/v1/apkdetect)
pairs=()
for model in "${models[@]}"; do
    roots+=("$C/bounded-$model/v1/apkdetect")
    pairs+=("$model=gcn" "$model=gcn_res64")
done
diagnostics=--bounded
if [[ ${2:-} == --recall ]]; then
    diagnostics=--recall
    mapfile -t recall < <(python -c 'from android_models.training.residual_fixed import RECALL_VARIANTS; print(*RECALL_VARIANTS, sep="\n")')
    [[ ${#recall[@]} == 10 ]]
    for model in "${recall[@]}"; do
        ref=$(<"$K/recall-16/$model.accepted")
        folder="$C/recall-$model/v${ref##*/}"
        python -c 'import json, sys; assert json.load(open(sys.argv[1]))["ref"] == sys.argv[2]' "$folder/.collected.json" "$ref"
        roots+=("$folder/apkdetect")
        scale=${model#gcn_}
        pairs+=("$model=gcn" "$model=gcn_res64_${scale%%_*}")
    done
    for model in "${recall[@]}"; do
        if [[ $model != gcn_s035_sqrt_memory ]]; then
            models+=("$model")
        fi
    done
fi
ml=$(mktemp -d)
trap 'rm -f "$ml/linear_svm" "$ml/random_forest"; rmdir "$ml"' EXIT
ln -s "$K"/../experiments/{linear_svm,random_forest} "$ml/"
reports=("${roots[@]/%//xai_v2}")
mkdir -p "$out"
extra=$C/bounded-rescore/v1/apkdetect
if [[ -s $extra/../.collected.json ]]; then
    test -s "$extra/xai_v2/gcn_res64_s035-13-test-v2.json"
    python scripts/audit_bounded_rescore.py "$C" --output "$out/rescore-audit.csv"
    roots+=("$extra")
    reports+=("$extra/xai_v2")
fi
repair=$C/recall-repair/v1/apkdetect
recovery=$C/recall-replay/v1/apkdetect
if [[ $diagnostics == --recall && -s $recovery/../.collected.json && -s $recovery/xai_v2/gcn_s035_sqrt_memory-2026-validation-v2.json ]]; then
    python scripts/audit_bounded_rescore.py "$C" --recall --output "$out/recall-repair-audit.csv"
    roots+=("$recovery" "$repair")
    reports+=("$recovery/xai_v2")
    models+=(gcn_s035_sqrt_memory)
elif [[ $diagnostics == --recall ]]; then
    echo "Pending recall-repair: excluding gcn_s035_sqrt_memory from XAI and epoch tables" >&2
    filtered=()
    for report in "${reports[@]}"; do
        if [[ $report != */recall-gcn_s035_sqrt_memory/* ]]; then
            filtered+=("$report")
        fi
    done
    reports=("${filtered[@]}")
fi
if [[ ${3:-} == --locked-test ]]; then
    [[ $diagnostics == --recall && $out == results/locked-17 ]]
    candidate=gcn_fpr_hard_consistent
    exact=$(<"$K/locked-17/$candidate.accepted")
    folder="$C/locked17-cedar-bay/v${exact##*/}"
    python -c 'import json,sys; assert json.load(open(sys.argv[1]))["ref"] == sys.argv[2]' "$folder/.collected.json" "$exact"
    python scripts/report_locked_test.py "$K" "$folder/apkdetect" "$out"
    roots+=("$folder/apkdetect")
    reports+=("$folder/apkdetect/xai_v2")
    pairs=("$candidate=gcn_res64_s02" "$candidate=gcn")
fi
all=("$ml" "$C"/xgb-fixed-s{13,42,2026}/v1/apkdetect "${roots[@]}")
if [[ $diagnostics == --recall && ${3:-} != --locked-test ]]; then
    python scripts/report_recall_pairs.py --roots "${roots[@]}" --output "$out/paired-changes.csv"
fi
python scripts/rank_detection.py --roots "${all[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/rank_xai_v2.py --reports-dir "${reports[@]}" --predictions-roots "${roots[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/report_detection_rates.py --roots "${all[@]}" --output "$out/rates"
python scripts/report_roc_diagnostic.py --roots "${all[@]}" --output "$out/roc-diagnostic.csv"
if [[ ${3:-} == --locked-test ]]; then
    python - "$out" <<'PYTEST'
import json, sys
from pathlib import Path
for filename, n in [("detection.json", 24), ("leaderboard_v2.json", 21)]:
    table = json.loads((Path(sys.argv[1]) / filename).read_text())
    assert len(table["models"]) == n and all(row["complete"] for row in table["models"])
    assert len(table["pairs"]) == 2
PYTEST
    exit 0
fi
python scripts/summarize_residual_diagnostics.py "$diagnostics" --collected "$C" --output "$out"
python scripts/analyze_xai_metrics.py --reports-dir "${reports[@]}" --output "$out"
# Match the audited XAI panel, including only the ML roots used for detection comparisons.
strata=("$ml" "$C"/xgb-fixed-s{13,42,2026}/v1/apkdetect "${reports[@]%/xai_v2}")
python scripts/report_gnn_strata.py "${strata[@]}" > "$out/by-stratum.md.tmp"
mv "$out/by-stratum.md.tmp" "$out/by-stratum.md"
if [[ -s $extra/../.collected.json ]]; then
    python scripts/summarize_fixed_epoch_curves.py --roots "${roots[@]}" --final-roots "${roots[@]}" --models "${models[@]}" --output "$out/epochs"
fi
