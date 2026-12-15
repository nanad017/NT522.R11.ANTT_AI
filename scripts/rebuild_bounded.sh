#!/usr/bin/env bash
# Rebuild local reports from exact versions. No Kaggle writes.
set -euo pipefail
K=${1:-/run/media/odixe/ORICO/apkdetect/kaggle}
C=$K/xai-v2-collected
out=results/bounded-16
export PYTHONPATH="$PWD/src:$PWD/scripts"
mapfile -t models < <(awk 'NF{print $2}' "$K/bounded-16/all-plan")
[[ ${#models[@]} == 6 ]]
roots=("$C"/fixed-gnn-s{13,42,2026}/v1/apkdetect "$C"/{graphsage-fixed,dual-fixed,gsat-sc-fixed,residual-gcn_res64}/v1/apkdetect)
pairs=()
for model in "${models[@]}"; do
    roots+=("$C/bounded-$model/v1/apkdetect")
    pairs+=("$model=gcn" "$model=gcn_res64")
done
ml=$(mktemp -d)
trap 'rm -f "$ml/linear_svm" "$ml/random_forest"; rmdir "$ml"' EXIT
ln -s "$K"/../experiments/{linear_svm,random_forest} "$ml/"
reports=("${roots[@]/%//xai_v2}")
extra=$C/bounded-rescore/v1/apkdetect
if [[ -s $extra/../.collected.json ]]; then
    test -s "$extra/xai_v2/gcn_res64_s035-13-test-v2.json"
    python scripts/audit_bounded_rescore.py "$C" --output "$out/rescore-audit.csv"
    roots+=("$extra")
    reports+=("$extra/xai_v2")
fi
all=("$ml" "$C"/xgb-fixed-s{13,42,2026}/v1/apkdetect "${roots[@]}")
mkdir -p "$out"
python scripts/rank_detection.py --roots "${all[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/rank_xai_v2.py --reports-dir "${reports[@]}" --predictions-roots "${roots[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/report_detection_rates.py --roots "${all[@]}" --output "$out/rates"
python scripts/report_roc_diagnostic.py --roots "${all[@]}" --output "$out/roc-diagnostic.csv"
python scripts/summarize_residual_diagnostics.py --bounded --collected "$C" --output "$out"
python scripts/analyze_xai_metrics.py --reports-dir "${reports[@]}" --output "$out"
python scripts/report_gnn_strata.py "${all[@]}" > "$out/by-stratum.md.tmp"
mv "$out/by-stratum.md.tmp" "$out/by-stratum.md"
if [[ -s $extra/../.collected.json ]]; then
    python scripts/summarize_fixed_epoch_curves.py --roots "${roots[@]}" --final-roots "${roots[@]}" --models "${models[@]}" --output "$out/epochs"
fi
