set -euo pipefail
D=${1:-/run/media/odixe/ORICO/apkdetect/kaggle}/residual-16
K=$(dirname "$D")
C=$K/xai-v2-collected
out=results/residual-16
mkdir -p "$out"
export PYTHONPATH="$PWD/src:$PWD/scripts"
mapfile -t models < <(awk '{print $2}' "$D/all-plan")
roots=("$C"/fixed-gnn-s*/v1/apkdetect "$C"/{graphsage-fixed,dual-fixed,gsat-sc-fixed}/v1/apkdetect)
roots+=("$C"/evidence-gcn{32,48}/v1/apkdetect)
pairs=()
for w in 64 48 32; do
  pairs+=("gcn_both$w=gcn_res$w" "gcn_both$w=gcn_rank$w")
  if [[ $w != 64 ]]; then
    for mode in res rank both; do pairs+=("gcn_${mode}$w=gcn$w"); done
  fi
done
for m in "${models[@]}"; do
  v=1; if [[ $m == gcn_res32 ]]; then v=2; fi; roots+=("$C/residual-$m/v$v/apkdetect")
  pairs+=("$m=gcn")
done

ml=$(mktemp -d)
trap 'rm -f "$ml/linear_svm" "$ml/random_forest"; rmdir "$ml"' EXIT
ln -s "$K"/../experiments/{linear_svm,random_forest} "$ml/"
all=("$ml" "$C"/xgb-fixed-s*/v1/apkdetect "${roots[@]}")
reports=("${roots[@]/%//xai_v2}")
if [[ ${2:-all} == all ]]; then
python scripts/summarize_residual_diagnostics.py --collected "$C" --output "$out"
python scripts/report_detection_rates.py --roots "${all[@]}" --output "$out/rates"
python scripts/rank_detection.py --roots "${all[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/rank_xai_v2.py --reports-dir "${reports[@]}" --predictions-roots "${roots[@]}" --pair "${pairs[@]}" --output "$out"
python scripts/analyze_xai_metrics.py --reports-dir "${reports[@]}" --output "$out"
fi
if [[ ${2:-all} != epochs ]]; then
python scripts/report_gnn_strata.py "${all[@]}" > "$out/by-stratum.md.tmp"
mv "$out/by-stratum.md.tmp" "$out/by-stratum.md"
fi
if [[ ${2:-all} != strata ]]; then
python scripts/summarize_fixed_epoch_curves.py --roots "${roots[@]}" --final-roots "${roots[@]}" --models "${models[@]}" --output "$out/epochs"
fi
