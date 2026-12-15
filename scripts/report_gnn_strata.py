import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import rank_detection as detection
import rank_xai_v2 as xai

roots = [Path(path) for path in sys.argv[1:]]
run_paths = detection.discover(roots)
reference = detection.load_run(run_paths['gcn'][13])['splits']['test']
sha, labels = reference['sha'], reference['y']
graph = pd.read_parquet('results/size-shortcut/graph-stats.parquet').set_index('apk_sha256').loc[sha]
assert np.array_equal(labels, graph.label) and graph.packed_stub.isin([0, 1]).all()
scores, values = {}, {}
for model, paths in run_paths.items():
    if set(paths) != set(detection.SEEDS):
        continue
    scores[model] = []
    for seed in detection.SEEDS:
        test = detection.load_run(paths[seed])['splits']['test']
        assert test['sha'] == sha and np.array_equal(test['y'], labels)
        scores[model].append(test['score'])
    reports = []
    for seed in detection.SEEDS:
        matches = [root / f'xai_v2/{model}-{seed}-test-v2.json' for root in roots]
        matches = [path for path in matches if path.is_file()]
        if not matches:
            break
        path, = matches
        report = json.loads(path.read_text())
        rows = {row['apk_sha256']: row for row in report['rows']}
        report['rows'] = [rows[item] for item in sha]
        reports.append(report)
    if len(reports) == len(detection.SEEDS):
        _, tier1 = xai.summarize_tier1(reports)
        _, tier2 = xai.summarize_tier2(reports)
        values[model] = {**tier1, **tier2}

print('# Detection và XAI v2 theo trạng thái FCG và năm\n')
print('PR-AUC là trung bình ba seed. Cột ΔGCN dùng bootstrap ghép cặp theo APK, phân tầng nhãn, 2.000 lượt.')
print('Tầng có mã dùng quy tắc components ≤ dex_classes và dex_classes ≥ 100.')
masks = {'Toàn test': np.ones(len(labels), dtype=bool), 'Có mã': graph.packed_stub.eq(0).to_numpy(),
         'Packed/stub': graph.packed_stub.eq(1).to_numpy()}
for year in sorted(graph.year.unique()):
    year_mask = graph.year.eq(year).to_numpy()
    masks[str(year)] = year_mask
    masks[f'{year} có mã'] = year_mask & masks['Có mã']
for cohort, mask in masks.items():
    y = labels[mask]
    print(f'\n## {cohort} ({len(y)} APK, {sum(y)} malware)\n')
    print('| Model | PR-AUC | ΔGCN [95% CI] | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    if len(np.unique(y)) != 2:
        print('| — | — | — | — | — | — | — |')
        continue
    rows = []
    for model, arrays in scores.items():
        pr_auc = np.mean([average_precision_score(y, s[mask]) for s in arrays])
        delta = '—'
        if model.startswith('gcn') and model != 'gcn' or model in {'graphsage', 'gsat_gine_sc', 'dual_channel_gine', 'gnamrff'}:
            ci = detection.paired_pr_auc_bootstrap([s[mask] for s in arrays],
                                                   [s[mask] for s in scores['gcn']], y, 2000, 0)
            delta = f"{ci['delta']:+.4f} [{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}]"
        primary = values.get(model)
        metrics = [f'{primary[key][mask].mean():.4f}' for key in xai.PRIMARY] if primary else ['—'] * 4
        rows.append((pr_auc, f"| {model} | {pr_auc:.4f} | {delta} | {' | '.join(metrics)} |"))
    for _, row in sorted(rows, reverse=True):
        print(row)
