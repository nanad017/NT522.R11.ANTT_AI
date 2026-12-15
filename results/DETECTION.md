# Detection trên test temporal

Cohort test 903 APK (416 malware). Mọi run được kiểm tra cùng tập APK và nhãn ở train/validation/test, một ngưỡng duy nhất và ngưỡng đó tái lập đúng bằng max-F1 trên validation. Chỉ mô hình đủ seed 13, 42, 2026 được xếp hạng. Sinh bởi `scripts/rank_detection.py`.

| Mô hình | Seeds | PR-AUC | ROC-AUC | F1 | MCC | TPR (Recall) ↑ | FPR ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest | 13,42,2026 | 0.8620 ± 0.0056 | 0.8640 ± 0.0046 | 0.6374 ± 0.0083 | 0.5465 ± 0.0073 | 0.4768 ± 0.0091 | 0.0164 ± 0.0000 |
| xgboost | 13,42,2026 | 0.8576 ± 0.0044 | 0.8526 ± 0.0012 | 0.6732 ± 0.0022 | 0.5734 ± 0.0052 | 0.5200 ± 0.0014 | 0.0212 ± 0.0031 |
| gcn | 13,42,2026 | 0.8434 ± 0.0026 | 0.8361 ± 0.0030 | 0.6558 ± 0.0105 | 0.5434 ± 0.0120 | 0.5080 ± 0.0246 | 0.0349 ± 0.0214 |
| gat | 13,42,2026 | 0.8403 ± 0.0100 | 0.8264 ± 0.0149 | 0.6507 ± 0.0241 | 0.5457 ± 0.0080 | 0.4992 ± 0.0373 | 0.0287 ± 0.0178 |
| graphsage | 13,42,2026 | 0.8332 ± 0.0146 | 0.8209 ± 0.0118 | 0.6489 ± 0.0043 | 0.5452 ± 0.0216 | 0.4952 ± 0.0042 | 0.0267 ± 0.0160 |
| concept_gine_pg | 13,42,2026 | 0.8182 ± 0.0072 | 0.8014 ± 0.0074 | 0.6335 ± 0.0019 | 0.5374 ± 0.0057 | 0.4752 ± 0.0028 | 0.0212 ± 0.0043 |
| gsat_gine_sc | 13,42,2026 | 0.8140 ± 0.0165 | 0.8247 ± 0.0031 | 0.6441 ± 0.0033 | 0.5416 ± 0.0079 | 0.4896 ± 0.0091 | 0.0260 ± 0.0097 |
| linear_svm | 13,42,2026 | 0.8102 ± 0.0000 | 0.7962 ± 0.0000 | 0.6482 ± 0.0000 | 0.5202 ± 0.0000 | 0.5072 ± 0.0000 | 0.0493 ± 0.0000 |
| gine | 13,42,2026 | 0.8096 ± 0.0316 | 0.8206 ± 0.0157 | 0.6325 ± 0.0097 | 0.5341 ± 0.0181 | 0.4752 ± 0.0069 | 0.0233 ± 0.0085 |
| concept_gine | 13,42,2026 | 0.8066 ± 0.0030 | 0.7918 ± 0.0025 | 0.6536 ± 0.0087 | 0.5555 ± 0.0029 | 0.4976 ± 0.0127 | 0.0212 ± 0.0052 |
| gin | 13,42,2026 | 0.7940 ± 0.0161 | 0.7937 ± 0.0290 | 0.6342 ± 0.0064 | 0.5381 ± 0.0034 | 0.4760 ± 0.0105 | 0.0212 ± 0.0066 |
| dual_channel_gine | 13,42,2026 | 0.7894 ± 0.0049 | 0.7590 ± 0.0012 | 0.6356 ± 0.0038 | 0.5320 ± 0.0055 | 0.4808 ± 0.0042 | 0.0274 ± 0.0031 |

## Non-inferiority so với backbone gốc (biên 0.01 PR-AUC)

Hiệu PR-AUC trung bình theo seed (mới − gốc), CI 95 % bootstrap ghép cặp theo APK, phân tầng theo nhãn.

| Mới | Gốc | Seeds | ΔPR-AUC | CI 95 % | Kết luận |
| --- | --- | --- | ---: | --- | --- |
| concept_gine | gine | 13,42,2026 | -0.0029 | [-0.0210, +0.0126] | inferiority not excluded |
| concept_gine | gcn | 13,42,2026 | -0.0368 | [-0.0556, -0.0187] | inferiority not excluded |
| concept_gine | gat | 13,42,2026 | -0.0337 | [-0.0540, -0.0154] | inferiority not excluded |
| concept_gine_pg | gine | 13,42,2026 | +0.0086 | [-0.0089, +0.0253] | non-inferior |
| concept_gine_pg | gcn | 13,42,2026 | -0.0252 | [-0.0468, -0.0044] | inferiority not excluded |
| concept_gine_pg | concept_gine | 13,42,2026 | +0.0115 | [-0.0048, +0.0294] | non-inferior |
| graphsage | gcn | 13,42,2026 | -0.0102 | [-0.0211, +0.0008] | inferiority not excluded |
| graphsage | gat | 13,42,2026 | -0.0071 | [-0.0201, +0.0052] | inferiority not excluded |
| gsat_gine_sc | gine | 13,42,2026 | +0.0044 | [-0.0136, +0.0234] | inferiority not excluded |
| gsat_gine_sc | gcn | 13,42,2026 | -0.0294 | [-0.0450, -0.0113] | inferiority not excluded |
| dual_channel_gine | gine | 13,42,2026 | -0.0202 | [-0.0426, +0.0006] | inferiority not excluded |
| dual_channel_gine | gcn | 13,42,2026 | -0.0540 | [-0.0794, -0.0303] | inferiority not excluded |
