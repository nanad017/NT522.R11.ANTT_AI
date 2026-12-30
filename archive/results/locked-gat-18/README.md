# Kiểm chứng GAT Hard Consistent trên test

Giữ nguyên [khóa trước khi chấm](lock.json) của Transfer-17, epoch 16, seed 13/42/2026. [Kiểm toán](audit.csv) đủ 903 APK mỗi seed, sai số logit tối đa 7,63 × 10⁻⁶, không fallback. Notebook `heykewtiie/apkdetect-locked-gat-birch-cove/1`.

| Mô hình | PR-AUC | TPR max-F1 | FPR max-F1 |
|---|---:|---:|---:|
| B2 | 0,8534 | 49,44% | 1,78% |
| GAT | 0,8403 | 49,92% | 2,87% |
| GAT Hard Consistent | 0,8289 | 49,68% | 3,22% |

[PR-AUC ghép cặp](paired-pr-auc.csv) trung bình ba seed, bootstrap 2.000 lần phân tầng nhãn theo APK. So với GAT, Δ = −0,0114 (CI 95% từ −0,0213 đến −0,0015). Cận dưới thấp hơn −0,01 nên chưa chứng minh được không thua kém. So với B2, Δ = −0,0245.

[Cả bốn chênh lệch XAI](paired-effects.csv) so với GAT đều có CI 95% dương. T1 ΔC tăng 0,0793, T2 ΔC tăng 0,0846, T1 κ@3 tăng 0,0608 và T2 κ@10 tăng 0,0414. So với B2, T1 κ@3 giảm 0,1739.

Với [ngưỡng khóa ở trần FPR validation 3%](frozen-rates.csv), FPR test là 4,93% so với 5,13% của GAT. Recall trên 209 malware có mã giảm từ 10,85% xuống 4,94%. Giữ B2 làm đối chứng chính. Không tối ưu lại trên test.
