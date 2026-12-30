# HardCons-18 · Kiểm chứng đồng thời bốn hướng phát triển Hard Consistent

Kế hoạch khóa ngày 18/12/2026 trước khi nhận kết quả. Giữ công thức 16 epoch, seed 13/42/2026, checkpoint đầy đủ mọi epoch, Kaggle T4 ×2 private. Không dùng test để chọn siêu tham số; chỉ mở test cho ứng viên duy nhất đã khóa từ Transfer-17 (`transfer_gat_hard_consistent`).

## Bốn hướng thử nghiệm

### Hướng 1 · Kiểm chứng test đã khóa cho `transfer_gat_hard_consistent` (`locked-gat-18`)
- Khóa checkpoint epoch 16 và ngưỡng validation (max-F1, trần logit FPR 1/3/5%) từ Transfer-17 tại [archive/results/locked-gat-18/lock.json](../results/locked-gat-18/lock.json).
- Đánh giá trên 903 APK test, đối chiếu ghép cặp với `gat`, `gcn_res64_s02` (B2) và `gcn` bằng `scripts/report_locked_gat_test.py`.
- Mục tiêu: kiểm tra liệu `GAT Hard Consistent` có giữ được biên không thua kém PR-AUC (0,01) và mức tăng cả bốn chỉ số XAI trên test hay lặp lại sụt giảm như B2 Hard Consistent.

### Hướng 2 · Giả thuyết chuẩn hóa thông điệp trên GIN (`gin_mean`)
- Transfer-17 (bài học 44) cho thấy phạt nhất quán node giúp GAT/GraphSAGE nhưng làm giảm XAI trên GIN/GINE.
- Giữ nguyên kiến trúc GIN 2 tầng, MLP 64 chiều và `train_eps=True`, chỉ đổi aggregation trong `GINConv` từ `add` sang `mean` (`kind="gin_mean"` trong `src/android_models/models/common_gnn.py`).
- Ba cấu hình validation-only: `hc18_gin_mean` (1 lượt BCE), `hc18_gin_mean_double` (2 lượt BCE, λ_node = 0), `hc18_gin_mean_consistent` (2 lượt BCE, λ_node = 0,05).
- Kiểm định trực tiếp chênh lệch `hc18_gin_mean_consistent − hc18_gin_mean_double` so với `transfer_gin_consistent − transfer_gin_double`.

### Hướng 3 · Tinh chỉnh λ_node nhẹ hơn và bỏ `hard` ranking trên GAT & GraphSAGE
- Trong Transfer-17, `hard` ranking thiếu ổn định giữa các seed, còn `consistent` (λ_node = 0,05) làm cận dưới CI ΔPR-AUC xuống dưới −0,01.
- Thử λ_node = 0,01 và 0,02 (không `hard` ranking) trên GAT và GraphSAGE: `hc18_gat_consistent_w001`, `hc18_gat_consistent_w002`, `hc18_graphsage_consistent_w001`, `hc18_graphsage_consistent_w002`.
- Đánh giá trên validation xem hệ số nhẹ hơn có giữ được biên PR-AUC 0,01 và recall nhóm có mã trong khi vẫn duy trì mức tăng XAI hay không.

### Hướng 4 · Giảm λ_node trên B2 / CoRe-GCN (α = 0,20), tách riêng và kết hợp `hard` ranking
- B2 Hard Consistent (λ_node = 0,05, λ_hard = 0,1) giảm PR-AUC test −0,0367 dù tăng mạnh XAI (hạng 2–4/21).
- Thử λ_node = 0,01 và 0,02 trên B2 với cả hai chế độ:
  - Chỉ nhất quán node: `hc18_b2_consistent_w001`, `hc18_b2_consistent_w002`.
  - Kết hợp `hard` ranking (λ_hard = 0,1): `hc18_b2_hard_consistent_w001`, `hc18_b2_hard_consistent_w002`.
- Đối chiếu với B2 (`gcn_res64_s02`), `gcn_node_control`, `gcn_node_consistency`, `gcn_fpr_hard_double`, `gcn_fpr_hard_consistent` và `gcn` trên validation.

## Kết quả 20/12/2026

Đã thu 17/17 kernel COMPLETE. Đã kiểm toán 33 lượt validation (561 checkpoint gồm bản cuối) và 3 lượt test khóa. [Bảng validation và phân tích xếp hạng bổ sung](../results/hardcons-18/README.md) · [GAT test](../results/locked-gat-18/README.md).

## Tái lập kiểm toán và báo cáo

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
K=/run/media/odixe/ORICO/apkdetect/kaggle
python scripts/report_locked_gat_test.py "$K" "$K/xai-v2-collected/locked18-gat-birch-cove/v1/apkdetect" archive/results/locked-gat-18
python scripts/audit_hardcons18.py "$K"
python scripts/report_hardcons18.py "$K" archive/results/hardcons-18
python scripts/report_hard_increment.py "$K" archive/results/hardcons-18/ranking
python scripts/screen_hardcons.py archive/results/hardcons-18 archive/results/hardcons-18/ranking archive/results/hardcons-18/sage
```
