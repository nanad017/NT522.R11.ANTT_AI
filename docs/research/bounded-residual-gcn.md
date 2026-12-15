# Vòng 3 — Bounded Residual Concept GCN

Ngày 15/12/2026. Mục tiêu giữ nguyên: đạt đồng thời **top 3 PR-AUC** (non-inferior với GCN `0,8434`, δ = `0,01`), **top 3 riêng từng metric chính XAI v2** (`T1 ΔC`, `T2 ΔC`, `T1 κ@3`, `T2 κ@10`) và **top 3–4 chi phí suy luận** (p95 latency, peak RSS trên CPU batch 1).

## Cơ sở thực nghiệm từ vòng 2

Trên 8/9 cấu hình vòng 2 đủ 3 seed ([Detection](../../results/residual-16/DETECTION.md) · [XAI v2](../../results/residual-16/leaderboard_v2.md) · [Diagnostics](../../results/residual-16/diagnostics-per-seed.csv)):

- **Nhánh concept residual giải quyết bài toán XAI**: `gcn_res64` đứng #1 `T1 ΔC` (`0,4858`), #1 `T2 ΔC` (`0,8381` Grad×Input / `0,8617` intrinsic), #2 `T1 κ@3` (`0,7180`), #2 `T2 κ@10` (`0,3293` Grad×Input / `0,5829` intrinsic) và `Sec-Enrich@10%` đạt `3,52–4,07×`.
- **Nguyên nhân tụt detection**: nhánh concept residual không giới hạn (scale `1,0`) chiếm **87–97% độ lớn logit** (`residual_abs_share`: `0,9698` ở `gcn_res64`, `0,9434` ở `gcn_both64`, `0,8718` ở `gcn_res48`), lấn át biểu diễn mean/max + MLP của backbone GCN và kéo PR-AUC từ `0,8434` xuống `0,7878–0,8115`.
- **Ranking loss theo sampler mặc định ít kích hoạt**: trên toàn bộ 8.368 APK train, chỉ **2,22% batch** (2.275 cặp / 16 epoch) có cặp malware–benign cùng nhóm kích thước. Vòng 3 tách bỏ ranking loss để cô lập hoàn toàn bài toán cân bằng tỷ trọng nhánh concept residual.

## Thiết kế đã khóa (6 cấu hình, 18 lượt × 16 epoch)

Giữ nguyên encoder GCN 2 lớp, readout mean/max + MLP, cùng tập AndroZoo 10k, FCG 274 chiều, seed **13, 42, 2026**, công thức 16 epoch cố định ([fixed_epoch.yaml](../../configs/models/fixed_epoch.yaml)), lưu full checkpoint mọi epoch (`checkpoints/epochs/epoch_XX/`), XAI v2 validation từng epoch và test cuối. Không dùng năm hay trạng thái pack trong huấn luyện.

Hai cơ chế điều tiết nhánh residual (`src/android_models/models/residual_gcn.py`, tương thích ngược hoàn toàn với checkpoint vòng 2 qua mặc định `residual_scale=1.0`, `residual_bound=0.0`):

1. **Scaled linear residual**: `logit = base + alpha * residual` (`alpha < 1`). Giảm gradient đi vào `self.weights` theo `alpha` so với nhánh `base`, giữ phân rã node tuyến tính chính xác (`base_node + alpha * residual_node + bias == logit`).
2. **Tanh-bounded residual**: `logit = base + bound * tanh(residual / bound)`. Chặn cứng `|residual_logit| <= bound` trên mọi đồ thị để nhánh concept không thể lấn át `base_logit` ở đồ thị lớn, trong khi vẫn giữ độ dốc ≈ 1 quanh 0 để perturbation XAI rõ nét. Phân rã node chính xác dùng hệ số vô hướng `s = bound * tanh(r / bound) / r` (với `r = sum(residual_node)`).

| ID | Tên cấu hình | `hidden_dim` | `residual_scale` | `residual_bound` | Vai trò |
| --- | --- | ---: | ---: | ---: | --- |
| B1 | `gcn_res64_s01` | 64 | 0.10 | 0.0 | Quét biên độ tuyến tính nhỏ |
| B2 | `gcn_res64_s02` | 64 | 0.20 | 0.0 | Quét biên độ tuyến tính vừa |
| B3 | `gcn_res64_s035` | 64 | 0.35 | 0.0 | Quét biên độ tuyến tính khá |
| B4 | `gcn_res64_b10` | 64 | 1.0 | 1.0 | Chặn cứng `|res| ≤ 1.0` |
| B5 | `gcn_res64_b20` | 64 | 1.0 | 2.0 | Chặn cứng `|res| ≤ 2.0` |
| B6 | `gcn_res48_b15` | 48 | 1.0 | 1.5 | Biến thể 48 chiều tối ưu latency/RSS |

## Tiêu chí đánh giá và chẩn đoán

- So sánh trực tiếp từng cấu hình với `gcn` (đối chứng detection), `gcn_res64` (đối chứng residual không giới hạn) và toàn bộ 10 baseline cố định (7 GNN cho XAI).
- Theo dõi `residual_abs_share` (kỳ vọng vùng cân bằng ~15–55%), `max_logit_error <= 1e-4`, PR-AUC toàn test + tầng `packed_stub`/`code` + theo năm, và cả 4 metric XAI chính (Grad×Input chuẩn và intrinsic báo riêng).
- Ứng viên vào top 3 detection & XAI sẽ đo tiếp chi phí CPU batch 1 cùng `gcn`/`gat`.
