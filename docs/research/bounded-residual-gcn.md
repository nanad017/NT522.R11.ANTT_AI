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

## Kết quả 15/12 và đề xuất vòng tiếp theo

**Giữ B2 làm đối chứng chính cho phát triển tiếp.** Đây là cấu hình duy nhất trong sáu cấu hình có cận dưới CI ΔPR-AUC so với GCN trên −0,01. Vẫn cần cải thiện giải thích và kiểm chứng chi phí. Các hạng sau so từng ứng viên với 10 baseline detection và 7 baseline GNN đã khóa, không tính ứng viên khác vào tập đối chứng.

| Chỉ số | GCN | B2 (α = 0,20) | Hạng B2 | Δ B2 − GCN [CI 95%] |
|---|---:|---:|---:|---|
| PR-AUC | 0,8434 | 0,8534 | 3 | +0,0100 [−0,0006, +0,0213] |
| T1 ΔC | 0,0265 | 0,0664 | 4 | +0,0399 [+0,0351, +0,0449] |
| T2 ΔC | 0,3843 | 0,3892 | 4 | +0,0049 [−0,0164, +0,0248] |
| T1 κ@3 | 0,2823 | 0,3931 | 2 | +0,1108 [+0,0842, +0,1374] |
| T2 κ@10 | 0,1452 | 0,1108 | 3 | −0,0344 [−0,0408, −0,0283] |

[Detection](../../results/bounded-16/DETECTION.md) · [XAI](../../results/bounded-16/leaderboard_v2.md) · [Phân tầng](../../results/bounded-16/by-stratum.md) · [ROC](../../results/bounded-16/roc-diagnostic.csv). B3 đủ ba seed sau khi chấm bù ngày 16/12. B2 chưa đạt mục tiêu top 3 cả bốn metric nên chưa kích hoạt lượt đo cost riêng.

**Rủi ro chính nằm ở APK có mã.** PR-AUC của B2 trên 661 APK có mã tăng 0,0454 so với GCN, trong khi trên 242 APK packed/stub giảm 0,0062. Tại ngưỡng khóa, TPR hai nhóm là 4,63% và 94,69%. Năm 2026, κ@10 trên 156 APK có mã chỉ đạt 0,0292. Tỷ lệ malware và kích thước mẫu thay đổi theo năm, nên không suy diễn nguyên nhân từ PR-AUC theo năm.

### Kết quả chấm bù B3 ngày 16/12

B3 đạt T1 ΔC 0,1292, T2 ΔC 0,4847, T1 κ@3 0,3741 và T2 κ@10 0,1733. Hạng tương ứng 1/2/2/2 khi so từng chỉ số với bảy GNN cố định. PR-AUC toàn test 0,8390, Δ so với GCN −0,0043 [−0,0205, +0,0111]. Cận dưới thấp hơn −0,01. B3 chưa đạt tiêu chí detection và chưa đủ điều kiện đo cost theo kế hoạch.

Trên 661 APK có mã, B3 đạt PR-AUC 0,5314 so với B2 0,5339. Trên 242 APK packed/stub, B3 đạt 0,9598 so với B2 0,9781. Giữ B2 làm đối chứng detection và B3 làm đối chứng XAI cho các thử nghiệm tăng TPR. [Kiểm toán chấm bù](../../results/bounded-16/rescore-audit.csv) · [Validation theo epoch](../../results/bounded-16/epochs/validation-by-epoch.csv).

### Thử nghiệm đề xuất, chưa chạy

1. Cố định B2, giữ nguyên backbone, α, 16 epoch, split và seed. Trước hết đo độ ổn định top node theo kích thước đồ thị và số node đồng điểm trên validation. Kiểm tra liệu nhiều node có cùng đặc trưng có làm thứ hạng biến động giữa seed.
2. Thử một biến thể dùng hai lần dropout trên cùng FCG train, thêm phạt sai khác giữa hai phân bố đóng góp node nội tại đã chuẩn hóa. Giữ nguyên định danh node giữa hai lần. Đối chứng gồm B2 gốc và B2 chạy hai lần với cùng ngân sách nhưng chỉ dùng BCE. Đây là giả thuyết nội bộ. Ổn định giữa lần dropout có thể không chuyển thành ổn định giữa seed.
3. Khóa trước hệ số loss bằng train, kiểm tra phân bố đóng góp không trở thành đều và chấm Grad×Input riêng với intrinsic. Loại phương án nếu κ tăng nhưng ΔC giảm trên validation. Báo cả T1 và T2, đặc biệt khoảng cách T1 ΔC đến baseline thứ ba (0,0886) và T2 ΔC đến 0,4435.
4. Đánh giá đủ ba seed trên Kaggle T4 ×2. Không điều chỉnh ngưỡng bằng test. Báo PR-AUC, CI theo APK, TPR tại trần FPR 1/3/5% và kết quả từng tầng. Các so sánh tiếp theo trên test đã xem có tính thăm dò. Cần cohort độc lập trước khi khẳng định khả năng khái quát.
