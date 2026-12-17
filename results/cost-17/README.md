# Cost-17 trên validation

Đo 12 cấu hình trong cùng phiên Kaggle private `dinhan25/apkdetect-cost-olive-hill/1`. Mỗi seed chạy riêng trên CPU Intel Xeon 2 GHz, hai luồng, batch 1. Đo từ FCG trong RAM đến nhãn. Mỗi lượt dùng trung vị ba lần đo trên từng APK rồi tính p95 qua 584 APK. Bảng dưới lấy trung bình ba seed, kể cả lượt có quyết định sai khác. Chỉ dùng để chẩn đoán.

Có 12/21.024 quyết định đổi từ dương sang âm trên 12 lượt. Xác suất gốc của cả 12 trường hợp bằng đúng ngưỡng max-F1. Sai số tuyệt đối lớn nhất trong các trường hợp đổi nhãn là 1,53 × 10⁻⁷. Giữ nguyên yêu cầu khớp nhãn và sai số điểm ≤ 10⁻⁴. Chỉ Hard Single và B3 đạt cả ba seed.

[Bảng đạt kiểm toán](DETECTOR_COST.md) · [36 lượt đo](diagnostics.csv) · [12 trường hợp đổi nhãn](differences.csv) · [Giao thức](../../docs/research/detection-latency.md)

| Cấu hình | p95 (ms/APK) | Peak RSS (MiB) | Seed đạt |
|---|---:|---:|---:|
| gcn_fpr_hard_consistent | 308.28 | 1587.69 | 1/3 |
| gcn_fpr_hard_double | 307.60 | 1591.76 | 2/3 |
| gcn_fpr_hard_single | 305.09 | 1593.20 | 3/3 |
| gcn_fpr_random_consistent | 305.71 | 1598.00 | 2/3 |
| gcn_fpr_random_double | 303.99 | 1594.76 | 2/3 |
| gcn_fpr_random_single | 314.47 | 1596.73 | 2/3 |
| gcn_node_consistency | 308.40 | 1591.33 | 2/3 |
| gcn_node_control | 308.85 | 1596.83 | 2/3 |
| gcn_res64_s02 | 309.16 | 1595.75 | 1/3 |
| gcn_res64_s035 | 305.88 | 1603.48 | 3/3 |
| gcn_s02_sqrt | 309.47 | 1600.84 | 2/3 |
| gcn_s035_sqrt | 307.66 | 1591.94 | 2/3 |
