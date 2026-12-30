# Kiểm chứng Hard Consistent trên test 2023–2026

**Giữ B2 làm mốc phát hiện.** Hard Consistent cải thiện cả bốn chỉ số XAI nhưng không đạt biên PR-AUC 0,01 so với B2 hoặc GCN. Chưa có mô hình đáp ứng đồng thời mục tiêu top 3 detection và top 3 từng chỉ số XAI trong vòng này.

Đánh giá 903 APK gồm 416 malware và 487 APK lành. Lấy trung bình ba seed 13, 42, 2026 ở epoch 16. [Khóa trước khi chạy](lock.json) · [Kiểm toán](audit.csv) · [24 mô hình detection](DETECTION.md) · [21 GNN XAI](leaderboard_v2.md).

| Chỉ số | B2 | Hard Consistent | Hạng Hard Consistent |
|---|---:|---:|---:|
| PR-AUC | 0,8534 | 0,8167 | 10/24 |
| T1 ΔC | 0,0664 | 0,3029 | 2/21 |
| T1 κ@3 | 0,3931 | 0,4532 | 4/21 |
| T2 ΔC | 0,3892 | 0,5657 | 4/21 |
| T2 κ@10 | 0,1108 | 0,2098 | 3/21 |

B2 đứng thứ 3/24 về PR-AUC. Chênh lệch PR-AUC của Hard Consistent so với B2 là −0,0367 (CI 95% từ −0,0505 đến −0,0223), so với GCN là −0,0266 (−0,0391 đến −0,0138). [CI ghép cặp](paired-vs-b2.csv) của cả bốn thay đổi XAI đều nằm trên 0 trên toàn bộ test và riêng 661 APK có mã. Các CI riêng lẻ chưa hiệu chỉnh cho nhiều phép so sánh.

## Recall và báo động giả

Các cột phần trăm dưới đây dùng [ngưỡng khóa trên validation](frozen-rates.csv). Trần FPR là mục tiêu khi đặt ngưỡng. FPR thực tế trên test có thể cao hơn.

| Quy tắc | TPR B2 | TPR Hard Consistent | FPR B2 | FPR Hard Consistent | TPR có mã B2 | TPR có mã Hard Consistent |
|---|---:|---:|---:|---:|---:|---:|
| Max-F1 | 49,44% | 49,84% | 1,78% | 3,83% | 4,63% | 5,42% |
| Trần 1% | 51,36% | 50,24% | 4,72% | 4,11% | 7,81% | 6,22% |
| Trần 3% | 53,29% | 51,92% | 6,71% | 5,82% | 10,53% | 8,61% |
| Trần 5% | 59,38% | 53,21% | 9,31% | 7,80% | 22,65% | 10,53% |

Ở max-F1, Hard Consistent phát hiện thêm trung bình 1,67 malware và tạo thêm 10 báo động giả mỗi seed. ΔTPR +0,40 điểm phần trăm (CI 95% từ −0,32 đến +1,12), ΔFPR +2,05 điểm (từ +1,23 đến +3,08). [Chẩn đoán ROC](roc-diagnostic.csv) riêng trên APK có mã cho TPR 5,90% so với 8,29% của B2 ở trần FPR thực nghiệm 3%. Không dùng ROC test để chọn ngưỡng triển khai.

Validation chỉ có 21 malware có mã, test có 209. Kết quả này giới hạn kết luận từ [so sánh validation](../../archive/research/fpr-17.md). Test lịch sử đã dùng cho baseline. Muốn kiểm chứng hướng tiếp theo cần cohort độc lập, tránh điều chỉnh lại theo nhãn test. [Chi phí](../cost-17/README.md) chỉ dùng tham khảo.
