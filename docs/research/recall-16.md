# Recall-16, kết luận ngày 17/12/2026

Đã hoàn tất 10 cấu hình × 3 seed, kiểm toán đủ 46 báo cáo phục hồi. Dừng Group DRO và bộ nhớ cặp theo cấu hình đã thử. [Thiết kế, biên nhận và kiểm tra chấm bù](../../archive/research/recall-16.md) · [So sánh trần FPR](directions.md).

## Hai đối chứng còn hữu ích

Trọng số sqrt thay tỷ trọng p của nhóm nhãn × packed/stub trên train bằng tỷ trọng tỉ lệ với √p. Trên B2, PR-AUC giảm còn 0,8281, không đạt tiêu chí so với GCN. Trên B3, PR-AUC đạt 0,8487, cận dưới CI 95% so với GCN là −0,0068. So với B2, B3 + sqrt tăng 1 TP và 12 FP cộng ba seed, TPR nhóm có mã giảm từ 4,63% xuống 4,15%. Giữ B3 + sqrt làm đối chứng. [Validation theo nhóm](fpr-17.md) phát hiện giảm độ ổn định concept và độ trung thực node trên APK có mã.

## Đối chiếu ngưỡng trên 10 baseline

Trung bình đều 10 mô hình × 3 seed trên test. Cột cuối đếm mô hình có FPR trung bình ba seed vượt 5%. Các trần chỉ áp dụng khi chọn ngưỡng trên validation. F2 đặt trọng số cao hơn cho recall. Ngưỡng theo nhóm cần biết trạng thái packed/stub khi suy luận.

| Quy tắc validation | TPR | FPR | TPR có mã | Precision | F1 | Vượt 5% |
|---|---:|---:|---:|---:|---:|---:|
| Max-F1 | 49,28% | 2,75% | 3,96% | 93,98% | 0,6461 | 0/10 |
| Trần 1% | 47,12% | 3,35% | 5,23% | 92,96% | 0,6110 | 1/10 |
| Trần 3% | 51,96% | 5,87% | 8,21% | 88,84% | 0,6538 | 6/10 |
| Trần 5% | 54,40% | 7,92% | 12,70% | 86,03% | 0,6641 | 8/10 |
| Trần 10% | 61,71% | 13,90% | 26,41% | 80,53% | 0,6911 | 10/10 |
| Max-F2 | 54,08% | 7,36% | 12,34% | 88,33% | 0,6630 | 6/10 |
| Max-F1 theo nhóm | 62,55% | 18,61% | 30,93% | 80,01% | 0,6762 | 7/10 |

Tái lập bằng `PYTHONPATH=src python scripts/report_tpr_budget.py --baseline-kaggle "$K" --output results/detection-rates/tpr-budget.csv`. Để tạo [bảng bổ sung](../../results/detection-rates/threshold-alternatives.csv), thêm --alternatives và đổi tên file đầu ra. [Bảng trần FPR](../../results/detection-rates/tpr-budget.csv). Giữ nguyên điểm liên tục nên PR-AUC và ROC-AUC tính từ điểm gốc giữ nguyên.

### Chi tiết theo baseline

Mỗi ô là TPR / FPR (%) trung bình ba seed trên 903 APK test. Với max-F2, trung bình mỗi lượt phát hiện thêm khoảng 20 malware và báo nhầm thêm 22–23 APK benign trên tập này. Với max-F1 theo nhóm, chênh lệch tương ứng là 55 và 77.

| Mô hình | Max-F1 | Trần 3% | Max-F2 | Max-F1 theo nhóm |
|---|---:|---:|---:|---:|
| Dual-Channel GINE | 48,08 / 2,74 | 49,84 / 7,73 | 59,21 / 18,89 | 78,61 / 44,76 |
| GAT | 49,92 / 2,87 | 53,21 / 5,13 | 51,92 / 4,18 | 58,89 / 10,81 |
| GCN | 50,80 / 3,49 | 54,17 / 7,19 | 54,65 / 7,60 | 56,73 / 9,45 |
| GIN | 47,60 / 2,12 | 50,00 / 4,24 | 49,20 / 3,01 | 54,25 / 7,87 |
| GINE | 47,52 / 2,33 | 48,48 / 2,67 | 50,80 / 7,05 | 81,89 / 51,81 |
| GraphSAGE | 49,52 / 2,67 | 58,25 / 13,21 | 63,94 / 16,43 | 63,22 / 17,73 |
| GSAT-GINE + SC | 48,96 / 2,60 | 51,28 / 5,61 | 50,32 / 3,49 | 75,72 / 34,02 |
| Linear SVM | 50,72 / 4,93 | 51,44 / 5,54 | 51,20 / 5,54 | 50,72 / 4,93 |
| Random Forest | 47,68 / 1,64 | 50,48 / 3,83 | 57,53 / 5,34 | 54,89 / 2,87 |
| XGBoost | 52,00 / 2,12 | 52,48 / 3,49 | 52,00 / 2,12 | 50,56 / 1,85 |

## Kết quả detection sau khi thu đủ 10 kernel

[Bảng detection](../../results/recall-16/DETECTION.md) và [thay đổi theo APK](../../results/recall-16/paired-changes.csv) có đủ ba seed của cả mười cấu hình. Trong số các biến thể mới, gcn_s035_sqrt có PR-AUC cao nhất (0,8487). Chênh lệch với GCN là +0,0054 (CI 95% −0,0068 đến +0,0173), với B3 là +0,0097 (−0,0012 đến +0,0211). Cả hai đạt tiêu chí không thua kém δ = 0,01, chưa chứng minh vượt trội. So với B3, trên test ba seed cộng lại chỉ thêm ròng sáu TP và tám FP ở nhóm có mã.

gcn_s02_dro_memory tăng TPR test từ 49,44% của B2 lên 68,99%, đồng thời FPR tăng từ 1,78% lên 18,62% và PR-AUC giảm từ 0,8534 xuống 0,7139. Riêng nhóm có mã tăng ròng 217 TP và 206 FP qua ba seed. Tiếp tục giữ đối chứng B2. Các so sánh trên test mang tính thăm dò.

## Kết luận sau phục hồi

[Bảng XAI](../../results/recall-16/leaderboard_v2.md) có 20 GNN đủ ba seed. gcn_s035_sqrt_memory đạt T1 ΔC 0,0272 và T2 ΔC 0,2459, thấp hơn B2 (0,0664 và 0,3892). Biến thể này cũng có TPR thấp hơn và FPR cao hơn B2.

Trong mười biến thể mới, gcn_s035_sqrt có PR-AUC cao nhất và cả bốn chỉ số XAI chính trung bình cao hơn B2. TPR chỉ tăng từ 49,44% lên 49,52% trong khi FPR tăng từ 1,78% lên 2,60%. Giữ B2 làm đối chứng. Các chênh lệch trên test là mô tả, chưa chứng minh cải thiện có ý nghĩa thống kê.
