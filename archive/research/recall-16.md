# Thí nghiệm tăng TPR ngày 16/12/2026

## Cấu hình so sánh

Đối chứng B2 và B3 của [vòng bounded](../../docs/research/bounded-residual-gcn.md) có hệ số residual 0,20 và 0,35. Với mỗi hệ số, chạy năm biến thể sqrt, dro, memory, sqrt_memory và dro_memory, seed 13, 42, 2026. Cả 30 lượt dùng [cấu hình chung](../../configs/models/fixed_epoch.yaml) và cùng launcher như đối chứng. AdamW, LR 0,001, cosine, weight decay 0,0001, clip 2, FP32, hai lớp 64 chiều, dropout 0,2, giới hạn 50.000 node và 200.000 cạnh. Giữ thứ tự batch theo seed và epoch. Kaggle T4 ×2. Chọn epoch 16, lưu đủ 16 snapshot và checkpoint cuối. Chấm XAI v2 trên validation cho mọi epoch và test cho epoch cuối.

Giữ split 8.368/584/903, ngưỡng max-F1 riêng từng seed trên validation. Báo TPR, FPR toàn bộ và theo nhóm, PR-AUC cùng CI ghép cặp với GCN (δ = 0,01), B2 hoặc B3 tương ứng và bốn metric XAI. Dùng validation để so sánh thiết kế. Test lịch sử đã được xem trong phân tích lỗi nên kết quả vòng này có tính thăm dò.

## Biến thể loss

Phân nhóm train theo nhãn × packed/stub (dưới 100 lớp DEX hoặc số component lớn hơn số lớp). [Phân bố](../../results/size-shortcut/train-group-counts.csv) và [mã dựng nhóm](../../scripts/build_recall_groups.py). Chỉ dùng nhóm để huấn luyện và thống kê. Gọi p là tần suất nhóm trên train, q là phân bố mục tiêu. Nhân BCE từng APK với q/p trước khi lấy trung bình batch. Đây là trọng số theo số APK, mỗi batch vẫn tạo một bước optimizer như đối chứng.

- **sqrt** dùng q tỉ lệ căn bậc hai của p để giảm ảnh hưởng của nhóm hiếm so với cân bằng tuyệt đối.
- **dro** điều chỉnh Group DRO của Sagawa et al. (ICLR 2020) từ ConceptGINE-PG. Khởi tạo q đều, cập nhật log q một lần sau mỗi epoch bằng BCE trung bình từng nhóm với hệ số 1, chuẩn hóa bằng logsumexp. Khôi phục từ next_log_q trong history của training_state.pt.
- **memory** mở rộng loss xếp hạng logistic của SizeRanking. Với mỗi APK, lấy cặp khác nhãn cùng phần nguyên log2(số node) trong batch và 32 batch trước, gồm cả hai nhóm. Điểm cũ đã tách gradient, xóa bộ nhớ ở đầu epoch. Mỗi cặp trong batch tính một lần. Hệ số 0,5. Ghi rank_batches, total_batches và rank_pairs để so với độ phủ thấp vòng trước. Điểm cũ có thể lệch khi mô hình cập nhật nhanh.
- Hai tổ hợp dùng cùng loss xếp hạng và một trong hai cách tính trọng số BCE.

Dựng nhóm trong Conda apk bằng `PYTHONPATH=src python scripts/build_recall_groups.py "$K/../ml-fcg-by-split" "$K/recall-16/groups.json"`. SHA-256 của file riêng tư là f5d6b6aab3d19a41c8cff5a8327461c2e676adc00f31c21e2cca110db63918f1. Truyền file qua --recall-groups cho stage_fixed_epoch_kernel.py. Mười notebook đã dựng dùng cùng overlay c1f567f305d004c90e13ab58ab014999509206124ccadd5c6f94a2888b56ab75.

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

## Đối chiếu quyết định theo APK

[Script ghép cặp](../../scripts/report_recall_pairs.py) so sánh từng biến thể với B2 hoặc B3 cùng hệ số, cùng seed và cùng SHA-256. Mỗi bên giữ ngưỡng max-F1 validation của chính nó. Báo riêng số TP mới, TP mất, FP mới và FP đã loại theo nhóm trên validation và test. Lệnh rebuild với --recall tạo paired-changes.csv.

Kết quả gcn_s035_sqrt_memory so với B3, cộng ba seed trên test. Nhóm có mã thêm 57 TP, mất 4 TP, thêm 43 FP và loại 4 FP. Nhóm packed/stub thêm 5 TP, mất 162 TP, thêm 5 FP và loại 9 FP. Tổng cộng giảm 104 TP và tăng 35 FP. Đây là lượt dự đoán lặp theo seed.

## Tái lập validation seed 2026 của gcn_s035_sqrt_memory

[Probe](../../scripts/probe_validation_batch.py) dùng trọng số cuối và bộ chia batch gốc. APK 594628cf5ae73f4feda443ea64e4d9e3211bb477c448603bdbf63302689ffa64 đứng thứ tư trong batch 6 đồ thị (34.942 node, 68.132 cạnh). Logit lưu 1,138421535. CPU FP32 chạy riêng 1,138022900, ghép batch 1,138068676. FP64 cả hai khoảng 1,137871907. Chênh lệch theo batch có thật nhưng chưa giải thích hết sai lệch so với logit đã lưu trên T4.

[Notebook chấm bù](../../scripts/stage_recall_recovery.py) giữ nguyên overlay huấn luyện, chỉ thay bước chạy cuối bằng probe, validation 2026 và chấm epoch 1–15 cho ba seed. Probe dùng đồ thị đọc trực tiếp, không đo đường giải mã cache GPU. Không thay thế logit lưu bằng điểm probe. Không nới dung sai. Tách mã trả về validation khỏi tác vụ epoch. Kiểm toán SHA-256 dự đoán và checkpoint trước khi ghép.

## Kết quả detection sau khi thu đủ 10 kernel

[Bảng detection](../../results/recall-16/DETECTION.md) và [thay đổi theo APK](../../results/recall-16/paired-changes.csv) có đủ ba seed của cả mười cấu hình. Trong số các biến thể mới, gcn_s035_sqrt có PR-AUC cao nhất (0,8487). Chênh lệch với GCN là +0,0054 (CI 95% −0,0068 đến +0,0173), với B3 là +0,0097 (−0,0012 đến +0,0211). Cả hai đạt tiêu chí không thua kém δ = 0,01, chưa chứng minh vượt trội. So với B3, trên test ba seed cộng lại chỉ thêm ròng sáu TP và tám FP ở nhóm có mã.

gcn_s02_dro_memory tăng TPR test từ 49,44% của B2 lên 68,99%, đồng thời FPR tăng từ 1,78% lên 18,62% và PR-AUC giảm từ 0,8534 xuống 0,7139. Riêng nhóm có mã tăng ròng 217 TP và 206 FP qua ba seed. Tiếp tục giữ đối chứng B2. Các so sánh trên test mang tính thăm dò.

Lần chấm bù maple-creek dừng trước khi chấm do Kaggle giải nén dataset. Cedar-brook dùng lại cùng dataset và kiểm tra SHA-256 từng tệp trước khi dựng cache. Báo cáo qua kiểm toán riêng lẻ được ghi vào CSV tạm nếu chưa đủ 46. Chỉ ghép sau khi đủ cả bộ.

Ngày 17/12, Cedar Brook thu được 43/46 báo cáo hợp lệ. River Pine dùng lại checkpoint để chấm validation seed 2026 ở epoch 13, 15 và 16. Dựa trên DynamicGraphBatchSampler của pipeline huấn luyện và probe_validation_batch.py, khi điểm đơn vượt dung sai thì dựng lại batch validation theo SHA và ngân sách node, cạnh gốc. Mỗi lần che concept chỉ đổi đồ thị đích. Kiểm tra nhãn của điểm đơn và áp dụng kiểm tra logit cũ lên điểm batch. Lưu điểm đơn, vị trí và kích thước batch tại tier1.batch_replay. Giữ Grad×Input trên đồ thị đơn. Không đổi cohort, seed hay dự đoán detection. [Kiểm toán](../../results/recall-16/recall-repair-audit.csv) xác nhận đủ 46/46 báo cáo. Chỉ hai APK cần chấm lại theo batch. Sai lệch logit sau khi chấm lại bằng 0 ở epoch 13 và 0,00001669 ở epoch 16, cả hai giữ nguyên nhãn. Epoch 15 không cần chấm theo batch.

## Kết luận sau phục hồi

[Bảng XAI](../../results/recall-16/leaderboard_v2.md) có 20 GNN đủ ba seed. gcn_s035_sqrt_memory đạt T1 ΔC 0,0272 và T2 ΔC 0,2459, thấp hơn B2 (0,0664 và 0,3892). Biến thể này cũng có TPR thấp hơn và FPR cao hơn B2.

Trong mười biến thể mới, gcn_s035_sqrt có PR-AUC cao nhất và cả bốn chỉ số XAI chính trung bình cao hơn B2. TPR chỉ tăng từ 49,44% lên 49,52% trong khi FPR tăng từ 1,78% lên 2,60%. Giữ B2 làm đối chứng. Các chênh lệch trên test là mô tả, chưa chứng minh cải thiện có ý nghĩa thống kê.
