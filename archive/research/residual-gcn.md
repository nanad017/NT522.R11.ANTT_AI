# Vòng 2 — GCN với nhánh concept và loss xếp hạng

Ngày 14/12/2026. Mục tiêu là vào top 3 PR-AUC, top 3 riêng từng metric chính XAI v2 và top 4 từng cột p95, peak RSS. So từng ứng viên với 10 baseline cố định, trong đó 7 GNN tham gia XAI. Ghi cả chênh lệch so với GCN-64 và đối chứng cùng chiều. Không tính TPR và recall hai lần.

## Cơ sở thực nghiệm

[Bảng vòng 1](../../results/evidence-16/leaderboard_v2.md) cho thấy cả 10 biến thể đều dưới PR-AUC của GCN-64. Concept GCN-48 đạt T2 ΔC 0,5590 nhưng T1 ΔC 0,0449. FPR tăng từ 3,49% lên 15,06%. Trên 661 APK có mã, TPR tại trần FPR 5% đạt 9,57%, gần GCN 9,41%. [Chẩn đoán ROC](../../results/evidence-16/roc-diagnostic.csv) chỉ mô tả kết quả. Không dùng ngưỡng lấy từ test. Test đã được xem nên vòng 2 có tính thăm dò.

## Thiết kế đã khóa

| Chiều | BCE, đối chứng đã có | Nhánh concept | Ranking | Kết hợp |
|---|---|---|---|---|
| 64 | gcn | R1 gcn_res64 | R2 gcn_rank64 | R3 gcn_both64 |
| 48 | gcn48 | R4 gcn_res48 | R5 gcn_rank48 | R6 gcn_both48 |
| 32 | gcn32 | R7 gcn_res32 | R8 gcn_rank32 | R9 gcn_both32 |

- Giữ GCN 2 lớp, mean/max và MLP. Cùng AndroZoo, FCG 274 chiều, seed 13/42/2026, 16 epoch, AdamW và batch như [cấu hình](../../configs/models/fixed_epoch.yaml). Lưu toàn bộ checkpoint, báo validation theo epoch và test cuối. Không cho năm hay trạng thái pack vào training.
- R1 cộng tổng 11 tích vô hướng giữa vector trọng số riêng và embedding trung bình các node mang concept tương ứng. Nếu vắng thì đóng góp 0. Trọng số ban đầu bằng 0, hệ số nhánh bằng 1. Logit gốc và logit nhánh được lưu riêng. Phân rã nội tại tính cả đường mean/max qua mặt nạ ReLU tại đầu vào hiện tại, chia đều khi đồng hạng cực đại và tách bias. Đánh giá Grad×Input chung và báo riêng giải thích nội tại. Kiểm tra xóa/giữ trên logit đầy đủ.
- R2 thêm 0,5 × trung bình softplus(logit benign − logit malware) trên mọi cặp khác lớp trong batch cùng floor(log2 số node). Khi không có cặp, chỉ dùng BCE. Hệ số 0,5 là lựa chọn thử nghiệm ban đầu. Ghi rank_pairs, rank_batches, total_batches theo epoch. Không đổi sampler. Trên mẫu 1.200 APK train, mô phỏng epoch đầu cho lần lượt 22/751, 15/744, 19/731 batch có cặp. Cần dùng thống kê thực của 8.368 APK để kết luận.
- R3 kết hợp hai thay đổi. So với cả R1 và R2 để đánh giá tương tác, lặp lại ở 48 và 32 chiều. Nếu tỷ lệ batch có cặp thấp, kết quả âm chỉ cho biết hiệu quả của loss với sampler hiện tại. Có thể thử ghép cặp xuyên batch trong vòng riêng có đối chứng.
- Báo TPR/FPR tại ngưỡng max-F1 validation từng seed, PR-AUC toàn test và theo năm, tầng có mã, CI ghép cặp, non-inferiority δ=0,01. Cost đo lại GCN-64/48/32 và GAT cùng phiên với 9 ứng viên. Các baseline ML và GNN còn lại dùng mốc lịch sử, cần kiểm tra sai lệch máy trước khi kết luận hạng sát ngưỡng.

Nguồn và điều chỉnh ở [REFERENCES](../../docs/REFERENCES.md). Đây là phương án nội bộ, chưa có kết luận về tính mới hoặc hiệu quả.

## Kết quả đủ chín cấu hình ngày 15/12

Đã kiểm tra 27 seed-run, 432 checkpoint epoch và 27 checkpoint cuối. R7 dùng phiên bản 2, PR-AUC 0,7974, T1/T2 ΔC 0,4537/0,8235. R2 có PR-AUC cao nhất vòng 2 (0,8371), dưới GCN (0,8434). [Detection](../../results/residual-16/DETECTION.md) · [XAI](../../results/residual-16/leaderboard_v2.md) · [Thống kê huấn luyện](../../results/residual-16/diagnostics-per-seed.csv). Phân tích tiếp theo chuyển sang [kiểm soát nhánh concept](../../docs/research/bounded-residual-gcn.md). Chưa đo cost cùng phiên cho R1–R9.

[Đường cong validation](../../results/residual-16/epochs/validation-by-epoch.csv) và [số liệu từng seed](../../results/residual-16/epochs/validation-per-seed.csv) đã đủ 16 epoch cho R1–R9. Khi so epoch cuối với epoch đầu, R1, R4 và R7 đều tăng độ trung thực node nhưng giảm độ ổn định top 10 node. Xem [bài học 29](../../LESSON.md). Các đường cong dùng để chẩn đoán, giữ nguyên checkpoint cuối cho test.
