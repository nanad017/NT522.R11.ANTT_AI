# Độ ổn định node trên B2, 17/12/2026

## Quan sát trước khi huấn luyện

[scripts/report_node_stability.py](../../scripts/report_node_stability.py) dùng 584 APK validation, ba seed B2 và κ@10 có hiệu chỉnh ngẫu nhiên của XAI v2. Đồng điểm ở ranh giới nghĩa là hạng 10 và 11 bằng nhau ở ít nhất một seed. Đặc trưng lặp là vector đầu vào float32 giống hệt của ít nhất hai node trong cùng đồ thị, chưa xét cạnh.

Trong 251 APK trên 10.000 node, 218 APK không đồng điểm vẫn có κ@10 Grad×Input trung bình 0,0524, so với 0,0481 ở 33 APK đồng điểm. Trong nhóm 101–1.000 node, 250/271 APK đồng điểm có κ@10 trung bình 0,2361. Vì vậy riêng đồng điểm không giải thích được mức ổn định thấp trên đồ thị lớn. Tỷ lệ node có vector lặp vượt 50% ở mọi APK. Tương quan Spearman của tỷ lệ này với κ@10 Grad×Input là 0,567 trong nhóm 101–1.000 và −0,190 trong nhóm trên 10.000. Không suy diễn quan hệ nhân quả. [Bảng theo nhóm](../../results/node-17/gcn_res64_s02-stability.csv) · [Tương quan](../../results/node-17/gcn_res64_s02-correlation.csv).

## Kế hoạch khóa trước khi chạy

B2 gốc là đối chứng một lượt. Hai biến thể dùng cùng FCG, cùng thứ tự node, hai lượt dropout độc lập và trung bình BCE. gcn_node_control đặt λ = 0. gcn_node_consistency đặt λ = 0,05. Mỗi lượt tách logit thành bias và đóng góp có dấu của từng node theo đúng mặt nạ dropout, chia đều phần max khi hòa, cộng nhánh residual α = 0,20. Phạt trung bình theo APK của nửa bình phương khoảng cách L2 giữa hai vector đóng góp sau chuẩn hóa L2 (sàn chuẩn 1e−6). Phạt nằm trong [0, 2], nên phần cộng vào loss tối đa 0,10. Đây là lựa chọn trước thí nghiệm dựa trên thang loss, chưa tối ưu hệ số. Cả đối chứng và biến thể tính cùng phép phạt để cân bằng chi phí. Kiến trúc suy luận giữ nguyên.

Train AndroZoo 10k đã khóa, 16 epoch, seed 13/42/2026, Kaggle T4 ×2, checkpoint đầy đủ từng epoch. Chỉ dự đoán train và validation. Giữ max-F1 và báo thêm TPR tại trần FPR 1/3/5% trên validation, gồm nhóm có mã. Chấm XAI v2 validation từng epoch, chỉ kết luận ở epoch 16. So sánh chính với đối chứng hai lượt và kiểm tra lại với B2. Muốn đi tiếp cần κ@10 Grad×Input tăng, T2 ΔC không giảm và cận dưới CI 95% ΔPR-AUC ghép cặp theo APK ≥ −0,01 so với cả hai. Báo riêng ΔC và κ của intrinsic, T1, độ tập trung top 10, tỷ lệ đồng điểm và nhóm trên 10.000 node. Không dùng test để chọn cấu hình. Nếu κ tăng do đóng góp trở nên đồng đều thì dừng hướng này.

[Chẩn đoán B2](../../results/node-17/b2-node-diagnostics.csv) · [TPR và FPR từng seed](../../results/node-17/b2-validation-rates.csv). Tỷ trọng top 10 tính bằng tổng trị tuyệt đối điểm mười node đầu chia cho tổng trị tuyệt đối trên tối đa 100 node đã lưu, chỉ là chỉ báo cục bộ. Cột tie_rate tính theo lượt APK × seed, khác tỷ lệ APK có ít nhất một seed đồng điểm trong bảng phân nhóm.

## Kết quả validation tại epoch cuối

[So sánh ba seed](../../results/fpr-17/final/leaderboard_v2.md) cho thấy κ@10 của Node Consistency là 0,2572, thấp hơn đối chứng hai lượt BCE 0,2637. T2 ΔC lần lượt là 0,4062 và 0,3948. Chưa có căn cứ quy mức tăng κ@10 so với B2 cho riêng phạt nhất quán. Xem [phân tích kết hợp với xếp hạng mẫu âm khó](fpr-17.md) và [danh sách đã chấm bù](../../results/node-17/missing-validation.csv).

Ngày 18/12 đã ghép 28 báo cáo trung gian từ hai kernel repair17 rồi dựng lại bằng `bash scripts/rebuild_node_validation.sh "$K"`. Kết quả gồm [48 tổ hợp model × epoch đủ ba seed](../../results/node-17/epochs/validation-by-epoch.csv) và [bảng epoch 16 của ba model](../../results/node-17/leaderboard_v2.md). Node Consistency có T1 ΔC tăng từ 0,1896 lên 0,2613 qua 16 epoch. κ@10 qua các epoch nằm trong khoảng 0,2112–0,3222, của đối chứng là 0,1581–0,2761, nên không thấy khác biệt ổn định. Kết luận tại epoch 16 không đổi.
