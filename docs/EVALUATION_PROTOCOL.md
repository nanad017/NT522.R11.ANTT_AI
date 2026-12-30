# Temporal evaluation protocol

- Train: năm 2019–2021, 8.368 mẫu usable.
- Validation: năm 2022, 584 mẫu usable.
- Test: năm 2023–2026, 903 mẫu usable.

Vocabulary, scaler, embedding và tham số mô hình chỉ được fit trên train.
Công thức GNN hiện tại khóa trước 16 epoch và dùng checkpoint cuối.
Validation 2022 dùng để khóa ngưỡng max-F1 và hiệu chỉnh xác suất cho XAI.
Khóa cấu hình trước khi đánh giá trên test. Các run early stopping cũ
được lưu trong [archive](../archive/early-stopping-v1/README.md).
Split được join theo SHA-256 từ manifest.

Manifest ban đầu có 10.000 APK; 145 APK thiếu đồng thời classical record hoặc
FCG hợp lệ và được ghi trong `data/processed/metadata/exclusions.parquet`. Vì vậy
mọi metric trong repository đều báo trên usable cohort 9.855, không tuyên bố là
kết quả của đủ 10.000 APK.

Metric chính là test PR-AUC; ROC-AUC, F1 và MCC là metric bổ sung. Báo cáo dùng
trung bình và độ lệch chuẩn của ba seed 13, 42 và 2026.

## TPR ở FPR thấp

Giữ max-F1 cho so sánh chính. Đối chiếu thêm trần FPR 1%, 3%, 5% trên validation từng seed. Khóa ngưỡng rồi báo TPR và FPR thực tế trên test cùng TP, FP toàn bộ và theo nhóm có mã, packed/stub. Báo riêng ngưỡng theo logit khi sigmoid bão hòa. Điểm ROC tính trực tiếp trên test chỉ dùng chẩn đoán khả năng xếp hạng. [Bằng chứng và hướng nghiên cứu](research/directions.md).

## Quyết định ngày 17/12/2026

Giữ cân bằng detection và explainability, bổ sung yêu cầu tăng recall trong vùng FPR thấp. [Ma trận ablation](../archive/research/fpr-17.md) đối chiếu ba seed trên train/validation trước khi chọn phương pháp. Khi diễn giải, báo đồng thời PR-AUC, TPR, FPR, hai chỉ số ΔC và hai chỉ số κ của XAI v2. Báo thay đổi ghép cặp riêng cho APK có mã. Chưa khóa ngưỡng vận hành và chưa chọn mô hình thắng.

[Kiểm chứng Hard Consistent](../archive/research/fpr-17.md) dùng duy nhất checkpoint cuối epoch 16, ba seed đã khóa. [Biên nhận ngưỡng](../results/locked-17/lock.json) lưu SHA-256 trọng số, metadata, dự đoán gốc, max-F1 và ba trần logit theo seed. Giữ nguyên dự đoán train/validation, chỉ bổ sung dự đoán test trong thư mục mới. Chấm XAI bằng mã gốc với calibration từ validation. Các lượt chấm bù trung gian chỉ phục vụ phân tích đường cong.

**Kết luận sau kiểm chứng.** [Kết quả test](../results/locked-17/README.md) giữ B2 làm mốc. Hard Consistent cải thiện XAI nhưng không đạt biên PR-AUC so với B2 và GCN. Không dùng test để điều chỉnh lại ngưỡng hoặc chọn biến thể khác.
