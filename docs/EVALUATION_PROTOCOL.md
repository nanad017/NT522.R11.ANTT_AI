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
