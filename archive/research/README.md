# Quyết định đã khép lại ngày 17/12/2026

[Hướng hiện tại](../../docs/research/directions.md) · [Bài học](../../LESSON.md) · [Dấu vết kernel](runs.md). Các kế hoạch trong thư mục này phản ánh thời điểm thiết kế. Giữ nguyên checkpoint, dự đoán và báo cáo để tái lập.

| Hướng | Kết luận |
|---|---|
| [MBFT và ConceptGINE](concept-designs.md) | MBFT dùng giao thức cũ. ConceptGINE chưa đạt tiêu chí PR-AUC của giao thức cố định. |
| [ConceptGINE-PG](concept-pg.md) | PR-AUC 0,8182. Tiếp tục dùng phân tầng packed/stub để đánh giá. |
| [Điều chuẩn theo năm](temporal-gcn-concepts.md) | Dừng ở thiết kế để giữ đồng nhất thông tin train. |
| [Pooling bằng chứng node](fcg-node-evidence.md) | Đã chạy 10 cấu hình. Lợi ích về TPR đi cùng mức FP cao, chuyển sang giữ readout GCN. |
| [R1–R9](residual-gcn.md) | Đã chạy 9 cấu hình. Nhánh không giới hạn giảm detection, ít batch có cặp cho ranking. Giữ ý tưởng residual đã điều tiết trong B2. |
| [Recall-16, Group DRO và bộ nhớ cặp](recall-16.md) | Dừng các cấu hình memory và DRO hiện tại. Giữ sqrt để đối chiếu detection và XAI. |
