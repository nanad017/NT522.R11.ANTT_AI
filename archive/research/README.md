# Quyết định đã khép lại

[Hướng hiện tại](../../docs/research/directions.md) · [Bài học](../../LESSON.md) · [Dấu vết kernel](runs.md). Các kế hoạch trong thư mục này phản ánh thời điểm thiết kế. Giữ nguyên checkpoint, dự đoán và báo cáo để tái lập.

| Hướng | Kết luận |
|---|---|
| [MBFT và ConceptGINE](concept-designs.md) | MBFT dùng giao thức cũ. ConceptGINE chưa đạt tiêu chí PR-AUC của giao thức cố định. |
| [ConceptGINE-PG](concept-pg.md) | PR-AUC 0,8182. Tiếp tục dùng phân tầng packed/stub để đánh giá. |
| [Điều chuẩn theo năm](temporal-gcn-concepts.md) | Dừng ở thiết kế để giữ đồng nhất thông tin train. |
| [Pooling bằng chứng node](fcg-node-evidence.md) | Đã chạy 10 cấu hình. Lợi ích về TPR đi cùng mức FP cao, chuyển sang giữ readout GCN. |
| [R1–R9](residual-gcn.md) | Đã chạy 9 cấu hình. Nhánh không giới hạn giảm detection, ít batch có cặp cho ranking. Giữ ý tưởng residual đã điều tiết trong B2. |
| [Recall-16, Group DRO và bộ nhớ cặp](recall-16.md) | Dừng các cấu hình memory và DRO hiện tại. Giữ sqrt để đối chiếu detection và XAI. |
| [Node-17](node-17.md) và [FPR-17](fpr-17.md) | Đối chứng dropout và xếp hạng mẫu âm khó. Hard Consistent trượt biên PR-AUC trên test B2. |
| [Transfer-17](transfer-17.md) | Hiệu ứng phụ thuộc backbone. Kết quả validation được lưu để đối chiếu. |
| [HardCons-18](hardcons-18.md) | B2 và GAT không đạt tiêu chí chung. GraphSAGE giảm XAI ở nhóm có mã so với B2. |
| [Locked GAT](../results/locked-gat-18/README.md) | ΔPR-AUC test −0,0114 so với GAT, trượt biên 0,01. |
| [Late B2](../results/late-b2-20/README.md) | Giữ biên PR-AUC nhưng giảm hai chỉ số XAI tầng node so với B2. |

[Thiết kế Recall-16](recall-16-protocol.md) · [Bảng kết quả lịch sử](../results/) · [Bàn giao các vòng 16–18](handoff-17-18.md). Panel Locked-17 vẫn nằm ở results vì chứa benchmark chung và đối chứng B2.
