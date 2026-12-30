# HardCons-18 · chọn hướng từ validation

**Giữ B2 và thử phạt nhất quán muộn.** [Thiết kế](../../research/hardcons-18.md) dùng 584 APK validation, 3 seed và epoch 16. Kiểm toán 33 lượt mới đạt, sai số logit tối đa 8,56 × 10⁻⁵, không fallback. [Bảng 23 GNN](leaderboard_v2.md) gồm 11 cấu hình mới và 12 đối chứng. [Test GAT đã khóa](../locked-gat-18/README.md) được báo riêng.

| So với đối chứng | ΔPR-AUC | Cận dưới 95% | XAI tăng / giảm có ý nghĩa |
|---|---:|---:|---:|
| GIN mean nhất quán so với hai lượt BCE | −0,0098 | −0,0198 | 0 / 4 |
| GAT 0,01 so với GAT | −0,0068 | −0,0106 | 3 / 1 |
| GAT 0,02 so với GAT | −0,0058 | −0,0096 | 3 / 1 |
| GraphSAGE 0,01 so với GraphSAGE | −0,0005 | −0,0032 | 4 / 0 |
| GraphSAGE 0,02 so với GraphSAGE | −0,0027 | −0,0061 | 4 / 0 |
| B2 0,01 so với B2 | −0,0163 | −0,0257 | 3 / 1 |
| B2 0,02 so với B2 | −0,0326 | −0,0479 | 4 / 0 |
| B2 hard 0,01 so với B2 | −0,0071 | −0,0110 | 3 / 0 |
| B2 hard 0,02 so với B2 | −0,0103 | −0,0206 | 4 / 0 |

[So sánh ghép cặp](screen.csv) dùng CI 95% theo APK, chưa hiệu chỉnh nhiều so sánh. Cận dưới ΔPR-AUC phải lớn hơn −0,01. GIN đổi tổng thành trung bình vẫn giảm cả bốn metric khi thêm nhất quán. GAT 0,01 giảm κ@10, GAT 0,02 giảm T2 ΔC. Bốn biến thể B2 đều trượt biên detection.

## Phân tích bổ sung sau khi xem bảng chính

[Giữ cố định hệ số nhất quán](ranking/screen.csv) trên GCN, GAT, GIN, GINE, GraphSAGE và ba mức của B2. Thêm xếp hạng mẫu âm khó làm giảm có ý nghĩa ít nhất một chỉ số XAI trong cả tám cặp. PR-AUC cải thiện rõ ở B2 0,01 và 0,02 so với chỉ phạt nhất quán, vẫn chưa đạt biên so với B2 gốc.

[GraphSAGE so với B2](sage/paired-xai.csv) ở cả hai hệ số đều tăng 3/4 chỉ số XAI toàn cohort, chỉ số còn lại chưa rõ khác biệt. Trên nhóm có mã, cả hai giảm 4/4. Ví dụ ở 0,01, T2 ΔC chỉ đạt 0,206 so với 0,416 của B2. Với [trần FPR validation 3%](sage/paired-rates.csv), recall có mã tăng từ 14,29% lên 19,05%, tương đương thêm một trong 21 malware mỗi seed tính trung bình. CI 95% của chênh lệch từ −3,17 đến +15,91 điểm phần trăm. Chưa thể kết luận tăng recall.

Dùng [paired-rates.csv](paired-rates.csv) cho so sánh trần FPR vì tính lại ngưỡng logit trong từng mẫu bootstrap. Bảng summary và validation-rates dùng xác suất nên có thể gặp đồng hạng khi bão hòa. Cột passes_ap_xai chỉ xét toàn cohort. Xem thêm code_losses và các CI theo nhóm trước khi chọn.

[Late B2](../late-b2-20/README.md) kiểm tra một thay đổi về thời điểm phạt, giữ B2 gốc và đối chứng cùng lịch. Chưa mở thêm test.
