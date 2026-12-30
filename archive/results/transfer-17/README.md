# Transfer-17 · Kết quả validation

**Tác động của loss phụ thuộc vào backbone.** Phạt nhất quán node tăng cả bốn chỉ số XAI trên GAT và GraphSAGE, nhưng làm giảm phần lớn các chỉ số trên GIN và GINE. Với GCN, chỉ số T1 ΔC tăng mạnh còn T1 κ@3 và T2 ΔC giảm. Xếp hạng mẫu âm khó không cho mức tăng ổn định trên bất kỳ backbone nào. Chỉ một cấu hình vừa tăng cả bốn chỉ số XAI vừa đạt biên PR-AUC 0,01: GAT Hard Consistent.

Đánh giá trên 584 APK validation, gồm 284 malware, trong đó 21 malware có mã. Lấy trung bình ba seed 13, 42, 2026 ở epoch 16. Kiểm toán đạt 90/90 lượt, gồm 15 baseline và 75 lượt mới. Không dùng test. Đây là phân tích thăm dò với 40 phép so sánh và chưa hiệu chỉnh đa so sánh. Validation bị shortcut "pack" chi phối nên PR-AUC nằm sát trần (xem [bài học 6](../../../LESSON.md)).

[Bảng tổng hợp](summary.csv) · [XAI và CI ghép cặp](leaderboard_v2.md) · [PR-AUC ghép cặp](paired-pr-auc.csv) · [XAI theo nhóm](paired-xai.csv) · [Recall tại trần FPR](paired-rates.csv) · [Danh sách 75 lượt](jobs.csv)

## Hiệu ứng riêng của phạt nhất quán node

Cột Δ là `consistent − double` trên toàn bộ validation. Hai lượt BCE với dropout được giữ giống nhau, nên khác biệt chỉ nằm ở số hạng nhất quán. Dấu `+` hoặc `−` nghĩa là CI 95% bootstrap ghép cặp phân tầng không chứa 0.

| Backbone | ΔPR-AUC [CI 95%] | T1 ΔC | T1 κ@3 | T2 ΔC | T2 κ@10 |
|---|---:|---:|---:|---:|---:|
| GCN | −0,0045 [−0,0086; −0,0013] | +0,210 + | −0,102 − | +0,101 + | +0,069 + |
| GAT | +0,0022 [−0,0124; +0,0173] | +0,152 + | −0,011 | +0,263 + | +0,011 + |
| GIN | −0,0206 [−0,0280; −0,0137] | −0,072 − | −0,076 − | −0,031 − | −0,004 − |
| GINE | +0,0500 [+0,0201; +0,0765] | −0,143 − | −0,008 | −0,123 − | −0,026 − |
| GraphSAGE | −0,0073 [−0,0126; −0,0029] | +0,096 + | −0,000 | +0,155 + | +0,054 + |

GIN và GINE cộng dồn thông điệp bằng tổng, trong khi GAT, GraphSAGE và GCN chuẩn hóa thông điệp theo trọng số hoặc trung bình. Kết quả phù hợp với giả thuyết là phạt nhất quán node chỉ hữu ích khi đóng góp của node đã được chuẩn hóa. Vòng này chưa kiểm chứng giả thuyết đó. Mức tăng PR-AUC của GINE chủ yếu phản ánh baseline GINE yếu và dao động mạnh giữa các seed (PR-AUC 0,9334, độ lệch chuẩn 0,0428).

## Ứng viên GAT Hard Consistent

So với GAT cùng seed, ΔPR-AUC −0,0029 [−0,0063; +0,0003], đạt biên không thua kém 0,01. Trên toàn bộ validation, cả bốn chỉ số đều tăng với CI không chứa 0: T1 ΔC +0,139, T1 κ@3 +0,166, T2 ΔC +0,140, T2 κ@10 +0,053. Trên 311 APK có mã, T2 κ@10 giảm 0,021 [−0,026; −0,017]. Ở trần FPR validation 3%, recall malware có mã đạt 9,52% so với 19,05% của GAT, CI [−20,6; +1,6] điểm phần trăm. Con số này chỉ dựa trên 21 mẫu.

GAT Consistent và hai biến thể GraphSAGE cũng tăng ba đến bốn chỉ số XAI, nhưng cận dưới CI của ΔPR-AUC thấp hơn −0,01. GraphSAGE Consistent và Hard Consistent giảm recall có mã ở trần FPR 5%, CI không chứa 0.

## Giới hạn

- Hệ số 0,1 và 0,05 được giữ từ FPR-17 trên B2, chưa điều chỉnh cho từng backbone.
- Mức tăng XAI trên toàn tập và mức giảm recall có mã lặp lại mẫu hình Hard Consistent trên B2, vốn thua B2 trên test ([bài học 43](../../../LESSON.md)).
- Muốn khẳng định cần cohort độc lập hoặc một lượt test đã khóa trước. Lượt test này phải được chủ dự án phê duyệt.

## Tái lập

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
K=/run/media/odixe/ORICO/apkdetect/kaggle
python scripts/audit_transfer.py "$K"
python scripts/audit_transfer.py "$K" $(tail -n +2 archive/results/transfer-17/jobs.csv | cut -d, -f1 | sort -u)
python scripts/report_transfer.py "$K"   # TRANSFER_PANEL 30 40
```
