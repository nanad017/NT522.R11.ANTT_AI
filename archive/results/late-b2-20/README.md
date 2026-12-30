# Late B2 · thiết kế khóa 20/12/2026

Giả thuyết thăm dò trên validation. Để B2 học detection trước khi phạt dao động giải thích có thể hạn chế suy giảm PR-AUC của việc phạt từ đầu. Giữ CoRe-GCN α = 0,20, 16 epoch, lịch cosine gốc, seed 13/42/2026. Không xếp hạng mẫu âm. Một kernel T4 ×2 chạy hai nhánh song song, lần lượt theo seed 13, 42 và 2026.

- Kế thừa 12 epoch đầu từ B2 gốc cùng seed. [Notebook](../../../scripts/stage_resume_b2.py) kiểm tra hash rồi khôi phục trọng số, optimizer, scheduler, scaler, RNG và history ở epoch_11. Giữ tổng lịch 16 epoch.
- Epoch 13–16 dùng hai lượt dropout, trung bình BCE. Nhánh `late_b2_control` không phạt, `late_b2_consistent` thêm khoảng cách đóng góp node chuẩn hóa của Node-17 với λ = 0,01. Bốn epoch là một phần tư cuối lịch, chưa khẳng định tối ưu.
- Lưu trọng số, kiến trúc và trạng thái huấn luyện mọi epoch. Chỉ chấm XAI v2 validation ở epoch cuối trên 584 APK. Không chọn lại epoch hay mở test.

So từng nhánh với B2, so phạt với đối chứng cùng lịch và với `hc18_b2_consistent_w001`. Cận dưới CI 95% ΔPR-AUC so với B2 phải lớn hơn −0,01. Yêu cầu ít nhất một XAI tăng có ý nghĩa và không giảm có ý nghĩa ở metric khác trên toàn cohort. Kiểm tra riêng suy giảm ở nhóm có mã. Báo TPR và FPR toàn cohort và nhóm có mã tại trần logit validation 1/3/5%, không chọn trần có lợi sau khi xem số liệu. Nếu không có bằng chứng tăng recall tại FPR tương đương thì giữ B2 và chưa kết luận cải thiện đồng thời.

## Kết quả validation 20/12/2026

**Giữ B2 gốc.** Kernel `hiulhuy/apkdetect-silver-orchard/1` hoàn thành cả 6 lượt. Log từng lượt xác nhận resume sau epoch index 11. Đã kiểm toán 102 checkpoint (72 bản kế thừa, 24 bản huấn luyện tiếp và 6 bản cuối), 96 training_state.pt và 6 báo cáo XAI v2 × 584 APK. Sai số logit tối đa 1,34 × 10⁻⁵, không fallback.

| Mô hình | PR-AUC | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 |
|---|---:|---:|---:|---:|---:|
| B2 | 0,981135 | 0,0440 | 0,2536 | 0,3250 | 0,1390 |
| Hai lượt cuối lịch, không phạt | 0,980580 | 0,0454 | 0,2286 | 0,3223 | 0,1198 |
| Late B2 λ = 0,01 | 0,980768 | 0,0459 | 0,2296 | 0,3259 | 0,1243 |

[PR-AUC từng seed](validation-pr-auc.csv) và [CI ghép cặp](paired-pr-auc.csv). Late B2 đạt biên so với B2, Δ −0,000367 (CI 95% từ −0,000917 đến +0,000123). So với phạt từ đầu ở cùng λ, PR-AUC tăng 0,01595 nhưng ba metric XAI giảm có ý nghĩa.

[So sánh XAI](paired-xai.csv). So với đối chứng cùng lịch, phạt muộn tăng T1 ΔC và T2 κ@10. So với B2 gốc, T2 ΔC giảm 0,0240 và T2 κ@10 giảm 0,0147, cả hai CI đều âm. Trong nhóm có mã, T2 ΔC giảm 0,0420 và T1 κ@3 giảm 0,0116. Chưa đạt tiêu chí XAI.

[Recall ở cùng trần FPR](paired-rates.csv) giống nhau giữa hai nhánh muộn. So với B2, recall toàn cohort không đổi ở 1% và 3%, giảm 0,35 điểm phần trăm ở 5%. Với 21 malware có mã, chênh lệch lần lượt 0, −1,59 và −6,35 điểm phần trăm, cả ba CI chứa 0. Chưa có bằng chứng tăng recall. Dừng hướng này ở validation.
