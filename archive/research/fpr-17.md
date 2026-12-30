# FPR-17, kế hoạch khóa ngày 17/12/2026

Đánh giá song song trước khi chọn phương pháp. Giữ B2 α = 0,20, GCN-64, 16 epoch, seed 13/42/2026. Chỉ dự đoán train và validation. Chấm XAI v2 trên 584 APK validation từng epoch, kết luận tại epoch 16. Lưu toàn bộ checkpoint. Mỗi kernel Kaggle private T4 ×2 chạy ba seed. Giữ nguyên split và cấu hình chung.

| Loss xếp hạng | Một lượt BCE | Hai lượt BCE | Hai lượt BCE + nhất quán |
|---|---|---|---|
| Không | gcn_res64_s02 | gcn_node_control | gcn_node_consistency |
| Cặp ngẫu nhiên | gcn_fpr_random_single | gcn_fpr_random_double | gcn_fpr_random_consistent |
| Mẫu âm khó | gcn_fpr_hard_single | gcn_fpr_hard_double | gcn_fpr_hard_consistent |

Đối chứng bổ sung cho sqrt dùng thiết kế 2 × 2 có sẵn B2, B3 và các bản gcn_s02_sqrt, gcn_s035_sqrt. Dùng báo cáo validation và dự đoán gốc, không chọn theo test. [Nguồn](../../docs/REFERENCES.md) · [Mã loss](../../src/android_models/training/fpr_fixed.py) · [Nhất quán node](node-17.md).

## Cách lấy cặp

Epoch 1 chỉ dùng mục tiêu của cột. Trước mỗi epoch 2–16, dùng trọng số cuối epoch trước, tắt dropout, tính logit của 4.180 APK lành train. Lấy 128 mẫu không hoàn lại từ toàn bộ 4.180 hoặc 209 điểm cao nhất, phá hòa bằng hoán vị theo seed và epoch. Ghép với 128 trong 1.868 malware có mã train. Dùng cùng vị trí bước cập nhật và mẫu dương ở hai nhánh. Không cấp trạng thái pack cho mô hình khi suy luận.

Tại mỗi bước được chọn, tính lại hai logit riêng với trọng số hiện tại và có gradient cả hai phía, tắt dropout cho cặp. Cộng 0,1 × softplus(logit lành − logit malware) vào loss tại bước đó. Không thêm bước optimizer. Mỗi seed có 1.920 cặp. Hệ số 0,1 là lựa chọn thử nghiệm, chưa tối ưu. Đây là biến thể RankNet lấy cảm hứng từ partial AUC. Chưa có kết luận về hiệu quả.

## Đối chiếu

So mẫu khó với ngẫu nhiên cùng cột để tách tác động chọn âm, ngẫu nhiên với không xếp hạng để đo tác động thêm cặp. So hai lượt BCE với một lượt để đo hiệu ứng số lượt, nhất quán với hai lượt BCE để đo đóng góp của phạt node. Đo tương tác bằng chênh lệch của hai chênh lệch. Chỉ so sánh khi đủ ba seed và cùng cohort. Báo CI ghép cặp theo APK cho PR-AUC và XAI. Đọc cùng TPR, FPR và TP/FP tại max-F1 và các trần validation 1/3/5%, gồm nhóm có mã. Báo logit riêng để phát hiện xác suất bão hòa. Validation có 21 malware có mã nên phải báo bất định. Đánh giá thăm dò nhiều so sánh, chưa xác nhận tính khái quát. [Tiêu chí lựa chọn](../../docs/research/directions.md).

## Điều kiện cân bằng theo yêu cầu của chủ dự án

Detection và explainability cùng quyết định lựa chọn. Recall là điều kiện bổ sung. Không quy đổi việc tăng recall thành điểm bù cho suy giảm XAI. Chưa chốt phương pháp chính, mức giảm XAI có thể chấp nhận hay trần FPR vận hành.

- Detection cần giữ tiêu chí không thua kém PR-AUC với biên 0,01 so với GCN và B2. Kiểm tra cả độ biến động giữa seed và FP từng nhóm.
- Đọc đồng thời T1 ΔC, T2 ΔC, T1 κ@3 và T2 κ@10 trên toàn bộ validation và nhóm có mã. Báo intrinsic riêng. Nếu CI 95% ghép cặp của thay đổi nằm hoàn toàn dưới 0, đánh dấu suy giảm. CI chứa 0 là chưa đủ bằng chứng, không chứng minh tương đương. Không đề xuất thay B2 khi một metric chính suy giảm rõ hoặc còn nguy cơ giảm lớn. Áp dụng thêm tiêu chí XAI v2 cho phương pháp giữ kiến trúc.
- So recall toàn bộ và trên APK có mã tại cùng trần FPR 1/3/5%, kiểm tra FPR thực tế từng nhóm và giữ max-F1 để đối chiếu. Với ngưỡng logit, bootstrap ghép cặp 2.000 lần theo nhãn × packed/stub, ước lượng lại ngưỡng mỗi seed trong từng lần lấy mẫu. Chỉ xem là tín hiệu cải thiện khi không đánh đổi bằng FP vượt ngân sách. Nếu không có ứng viên cân bằng, giữ B2 và báo rõ phần còn thiếu.

[Script so sánh](../../scripts/report_fpr_ablation.py) dựng bảng PR-AUC, XAI, TPR/FPR và tương tác (d − c) − (b − a). [Kiểm tra ghép cặp](../../scripts/report_balanced_validation.py) báo thay đổi XAI và recall so với B2. Cùng APK và seed ở hai vế. Các CI riêng lẻ mang tính thăm dò, không hiệu chỉnh nhiều phép so sánh. Không lấy số validation thay cho kiểm chứng ngoài mẫu.

## Đối chiếu trước với các cấu hình đã có

[Validation của 4 cấu hình](../results/fpr-17/sqrt/summary.csv) · [So XAI với B2](../results/fpr-17/sqrt/paired-xai-vs-b2.csv) · [Recall tại cùng trần FPR](../results/fpr-17/sqrt/paired-rates-vs-b2.csv) · [Tương tác](../results/fpr-17/sqrt/interactions.csv).

B3 + sqrt so với B2 có ΔPR-AUC −0,0040, CI 95% [−0,0068, −0,0013], đạt biên không thua kém 0,01. Bốn chỉ số chính XAI đều tăng trên toàn validation. Trong 311 APK có mã, T1 ΔC và T2 κ@10 tăng, nhưng T1 κ@3 giảm từ 0,4800 xuống 0,3859 và T2 ΔC giảm từ 0,4159 xuống 0,3596. Trần FPR toàn tập 3% cho TPR nhóm có mã 12,70% so với 14,29% của B2, chênh lệch −1,59 điểm phần trăm, CI 95% [−9,52, +3,17]. Chưa đủ bằng chứng cải thiện recall. Chỉ dùng làm đối chứng.

Tái lập trước khi có kernel mới trong Conda apk từ gốc repo.

```bash
PYTHONPATH=src python scripts/report_fpr_ablation.py "$K" --sqrt-only --output archive/results/fpr-17/sqrt
PYTHONPATH=src python scripts/report_balanced_validation.py "$K" archive/results/fpr-17/sqrt
```

Sau khi đủ sáu kernel FPR-17 và hai kernel Node-17, dùng `bash scripts/rebuild_fpr_validation.sh "$K"` để kiểm toán và so sánh toàn bộ 12 cấu hình. Chín ô chính và bốn ô sqrt dùng chung B2. GCN là mốc kiểm tra PR-AUC bổ sung.

## Kết quả epoch 16 ngày 17/12

[12 cấu hình](../results/fpr-17/final/summary.csv), 584 APK validation, ba seed. Chạy hai lệnh trên với output archive/results/fpr-17/final và bỏ --sqrt-only.

Ưu tiên kiểm chứng gcn_fpr_hard_consistent, giữ B2 làm mốc. [ΔPR-AUC](../results/fpr-17/final/paired-pr-auc.csv) −0,00373, cận dưới 95% −0,00908 so B2 và −0,0093 [so GCN](../results/fpr-17/final/pr-auc-vs-gcn.csv), đạt biên −0,01. [Bốn metric XAI](../results/fpr-17/final/paired-xai-vs-b2.csv) tăng trên cả hai nhóm phân tích. [Recall nhóm có mã](../results/fpr-17/final/paired-rates-vs-b2.csv) tăng 3,17 điểm tại trần toàn tập 3%, CI 95% [−3,17, +9,52]. Theo seed, TP thay đổi +3/0/−1 trên 21 malware có mã, FP packed/stub đổi từ 0/1/2 thành 1/2/2 trên 10 mẫu lành. Tại trần 5% recall có mã giảm 1,59 điểm. Chưa chốt ngưỡng hoặc thay B2. Hard_single là đối chứng recall, giảm T1 κ@3 và T2 ΔC nhóm có mã.

## Kiểm chứng đã khóa trước khi mở test

Chọn duy nhất gcn_fpr_hard_consistent epoch 16, ba seed 13/42/2026. Giữ B2 làm đối chứng chính, GCN là mốc không thua kém bổ sung. [Khóa checkpoint và ngưỡng](../../results/locked-17/lock.json) theo dự đoán validation gốc. So max-F1 chính và cả ba trần 1/3/5% đã quy định, không chọn ngưỡng theo test. Đánh giá PR-AUC biên 0,01 và bốn metric XAI trên cùng cohort, báo riêng nhóm có mã và FP từng nhóm. Dùng test lịch sử để kiểm chứng so sánh với baseline, chưa có cohort độc lập mới. Không chỉnh phương pháp theo các báo cáo trung gian chấm bù. Cost chỉ tham khảo.

**Kết luận sau kiểm chứng.** [Kết quả test](../../results/locked-17/README.md) giữ B2 làm mốc. Hard Consistent cải thiện XAI nhưng không đạt biên PR-AUC so với B2 và GCN. Không dùng test để điều chỉnh lại ngưỡng hoặc chọn biến thể khác.

## Đường cong validation đủ 16 epoch ngày 18/12

Sáu kernel repair17 chấm bù 110 báo cáo trung gian. Cả sáu đều COMPLETE, mỗi báo cáo đạt `scripts/audit_validation_repair.py`. Lệnh `bash scripts/rebuild_fpr_validation.sh "$K"` sinh [288 dòng kiểm toán](../results/fpr-17/final/audit.csv) và [96 tổ hợp model × epoch](../results/fpr-17/final/epochs/validation-by-epoch.csv), đủ ba seed cho cả detection lẫn XAI. Các bảng epoch 16 trùng từng byte với bản ngày 17/12, nên kết luận ở trên không đổi.

Mô tả, không dùng để chọn epoch: Hard Consistent có T1 ΔC tăng từ 0,2121 ở epoch 1 lên 0,2952 ở epoch 16. T2 ΔC cao nhất 0,4749 ở epoch 2 rồi còn 0,3694 ở epoch 16. Ba cấu hình single có T1 κ@3 giảm dần, chẳng hạn hard_single giảm từ 0,4783 xuống 0,2041. Công thức vẫn giữ checkpoint epoch 16.
