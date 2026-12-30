# Chọn hướng nghiên cứu ngày 17/12/2026

**Giữ [B2](bounded-residual-gcn.md) làm mô hình tham chiếu.** Detection và explainability là hai mục tiêu chính ngang nhau. Yêu cầu bổ sung là cải thiện recall ở FPR tương đương, nhất là trên APK có mã. Sau so sánh 12 cấu hình ở epoch 16, [kiểm chứng test](../../results/locked-17/README.md) cho thấy Hard Consistent tăng XAI nhưng không đạt biên PR-AUC. Giữ B2. Chưa chốt trần vận hành. So sánh 1%, 3%, 5% để người dùng lựa chọn. Hiệu năng tính toán chỉ dùng tham khảo. [Cost-17](detection-latency.md) đo riêng, không ảnh hưởng quyết định chọn phương pháp.

## Vì sao hạ ngưỡng chưa đủ

Validation có 21 malware có mã trong 284 malware, test có 209 trong 416. B2 phát hiện 94,69% malware packed/stub và 4,63% malware có mã trên test. Trong 300 mẫu lành validation, ba FP đã tương ứng 1%. Một malware có mã thay đổi TPR nhóm này 4,76 điểm phần trăm mỗi seed. Không thể suy ra bảo đảm về FPR tương lai từ ngưỡng trên validation.

| Mô hình và quy tắc trên validation | TPR test | FPR test | PR-AUC test |
|---|---:|---:|---:|
| B2 max-F1 | 49,44% | 1,78% | 0,8534 |
| B2 trần 1% | 51,36% | 4,72% | 0,8534 |
| B2 trần 3% | 53,29% | 6,71% | 0,8534 |
| B2 trần 5% | 59,38% | 9,31% | 0,8534 |
| B2 + sqrt max-F1 | 49,92% | 2,26% | 0,8281 |
| B3 + sqrt max-F1 | 49,52% | 2,60% | 0,8487 |
| B2 + DRO + memory max-F1 | 68,99% | 18,62% | 0,7139 |
| XGBoost max-F1, baseline detection | 52,00% | 2,12% | 0,8576 |

Trung bình ba seed 13, 42, 2026. [Detection](../../archive/results/recall-16/DETECTION.md) · [10 baseline](../../results/detection-rates/tpr-budget.csv) · [16 biến thể](../../results/detection-rates/research-budget.csv) · [Kiểm tra bão hòa](../../results/detection-rates/logit-budget.csv). Mỗi ngưỡng khóa riêng theo seed trên validation. Với xác suất bão hòa, ngưỡng trần có thể vượt 1. Giữ bảng logit riêng. Các số test đã xem chỉ có giá trị thăm dò.

Trên [ROC test của nhóm có mã](../../archive/results/recall-16/roc-diagnostic.csv), tại FPR thực nghiệm ≤ 3%, B2 đạt TPR 8,3%, B2 + sqrt 12,3%, Random Forest 20,7%. Đây là chẩn đoán sau khi đã biết nhãn, không dùng ngưỡng này để triển khai. Khoảng cách gợi ý kiểm tra khả năng xếp hạng riêng của GNN trên nhóm có mã. ML chỉ dùng đối chiếu detection.

## Các phép thử đã khép lại

- Hard Consistent trên B2 và GAT tăng XAI nhưng không đạt biên PR-AUC trên test đã khóa. [B2](../../results/locked-17/README.md) · [GAT](../../archive/results/locked-gat-18/README.md).
- GraphSAGE với phạt node nhẹ đạt tiêu chí trên toàn validation. Cả bốn chỉ số XAI đều giảm so với B2 ở nhóm có mã. [HardCons-18](../../archive/results/hardcons-18/README.md).
- Late B2 giữ biên PR-AUC nhưng giảm hai chỉ số tầng node và chưa tăng recall. [Late B2](../../archive/results/late-b2-20/README.md).

## Quy tắc so sánh chung

Chọn cấu hình trên train và validation. Dùng các năm trong train để kiểm tra độ nhạy theo thời gian nếu cần, giữ split chính thức. Báo TPR tại cùng FPR thực nghiệm để đo khả năng xếp hạng. Báo riêng TPR và FPR thực tế khi chuyển ngưỡng đã khóa sang dữ liệu muộn hơn. Giữ max-F1 cho bảng chung. Dùng logit gốc cho chẩn đoán vùng sát 1. Báo số TP/FP, CI ghép cặp theo APK và từng seed. Không coi ba lần dự đoán trên cùng APK là ba mẫu độc lập.

Chỉ cân nhắc thay B2 nếu TPR có mã tăng ở vùng FPR đã chọn, kiểm soát FP toàn bộ và từng nhóm, cận dưới CI 95% ΔPR-AUC vượt −0,01 so với B2 và GCN, đồng thời đạt tiêu chí [XAI v2](../RESEARCH_GAP_AND_XAI_V2.md). Cần kiểm chứng trên cohort độc lập trước khi tuyên bố khái quát. [Các hướng đã dừng](../../archive/research/README.md).

## Tái lập từ artifact

Trong Conda apk, đặt K theo [bàn giao](../../CONTINUE.md). Hai lệnh chỉ đọc dự đoán đã lưu.

```bash
PYTHONPATH=src python scripts/report_tpr_budget.py --research-kaggle "$K" --output results/detection-rates/research-budget.csv
PYTHONPATH=src python scripts/check_logit_budget.py "$K" --output results/detection-rates/logit-budget.csv
```
