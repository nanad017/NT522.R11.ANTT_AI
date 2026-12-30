---
name: apkdetect-xai
description: Benchmark FCG GNN explanations with the XAI v2 GNN suite and compare new GNN methods against their backbones on the locked temporal AndroZoo cohort. Use when scoring, ranking or designing explanation metrics, or adding a GNN baseline or method.
---

# Benchmark giải thích GNN

Giao thức và lý do chọn metric: [XAI v2 cho GNN](../../../docs/RESEARCH_GAP_AND_XAI_V2.md#2-giao-thức-xai-v2-cho-gnn-cập-nhật-08122026). Nguồn gốc metric: [khảo cứu đánh giá](../../../docs/research/gnn-xai-evaluation.md). ML truyền thống chỉ là baseline detection.

1. **Chấm.** Mỗi GNN chấm đủ seed 13, 42, 2026 trên cùng 903 APK test bằng `scripts/explain_v2.py` (một run) hoặc `scripts/run_xai_v2_kaggle.py` (T4 ×2, mỗi GPU một worker). Mô hình mới chấm checkpoint cuối khi huấn luyện qua `scripts/train_fixed_gnn.py --xai-splits validation test`. Giữ nguyên cấu hình chấm (concept, k, r, số lần ngẫu nhiên, `benchmark_seed`). Xác minh báo cáo `<model>-<seed>-<split>-v2.json` khớp hash predictions, đủ 584 dòng validation và 903 dòng test với `absolute_score_error` nhỏ.
2. **Detection.** `scripts/rank_detection.py --roots <experiments> <thư mục run mới> --pair <mới>=<backbone>` kiểm tra cùng APK/nhãn, ngưỡng max-F1 trên validation và báo non-inferiority (δ = 0,01 PR-AUC mặc định).
3. **Xếp hạng.** `scripts/rank_xai_v2.py --reports-dir ... --predictions-roots ... --pair <mới>=<backbone>` cho bốn metric chính (T1 ΔC, T2 ΔC, T1 κ@3, T2 κ@10), phân rã concept reliance/capture, CI ghép cặp và Pareto front. Mô hình thiếu seed chỉ được báo, không xếp hạng.
4. **Thêm hoặc đổi metric.** Chạy `scripts/analyze_xai_metrics.py` trên báo cáo đã thu và giữ metric phân biệt được mô hình vượt nhiễu seed, có mức ngẫu nhiên 0 và không trùng lặp với metric đã có; ghi bằng chứng vào [LESSON.md](../../../LESSON.md).
5. **Phương pháp mới.** Chốt cấu hình và ablation trên train/validation trước khi mở test. Kỹ thuật giữ kiến trúc phải non-inferior với đúng backbone; mô hình mới phải lên Pareto front. Ghi nguồn gốc, vai trò và cách điều chỉnh của mọi phương pháp vào [REFERENCES.md](../../../docs/REFERENCES.md).

Với [ma trận GCN evidence](../../../archive/research/fcg-node-evidence.md), truyền `--score-epochs --xai-splits validation test` khi stage job huấn luyện 16 epoch. Đọc báo cáo cuối trong `xai_v2/`, truyền `--models` khi tổng hợp epoch. Giữ Grad×Input cho bảng chung và báo riêng `tier2_intrinsic` trên các biến thể có evidence. So 48 và 32 chiều với đúng GCN cùng chiều và GCN-64.

Vòng residual-16 dùng [ma trận R1–R9](../../../archive/research/residual-gcn.md). Chấm Grad×Input chung, kiểm tra base_logit, residual_logit và tier2_intrinsic trên res/both. Với rank/both kiểm tra rank_batches, rank_pairs, total_batches trong history.json.

[Node-17](../../../archive/research/node-17.md) chỉ dự đoán train và validation, XAI validation 584 APK, không chấm bù test. Dùng job apkdetect-node-1217 và biên nhận trong $K/node-17 theo CONTINUE.md. Kiểm toán riêng hai model bằng $K/node-17/audit.py, dựng bảng qua scripts/rebuild_node_validation.sh. Tách khỏi panel test chính thức.

[FPR-17](../../../archive/research/fpr-17.md) chạy song song với Node-17, sáu kernel × ba seed × 16 epoch. Chỉ dự đoán train và validation, XAI validation 584 APK. Không chấm bù test. Kiểm tra biên nhận và monitor $K/fpr-17 trước khi thu. Dùng scripts/rebuild_fpr_validation.sh sau kiểm toán cả hai vòng. Giữ detection và explainability ngang nhau, thêm điều kiện cải thiện recall tại FPR tương đương. Đọc paired-xai-vs-b2.csv và paired-rates-vs-b2.csv cho toàn bộ validation và nhóm có mã trước khi đề xuất.

Với [HardCons-18](../../../archive/research/hardcons-18.md), dùng scripts/screen_hardcons.py trên từng thư mục có ba bảng paired-pr-auc, paired-xai và paired-rates. Xét từng backbone, đọc thêm cặp so với B2 và recall nhóm có mã theo ngưỡng logit. Không dùng test GAT hoặc B2 đã mở để chọn λ.
