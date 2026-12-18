# Bàn giao apkdetect

Cập nhật 18/12/2026 (UTC+7), nhánh `experiment/apk-explainability`, Conda env `apk`.

Đọc trước: [CONTEXT.md](CONTEXT.md) · [Giao thức XAI v2 cho GNN](docs/RESEARCH_GAP_AND_XAI_V2.md) · [LESSON.md](LESSON.md) · [LESSON_OP.md](LESSON_OP.md) · [Khảo cứu metric](docs/research/gnn-xai-evaluation.md) · [Khảo cứu baseline giải thích](docs/research/gnn-explainable-baselines.md).

## Bàn giao 18/12/2026

Cập nhật 04:50 UTC+7. K=/run/media/odixe/ORICO/apkdetect/kaggle. Không tự gửi thêm job.

### Slide báo cáo môn học · xong

Deck Canva 26 trang `DAHeBT78K30` (sao từ mẫu DAHdvb38JgA), đã lưu và đọc lại kiểm tra: [sửa](https://www.canva.com/d/icd9kmrsY619GCc) · [xem](https://www.canva.com/d/cYJMoG9tU1CHq2S). Trên slide, B2 có tên CoRe-GCN và không ghi mã B2. Slide 6–7 chỉ dùng thông tin chung (hình draw.io 14, 15), không dùng số liệu dự án. Có thêm 2 trang dự phòng về hiệu quả (sau slide 20 và 23, số trang ghi "Dự phòng"); người dùng tự ẩn trong Canva. CoRe-GCN chỉ có số đo chi phí trên validation, 1/3 seed khớp nhãn. Mọi trang có speaker notes. `report/` (chưa commit git) chứa `report.md` (ý trình bày 26 slide kèm bảng nguồn số liệu), `README.md` (cách dựng lại hình), 13 draw.io, các biểu đồ matplotlib và `canva-assets.md`. Skill dùng chung ở `/home/odixe/Tools/canva-skills` đã viết lại: SKILL.md 6 bước, `references/style.md`, `references/canva-edit.md`; repo đó cũng chưa commit. Người dùng đã quyết: AUT chỉ có trong biểu đồ, không có trong bảng; α chỉ ghi 0,20 và ngưỡng chọn trên validation; phần II có đúng một bảng.

### Transfer-17 · đã thu, kiểm toán và dựng bảng

[Thiết kế](docs/research/transfer-17.md) · [Kết quả](results/transfer-17/README.md) · [75 lượt, exact ref, collector](results/transfer-17/jobs.csv). Cả 36 notebook đều COMPLETE. Monitor in TRANSFER17_COLLECTED lúc 04:40 ngày 18/12 (`~/.codex/long-jobs/transfer17-pull.log`). Artifact ở $K/xai-v2-collected/transfer17-<tên>/v1. `scripts/audit_transfer.py` đạt 90/90 lượt (15 baseline, 75 mới), log ở `~/.codex/long-jobs/transfer17-audit-full.log`. `python scripts/report_transfer.py "$K"` in TRANSFER_PANEL 30 40, log ở `~/.codex/long-jobs/transfer17-report.log`, kết quả ở results/transfer-17.

Kết luận validation: phạt nhất quán node tăng XAI trên GAT và GraphSAGE, giảm XAI trên GIN và GINE. Xếp hạng mẫu âm khó không cho mức tăng ổn định. GAT Hard Consistent tăng cả bốn chỉ số XAI, ΔPR-AUC −0,0029 [−0,0063; +0,0003] so với GAT. Recall có mã ở trần FPR 3% đạt 9,52% so với 19,05% của GAT, chỉ dựa trên 21 mẫu. Chưa mở test, chưa gửi job mới.

Việc cần chủ dự án quyết định:
1. Có khóa GAT Hard Consistent cho một lượt test riêng hay không. Lượt này cần thêm XAI test cho GAT và ứng viên, hoặc chờ cohort độc lập.
2. Có kiểm chứng giả thuyết chuẩn hóa thông điệp, ví dụ dùng GIN với mean aggregation, hay không.
3. Có điều chỉnh hệ số node theo từng backbone trên train/validation hay không.

### Chấm bù validation đã xong

Sáu kernel repair17 COMPLETE. Monitor `$K/repair-17/monitor.py` thu, kiểm toán 110/110 báo cáo và in REPAIR17_REBUILT lúc 01:03 ngày 18/12 (`~/.codex/long-jobs/repair17-pull-1218.log`). [Đường cong FPR-17](results/fpr-17/final/epochs/validation-by-epoch.csv) có 96 tổ hợp, [audit 288 dòng](results/fpr-17/final/audit.csv). [Đường cong Node-17](results/node-17/epochs/validation-by-epoch.csv) có 48 tổ hợp, đủ ba seed. Bảng epoch 16 trùng từng byte với results/fpr-17/final ngày 17/12. `scripts/rebuild_fpr_validation.sh` giờ ghi thẳng vào results/fpr-17/final.

**Test hoàn tất** `heykewtiie/apkdetect-locked-cedar-bay/1` COMPLETE 22:06, 14/14 file tại $K/xai-v2-collected/locked17-cedar-bay/v1. Job apkdetect-locked17-pull exit 0 lúc 22:13, ~/.codex/long-jobs/locked17-pull.log có LOCKED_TEST_AUDITED. Đã chạy lại scripts/report_locked_test.py vào thư mục tạm, audit.csv, paired-vs-b2.csv và frozen-rates.csv trùng từng byte. [Kết luận](results/locked-17/README.md) giữ B2, Hard Consistent hạng 10/24 PR-AUC, 2/21, 4/21, 4/21, 3/21 cho T1 ΔC, T1 κ@3, T2 ΔC, T2 κ@10. Không điều chỉnh theo test. [Tái lập](docs/MODELING_QUICKSTART.md). 62 test local qua tại $K/repair-17/pytest-final.log.

Chủ dự án đã yêu cầu cập nhật tài liệu và push lên GitHub nhánh nghiên cứu sau khi có kết quả. Khi các job trả về, kiểm tra artifact thật, cập nhật README, CONTEXT, CONTINUE, docs và kết quả tương ứng rồi push. Không công bố số liệu chưa qua kiểm toán.

### Cost-17 chỉ để tham khảo

Đo trước 6 cấu hình có sẵn (B2, B3, hai sqrt, FPR random_single và hard_single) × 3 seed trên 584 APK validation. dinhan25/apkdetect-cost-cedar-hill/1 COMPLETE 18:03, 21/21 file tại $K/xai-v2-collected/cost17-cedar-hill/v1. Job apkdetect-cost-early-1217 exit 1 tại tổng hợp local ($K/cost-17-early/watch.log). Đã đối chiếu ZIP và dựng bảng con bằng `python scripts/audit_cost17.py "$K/cost-17-early" results/cost-17-early`. 13/18 lượt khớp, 5 quyết định đổi tại ngưỡng, chỉ B3 và hard_single đạt cả 3 seed. Test tests/test_cost_validation.py qua. Nếu lượt chung gặp lỗi tương tự, dùng cùng script với "$K/cost-17" và results/cost-17 sau thu. Không gộp số đo khác host với lượt đủ 12 cấu hình bên dưới.

dinhan25/apkdetect-cost-olive-hill/1 COMPLETE, thu 39 file tại $K/xai-v2-collected/cost17-olive-hill/v1/apkdetect. Job apkdetect-cost-1217b exit 1 lúc 21:46, EIO khi ghi log cũ sau mất mount, watch-resume.log dừng lúc 17:13. Đã đối chiếu 72 file checkpoint và metadata, 36 parquet validation, 36 báo cáo cùng host và tính lại p95/RSS. Dựng [bảng chẩn đoán và bảng đạt kiểm toán](results/cost-17/README.md) bằng `python scripts/audit_cost17.py "$K/cost-17" results/cost-17`. Có 12 quyết định đổi tại ngưỡng, chỉ Hard Single và B3 đạt cả ba seed. Không cần gửi hoặc thu lại. Cost không dùng xếp hạng.

### FPR-17 đã thu

Đã dựng results/fpr-17/final bằng report_fpr_ablation.py và report_balanced_validation.py, VALIDATION_PANEL 12 23, epoch 16 đủ ba seed. Xem docs/research/fpr-17.md. Đã kiểm chứng hard_consistent, giữ B2 làm mốc. Chưa chốt trần FPR. Tách bảng cuối khỏi việc phục hồi 110 báo cáo trung gian.

Đã kiểm lại 1.652 file theo danh sách Kaggle, 18 lượt đạt audit, CRC 288 training_state.pt đạt, hash 188 XAI trung gian khớp. Xem ~/.codex/long-jobs/jobs/apkdetect-fpr-1217c/{recheck,verify}.log. Kernel gốc thiếu 82 XAI trung gian (hard_consistent 19, random_consistent 21, hard_double 23, random_double 19).

Chủ dự án yêu cầu cân bằng detection và explainability, đồng thời cải thiện recall tại FPR tương đương. Hard Consistent đã được kiểm chứng. [Ma trận và tiêu chí](docs/research/fpr-17.md) · [Kết quả sqrt validation](results/fpr-17/sqrt/summary.csv). Xem bài học 42 trước khi so XAI theo nhóm. Dùng toàn bộ validation và riêng APK có mã. Chỉ mở test cho ứng viên đã khóa, tách khỏi kernel gốc.

`K=/run/media/odixe/ORICO/apkdetect/kaggle`, `F=$K/fpr-17`. Đã kiểm cùng overlay 26de55c79005c819eb0a349176a94da9a0e23eb19f139c1dcc9781bb49b0752b, tree dirty, trùng Node-17 ở cấu hình chung, seeds, mã nhất quán node, kiến trúc và hai script chấm. Nhóm train từ $K/recall-16/groups.json. Local 61 test qua, 9 cảnh báo ($F/tests-final.log).

| Collector | Exact ref |
|---|---|
| fpr17-gcn_fpr_hard_consistent | `annhannh331/apkdetect-fpr17-gcn-fpr-hard-consistent/1` |
| fpr17-gcn_fpr_hard_double | `outlookcheck/apkdetect-fpr17-gcn-fpr-hard-double/1` |
| fpr17-gcn_fpr_hard_single | `heykewtiie/apkdetect-fpr17-gcn-fpr-hard-single/1` |
| fpr17-gcn_fpr_random_consistent | `emtrangtri/apkdetect-fpr17-gcn-fpr-random-consistent/1` |
| fpr17-gcn_fpr_random_double | `sonlebaodac/apkdetect-fpr17-gcn-fpr-random-double/1` |
| fpr17-gcn_fpr_random_single | `minhtran0601/apkdetect-fpr17-gcn-fpr-random-single/1` |

Sau chấm bù và kiểm toán, dùng scripts/rebuild_fpr_validation.sh với nguồn báo cáo đã ghép.

Dự kiến riêng FPR-17 có 18 lượt, 306 checkpoint, 288 báo cáo validation, không yêu cầu báo cáo test. Kiểm tra results/fpr-17/audit.csv, summary.csv đủ 12 cấu hình, interactions.csv 5 tương tác, paired-pr-auc.csv, pr-auc-vs-gcn.csv, paired-xai-vs-b2.csv, paired-rates-vs-b2.csv. Đọc CI từng metric trước khi kết luận.

### Node-17 đã thu, chỉ train và validation

Đặt `K=/run/media/odixe/ORICO/apkdetect/kaggle`, `N=$K/node-17`, `C=$K/xai-v2-collected`. [Thiết kế](docs/research/node-17.md) · [Lựa chọn tiếp theo](docs/research/directions.md). Đã gửi qua guard trên nhánh nghiên cứu, overlay 613fa755773ed3500f533752d9f3a365a8b4439038b9e19e5ee90b50505591b4, tree dirty, T4 ×2 private. Seed 13/42/2026, 16 epoch.

| Collector | Exact ref |
|---|---|
| node17-gcn_node_control | `catbaochau/apkdetect-node17-gcn-node-control/1` |
| node17-gcn_node_consistency | `chuchimnon/apkdetect-node17-gcn-node-consistency/1` |

Đã kiểm lại 550 file theo danh sách Kaggle, CRC 96 training_state.pt đạt, 28 mục thiếu trùng CSV. Đủ 102 checkpoint, 68/96 XAI validation, 8.952 dự đoán mỗi seed. Đã thu đủ 28 XAI trung gian từ hai kernel chấm bù. Sau khi ghép báo cáo chấm bù, dùng scripts/rebuild_node_validation.sh. Không chọn theo test.

Đã chạy scripts/report_node_stability.py với $C/bounded-gcn_res64_s02/v1/apkdetect và $K/../ml-fcg-by-split. Kết quả results/node-17. Kiểm tra local 58 test qua, 9 cảnh báo ($N/tests-budget.log). Đã so sánh ngưỡng của 16 biến thể và đối chiếu logit với xác suất tại results/detection-rates/{research-budget,logit-budget}.csv. Bài học 38–41.

### Recall-16 đã hoàn tất và kiểm toán

[Thiết kế và kết quả ngưỡng](docs/research/recall-16.md). Mười cấu hình B2/B3 × ba seed, Kaggle T4 ×2. So sánh trực tiếp notebook đã đóng gói với hai notebook bounded gốc, trùng đủ 18 trường fixed_epoch, seeds và nội dung train_fixed_gnn.py. Dataset private minhgia2026/apkdetect-androzoo-10k-processed v1 (SDK, 16/12), overlay c1f567f305d0, working_tree_dirty=true, groups.json chỉ có tập train. Kiểm tra local 48 test qua, 9 cảnh báo. Giữ max-F1 chính thức.

K=/run/media/odixe/ORICO/apkdetect/kaggle, D=$K/recall-16. Đã thu 10/10 kernel gốc. buidinh0303/apkdetect-recall-maple-creek/1 ERROR chỉ có metadata. buidinh0303/apkdetect-recall-cedar-brook/1 ERROR cung cấp 43 báo cáo hợp lệ tại $K/xai-v2-collected/recall-repair/v1. buidinh0303/apkdetect-recall-river-pine/1 COMPLETE lúc kiểm tra 01:12:55 ngày 17/12, thu 13 file tại $K/xai-v2-collected/recall-replay/v1 gồm validation seed 2026 epoch 13, 15 và 16. Không cần gửi hoặc thu lại.

Job apkdetect-replay-1217 exit 0, $D/watch-recovery3.log có RECALL_REBUILT. $D/inventory-recovery3.log xác nhận 70 ref đúng marker, 132 lượt GNN, đủ 2.244 checkpoint, 264 XAI cuối và 1.800 trung gian. Chạy lại scripts/audit_bounded_rescore.py --recall cho 46/46 báo cáo, $D/recheck-recovery3.csv trùng byte results/recall-16/recall-repair-audit.csv. Kiểm tra tier1.batch_replay chỉ có 2 APK, giữ nhãn. Local 55 test qua, 9 cảnh báo ($D/tests-recovery3.log).

Dựng bảng bằng bash scripts/rebuild_bounded.sh "$K" --recall. $D/rebuild-recovery3.log và results/recall-16 có 23 model detection, 20 GNN XAI. Đã kiểm tra 576 dòng validation (12 model × 16 epoch × 3 seed, mỗi dòng 584 APK), 192 tổ hợp đủ 3 seed detection và XAI. Giữ B2, xem docs/research/recall-16.md.

[Tra các kernel đã kết thúc, nguồn artifact và lệnh tái lập](archive/research/runs.md) · [Quyết định đã khép lại](archive/research/README.md). Giữ nguyên các bảng kết quả để đối chiếu. Tái lập B2/B3 bằng `bash scripts/rebuild_bounded.sh "$K"`, residual bằng `bash scripts/rebuild_residual.sh "$K"`.

## Quyết định của chủ dự án (08–10/12/2026)

- XAI chỉ đánh giá trên GNN; ML (Linear SVM, RF, XGBoost) chỉ là baseline detection. Thử nghiệm XAI trên ML đã vào [archive/xai-ml-v2/](archive/xai-ml-v2/README.md); XAI v1 vào [archive/xai-v1/](archive/xai-v1/README.md).
- Hai hướng mục tiêu: (1) kỹ thuật chung giữ nguyên kiến trúc, giải thích tốt hơn mà detection non-inferior với backbone; (2) GNN mới vừa detect vừa explain tốt.
- Bộ baseline GNN phải cân bằng: thêm khoảng ba baseline thiên về giải thích, ưu tiên bài 2025–2026 ở hội nghị A*/A hoặc tạp chí Q1/Q2.
- Mọi mô hình phải đủ seed 13, 42, 2026.
- (10/12) Giữ nguyên split thời gian và validation 2022. Mô hình mới huấn luyện số epoch cố định, không early stopping theo validation; validation chỉ khóa ngưỡng và calibration.
- (10/12) δ non-inferiority = 0,01 PR-AUC.
- (10/12) Huấn luyện lại GCN/GAT/GIN/GINE × 3 seed với cùng công thức epoch cố định (12 lượt), mã đồng nhất, tối ưu tốc độ Kaggle; lưu checkpoint đầy đủ mọi epoch (dựng lại được mô hình tại từng epoch).
- (10/12) Tầng bị pack/stub: `components > dex_classes` hoặc `dex_classes < 100` (định nghĩa ở `docs/research/packing-shortcut.md`).
- (10/12) Được dùng mọi tài khoản Kaggle lưu ở local cho thử nghiệm của dự án, không chỉ nhóm tài khoản ban đầu.

## Công cụ đang dùng

| Việc | Lệnh / file |
| --- | --- |
| Chấm XAI một run | `scripts/explain_v2.py` (chỉ GNN) |
| Chấm XAI trên Kaggle | `scripts/run_xai_v2_kaggle.py` (T4 ×2) |
| Huấn luyện ConceptGINE / ConceptGINE-PG + chấm XAI | `scripts/train_fixed_gnn.py --jobs kind:seed --xai-splits validation test` |
| Bảng detection + non-inferiority | `scripts/rank_detection.py --roots <experiments> <run mới> --pair mới=gốc --output results` |
| Bảng XAI GNN + CI + Pareto | `scripts/rank_xai_v2.py --reports-dir ... --predictions-roots ... --pair mới=gốc --output results/xai-gnn` |
| Meta-evaluation metric | `scripts/analyze_xai_metrics.py --reports-dir ... --output results/xai-gnn` |
| Thu Kaggle | `/run/media/odixe/ORICO/apkdetect/kaggle/collect_xai_v2.py [tên]` (thu cả `CANCEL_ACKNOWLEDGED`) → `/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected/<tên>/v<n>/` |
| Chấm bù XAI cho seed có checkpoint | `scripts/stage_xai_rescore.py --code-from <notebook huấn luyện> --run model:seed:<seed_dir> ...` (notebook + dataset `<slug>-runs`; quy trình ở skill `apkdetect-resume`) |
| Chẩn đoán shortcut kích thước / pack | `scripts/analyze_size_shortcut.py {stats,detection,xai}` (local) |
| **Công thức epoch cố định (mọi GNN)** | `src/android_models/training/fast_gnn.py` + `configs/models/fixed_epoch.yaml` (16 epoch, AdamW 1e-3/1e-4, cosine về 0, clip 2.0, batch 50k node/200k cạnh, xáo trộn mới mỗi epoch, checkpoint epoch cuối, validation chỉ dùng để khóa ngưỡng; checkpoint đầy đủ mỗi epoch ở `checkpoints/epochs/epoch_XX/` gồm `checkpoint.safetensors`, `checkpoint.json` (nạp được bằng `load_trained_gnn`/`explain_v2`) và `training_state.pt` (optimizer, scheduler, scaler, RNG); chạy tiếp từ một epoch bằng override `resume_from=<thư mục epoch>`, trùng từng bit với lượt chạy liền mạch; chỉ để phân tích/khôi phục, không dùng để chọn) |
| Cache FCG lossless | `src/android_models/features/graph_cache.py`, `scripts/build_graph_cache.py` (khoảng 15 GiB, dựng trong `/tmp` của mỗi kernel, kiểm tra bit-exact) |
| Chạy job trên T4 ×2 | `scripts/train_fixed_gnn.py --jobs kind:seed[:k=v;k=v] --xai-splits validation test` |
| Dựng notebook Kaggle | `scripts/stage_fixed_epoch_kernel.py --id owner/slug --title ... --jobs ... --out <staging>` (nhúng toàn bộ `src/`, khoảng 117 KB) |
| Notebook CPU baseline ML (dựng lại ma trận, khóa hash) | `scripts/stage_classical_kernel.py --id owner/slug --title ... --model xgboost --seeds <seed> --out <staging>`, chạy `scripts/train_classical_fixed.py` |
| Stage seed mới từ notebook có sẵn | `python3 /run/media/odixe/ORICO/apkdetect/kaggle/stage-seed-notebook.py <src> <dst> <owner/slug> "<Title>"` (sao notebook, chỉ giữ seed 2026, kiểm tra title sinh đúng slug) |
