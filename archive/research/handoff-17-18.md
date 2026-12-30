# Bàn giao lịch sử các vòng 16–18

### HardCons-18 & Locked-GAT-18 · 17/17 đã push, 17/17 đã thu (19/12)

Chủ dự án yêu cầu thử nghiệm đồng thời cả bốn hướng phát triển Hard Consistent để chọn hướng phù hợp. [Thiết kế khóa trước](../../archive/research/hardcons-18.md) · [Kế hoạch 33 lượt validation](../../archive/results/hardcons-18/plan.csv) · [Danh sách exact ref](../../archive/results/hardcons-18/jobs.csv) · [Khóa test GAT](../../archive/results/locked-gat-18/lock.json). Local 66/66 `pytest` qua (gồm `tests/test_hardcons18.py`). Đã cấp quyền READER `minhgia2026/apkdetect-androzoo-10k-processed` cho 12 tài khoản quota 13–30h (`anduyvo06`, `dangthiet`, `huynhkyy`, `hango2011`, `nguynkhacao`, `nhipham228`, `voxuandatapply`, `tuntrnhvminh`, `hoangdv1711`, `trtai0111`, `nlphk252`, `iamabighotdog`).

- **Đã push 17/17 kernel qua guard** (16/16 `hardcons-18` lúc 12:18:59, 33 job, shared overlay `cc622fabec85`; 1/1 `locked-gat-18` lúc 12:29:14, overlay `8caf1a86e9af`). Log push: `~/.local/state/apkdetect/hc18-resume-1219.log`. Hai lần thử lỗi tối 18/12 (`spruce-bluff`, `juniper-knoll`) đã xác minh chưa tạo kernel và lưu vết `.timeout-1218` / `.aborted-1218`.
- **Đã thu đủ 17/17 kernel COMPLETE** về `$K/xai-v2-collected/` (3 kernel đầu: `~/.local/state/apkdetect/hc18-collect-first3.log`; 13 kernel còn lại và `locked18`: `~/.local/state/apkdetect/hc18-resume-1219.log`). Monitor tách phiên in `HC18_ALL_COLLECTED (17/17)` lúc 18:05:23 ngày 19/12 rồi dừng (PID `7412` không còn); `kernel_registry.py active --refresh` trống, không còn kernel đang chạy.
  - **Kiểm kê theo marker `.collected.json`:** 0 file thiếu; đủ **561 checkpoint** (17/seed: `epoch_00`–`epoch_15` + checkpoint cuối) và **528 `training_state.pt`** (16/seed) cho 11 model × 3 seed, cùng **33 báo cáo XAI v2 validation**; `audit_hardcons18.py` in `HC18_AUDIT_OK (11 models x 3 seeds)` (584 APK/seed, `max_logit_error` ≤ `8,56e-5`, `fallback_count=0`).
  - **`locked18-gat-birch-cove`:** 3 checkpoint khớp SHA-256 với `archive/results/locked-gat-18/lock.json`, 3 báo cáo XAI v2 test (903 dòng/seed).
- **Phạm vi 4 hướng**:
  - **Hướng 1 (`locked-gat-18`)**: 1 kernel test khóa `heykewtiie/apkdetect-locked-gat-birch-cove/1` (`locked18-gat-birch-cove`, dataset private `heykewtiie/apkdetect-locked-gat-birch-cove-runs`). Đánh giá `transfer_gat_hard_consistent` epoch 16 trên 903 APK test với ngưỡng validation khóa sẵn.
  - **Hướng 2 (`gin_mean`)**: 3 cấu hình (`hc18_gin_mean`, `hc18_gin_mean_double`, `hc18_gin_mean_consistent`) × 3 seed (`GINConv(..., aggr="mean")`).
  - **Hướng 3 (GAT & GraphSAGE nhẹ hơn, bỏ `hard`)**: 4 cấu hình (`hc18_{gat,graphsage}_consistent_w001/w002`, λ_node = 0,01 và 0,02) × 3 seed.
  - **Hướng 4 (B2 / CoRe-GCN nhẹ hơn, tách & ghép `hard`)**: 4 cấu hình (`hc18_b2_{consistent,hard_consistent}_w001/w002`, λ_node = 0,01 và 0,02) × 3 seed.
- **20/12**. Đã chạy lại audit và [báo cáo validation](../../archive/results/hardcons-18/README.md), thêm so sánh riêng hiệu ứng xếp hạng trên 8 cặp và [PR-AUC test khóa](../../archive/results/locked-gat-18/README.md). GAT Hard Consistent tăng 4/4 XAI nhưng ΔPR-AUC −0,0114 so với GAT, CI 95% từ −0,0213 đến −0,0015. Giữ B2. Tái lập theo [các lệnh cuối tài liệu](../../archive/research/hardcons-18.md). Đã dựng HC18_PANEL 23 31 và 8 cặp ranking, 3 cặp sage.

### Slide báo cáo môn học · 33 trang đã xong (18/12, phiên Claude)

Deck Canva `DAHeBT78K30`: [sửa](https://www.canva.com/d/icd9kmrsY619GCc) · [xem](https://www.canva.com/d/cYJMoG9tU1CHq2S). Có 36 trang: 33 trang hiển thị, đánh số "NN / 33", 2 trang dự phòng về efficiency ở vị trí 24 và 28 (người dùng tự ẩn) và trang cuối là link video demo. Trên slide, B2 có tên CoRe-GCN. Không đưa lên slide quy ước nội bộ "không kém GCN". Nguồn nằm trong `report/` (chưa commit git): `report.md` (ý trình bày 33 slide), `README.md`, `canva-assets.md`, các script dựng hình. Skill dùng chung: `/home/odixe/Tools/canva-skills` (chưa commit).

- Đã thêm: slide 9 (RQ1–RQ3); slide 10 (phạm vi, giả định, mô hình tấn công, giới hạn); slide 12 (MsDroid, XGCN-GAT, khoảng trống, lý do chọn CoRe-GCN); slide 29 (ablation: bỏ nhánh ≡ GCN, CoRe-GCN, nhánh không giới hạn); slide 31 (hạn chế); slide 32 (hướng phát triển). Đã kiểm lại số trang bằng `read-design`.
- α = 0,20 **không** được chọn trên validation: ở epoch 16, s01 0,9816 > s02 0,9811, và B2 được chọn sau khi so 6 cấu hình trên test. Slide chỉ ghi "ngưỡng chọn trên validation". Theo yêu cầu người dùng (18/12), slide 31 không nhắc α; thẻ 04 đổi thành "Quy mô đánh giá còn nhỏ" (9.855 APK một nguồn, test 903 APK, chênh PR-AUC với GCN chưa có ý nghĩa thống kê).
- Slide 29 mới: biểu đồ matplotlib `report/figures/xai-vs-gnn.png` (`report/scripts/plot_xai.py`), vị trí CoRe-GCN trong 8 GNN theo 4 chỉ số giải thích và Δ so với GCN kèm CI 95%. Các slide sau dời +1.
- Slide 26 (bảng phát hiện) có đủ 6 cột PR-AUC, ROC-AUC, F1, MCC, TPR, FPR. `report.md` mục 23–24 có định nghĩa và ý nghĩa từng chỉ số. Trang 35 trên Canva là link video demo do người dùng thêm.
- Bảng phát hiện (slide 26), giải thích (slide 28) và chi phí (dự phòng) tô màu cột tên theo nhóm kèm chú thích: ML #E6DFC8, GNN thiên phát hiện #CDE3DF (GCN, GAT, GraphSAGE, GIN, GINE), GNN thiên giải thích #E5D5E8 (GSAT-GINE+SC, Dual-Channel GINE), CoRe-GCN #f6dfd2. `report.md` mục 23–24 và dự phòng hiệu quả viết gọn thành định nghĩa + ý nghĩa.
- Notion "BCCK: Học máy trong ATTT" (database Ghi bài HK5) đã có ảnh 34 trang kèm ý trình bày (giải thích chỉ số slide 23–24 nằm ở cột phải, không dùng toggle; ảnh 3 bảng đã thay bản tô màu), theo mẫu trang "Báo cáo cuối kỳ IDS"; dựng lại từ `report.md` nếu slide đổi.
- Demo `report/demo/` (2,2 MB): `demo.ipynb` (kernel Conda `apk`, Run All khoảng 2,5 s) nạp checkpoint B2 seed 42 và chấm 10 APK test (5 độc, 5 lành; `random_state=2026`, đồ thị < 1,5 MB). Kết quả 9/10 đúng; mẫu 03 là mã độc có mã thật bị bỏ sót. Notebook tự đối chiếu xác suất với `predictions.parquet` gốc (sai số < 1e-4). Hướng dẫn ở `demo.md`; kịch bản quay ở `script-demo.md`.

### Transfer-17 · đã thu, kiểm toán và dựng bảng

[Thiết kế](../../archive/research/transfer-17.md) · [Kết quả](../../archive/results/transfer-17/README.md) · [75 lượt, exact ref, collector](../../archive/results/transfer-17/jobs.csv). Cả 36 notebook đều COMPLETE. Monitor in TRANSFER17_COLLECTED lúc 04:40 ngày 18/12 (`~/.codex/long-jobs/transfer17-pull.log`). Artifact ở $K/xai-v2-collected/transfer17-<tên>/v1. `scripts/audit_transfer.py` đạt 90/90 lượt (15 baseline, 75 mới), log ở `~/.codex/long-jobs/transfer17-audit-full.log`. `python scripts/report_transfer.py "$K"` in TRANSFER_PANEL 30 40, log ở `~/.codex/long-jobs/transfer17-report.log`, kết quả ở results/transfer-17.

Kết luận validation: phạt nhất quán node tăng XAI trên GAT và GraphSAGE, giảm XAI trên GIN và GINE. Xếp hạng mẫu âm khó không cho mức tăng ổn định. GAT Hard Consistent tăng cả bốn chỉ số XAI, ΔPR-AUC −0,0029 [−0,0063; +0,0003] so với GAT. Recall có mã ở trần FPR 3% đạt 9,52% so với 19,05% của GAT, chỉ dựa trên 21 mẫu. Đã kiểm chứng ở vòng 18 phía trên.

### Chấm bù validation đã xong

Sáu kernel repair17 COMPLETE. Monitor `$K/repair-17/monitor.py` thu, kiểm toán 110/110 báo cáo và in REPAIR17_REBUILT lúc 01:03 ngày 18/12 (`~/.codex/long-jobs/repair17-pull-1218.log`). [Đường cong FPR-17](../../archive/results/fpr-17/final/epochs/validation-by-epoch.csv) có 96 tổ hợp, [audit 288 dòng](../../archive/results/fpr-17/final/audit.csv). [Đường cong Node-17](../../archive/results/node-17/epochs/validation-by-epoch.csv) có 48 tổ hợp, đủ ba seed. Bảng epoch 16 trùng từng byte với archive/results/fpr-17/final ngày 17/12. `scripts/rebuild_fpr_validation.sh` giờ ghi thẳng vào archive/results/fpr-17/final.

**Test hoàn tất** `heykewtiie/apkdetect-locked-cedar-bay/1` COMPLETE 22:06, 14/14 file tại $K/xai-v2-collected/locked17-cedar-bay/v1. Job apkdetect-locked17-pull exit 0 lúc 22:13, ~/.codex/long-jobs/locked17-pull.log có LOCKED_TEST_AUDITED. Đã chạy lại scripts/report_locked_test.py vào thư mục tạm, audit.csv, paired-vs-b2.csv và frozen-rates.csv trùng từng byte. [Kết luận](../../results/locked-17/README.md) giữ B2, Hard Consistent hạng 10/24 PR-AUC, 2/21, 4/21, 4/21, 3/21 cho T1 ΔC, T1 κ@3, T2 ΔC, T2 κ@10. Không điều chỉnh theo test. [Tái lập](../../docs/MODELING_QUICKSTART.md). 62 test local qua tại $K/repair-17/pytest-final.log.

Chủ dự án đã yêu cầu cập nhật tài liệu và push lên GitHub nhánh nghiên cứu sau khi có kết quả. Khi các job trả về, kiểm tra artifact thật, cập nhật README, CONTEXT, CONTINUE, docs và kết quả tương ứng rồi push. Không công bố số liệu chưa qua kiểm toán.

### Cost-17 chỉ để tham khảo

Đo trước 6 cấu hình có sẵn (B2, B3, hai sqrt, FPR random_single và hard_single) × 3 seed trên 584 APK validation. dinhan25/apkdetect-cost-cedar-hill/1 COMPLETE 18:03, 21/21 file tại $K/xai-v2-collected/cost17-cedar-hill/v1. Job apkdetect-cost-early-1217 exit 1 tại tổng hợp local ($K/cost-17-early/watch.log). Đã đối chiếu ZIP và dựng bảng con bằng `python scripts/audit_cost17.py "$K/cost-17-early" results/cost-17-early`. 13/18 lượt khớp, 5 quyết định đổi tại ngưỡng, chỉ B3 và hard_single đạt cả 3 seed. Test tests/test_cost_validation.py qua. Nếu lượt chung gặp lỗi tương tự, dùng cùng script với "$K/cost-17" và results/cost-17 sau thu. Không gộp số đo khác host với lượt đủ 12 cấu hình bên dưới.

dinhan25/apkdetect-cost-olive-hill/1 COMPLETE, thu 39 file tại $K/xai-v2-collected/cost17-olive-hill/v1/apkdetect. Job apkdetect-cost-1217b exit 1 lúc 21:46, EIO khi ghi log cũ sau mất mount, watch-resume.log dừng lúc 17:13. Đã đối chiếu 72 file checkpoint và metadata, 36 parquet validation, 36 báo cáo cùng host và tính lại p95/RSS. Dựng [bảng chẩn đoán và bảng đạt kiểm toán](../../results/cost-17/README.md) bằng `python scripts/audit_cost17.py "$K/cost-17" results/cost-17`. Có 12 quyết định đổi tại ngưỡng, chỉ Hard Single và B3 đạt cả ba seed. Không cần gửi hoặc thu lại. Cost không dùng xếp hạng.

### FPR-17 đã thu

Đã dựng archive/results/fpr-17/final bằng report_fpr_ablation.py và report_balanced_validation.py, VALIDATION_PANEL 12 23, epoch 16 đủ ba seed. Xem docs/research/fpr-17.md. Đã kiểm chứng hard_consistent, giữ B2 làm mốc. Chưa chốt trần FPR. Tách bảng cuối khỏi việc phục hồi 110 báo cáo trung gian.

Đã kiểm lại 1.652 file theo danh sách Kaggle, 18 lượt đạt audit, CRC 288 training_state.pt đạt, hash 188 XAI trung gian khớp. Xem ~/.codex/long-jobs/jobs/apkdetect-fpr-1217c/{recheck,verify}.log. Kernel gốc thiếu 82 XAI trung gian (hard_consistent 19, random_consistent 21, hard_double 23, random_double 19).

Chủ dự án yêu cầu cân bằng detection và explainability, đồng thời cải thiện recall tại FPR tương đương. Hard Consistent đã được kiểm chứng. [Ma trận và tiêu chí](../../archive/research/fpr-17.md) · [Kết quả sqrt validation](../../archive/results/fpr-17/sqrt/summary.csv). Xem bài học 42 trước khi so XAI theo nhóm. Dùng toàn bộ validation và riêng APK có mã. Chỉ mở test cho ứng viên đã khóa, tách khỏi kernel gốc.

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

Dự kiến riêng FPR-17 có 18 lượt, 306 checkpoint, 288 báo cáo validation, không yêu cầu báo cáo test. Kiểm tra archive/results/fpr-17/audit.csv, summary.csv đủ 12 cấu hình, interactions.csv 5 tương tác, paired-pr-auc.csv, pr-auc-vs-gcn.csv, paired-xai-vs-b2.csv, paired-rates-vs-b2.csv. Đọc CI từng metric trước khi kết luận.

### Node-17 đã thu, chỉ train và validation

Đặt `K=/run/media/odixe/ORICO/apkdetect/kaggle`, `N=$K/node-17`, `C=$K/xai-v2-collected`. [Thiết kế](../../archive/research/node-17.md) · [Lựa chọn tiếp theo](../../docs/research/directions.md). Đã gửi qua guard trên nhánh nghiên cứu, overlay 613fa755773ed3500f533752d9f3a365a8b4439038b9e19e5ee90b50505591b4, tree dirty, T4 ×2 private. Seed 13/42/2026, 16 epoch.

| Collector | Exact ref |
|---|---|
| node17-gcn_node_control | `catbaochau/apkdetect-node17-gcn-node-control/1` |
| node17-gcn_node_consistency | `chuchimnon/apkdetect-node17-gcn-node-consistency/1` |

Đã kiểm lại 550 file theo danh sách Kaggle, CRC 96 training_state.pt đạt, 28 mục thiếu trùng CSV. Đủ 102 checkpoint, 68/96 XAI validation, 8.952 dự đoán mỗi seed. Đã thu đủ 28 XAI trung gian từ hai kernel chấm bù. Sau khi ghép báo cáo chấm bù, dùng scripts/rebuild_node_validation.sh. Không chọn theo test.

Đã chạy scripts/report_node_stability.py với $C/bounded-gcn_res64_s02/v1/apkdetect và $K/../ml-fcg-by-split. Kết quả results/node-17. Kiểm tra local 58 test qua, 9 cảnh báo ($N/tests-budget.log). Đã so sánh ngưỡng của 16 biến thể và đối chiếu logit với xác suất tại results/detection-rates/{research-budget,logit-budget}.csv. Bài học 38–41.

### Recall-16 đã hoàn tất và kiểm toán

[Thiết kế và kết quả ngưỡng](../../archive/research/recall-16-protocol.md). Mười cấu hình B2/B3 × ba seed, Kaggle T4 ×2. So sánh trực tiếp notebook đã đóng gói với hai notebook bounded gốc, trùng đủ 18 trường fixed_epoch, seeds và nội dung train_fixed_gnn.py. Dataset private minhgia2026/apkdetect-androzoo-10k-processed v1 (SDK, 16/12), overlay c1f567f305d0, working_tree_dirty=true, groups.json chỉ có tập train. Kiểm tra local 48 test qua, 9 cảnh báo. Giữ max-F1 chính thức.

K=/run/media/odixe/ORICO/apkdetect/kaggle, D=$K/recall-16. Đã thu 10/10 kernel gốc. buidinh0303/apkdetect-recall-maple-creek/1 ERROR chỉ có metadata. buidinh0303/apkdetect-recall-cedar-brook/1 ERROR cung cấp 43 báo cáo hợp lệ tại $K/xai-v2-collected/recall-repair/v1. buidinh0303/apkdetect-recall-river-pine/1 COMPLETE lúc kiểm tra 01:12:55 ngày 17/12, thu 13 file tại $K/xai-v2-collected/recall-replay/v1 gồm validation seed 2026 epoch 13, 15 và 16. Không cần gửi hoặc thu lại.

Job apkdetect-replay-1217 exit 0, $D/watch-recovery3.log có RECALL_REBUILT. $D/inventory-recovery3.log xác nhận 70 ref đúng marker, 132 lượt GNN, đủ 2.244 checkpoint, 264 XAI cuối và 1.800 trung gian. Chạy lại scripts/audit_bounded_rescore.py --recall cho 46/46 báo cáo, $D/recheck-recovery3.csv trùng byte archive/results/recall-16/recall-repair-audit.csv. Kiểm tra tier1.batch_replay chỉ có 2 APK, giữ nhãn. Local 55 test qua, 9 cảnh báo ($D/tests-recovery3.log).

Dựng bảng bằng bash scripts/rebuild_bounded.sh "$K" --recall. $D/rebuild-recovery3.log và archive/results/recall-16 có 23 model detection, 20 GNN XAI. Đã kiểm tra 576 dòng validation (12 model × 16 epoch × 3 seed, mỗi dòng 584 APK), 192 tổ hợp đủ 3 seed detection và XAI. Giữ B2, xem docs/research/recall-16.md.

[Tra các kernel đã kết thúc, nguồn artifact và lệnh tái lập](../../archive/research/runs.md) · [Quyết định đã khép lại](../../archive/research/README.md). Giữ nguyên các bảng kết quả để đối chiếu. Tái lập B2/B3 bằng `bash scripts/rebuild_bounded.sh "$K"`, residual bằng `bash scripts/rebuild_residual.sh "$K"`.

