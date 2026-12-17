# Dấu vết artifact các vòng đến 16/12/2026

Trích từ bàn giao cũ để tra exact ref và lệnh tái lập. Trạng thái, số lượng và cấu hình trong từng mục thuộc thời điểm ghi nhận. Xem [bàn giao hiện tại](../../CONTINUE.md) trước khi thu.

## Recall-16

| Model | Exact ref | Trạng thái gần nhất |
|---|---|---|
| gcn_s02_dro | `nguyenminhtran060113/apkdetect-recall-gcn-s02-dro/1` | COMPLETE |
| gcn_s02_dro_memory | `chuchimnon/apkdetect-recall-gcn-s02-dro-memory/1` | COMPLETE |
| gcn_s02_memory | `thuyanh316/apkdetect-recall-gcn-s02-memory/1` | COMPLETE |
| gcn_s02_sqrt | `annhtnt/apkdetect-recall-gcn-s02-sqrt/1` | COMPLETE |
| gcn_s02_sqrt_memory | `catbaochau/apkdetect-recall-gcn-s02-sqrt-memory/1` | COMPLETE |
| gcn_s035_dro | `outlookcheck/apkdetect-recall-gcn-s035-dro/1` | COMPLETE |
| gcn_s035_dro_memory | `minhtriethihi/apkdetect-recall-gcn-s035-dro-memory/1` | COMPLETE |
| gcn_s035_memory | `dinhan25/apkdetect-recall-gcn-s035-memory/1` | COMPLETE |
| gcn_s035_sqrt | `heykewtiie/apkdetect-recall-gcn-s035-sqrt/1` | COMPLETE |
| gcn_s035_sqrt_memory | `buidinh0303/apkdetect-recall-gcn-s035-sqrt-memory/1` | ERROR |
### Phục hồi hoàn tất ngày 16/12
| Collector | Exact ref | Kaggle | Đầu ra đã kiểm |
|---|---|---|---|
| bounded-rescore | `ohkazu/apkdetect-bounded-sage-bay/1` | COMPLETE | 1 test B3 seed 13 và 45 validation epoch 1–15, overlay 2f0f35a01c22 |
| evidence-cost-recovery | `trietbackup/apkdetect-evidence-cost-birch-lagoon/3` | COMPLETE | 2 seed gcn_concept10 và 9 lượt ML, overlay 58204ba5d5f9 |
### Vòng 3
| Collector | Exact ref | Kaggle | Checkpoint / XAI |
|---|---|---|---|
| bounded-gcn_res64_s01 | `minhtriethihi/apkdetect-bounded-amber-cove/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_s02 | `hiulhuy/apkdetect-bounded-birch-ridge/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_s035 | `ohkazu/apkdetect-bounded-cedar-vale/1` | ERROR | 51 / 5 gốc + 46 chấm bù |
| bounded-gcn_res64_b10 | `thuyanh316/apkdetect-bounded-delta-crest/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_b20 | `annhtnt/apkdetect-bounded-elm-shore/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res48_b15 | `nguyenminhtran060113/apkdetect-bounded-fern-meadow/1` | COMPLETE | 51 / 51 |
### Vòng 2
## GCN evidence (14/12/2026, UTC+7)
| Kind | Exact ref nếu đã nhận, slug nếu đang chờ gửi | Trạng thái gần nhất (UTC+7) |
|---|---|---|
| `gcn_concept` | `minhtriethihi/apkdetect-evidence-cedar-inlet/1` | COMPLETE 17:30 |
| `gcn_top` | `hiulhuy/apkdetect-evidence-coral-plateau/1` | COMPLETE 17:31 |
| `gcn_concept48` | `nguyenminhtran060113/apkdetect-evidence-aspen-brook/1` | COMPLETE 17:31 |
| `gcn_mean` | `thuyanh316/apkdetect-evidence-orchid-strand/1` | COMPLETE 17:31 |
| `gcn48` | `trietbackup/apkdetect-evidence-juniper-summit/1` | COMPLETE 17:30 |
| `gcn_concept32` | `ohkazu/apkdetect-evidence-silver-estuary/1` | COMPLETE 17:31 |
| `gcn_concept_mean` | `buidinh0303/apkdetect-evidence-cobalt-glen/1` | COMPLETE 17:31 |
| `gcn32` | `annhtnt/apkdetect-evidence-amber-tide/1` | COMPLETE 17:30 |
| `gcn_concept01` | `heykewtiie/apkdetect-evidence-granite-delta/1` | COMPLETE 17:31 |
| `gcn_concept10` | `dinhan25/apkdetect-evidence-hazel-valley/1` | COMPLETE 17:31 |
Thư mục `D=/run/media/odixe/ORICO/apkdetect/kaggle/evidence-16`. Danh sách `all-plan`, biên nhận `$D/<kind>.accepted`, log `push.log`, `extra-push.log` và `collect.log`. Collector `evidence-<kind>` trong `$D/../collect_xai_v2.py`. Đích `$D/../xai-v2-collected/evidence-<kind>/v1/apkdetect`. Cập nhật bảng bằng `conda run -n apk python "$D/ledger.py"` sau khi kiểm tra registry. Không gửi trùng. Hai snapshot 13b04a5e2745 và 247863be8003 chỉ khác đăng ký biến thể và YAML. `check.py` đã xác minh lệnh chạy của 10 notebook có ba seed và 45 job validation bổ sung mỗi notebook. Pytest 32/32, kiểm tra trên dữ liệu tổng hợp, chưa có kết quả thực nghiệm mới tại thời điểm khởi chạy.
## Nối benchmark (14/12/2026, UTC+7)
Đã xác minh cả chín exact ref dưới đây báo `COMPLETE`. Artifact ở `/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected/<collector>/v1/apkdetect`. Kiểm toán theo seed, vì trạng thái Kaggle chưa xác nhận nội dung từng job.
| Exact ref | Collector | Kiểm tra |
| --- | --- | --- |
| `fuocs2k6/apkdetect-graphsage-fixed-indigo-marsh/1` | `graphsage-fixed` | Đủ ba seed, 16 checkpoint mỗi seed và XAI v2 validation/test |
| `fuocs2k6/apkdetect-epoch-s13-copper-hill/1` | `epoch-s13` | Đã thu 60 báo cáo XAI validation |
| `ohkazu/apkdetect-epoch-s42-silver-brook/1` | `epoch-s42` | Đã thu 60 báo cáo XAI validation |
| `sunny0703/apkdetect-epoch-s2026-maple-creek/1` | `epoch-s2026` | Đã thu 60 báo cáo XAI validation |
| `minhtriethihi/apkdetect-epoch-graphsage-elm-terrace/1` | `epoch-graphsage` | Đã thu và xác minh 45 báo cáo XAI validation, 45 file predictions và provenance huấn luyện gốc |
| `hiulhuy/apkdetect-gsat-sc-fixed-larch-bend/1` | `gsat-sc-fixed` | Đủ ba seed, 16 checkpoint mỗi seed và XAI v2 validation/test |
| `trietbackup/apkdetect-dual-fixed-bronze-grove/1` | `dual-fixed` | Đủ ba seed, 16 checkpoint mỗi seed và XAI v2 validation/test |
| `minhtriethihi/apkdetect-gnam-pilot-ivory-field/1` | `gnam-pilot` | Đã thu, 5.659,8 s cho 1 epoch (ước tính 25,15 giờ/seed cho 16 epoch trước cache và XAI) |
| `trietbackup/apkdetect-detector-cost-willow-vale/1` | `detector-cost` | Thu 14/12. Đủ 30 báo cáo cho 10 mô hình × 3 seed. |
Kiểm toán trên ORICO tại `/run/media/odixe/ORICO/apkdetect/kaggle/audits/benchmark-2026-12-13/`. Các monitor từ trước khi tắt máy đã dừng. Dùng state `~/.codex/long-jobs/jobs/<tên>/state.json` và registry trước mọi lần nối lại.
Tái lập bảng cost bằng `conda run -n apk python scripts/summarize_detector_cost.py --input "$C/detector-cost/v1/apkdetect" --output results/detector-cost --graph-stats results/size-shortcut/graph-stats.parquet --gnns gcn gat gin gine graphsage gsat_gine_sc dual_channel_gine` với `C=/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected`.
Tái lập bảng từ thư mục audit bằng `conda run -n apk bash "$A/rebuild.sh" graphsage-fixed gsat-sc-fixed dual-fixed` với `A=/run/media/odixe/ORICO/apkdetect/kaggle/audits/benchmark-2026-12-13`. So sánh trên cùng AndroZoo, epoch cuối 16, ba seed 13/42/2026, XAI v2 và biên non-inferiority 0,01 PR-AUC. [Detection](../../results/DETECTION.md) · [XAI v2](../../results/xai-gnn/leaderboard_v2.md) · [Theo tầng và năm](../../results/size-shortcut/fixed-16-by-stratum.md)
## Kaggle
Các kernel dưới đây đã kết thúc và được thu vào `/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected/<tên>/v1/`.
| Vai trò | Exact ref | Trạng thái | Seed thu được |
| --- | --- | --- | --- |
| ConceptGINE epoch cố định (GPU0 của `*/apkdetect-concept-fixed-s{13,42,2026}-jade-cliff/1`) | `fuocs2k6/…-s13-…`, `ohkazu/…-s42-…`, `sunny0703/…-s2026-…` | ERROR (do job PG ở GPU1) | ConceptGINE đủ cả 3 seed kèm XAI (3,8 phút/epoch); ConceptGINE-PG dừng vì loss NaN ở epoch 5 (LESSON.md bài học 10), chỉ còn checkpoint epoch 0–3 |
| 12 GNN baseline epoch cố định (GAT, GINE, GCN, GIN) | `fuocs2k6/apkdetect-fixed-gnn-s13-amber-ridge/1`, `ohkazu/apkdetect-fixed-gnn-s42-birch-lake/1`, `sunny0703/apkdetect-fixed-gnn-s2026-cobalt-fern/1` | COMPLETE | đủ cả 3 seed, 16 checkpoint mỗi run |
| XGBoost 500 cây cố định | `trietbackup/apkdetect-xgb-fixed-s{13,42,2026}-maple-dune/1` (CPU) | COMPLETE | đủ cả 3 seed |
| XAI v2, 12 GNN baseline (test) | `chuchimnon/apkdetect-xai-v2-amber-harbor/1` | COMPLETE | đủ |
| MBFT-GCN | `annhannh331/apkdetect-mbft-gcn-cedar-crest/1` | CANCEL_ACKNOWLEDGED (12 h) | 13, 42 đủ |
| MBFT-GINE | `emtrangtri/apkdetect-mbft-gine-ivory-shore/1` | CANCEL_ACKNOWLEDGED (12 h) | 13, 42 đủ |
| MBFT-GAT | `chuchimnon/apkdetect-mbft-gat-frost-glen/1` | CANCEL_ACKNOWLEDGED (12 h) | 13 đủ; **42 có checkpoint, predictions và XAI validation nhưng thiếu XAI test** (mỗi seed ~10,5 h) |
| ConceptGINE | `dinhan25/apkdetect-conceptgine-velvet-peak/1` | ERROR | 13, 2026 đủ; **42 có checkpoint, predictions và XAI validation nhưng thiếu XAI test** (OOM, xem LESSON_OP) |
| MBFT-GCN/GINE/GAT seed 2026 | `minhgia2026/…-birch-hollow/1`, `sonlebaodac/…-copper-fjord/1`, `minhtran0601/…-maple-dune/1` | COMPLETE | 2026 đủ |
| ConceptGINE seed 2026 | `heykewtiie/apkdetect-conceptgine-s2026-slate-cove/1` | COMPLETE | 2026, trùng khớp bản trong kernel gốc (PR-AUC val 0,9836, test 0,8195); bảng dùng bản gốc |
## Kết quả đã kiểm tra (công thức epoch cố định)
Lệnh tái lập (`C=/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected`, `E=/run/media/odixe/ORICO/apkdetect/experiments`):
- Detection: `rank_detection.py --roots <thư mục symlink chỉ gồm $E/linear_svm và $E/random_forest> $C/xgb-fixed-s{13,42,2026}/v1/apkdetect $C/fixed-gnn-s{13,42,2026}/v1/apkdetect $C/concept-fixed-s{13,42,2026}/v1/apkdetect $C/conceptpg-fixed/v1/apkdetect --pair concept_gine=gine concept_gine=gcn concept_gine=gat concept_gine_pg=gine concept_gine_pg=gcn concept_gine_pg=concept_gine --output results`.
- XAI: đặt `G=("$C"/fixed-gnn-s*/v1/apkdetect "$C"/concept-fixed-s*/v1/apkdetect "$C"/conceptpg-fixed/v1/apkdetect)` và `X=("${G[@]/%//xai_v2}")`. Chạy `rank_xai_v2.py --reports-dir "${X[@]}" --predictions-roots "${G[@]}" --split test --pair concept_gine=gine concept_gine_pg=gine concept_gine_pg=gcn concept_gine_pg=concept_gine --output results/xai-gnn`. Meta-evaluation: `analyze_xai_metrics.py --reports-dir "${X[@]}" --output results/xai-gnn`.
- Theo tầng: `analyze_size_shortcut.py detection|xai --run name=<glob thư mục seed hoặc báo cáo> --cut 1000|5000` (đặt `set -f` để shell không tự mở glob; với `xai` thêm `PYTHONPATH=scripts`).
## ConceptGINE-PG (thu 12/12/2026)
| Vai trò | Exact ref | Trạng thái | Ghi chú |
| --- | --- | --- | --- |
| ConceptGINE-PG epoch cố định, seed 13/42/2026 (chạy lại sau lỗi Group DRO) | `fuocs2k6/apkdetect-conceptpg-fixed-onyx-bay/1` | COMPLETE | Thu về `$C/conceptpg-fixed/v1/apkdetect`. Code overlay `f00c406a95c5`. |
Tái lập kiểm toán từ gốc repo bằng `conda run -n apk env PYTHONPATH=scripts python /run/media/odixe/ORICO/apkdetect/kaggle/audits/conceptpg-fixed-v1/check.py`. Bảng XAI validation đã đối chiếu cohort và cấu hình chấm nằm cùng thư mục audit trong `xai-validation/`.
Pilot `trietbackup/apkdetect-fixed-gnn-pilot-quartz-delta/1` COMPLETE, đã thu về `/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected/fixed-epoch-pilot/v1`. Dựng cache 42 phút (16 GB trong `/tmp`, RAM còn đủ), 150 đồ thị kiểm trùng từng bit. Một epoch trên T4: GINE deterministic 602 s, GINE không deterministic 183 s (3,3×), GAT deterministic 600 s, GAT có AMP 597 s; chờ dữ liệu < 0,3 s mỗi epoch; VRAM đỉnh 1,8–3,5 GB. Chốt `amp: false`, `deterministic: false`. Chấm XAI cũ mất 6–13 phút (validation) và 17–41 phút (test) mỗi mô hình.
XGBoost 500 cây cố định (không early stopping) đã xong 10/12: `trietbackup/apkdetect-xgb-fixed-s{13,42,2026}-maple-dune/1` COMPLETE, thu về `xai-v2-collected/xgb-fixed-s*/v1/apkdetect`. Ma trận dựng lại trên Kaggle khớp feature hash và row hash của lượt cũ. Mỗi kernel 35–45 phút (dựng ma trận 15–38 phút, huấn luyện 20–22 phút). PR-AUC test 0,8576 ± 0,0044 (lượt early stopping cũ 0,8342), đứng thứ hai sau Random Forest; `results/DETECTION.md` đã dựng lại.
Kernel chấm bù `trietbackup/apkdetect-xai-rescore-hazel-ford/1` đã bị xóa khi còn QUEUED (lỗi thời); xem `archive/README.md`.
## Baseline XAI và chi phí detector (13/12/2026)
| Run | Exact ref | Thu kết quả |
| --- | --- | --- |
| GSAT-GINE + SC, 16 epoch, seed 13/42/2026, XAI v2 validation + test | `hiulhuy/apkdetect-gsat-sc-fixed-larch-bend/1` | `gsat-sc-fixed`, overlay `3f316399a2d0` |
| Dual-Channel GINE, 16 epoch, seed 13/42/2026, XAI v2 validation + test | `trietbackup/apkdetect-dual-fixed-bronze-grove/1` | `dual-fixed`, overlay `463946cea7fb` |
| G-NAMRFF sparse, pilot 1 epoch seed 13 trên train, prediction validation | `minhtriethihi/apkdetect-gnam-pilot-ivory-field/1` | `gnam-pilot`, overlay `463946cea7fb` |
## Kernel residual-16 và evidence-cost (15/12/2026)
| Collector | Exact ref | Trạng thái | Kiểm toán ORICO |
| --- | --- | --- | --- |
| `residual-gcn_both64` | `minhtriethihi/apkdetect-residual-larch-cove/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_res64` | `hiulhuy/apkdetect-residual-pearl-crest/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_rank64` | `ohkazu/apkdetect-residual-maple-canyon/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_both48` | `dinhan25/apkdetect-residual-quartz-shore/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_res48` | `thuyanh316/apkdetect-residual-olive-heights/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_rank48` | `annhtnt/apkdetect-residual-topaz-bay/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_both32` | `nguyenminhtran060113/apkdetect-residual-willow-ridge/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_res32` | `buidinh0303/apkdetect-residual-fern-bluff/2` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `residual-gcn_rank32` | `heykewtiie/apkdetect-residual-opal-meadow/1` | COMPLETE | PASS 3/3 seed (51 ckpt, 51 XAI) |
| `evidence-cost` | `trietbackup/apkdetect-evidence-cost-birch-lagoon/2` | ERROR | 34/45 báo cáo, lệch xác suất 0,001263 ở gcn_concept10 seed 42 |
Ưu tiên tăng TPR, đặc biệt trên APK có mã. Chưa chốt mức FPR vận hành. [Phân tích ngưỡng B2](../../results/bounded-16/tpr-budget.csv) có 90 dòng, đối chiếu đúng TP/FP/TN/FN max-F1 ở cả ba seed và ba nhóm test. Tái lập bằng `PYTHONPATH=src python scripts/report_tpr_budget.py "$K/xai-v2-collected/bounded-gcn_res64_s02/v1/apkdetect/gcn_res64_s02" --output results/bounded-16/tpr-budget.csv`. Giữ nguyên ngưỡng benchmark. Xem bài học 31.
16/12. Đã phân tích ngưỡng 10 baseline × 3 seed bằng `PYTHONPATH=src python scripts/report_tpr_budget.py --baseline-kaggle "$K" --output results/detection-rates/tpr-budget.csv`. Đã đối chiếu TP/FP/TN/FN với max-F1 gốc. Đã bổ sung --alternatives cho max-F2 và max-F1 theo nhóm. Đã đối chiếu 1.260 dòng đếm và tái lập tối ưu F2 ở 30 lượt bằng precision_recall_curve. Xem bài học 33–35.
