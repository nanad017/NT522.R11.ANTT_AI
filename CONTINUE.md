# Bàn giao apkdetect

Cập nhật 16/12/2026 (UTC+7), nhánh `experiment/apk-explainability`, Conda env `apk`.

Đọc trước: [CONTEXT.md](CONTEXT.md) · [Giao thức XAI v2 cho GNN](docs/RESEARCH_GAP_AND_XAI_V2.md) · [LESSON.md](LESSON.md) · [LESSON_OP.md](LESSON_OP.md) · [Khảo cứu metric](docs/research/gnn-xai-evaluation.md) · [Khảo cứu baseline giải thích](docs/research/gnn-explainable-baselines.md).

## Bàn giao 16/12/2026

Đọc [kết luận và hướng tiếp theo](docs/research/bounded-residual-gcn.md) và [bài học 22–32](LESSON.md). Ưu tiên B2 `gcn_res64_s02`, PR-AUC 0,8534 (hạng 3), không thua kém GCN theo δ = 0,01. Hạng T1 ΔC / T2 ΔC / T1 κ@3 / T2 κ@10 là 4/4/2/3 so với bảy GNN. Chưa đạt đủ mục tiêu XAI, chưa có cost B2. Chưa gửi thí nghiệm mới cho hướng nhất quán node.

`K=/run/media/odixe/ORICO/apkdetect/kaggle`. Lưu theo `$K/xai-v2-collected/<collector>/v<version>/apkdetect`. Nhật ký `$K/bounded-16/inventory-final.log` kiểm tra 57/57 ref có marker đúng phiên bản. Bộ 34 GNN cố định × 3 seed đủ **1.734/1.734 checkpoint** (1.632 epoch và 102 cuối), 204/204 XAI cuối, 1.350/1.350 XAI validation trung gian theo kế hoạch. Kiểm kê kiểm tra metadata, header trọng số và file. Các log `{residual-16,bounded-16}/recheck.log` kiểm tra thêm tensor hữu hạn, SHA dự đoán, cấu hình, cohort và provenance cho 27 + 15 seed, thêm 3 seed B3 ở `$K/bounded-16/s035-recheck.log`. Kiểm tra local `python -m pytest -o addopts='' -q` qua 38 test, 9 cảnh báo.

### Phục hồi hoàn tất ngày 16/12

| Collector | Exact ref | Kaggle | Đầu ra đã kiểm |
|---|---|---|---|
| bounded-rescore | `ohkazu/apkdetect-bounded-sage-bay/1` | COMPLETE | 1 test B3 seed 13 và 45 validation epoch 1–15, overlay 2f0f35a01c22 |
| evidence-cost-recovery | `trietbackup/apkdetect-evidence-cost-birch-lagoon/3` | COMPLETE | 2 seed gcn_concept10 và 9 lượt ML, overlay 58204ba5d5f9 |

- `apkdetect-recovery-1215` đã kết thúc thành công, exit 0. Log `$K/bounded-16/recovery-monitor.log` có `RECOVERY_FILES_VERIFIED`. Không chạy lại monitor. [Kiểm toán XAI](results/bounded-16/rescore-audit.csv) khớp SHA-256 trọng số, metadata và predictions cả 46 báo cáo. Một APK test cần dung sai bổ sung, nhãn giữ nguyên.
- `apkdetect-curves-1215` đã hoàn tất lúc 21:39 ngày 15/12. State `succeeded`, exit 0, log `$K/residual-16/curves-monitor.log` có `EPOCHS_VERIFIED`. Đã kiểm tra [432 dòng theo seed](results/residual-16/epochs/validation-per-seed.csv) và [144 dòng theo epoch](results/residual-16/epochs/validation-by-epoch.csv). Đủ 9 cấu hình × 16 epoch × 3 seed trên 584 APK validation, không trùng khóa hay thiếu XAI. Trung bình và SD mẫu của sáu metric detection khớp dữ liệu từng seed với sai số ≤ 1e-12. Chỉ khi cần tái lập mới chạy `bash scripts/rebuild_residual.sh "$K" epochs`.
- Log gửi ở `$K/bounded-16/rescore-push.log` và `$K/evidence-16/cost-v3-push.log`. [Cost v3](results/evidence-16/cost-v3-audit.csv) có đủ 9.933 phép đo. Seed 42 lệch xác suất 0,001263 trên một APK. Seed 2026 đổi 3 nhãn. Không xếp hạng chung v2 và v3.

### Vòng 3

[Detection](results/bounded-16/DETECTION.md) · [XAI](results/bounded-16/leaderboard_v2.md) · [Phân tầng](results/bounded-16/by-stratum.md) · [ROC](results/bounded-16/roc-diagnostic.csv) · [Meta-evaluation](results/bounded-16/metric-analysis.md). B3 đã đủ ba seed detection và XAI. Giữ v1 gốc và đọc bổ sung 46 báo cáo từ bounded-rescore. [Đường cong validation](results/bounded-16/epochs/validation-by-epoch.csv) đủ 96 dòng và [288 dòng từng seed](results/bounded-16/epochs/validation-per-seed.csv), mỗi lượt 584 APK.

| Collector | Exact ref | Kaggle | Checkpoint / XAI |
|---|---|---|---|
| bounded-gcn_res64_s01 | `minhtriethihi/apkdetect-bounded-amber-cove/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_s02 | `hiulhuy/apkdetect-bounded-birch-ridge/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_s035 | `ohkazu/apkdetect-bounded-cedar-vale/1` | ERROR | 51 / 5 gốc + 46 chấm bù |
| bounded-gcn_res64_b10 | `thuyanh316/apkdetect-bounded-delta-crest/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res64_b20 | `annhtnt/apkdetect-bounded-elm-shore/1` | COMPLETE | 51 / 51 |
| bounded-gcn_res48_b15 | `nguyenminhtran060113/apkdetect-bounded-fern-meadow/1` | COMPLETE | 51 / 51 |

### Vòng 2

Đủ 9/9 cấu hình và 459 checkpoint. R7 dùng v2. [Detection](results/residual-16/DETECTION.md) · [XAI](results/residual-16/leaderboard_v2.md) · [Chẩn đoán](results/residual-16/diagnostics-per-seed.csv). GCN rank64 cao nhất vòng 2 với PR-AUC 0,8371. GCN res64 đạt T1/T2 ΔC 0,4858/0,8381 nhưng PR-AUC 0,8076.

[TPR và FPR](results/detection-rates/README.md) đã kiểm tra 22 mô hình × 3 seed trên 416 malware và 487 benign. Có 720 dòng validation theo epoch cho 15 GNN đủ dữ liệu. TPR chính là Recall.

## GCN evidence (14/12/2026, UTC+7)

Chủ dự án yêu cầu chạy đủ ba hướng và các ablation, mỗi cấu hình đủ seed **13, 42, 2026**. [Thiết kế đã khóa](docs/research/fcg-node-evidence.md). GCN-64 dùng lại checkpoint gốc. Tổng cộng 10 cấu hình mới, 30 lượt, 480 checkpoint epoch, XAI v2 validation từng epoch và test cuối. Không chọn epoch theo validation. Chưa vẽ.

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

18:37 ngày 14/12. Đủ 10 kernel, 30 lượt, 480 checkpoint epoch và 30 checkpoint cuối. [Detection](results/evidence-16/DETECTION.md) · [XAI](results/evidence-16/leaderboard_v2.md). [Kiểm toán cost v2](results/evidence-16/cost-v2-audit.csv) phát hiện 19/30.702 nhãn lệch. Cả 19 tái hiện được khi dùng sigmoid float32 với logit lưu. v3 đã gửi trước khi sửa phép sigmoid, chỉ dùng để kiểm tra. Chưa công bố independent-ranks.csv.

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

Gác G-NAMRFF khỏi benchmark chính sau pilot. Giữ artifact pilot và hai notebook đã stage để truy vết. Hai notebook 16 epoch chưa gửi. Pilot dùng lịch cosine một epoch và ước tính 25,15 giờ huấn luyện mỗi seed theo lịch 16 epoch, vượt ngân sách một phiên Kaggle. [LESSON.md](LESSON.md)

Kiểm toán trên ORICO tại `/run/media/odixe/ORICO/apkdetect/kaggle/audits/benchmark-2026-12-13/`. Các monitor từ trước khi tắt máy đã dừng. Dùng state `~/.codex/long-jobs/jobs/<tên>/state.json` và registry trước mọi lần nối lại.

Benchmark cost đã hoàn tất. Đo p95 ms/APK và peak RSS MiB trên một Intel Xeon 2,00 GHz, CPU hai luồng, batch 1, cùng 903 APK. Đã kiểm toán 27.090 cặp APK–model/seed với sai lệch score lớn nhất 1,56e-5 và 0 nhãn dự đoán thay đổi. Bảng gồm p95 toàn test và p95 trên 661 APK có mã. Monitor cũ còn state `running` nhưng mất tiến trình. Kết quả thu trực tiếp từ exact ref đã được tổng hợp. [Bảng cost](results/detector-cost/DETECTOR_COST.md) · [CSV theo seed](results/detector-cost/detector-cost-per-seed.csv) · [Giao thức](docs/research/detection-latency.md)

Tái lập bảng cost bằng `conda run -n apk python scripts/summarize_detector_cost.py --input "$C/detector-cost/v1/apkdetect" --output results/detector-cost --graph-stats results/size-shortcut/graph-stats.parquet --gnns gcn gat gin gine graphsage gsat_gine_sc dual_channel_gine` với `C=/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected`.

Tái lập bảng từ thư mục audit bằng `conda run -n apk bash "$A/rebuild.sh" graphsage-fixed gsat-sc-fixed dual-fixed` với `A=/run/media/odixe/ORICO/apkdetect/kaggle/audits/benchmark-2026-12-13`. So sánh trên cùng AndroZoo, epoch cuối 16, ba seed 13/42/2026, XAI v2 và biên non-inferiority 0,01 PR-AUC. [Detection](results/DETECTION.md) · [XAI v2](results/xai-gnn/leaderboard_v2.md) · [Theo tầng và năm](results/size-shortcut/fixed-16-by-stratum.md)

Đã xác minh đủ 80/80 cặp mô hình–epoch và 240 dòng theo seed cho detection và XAI validation. GCN, GAT, GIN, GINE và GraphSAGE đều đủ 16 epoch và ba seed. GraphSAGE epoch 1–15 dùng 45 checkpoint gốc, giữ overlay, T4 ×2 và cohort validation. [CSV theo epoch](results/epoch-curves/validation-by-epoch.csv) · [CSV theo seed](results/epoch-curves/validation-per-seed.csv)

Benchmark detection toàn test hiện xếp GCN 0,8434 PR-AUC, GraphSAGE 0,8332, GSAT-GINE + SC 0,8140 và Dual-Channel GINE 0,7894. GraphSAGE thấp hơn GCN ở cả bốn metric XAI trên toàn test. GSAT-GINE + SC tăng hai metric trung thực so với GCN và giảm hai metric ổn định. Dual-Channel GINE có κ@10 Grad×Input 0,8351, κ@10 của gate nội tại 0,0000 và PR-AUC 0,3658 trên APK có mã. Hướng phát triển ưu tiên là giữ GCN encoder và thử readout cộng tính theo node, dùng lại checkpoint GCN làm đối chứng. [Thiết kế và tiêu chí](docs/research/fcg-node-evidence.md)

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

Checkpoint baseline và predictions: `/run/media/odixe/ORICO/apkdetect/experiments/<model>/seed_<seed>/`. `pytest tests`: 27 pass (đã gỡ các test XAI của ML).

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

"Đủ" = `checkpoint.safetensors`, `checkpoint.json`, `fit.json`, `metrics/predictions.parquet`, XAI validation 584 APK và test 903 APK.

**Tài khoản.** Từ 10/12/2026 được dùng mọi tài khoản Kaggle lưu ở local: 48 username trong `~/.kaggle/accounts/` (32) và `~/.kaggle/accounts-veremi/` (27), có trùng lặp. Hai dataset private mới cấp READER cho nhóm tài khoản cộng tác ban đầu; tài khoản khác (ví dụ các tài khoản chỉ có trong `accounts-veremi`) phải được cấp READER và kiểm tra slot (có thể đang chạy notebook của dự án khác) trước khi push. Quota GPU làm mới 12/12/2026 00:00. Ưu tiên (hàng đợi lịch sử thấp): `trietbackup`, `nguyenminhtran060113`, `hiulhuy`, `minhtriethihi`, `catbaochau`, `thuyanh316`, `annhtnt`, `odixe0502`, `outlookcheck`. Hàng đợi lịch sử dài: `khanhmay0304`, `emtrangtri`, `minhtran0601`. Một seed MBFT mất 8–10,5 h, ConceptGINE ~3,9 h.

## Kết quả đã kiểm tra (công thức epoch cố định)

Chỉ gồm run theo quy tắc "validation chỉ chọn ngưỡng". Bảng cũ (early stopping, có MBFT và ConceptGINE) chuyển vào [archive/early-stopping-v1/](archive/early-stopping-v1/README.md).

Lệnh tái lập (`C=/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected`, `E=/run/media/odixe/ORICO/apkdetect/experiments`):
- Detection: `rank_detection.py --roots <thư mục symlink chỉ gồm $E/linear_svm và $E/random_forest> $C/xgb-fixed-s{13,42,2026}/v1/apkdetect $C/fixed-gnn-s{13,42,2026}/v1/apkdetect $C/concept-fixed-s{13,42,2026}/v1/apkdetect $C/conceptpg-fixed/v1/apkdetect --pair concept_gine=gine concept_gine=gcn concept_gine=gat concept_gine_pg=gine concept_gine_pg=gcn concept_gine_pg=concept_gine --output results`.
- XAI: đặt `G=("$C"/fixed-gnn-s*/v1/apkdetect "$C"/concept-fixed-s*/v1/apkdetect "$C"/conceptpg-fixed/v1/apkdetect)` và `X=("${G[@]/%//xai_v2}")`. Chạy `rank_xai_v2.py --reports-dir "${X[@]}" --predictions-roots "${G[@]}" --split test --pair concept_gine=gine concept_gine_pg=gine concept_gine_pg=gcn concept_gine_pg=concept_gine --output results/xai-gnn`. Meta-evaluation: `analyze_xai_metrics.py --reports-dir "${X[@]}" --output results/xai-gnn`.
- Theo tầng: `analyze_size_shortcut.py detection|xai --run name=<glob thư mục seed hoặc báo cáo> --cut 1000|5000` (đặt `set -f` để shell không tự mở glob; với `xai` thêm `PYTHONPATH=scripts`).

- **Detection baseline** ([results/DETECTION.md](results/DETECTION.md)), PR-AUC test trung bình 3 seed: RF 0,8620 · XGBoost 0,8576 · **GCN 0,8434** · **GAT 0,8403** · Linear SVM 0,8102 · GINE 0,8096 · GIN 0,7940. So với early stopping: GCN +0,012, GAT +0,026, GINE +0,011, GIN −0,002, XGBoost +0,023.
- **XAI GNN baseline** ([results/xai-gnn/leaderboard_v2.md](results/xai-gnn/leaderboard_v2.md)), Pareto front khi xét bốn baseline: GINE, GCN, GAT. T1 ΔC: GINE 0,128, GIN 0,089, GCN 0,027, GAT 0,004. T2 ΔC: GAT 0,471, GCN 0,384, GINE 0,338, GIN 0,252. T1 κ@3 cao nhất GCN 0,282; T2 κ@10 cao nhất GCN 0,145. Đã chạy lại [meta-evaluation](results/xai-gnn/metric-analysis.md) với sáu GNN theo công thức mới.
- **Theo tầng kích thước** (`results/size-shortcut/`, ngưỡng 1k node ≈ `packed_stub`; PR-AUC của trung bình hạng 3 seed): trên app ≥ 1k node (663 APK, 209 malware) RF 0,634 · XGBoost 0,592 · GCN 0,518 · GAT 0,503 · GINE 0,503 · SVM 0,449 · GIN 0,443; chỉ dùng kích thước 0,347. Trên app nhỏ mọi mô hình đạt 0,945–0,988. XAI trên app lớn sụp ở mọi GNN: T1 ΔC ≤ 0,041, T2 κ@10 ≤ 0,040 (app nhỏ: GINE T1 ΔC 0,424, GCN T2 κ@10 0,439).
- **ConceptGINE theo công thức epoch cố định** (11/12/2026, roots thêm `$C/concept-fixed-s{13,42,2026}/v1/apkdetect`, `--pair concept_gine=gine concept_gine=gcn concept_gine=gat`). Detection PR-AUC 0,8066 ± 0,0030: so GINE −0,003 [−0,021; +0,013], so GCN −0,037 [−0,056; −0,019], so GAT −0,034 [−0,054; −0,015]; không đạt non-inferiority (δ = 0,01) với cặp nào. XAI test vượt mọi baseline ở cả 4 metric chính: T1 ΔC 0,572, T2 ΔC 0,747, T1 κ@3 0,699, T2 κ@10 0,227 (so GINE +0,445 / +0,409 / +0,482 / +0,144, mọi CI không chứa 0). Trên app ≥ 1k node: giải thích vẫn tốt (T1 ΔC 0,557, T2 ΔC 0,868, T1 κ@3 0,629, T2 κ@10 0,230; baseline ≤ 0,041 / 0,381 / 0,223 / 0,040) nhưng PR-AUC chỉ 0,443 (GCN 0,518, RF 0,634). Đây đúng là khoảng trống ConceptGINE-PG nhắm tới.
- Thời gian thực tế (T4, không deterministic): một epoch GCN 107–112 s, GIN 125–130 s, GAT 139–145 s, GINE 178–183 s; mỗi kernel 4 job + XAI validation và test mất 3,1 h, gồm 42 phút dựng cache. Mỗi run có 16 thư mục `checkpoints/epochs/epoch_XX/` đầy đủ.

## Phát hiện 10/12/2026: shortcut APK bị pack

Chi tiết ở [docs/research/packing-shortcut.md](docs/research/packing-shortcut.md) (số liệu trong đó lấy từ run early stopping); số liệu theo công thức mới ở mục trên. Riêng `−log(nodes)` đạt AUC 0,931 trên validation và PR-AUC test 0,747; 93 % malware validation là APK bị pack.

## ConceptGINE-PG (thu 12/12/2026)

| Vai trò | Exact ref | Trạng thái | Ghi chú |
| --- | --- | --- | --- |
| ConceptGINE-PG epoch cố định, seed 13/42/2026 (chạy lại sau lỗi Group DRO) | `fuocs2k6/apkdetect-conceptpg-fixed-onyx-bay/1` | COMPLETE | Thu về `$C/conceptpg-fixed/v1/apkdetect`. Code overlay `f00c406a95c5`. |

Cả 3 seed 13, 42, 2026 có checkpoint cuối và đủ 16 checkpoint epoch kèm metadata và training state (51 bộ trọng số, đã nạp thử trên CPU). Mỗi seed có 9.855 predictions, XAI validation 584 APK và test 903 APK khớp predictions theo SHA-256, nhãn và năm. Tất cả returncode huấn luyện và XAI bằng 0. Huấn luyện mất 110–111 phút mỗi seed theo tổng thời gian epoch.

**Kết luận:** PG chưa đạt tiêu chí nghiên cứu. Trên toàn test, PR-AUC 0,8182 ± 0,0072, non-inferior với GINE (+0,0086 [−0,0089; +0,0253]) và ConceptGINE (+0,0115 [−0,0048; +0,0294]). So với GCN, ΔPR-AUC −0,0252 [−0,0468; −0,0044], trượt biên −0,01. PG vào Pareto front toàn test. So với ConceptGINE, T1 ΔC tăng 0,0331, T1 κ@3 tăng 0,0802, T2 κ@10 tăng 0,0278 và T2 ΔC giảm 0,2959 với Grad×Input (CI 95 % của cả bốn hiệu đều nằm về một phía của 0). [Detection](results/DETECTION.md) · [XAI](results/xai-gnn/leaderboard_v2.md)

Theo quy tắc `packed_stub`, tầng có mã gồm 661 APK (209 malware). PR-AUC PG 0,4441, GCN 0,4885, ConceptGINE 0,4396. Hiệu PG − GCN là −0,0444 [−0,0944; +0,0102], trượt biên −0,01. Hiệu PG − ConceptGINE là +0,0045 [−0,0370; +0,0565]. Trên APK có mã năm 2025, PG đạt 0,5249 và GCN 0,5366. Năm 2026, hai giá trị tương ứng là 0,5804 và 0,6171. Trên tầng có mã, PG và ConceptGINE cùng vào Pareto front của bốn metric XAI. PG có T1 ΔC 0,6040, T2 ΔC 0,4242, T1 κ@3 0,7307 và T2 κ@10 0,2627. ConceptGINE giữ T2 ΔC cao hơn (0,8696). [Bảng theo tầng và năm](results/size-shortcut/conceptpg-packed-stub.txt)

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

GSAT-GINE thuần đã xóa khi QUEUED theo quyết định chủ dự án. [Lịch sử hủy](archive/README.md). GSAT-GINE + SC là đại diện chính trong họ GSAT; kết quả này đánh giá cả quy trình, vì đối chứng GSAT thuần đã dừng.

Lịch thu artifact và benchmark cost nằm ở mục [Nối benchmark](#nối-benchmark-14122026-utc7). G-NAMRFF dừng ở pilot.

Dual-Channel dùng hai nhánh GSAT-GINE và linear global mean trên FCG, kết hợp qua lớp có trọng số theo độ lớn tham số. G-NAMRFF giữ 100 RFF, 5 hạng đa thức Laplacian, chuyển sparse với cùng hướng phép nhân và dùng mean pooling cộng tính. Hai bản đã qua smoke train/nạp checkpoint; G-NAMRFF đã đối chiếu logit bộ lọc và gradient với dense trên đồ thị nhỏ có hướng.

## Việc tiếp theo, theo thứ tự

1. Ưu tiên tăng TPR trên APK có mã, kiểm soát FPR. Chưa khóa trần FPR vận hành. Giữ nguyên kết quả max-F1 hiện tại. Lệnh tái lập bảng là `bash scripts/rebuild_bounded.sh "$K"` và `bash scripts/rebuild_residual.sh "$K"`.
2. Trước khi công bố cost, cần kiểm chứng sigmoid float64 và tái đo cùng phiên. Vòng 2 chưa đo cost. Không suy ra thứ hạng chi phí từ số chiều.
3. Đánh giá [đề xuất vòng tiếp theo](docs/research/bounded-residual-gcn.md) trên train/validation. Giữ báo cáo phân tầng riêng bằng `scripts/report_gnn_strata.py`. Metric bổ sung theo mục 2.5 giao thức vẫn là đề xuất.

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

Chẩn đoán B2 ngày 15/12 ghi ở [bài học 30](LESSON.md). Giữ ngưỡng max-F1 validation cho kết quả chính.

Ưu tiên tăng TPR, đặc biệt trên APK có mã. Chưa chốt mức FPR vận hành. [Phân tích ngưỡng B2](results/bounded-16/tpr-budget.csv) có 90 dòng, đối chiếu đúng TP/FP/TN/FN max-F1 ở cả ba seed và ba nhóm test. Tái lập bằng `PYTHONPATH=src python scripts/report_tpr_budget.py "$K/xai-v2-collected/bounded-gcn_res64_s02/v1/apkdetect/gcn_res64_s02" --output results/bounded-16/tpr-budget.csv`. Giữ nguyên ngưỡng benchmark. Xem bài học 31.
