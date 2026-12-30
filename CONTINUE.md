# Bàn giao apkdetect

Cập nhật 30/12/2026 (UTC+7), nhánh `experiment/apk-explainability`, Conda env `apk`.

Đọc trước: [CONTEXT.md](CONTEXT.md) · [Giao thức XAI v2 cho GNN](docs/RESEARCH_GAP_AND_XAI_V2.md) · [LESSON.md](LESSON.md) · [LESSON_OP.md](LESSON_OP.md) · [Khảo cứu metric](docs/research/gnn-xai-evaluation.md) · [Khảo cứu baseline giải thích](docs/research/gnn-explainable-baselines.md).

## 30/12/2026 — bản lưu đầy đủ

[Release artifacts](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/artifacts-2026-12-30) chứa mọi file từng ở `ORICO/apkdetect` ngoài trọng số đã có trong release checkpoint: báo cáo XAI, prediction, notebook, biên nhận, log, collector và dataset đã xử lý. 14.180 tệp trọng số và metadata trên đĩa đều có trong release checkpoint theo SHA-256. Trên máy mới, làm theo [hướng dẫn khôi phục](docs/RESTORE.md) rồi đặt `K=<thư mục khôi phục>/kaggle`. Hai archive APK gốc `test-2024-malware` và `test-2026-malware` trên Drive đã trả về 404, chỉ tải lại được từ AndroZoo.

Kiểm chứng bằng clone mới, env mới, dữ liệu gắn ở `/mnt/kaggle` chỉ đọc, che ORICO, `~/project` và `~/.local/bin` (`bwrap`): 75/75 test đạt, `audit_fixed_artifacts.py` báo 2.244/2.244 checkpoint, 264/264 XAI cuối, 1.800/1.800 XAI trung gian. Late B2, HardCons-18, Transfer-17, Node-17 và locked-17 dựng lại trùng bản đã commit. FPR-17, bounded-16 và residual-16 đã dựng lại trọn vẹn ở đường dẫn gốc. FPR-17 từng lỗi khi đổi đường dẫn, đã sửa bằng `scripts/run_artifact_audit.py` và qua bước kiểm toán ở đường dẫn mới. Hai file `detection.json` của vòng 16 có cận CI lệch tối đa 1,1e-15. Chưa thử khôi phục toàn bộ release trong một lượt; đã khôi phục thử 715 file, giống bản gốc từng byte. Chủ dự án quyết định xóa bản local trên máy nghiên cứu (30/12/2026).

## 24/12/2026 — mất account Kaggle

Không có kernel nào cần chạy lại. Các kernel COMPLETE trên account đã mất (annhannh331, annhtnt, catbaochau, dinhan25, fuocs2k6, hango2011, khanhmay0304,
nguyenminhtran060113, odixe0502, outlookcheck, takids1909, tamnp2807) đều có thư mục thu ở `$K/xai-v2-collected/` hoặc `archive/xai-ml-v2/` trên ORICO.
Lần kiểm này chỉ đối chiếu sự tồn tại của thư mục, không băm lại file. Output gốc trên Kaggle không còn, nên ORICO và Release là nguồn duy nhất.
Dataset nguồn của `minhgia2026` vẫn thuộc account còn dùng được. Không giao job mới cho các account trên.

## Bàn giao 20/12/2026

K=/run/media/odixe/ORICO/apkdetect/kaggle.

### Bản lưu checkpoint GitHub Releases

Tag `checkpoints-2026-12-20` lưu 13 ZIP, 4.941 thư mục checkpoint và 14.264 tệp. Mỗi thư mục có trọng số và metadata, 4.382 thư mục có `training_state.pt`. Số thư mục bao gồm các bản sao lịch sử và staging. Lọc chỉ mục theo model, seed, epoch và exact ref. ZIP giữ đường dẫn nguồn và checksum từng tệp. Bản tag trỏ đến commit `470a41f` của nhánh nghiên cứu đã có trên GitHub. [Release và hướng dẫn](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/checkpoints-2026-12-20) · [Chỉ mục CSV](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/download/checkpoints-2026-12-20/CHECKPOINT_INDEX.csv).

Đã công bố dưới dạng prerelease. Đã đối chiếu SHA-256 của cả 18 asset với GitHub và kiểm tra đường dẫn của 4.941 dòng chỉ mục trong ZIP. Kiểm toán sau công bố đối chiếu 160 phiên bản Kaggle, gồm 139 exact ref trong `archive/`. Có 122 phiên bản có trọng số trong release và 4.350 tệp trọng số khác nhau theo SHA-256. Ba lượt ConceptGINE-PG ban đầu chỉ có các epoch trước lỗi NaN. Các lượt early stopping giữ checkpoint được chọn theo giao thức cũ. Hai notebook G-NAMRFF fixed chỉ có staging và chưa có biên nhận phiên bản xác minh được. [Chỉ mục theo round và lượt](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/download/checkpoints-2026-12-20/RUN_INDEX.csv) · [Kiểm kê Kaggle](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/download/checkpoints-2026-12-20/KAGGLE_COVERAGE.csv).

### Late B2 · hoàn tất 20/12/2026

[Kết quả](archive/results/late-b2-20/README.md) · [6 lượt](archive/results/late-b2-20/jobs.csv). Kernel `hiulhuy/apkdetect-silver-orchard/1` COMPLETE. Job apkdetect-resume20-pull kết thúc exit 0, LATE20_REPORT_OK trong `~/.codex/long-jobs/apkdetect-resume20-pull.log`. Artifact ở `$K/xai-v2-collected/resume20-silver-orchard/v1/apkdetect`, staging ở `$K/resume-b2-20/`. [Ba bản cũ đã hủy](archive/late-b2-20.md). Kiểm tra lại LATE20_AUDIT_OK, 102 checkpoint, 96 training_state.pt, 6 báo cáo validation đủ 584 APK. Tái lập bằng `PYTHONPATH=src:scripts python scripts/report_late_b2.py "$K"`.

Giữ B2. Late B2 đạt biên PR-AUC nhưng giảm T2 ΔC và T2 κ@10 so với B2, không tăng recall tại trần 1/3/5%. Dừng ở validation, không chấm bù test hay gửi lại.

[Lịch sử các vòng đã thu](archive/research/handoff-17-18.md) lưu exact ref, artifact, lệnh tái lập và bàn giao slide.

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
| Thu Kaggle | `.agents/skills/apkdetect-kaggle-push/scripts/kaggle.sh collect <tên>` (thu cả `CANCEL_ACKNOWLEDGED`) → `/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected/<tên>/v<n>/` |
| Chấm bù XAI cho seed có checkpoint | `scripts/stage_xai_rescore.py --code-from <notebook huấn luyện> --run model:seed:<seed_dir> ...` (notebook + dataset `<slug>-runs`; quy trình ở skill `apkdetect-resume`) |
| Chẩn đoán shortcut kích thước / pack | `scripts/analyze_size_shortcut.py {stats,detection,xai}` (local) |
| **Công thức epoch cố định (mọi GNN)** | `src/android_models/training/fast_gnn.py` + `configs/models/fixed_epoch.yaml` (16 epoch, AdamW 1e-3/1e-4, cosine về 0, clip 2.0, batch 50k node/200k cạnh, xáo trộn mới mỗi epoch, checkpoint epoch cuối, validation chỉ dùng để khóa ngưỡng; checkpoint đầy đủ mỗi epoch ở `checkpoints/epochs/epoch_XX/` gồm `checkpoint.safetensors`, `checkpoint.json` (nạp được bằng `load_trained_gnn`/`explain_v2`) và `training_state.pt` (optimizer, scheduler, scaler, RNG); chạy tiếp từ một epoch bằng override `resume_from=<thư mục epoch>`, trùng từng bit với lượt chạy liền mạch; chỉ để phân tích/khôi phục, không dùng để chọn) |
| Cache FCG lossless | `src/android_models/features/graph_cache.py`, `scripts/build_graph_cache.py` (khoảng 15 GiB, dựng trong `/tmp` của mỗi kernel, kiểm tra bit-exact) |
| Chạy job trên T4 ×2 | `scripts/train_fixed_gnn.py --jobs kind:seed[:k=v;k=v] --xai-splits validation test` |
| Dựng notebook Kaggle | `scripts/stage_fixed_epoch_kernel.py --id owner/slug --title ... --jobs ... --out <staging>` (nhúng toàn bộ `src/`, khoảng 117 KB) |
| Notebook CPU baseline ML (dựng lại ma trận, khóa hash) | `scripts/stage_classical_kernel.py --id owner/slug --title ... --model xgboost --seeds <seed> --out <staging>`, chạy `scripts/train_classical_fixed.py` |
| Stage seed mới từ notebook có sẵn | `python scripts/stage_seed_notebook.py <src> <dst> <owner/slug> "<Title>"` (sao notebook, chỉ giữ seed 2026, kiểm tra title sinh đúng slug) |
