# Kết quả early stopping (trước 10/12/2026)

Bảng và phân tích ở thư mục này dựng từ các run chọn checkpoint theo PR-AUC validation (early stopping), cùng MBFT và ConceptGINE huấn luyện theo cách đó. Bị thay bởi công thức epoch cố định (quyết định của chủ dự án 10/12/2026, xem `LESSON.md` bài học 6, 8 và 9). Giữ lại để truy vết bằng chứng đã dẫn tới ConceptGINE-PG và quyết định bỏ MBFT.

## Kết quả (bản cũ)

Lệnh tái lập (`C=/run/media/odixe/ORICO/apkdetect/kaggle/xai-v2-collected`): roots/predictions = `experiments` (trừ `xgboost`, dùng thư mục symlink) + `$C/xgb-fixed-s{13,42,2026}/v1/apkdetect` + `$C/train-{mbft-gcn,mbft-gcn-s2026,mbft-gine,mbft-gine-s2026,mbft-gat,mbft-gat-s2026,concept-gine}/v1/apkdetect`; reports = `$C/baseline-gpu-gnn/v1/apkdetect/xai-v2-gpu` + `xai_v2/` của từng thư mục trên. Không đưa `train-concept-gine-s2026` vào để tránh trùng seed.

- **Detection** ([results/DETECTION.md](../../results/DETECTION.md)), 33 run đủ 3 seed. PR-AUC test: GCN 0,8319 · **ConceptGINE 0,8218** · GAT 0,8144 · GINE 0,7989 · GIN 0,7957 · MBFT-GAT 0,7874 · MBFT-GCN 0,7836 · MBFT-GINE 0,7634.
  - Non-inferiority (δ = 0,01): MBFT-GCN −0,048 [−0,065; −0,030], MBFT-GINE −0,035 [−0,057; −0,013], MBFT-GAT −0,027 [−0,041; −0,012] đều **không đạt**. ConceptGINE vs GINE +0,023 [+0,006; +0,040] đạt; vs GAT +0,007 [−0,007; +0,022] đạt; **vs GCN −0,010 [−0,024; +0,004] chưa loại được kém hơn** (chạy riêng, chưa nằm trong `DETECTION.md`).
- **XAI GNN** ([results/xai-gnn/leaderboard_v2.md](../../results/xai-gnn/leaderboard_v2.md)). Pareto front (đủ 3 seed): MBFT-GCN, MBFT-GINE, GAT, GCN. MBFT-GAT và ConceptGINE chỉ có test XAI seed 13, 2026 nên chưa xếp hạng.
  - MBFT (cả 3 backbone): T1 ΔC tăng (+0,04 đến +0,20) nhưng T2 ΔC giảm mạnh (−0,15 đến −0,32); T1 κ@3 tăng với GINE/GAT, giảm với GCN.
  - ConceptGINE (2 seed, so với GINE): T1 ΔC +0,566, T2 ΔC +0,447, T1 κ@3 +0,172, T2 κ@10 +0,107, mọi CI không chứa 0. Gate nội tại cho T2 ΔC 0,814. T1 κ@3 = 0,227 vẫn thấp hơn GCN (0,426).
- **Meta-evaluation chạy lại** trên 8 mô hình ([metric-analysis.md](../../results/xai-gnn/metric-analysis.md)): bộ metric chính giữ nguyên. η²: T1 ΔC 0,96, T2 ΔC 0,87, T1 κ@3 0,82 (τ-b 0,70), T2 κ@10 0,68; Tier 1 và Tier 2 vẫn độc lập (ρ ≈ 0). Sec-Enrich tăng lên 0,84 chủ yếu nhờ ConceptGINE.
- `scripts/train_xai_gnn.py` giải phóng bộ nhớ CUDA trước khi gọi `explain_v2.py`; `pytest tests`: 27 pass.


## Shortcut APK bị pack trên run cũ

Chi tiết ở [docs/research/packing-shortcut.md](../../docs/research/packing-shortcut.md); số liệu ở `results/size-shortcut/` (tái lập bằng `scripts/analyze_size_shortcut.py`, chạy local khoảng 2 phút).

- Riêng `−log(nodes)` đạt AUC 0,931 trên validation, 0,92–0,95 cho test 2023–2024 và PR-AUC test toàn cohort 0,747. Đồ thị dưới 1k node là stub của APK bị pack (ví dụ `1d8a70d1…`: APK 31 MB, 7 class dex, 17 thư viện native).
- Trên app ≥ 5k node (619 APK, 186 malware), PR-AUC: RF 0,575 · GCN 0,498 · ConceptGINE 0,488 · GINE 0,417 · MBFT 0,32–0,39. Năm 2025–2026 mọi mô hình về gần mức ngẫu nhiên.
- XAI trên app lớn: ConceptGINE dẫn đầu T1 ΔC (0,639), T2 ΔC (0,853) và T2 κ@10 (0,185), nhưng yếu T1 κ@3 (0,151; GCN 0,276, MBFT-GINE 0,433).
