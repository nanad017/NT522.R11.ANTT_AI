# Bối cảnh dự án

`apkdetect` đánh giá phát hiện malware Android và khả năng giải thích của GNN trên AndroZoo 10k. Cohort có 9.855 APK khả dụng với 8.368 train, 584 validation và 903 test theo thời gian. Baseline có checkpoint cho Linear SVM, Random Forest, XGBoost, GCN, GAT, GIN và GINE ở seed 13, 42, 2026.

Khả năng giải thích chỉ đánh giá trên GNN; ML truyền thống chỉ là baseline detection. Mục tiêu hiện tại là GNN mới đạt top 3 detection và XAI, top 3–4 chi phí suy luận. Bộ baseline GNN cần có cả mô hình mạnh về detection (GCN, GAT, GIN, GINE) lẫn mô hình mạnh về giải thích (GSAT-GINE + Self-Consistency và Dual-Channel GINE). Chọn và điều chỉnh thiết kế trên train/validation; test lịch sử đã dùng cho benchmark baseline.

ConceptGINE và ConceptGINE-PG đã chạy đủ 3 seed theo công thức cố định 16 epoch. ConceptGINE-PG đạt PR-AUC test 0,8182, dưới tiêu chí non-inferiority với GCN (0,8434, δ = 0,01). Xem kết quả và đường dẫn checkpoint trong [CONTINUE.md](CONTINUE.md).

Bảng detection bổ sung p95 latency và peak RSS trên cùng mốc từ đầu vào đã trích xuất đến nhãn, đo CPU batch 1. GSAT-GINE + SC là đại diện họ GSAT. G-NAMRFF được gác sau pilot vì vượt ngân sách một phiên Kaggle. Theo dõi các lượt Kaggle và artifact trong [CONTINUE.md](CONTINUE.md). Đã thử nghiệm GCN với readout bằng chứng theo node, nhánh concept và các bản 48, 32 chiều cùng đối chứng. Mỗi cấu hình chạy ba seed 13, 42, 2026. [Kết quả latency và cost](results/detector-cost/DETECTOR_COST.md) · [Giao thức](docs/research/detection-latency.md) · [Readout bằng chứng](docs/research/fcg-node-evidence.md)

Toàn bộ pilot và benchmark chạy trên Kaggle T4 ×2 (GNN) hoặc CPU (huấn luyện ML). Máy local chuẩn bị mã, gửi notebook, thu kết quả và tạo bảng. Hai dataset private `minhgia2026/apkdetect-androzoo-10k-processed` và `minhgia2026/apkdetect-xai-run-artifacts` đã cấp READER cho nhóm tài khoản cộng tác ban đầu. Được dùng mọi tài khoản Kaggle lưu ở local (`~/.kaggle/accounts/`, `~/.kaggle/accounts-veremi/`); tài khoản mới phải được cấp READER trước khi push. Thứ tự ưu tiên ghi ở [CONTINUE.md](CONTINUE.md).

- [Giao thức temporal](docs/EVALUATION_PROTOCOL.md) · [Giao thức XAI v2 cho GNN](docs/RESEARCH_GAP_AND_XAI_V2.md) · [Khảo cứu metric](docs/research/gnn-xai-evaluation.md) · [Khảo cứu baseline giải thích](docs/research/gnn-explainable-baselines.md) · [References](docs/REFERENCES.md)
- [Shortcut APK bị pack và hướng phát triển](docs/research/packing-shortcut.md)
- [Detection (ML + GNN + phương pháp mới)](results/DETECTION.md) · [XAI GNN](results/xai-gnn/leaderboard_v2.md) · [Theo tầng và năm](results/size-shortcut/fixed-16-by-stratum.md) · [Phân tích metric](results/xai-gnn/metric-analysis.md) · [GINE](results/GINE.md)
- [Dữ liệu đã xử lý](data/processed/DRIVE_LINK.md) · [Checkpoint](experiments/DRIVE_LINK.md) · [Lịch sử](archive/README.md)

[TPR và FPR theo năm và trạng thái FCG](results/detection-rates/README.md) dùng ngưỡng max-F1 khóa riêng từng seed trên validation. Malware là lớp dương. TPR chính là recall.

[Vòng 2 R1–R9](docs/research/residual-gcn.md) giữ mean/max GCN, thử riêng nhánh concept và ranking loss cùng nhóm kích thước, sau đó kết hợp ở 64/48/32 chiều. [Vòng 3 Bounded Residual GCN](docs/research/bounded-residual-gcn.md) điều tiết biên độ nhánh concept (`residual_scale`, `residual_bound`) để giữ PR-AUC ngang GCN trong khi duy trì XAI top 3.

**Cập nhật 16/12/2026.** Vòng 2 đủ 9/9 cấu hình. Vòng 3 có [detection](results/bounded-16/DETECTION.md) đủ 6/6 và [XAI](results/bounded-16/leaderboard_v2.md) đủ 6/6 sau chấm bù. Ưu tiên B2 (α = 0,20), PR-AUC 0,8534, đạt non-inferiority so với GCN. Còn yếu về ổn định node trên APK có mã. [Kế hoạch kiểm chứng](docs/research/bounded-residual-gcn.md) · [Kiểm kê sau phục hồi](CONTINUE.md).
