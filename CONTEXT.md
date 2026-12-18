# Bối cảnh dự án

`apkdetect` đánh giá phát hiện malware Android và khả năng giải thích của GNN trên AndroZoo 10k. Cohort có 9.855 APK khả dụng với 8.368 train, 584 validation và 903 test theo thời gian. Baseline có checkpoint cho Linear SVM, Random Forest, XGBoost, GCN, GAT, GIN và GINE ở seed 13, 42, 2026.

Khả năng giải thích chỉ đánh giá trên GNN; ML truyền thống chỉ là baseline detection. Mục tiêu hiện tại là GNN mới đạt top 3 detection và XAI. Vẫn đo latency và RAM để tham khảo, tạm bỏ efficiency khỏi tiêu chí chọn và xếp hạng. Bộ baseline GNN cần có cả mô hình mạnh về detection (GCN, GAT, GIN, GINE) lẫn mô hình mạnh về giải thích (GSAT-GINE + Self-Consistency và Dual-Channel GINE). Chọn và điều chỉnh thiết kế trên train/validation; test lịch sử đã dùng cho benchmark baseline.

**Ngày 17/12/2026.** [Các lựa chọn nghiên cứu](docs/research/directions.md) giữ detection và XAI là hai mục tiêu chính ngang nhau, thêm yêu cầu tăng recall khi kiểm soát FPR. B2 (α = 0,20) đạt PR-AUC 0,8534, TPR 49,44% và FPR 1,78% trên test. B3 + sqrt là đối chứng XAI. [Node-17](docs/research/node-17.md) đã đánh giá epoch cuối về nhất quán node trên validation. [FPR-17](docs/research/fpr-17.md) đã so 12 cấu hình validation, sau đó [kiểm chứng Hard Consistent](results/locked-17/README.md). Giữ B2 vì PR-AUC Hard Consistent giảm 0,0367 dù cả bốn chỉ số XAI tốt hơn. Chưa chọn trần FPR vận hành.

Toàn bộ pilot và benchmark chạy trên Kaggle T4 ×2 (GNN) hoặc CPU (huấn luyện ML). Máy local chuẩn bị mã, gửi notebook, thu kết quả và tạo bảng. Hai dataset private `minhgia2026/apkdetect-androzoo-10k-processed` và `minhgia2026/apkdetect-xai-run-artifacts` đã cấp READER cho nhóm tài khoản cộng tác ban đầu. Được dùng mọi tài khoản Kaggle lưu ở local (`~/.kaggle/accounts/`, `~/.kaggle/accounts-veremi/`); tài khoản mới phải được cấp READER trước khi push. Thứ tự ưu tiên ghi ở [CONTINUE.md](CONTINUE.md).

- [Giao thức temporal](docs/EVALUATION_PROTOCOL.md) · [Giao thức XAI v2 cho GNN](docs/RESEARCH_GAP_AND_XAI_V2.md) · [Khảo cứu metric](docs/research/gnn-xai-evaluation.md) · [Khảo cứu baseline giải thích](docs/research/gnn-explainable-baselines.md) · [References](docs/REFERENCES.md)
- [Shortcut APK bị pack và hướng phát triển](docs/research/packing-shortcut.md)
- [Detection (ML + GNN + phương pháp mới)](results/DETECTION.md) · [XAI GNN](results/xai-gnn/leaderboard_v2.md) · [Theo tầng và năm](results/size-shortcut/fixed-16-by-stratum.md) · [Phân tích metric](results/xai-gnn/metric-analysis.md) · [GINE](results/GINE.md)
- [Dữ liệu đã xử lý](data/processed/DRIVE_LINK.md) · [Checkpoint](experiments/DRIVE_LINK.md) · [Lịch sử](archive/README.md)

[TPR và FPR theo năm và trạng thái FCG](results/detection-rates/README.md) dùng ngưỡng max-F1 khóa riêng từng seed trên validation. Malware là lớp dương. TPR chính là recall.

[Bounded GCN](docs/research/bounded-residual-gcn.md) · [Recall-16 đã kiểm toán](docs/research/recall-16.md) · [Detection 24 mô hình](results/locked-17/DETECTION.md) · [XAI 21 GNN](results/locked-17/leaderboard_v2.md) · [Giao thức cost](docs/research/detection-latency.md) · [Hướng đã dừng](archive/research/README.md). [Cost-17](results/cost-17/README.md) đã đo chung 12 cấu hình, 24/36 lượt khớp nhãn, chỉ hai cấu hình đạt cả ba seed. Theo dõi kernel và artifact trong [CONTINUE.md](CONTINUE.md).

[Transfer-17](docs/research/transfer-17.md) đã kiểm toán [75 lượt validation](results/transfer-17/README.md) trên GCN, GAT, GIN, GINE và GraphSAGE. Phạt nhất quán node tăng XAI trên GAT và GraphSAGE, làm giảm XAI trên GIN và GINE. GAT Hard Consistent tăng cả bốn chỉ số XAI và đạt biên PR-AUC so với GAT, nhưng recall có mã giảm. Chưa mở test.
