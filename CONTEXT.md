# Bối cảnh dự án

`apkdetect` đánh giá phát hiện malware Android và khả năng giải thích GNN trên AndroZoo 10k. Cohort khóa theo thời gian gồm 8.368 train, 584 validation và 903 test. Dùng seed 13, 42 và 2026. ML truyền thống chỉ làm baseline detection. [Giao thức temporal](docs/EVALUATION_PROTOCOL.md) · [XAI v2](docs/RESEARCH_GAP_AND_XAI_V2.md).

**B2 (CoRe-GCN, α = 0,20) là đối chứng chính.** Test với ngưỡng max-F1 khóa trên validation cho PR-AUC 0,8534, recall 49,44% và FPR 1,78%. Detection và XAI có trọng số ngang nhau khi chọn phương pháp. Theo dõi recall tại FPR tương đương, đặc biệt trên APK có mã. Latency và RAM dùng tham khảo. [Hướng nghiên cứu](docs/research/directions.md) · [Detection](results/locked-17/DETECTION.md) · [XAI](results/locked-17/leaderboard_v2.md).

Hai lượt Hard Consistent đã khóa trên B2 và GAT đều trượt biên PR-AUC trên test. GraphSAGE consistency cho kết quả tốt trên toàn validation nhưng giảm cả bốn chỉ số XAI so với B2 ở nhóm có mã. Late B2 đạt biên PR-AUC trên validation và giảm cả hai chỉ số XAI tầng node. [Các hướng đã khép lại](archive/research/README.md).

Huấn luyện và benchmark GNN chạy trên Kaggle private T4 ×2. Tác vụ nhẹ chạy trong Conda `apk`. Giữ checkpoint đầy đủ từng epoch. Dataset và artifact nặng nằm trên ORICO hoặc Kaggle private. Tài khoản gửi cần quyền đọc đúng input private. [Cấu trúc](docs/REPOSITORY_LAYOUT.md) · [Tái lập](docs/MODELING_QUICKSTART.md) · [Trạng thái và đường dẫn artifact](CONTINUE.md).

Bản lưu đầy đủ để dựng lại dự án trên máy khác gồm Git, release checkpoint và [release artifacts](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/artifacts-2026-12-30). Bắt đầu từ [hướng dẫn khôi phục](docs/RESTORE.md).

Tải bản lưu checkpoint ngày 20/12/2026 theo model, seed, epoch hoặc exact ref. [GitHub Releases](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/checkpoints-2026-12-20).
