# Android Malware Detection on a Temporal Dataset

Dự án đánh giá phát hiện malware Android và giải thích GNN trên AndroZoo 10k theo thời gian. [Bối cảnh](CONTEXT.md) · [Hướng nghiên cứu](docs/research/directions.md) · [Bàn giao](CONTINUE.md).

## Kết quả và giao thức

Dùng split cố định theo SHA-256 với 9.855 APK hợp lệ gồm 8.368 train (2019–2021), 584 validation (2022) và 903 test (2023–2026). Các GNN dùng seed 13, 42 và 2026. ML truyền thống chỉ tham gia bảng detection. [Giao thức đánh giá](docs/EVALUATION_PROTOCOL.md) · [XAI v2](docs/RESEARCH_GAP_AND_XAI_V2.md).

**B2 (CoRe-GCN, α = 0,20) là mô hình tham chiếu.** Trên test, PR-AUC là 0,8534, recall 49,44% và FPR 1,78% với ngưỡng max-F1 khóa từ validation. Hai lượt Hard Consistent đã khóa trên B2 và GAT giảm PR-AUC. Late B2 giữ biên PR-AUC trên validation nhưng giảm XAI tầng node. [Detection](results/locked-17/DETECTION.md) · [XAI](results/locked-17/leaderboard_v2.md) · [Lịch sử thử nghiệm](archive/research/README.md).

## Cấu trúc và tái lập

| Vị trí | Nội dung |
|---|---|
| `src/android_models/`, `src/android_pipeline/` | Huấn luyện, đánh giá, XAI và trích xuất APK |
| `configs/`, `scripts/`, `notebooks/`, `tests/` | Cấu hình, lệnh thực thi, notebook và kiểm thử |
| `docs/`, `report/` | Giao thức, hướng dẫn và nội dung báo cáo môn học |
| `data/`, `experiments/` | Metadata và chỉ dẫn truy cập dữ liệu, checkpoint |
| `results/` | Benchmark chung và đối chứng còn được dùng |
| `archive/research/`, `archive/results/` | Thiết kế và kết quả của các hướng đã khép lại |

Chạy tác vụ nhẹ trong Conda `apk`. Huấn luyện và benchmark GNN trên Kaggle private T4 ×2. Dữ liệu nặng và checkpoint lưu ngoài Git. [Dựng lại trên máy khác](docs/RESTORE.md) · [Cấu trúc chi tiết](docs/REPOSITORY_LAYOUT.md) · [Tái lập mô hình](docs/MODELING_QUICKSTART.md) · [Dữ liệu xử lý](data/processed/DRIVE_LINK.md) · [Checkpoint](experiments/DRIVE_LINK.md).

## Dataset gốc

Không cần tải APK gốc để đọc kết quả hoặc chạy lại model trên feature đã trích
xuất. Khi cần trích xuất lại, dùng `data/raw/source-archives.csv`,
`source-checksums.sha256`, `final-manifest.csv` và hướng dẫn trong
`data/raw/download-instructions.md`. Repository không chứa credential tải dữ liệu.
