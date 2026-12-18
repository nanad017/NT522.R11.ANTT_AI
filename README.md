# Android Malware Detection on a Temporal Dataset

Dự án đánh giá phát hiện malware Android và giải thích GNN trên AndroZoo 10k theo thời gian. [Bối cảnh](CONTEXT.md) · [Hướng nghiên cứu](docs/research/directions.md) · [Bàn giao](CONTINUE.md).

## Phạm vi hiện có

- [Detection](results/locked-17/DETECTION.md) có 24 mô hình và [XAI v2](results/locked-17/leaderboard_v2.md) có 21 GNN, mỗi mô hình ba seed 13, 42 và 2026. ML truyền thống chỉ là baseline detection.
- 9.855 APK hợp lệ gồm 8.368 train (2019–2021), 584 validation (2022) và 903 test (2023–2026). Giữ nguyên split theo SHA-256.
- B2 là đối chứng hiện tại. [Node-17](docs/research/node-17.md) được đánh giá riêng trên validation.

## Kết quả kiểm chứng

**Giữ B2 làm mốc phát hiện.** Trên [903 APK test](results/locked-17/README.md), Hard Consistent cải thiện cả bốn metric XAI nhưng PR-AUC giảm từ 0,8534 xuống 0,8167. Ở max-F1, FPR tăng từ 1,78% lên 3,83% và chưa có bằng chứng recall tăng. Hard Consistent đứng thứ 10/24 về detection và đạt top 3 ở hai trong bốn metric XAI.

## Cơ sở lựa chọn trên validation

Đã so [12 cấu hình ở epoch 16](results/fpr-17/final/leaderboard_v2.md) trên 584 APK validation. Hard Consistent kết hợp GCN có nhánh concept giới hạn, xếp hạng mẫu âm khó và nhất quán node. PR-AUC đạt 0,9774 so với 0,9811 của B2, trong biên không thua kém 0,01. [Bốn chỉ số XAI](results/fpr-17/final/paired-xai-vs-b2.csv) tăng trên toàn tập và nhóm có mã. Tại FPR toàn tập 3%, recall trên 21 malware có mã tăng từ 14,29% lên 17,46%. CI 95% cho chênh lệch là [−3,17, +9,52] điểm phần trăm, chưa đủ để kết luận recall tăng.

[Phương pháp và ngưỡng đã khóa](results/locked-17/lock.json). [Thiết kế, đối chứng và giới hạn](docs/research/fpr-17.md) · [Cost validation của 12 cấu hình](results/cost-17/README.md). Latency và RAM được báo riêng, không tham gia xếp hạng.

[Transfer-17](docs/research/transfer-17.md) đã kiểm toán [75 lượt validation](results/transfer-17/README.md) trên GCN, GAT, GIN, GINE và GraphSAGE. Phạt nhất quán node tăng XAI trên GAT và GraphSAGE, làm giảm XAI trên GIN và GINE. GAT Hard Consistent tăng cả bốn chỉ số XAI và đạt biên PR-AUC so với GAT, nhưng recall có mã giảm. Chưa mở test.

## Tải artifact dung lượng lớn

GitHub không chứa dataset đã xử lý và artifact experiment. Xem liên kết Google Drive trong hai file sau.

- `data/processed/DRIVE_LINK.md`: feature, graph và metadata processed.
- `experiments/DRIVE_LINK.md`: checkpoint, log, metric, prediction và figure.

Sau khi tải, giải nén vào đúng hai thư mục tương ứng trước khi chạy train/test
hoặc kiểm tra checksum.

## Cấu trúc

```text
configs/                 cấu hình model
data/raw/                metadata để tìm/tải lại dữ liệu gốc
data/processed/          feature và graph theo train/validation/test
src/datasets/            đọc dataset và preprocessing
src/models/              facade theo từng model
src/android_models/      implementation train/evaluate dùng thực tế
src/android_pipeline/    pipeline trích xuất APK
src/engine/              train/validation/test/checkpoint
src/utils/               metric, seed, registry và quality
src/android_models/xai/  chấm XAI v2 trên GNN
scripts/                  entry point thực thi
experiments/              checkpoint, log, metric, figure theo model/seed
results/                  bảng tổng hợp và so sánh
tests/                    kiểm thử
docs/                     giao thức và tài liệu thiết kế
```

## Kiểm tra và tái lập

Xem [hướng dẫn mô hình](docs/MODELING_QUICKSTART.md) và [giao thức](docs/EVALUATION_PROTOCOL.md). Chạy kiểm tra nhẹ trong Conda apk. Huấn luyện và benchmark GNN trên Kaggle private T4 ×2. Xem [lịch sử nghiên cứu](archive/research/README.md) để tra cứu cấu hình đã dừng.

## Dataset gốc

Không cần tải APK gốc để đọc kết quả hoặc chạy lại model trên feature đã trích
xuất. Khi cần trích xuất lại, dùng `data/raw/source-archives.csv`,
`source-checksums.sha256`, `final-manifest.csv` và hướng dẫn trong
`data/raw/download-instructions.md`. Repository không chứa credential tải dữ liệu.
