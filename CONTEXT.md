# Bối cảnh dự án

`apkdetect` đánh giá phát hiện malware Android và khả năng giải thích trên AndroZoo 10k. Cohort có 9.855 APK khả dụng với 8.368 train, 584 validation và 903 test theo thời gian. Baseline có checkpoint cho Linear SVM, Random Forest, XGBoost, GCN, GAT, GIN và GINE ở seed 13, 42, 2026.

Mục tiêu hiện tại là xếp hạng bảy baseline theo hiệu quả phát hiện và độ trung thực của giải thích ở cấp kênh security concept. Sau khi có kết quả, dùng chênh lệch giữa các baseline để hình thành giả thuyết cho GNN mới. Chọn và điều chỉnh thiết kế trên train/validation. Ghi rõ test lịch sử đã được sử dụng cho benchmark baseline.

Toàn bộ lượt pilot và benchmark chạy trên Kaggle, với CPU cho ML truyền thống và T4 ×2 cho GNN. Máy local dùng để chuẩn bị mã, gửi notebook, thu kết quả và tạo bảng tổng hợp.

Tài khoản ưu tiên cho lượt Kaggle mới là `chuchimnon`. Tài khoản cộng tác là `dinhan25`, `annhannh331` và `emtrangtri`. Các phiên đã nhận trên `minhgia2026` tiếp tục được theo dõi và thu đầu ra.

- [Giao thức temporal](docs/EVALUATION_PROTOCOL.md) · [Giao thức XAI và nguồn phương pháp](docs/research-kaggle-xai.md)
- [Baseline detection](results/RESULTS.md) · [Kết quả GINE](results/GINE.md) · [Kết quả XAI](results/XAI.md)
- [Dữ liệu đã xử lý](data/processed/DRIVE_LINK.md) · [Checkpoint](experiments/DRIVE_LINK.md)
