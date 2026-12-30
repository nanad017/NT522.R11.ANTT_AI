# Processed dataset download

GitHub Release: các tệp `dataset.tar.gz.part-*` trong [artifacts-2026-12-30](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/artifacts-2026-12-30). Chạy `python scripts/restore_release_artifacts.py <đích> --dataset-only` để tải, ghép và kiểm tra MD5.

Google Drive: https://drive.google.com/file/d/1pbTxUeqgLH1Mp7eYyTwoD6eSoxs29x4S/view?usp=sharing

Nội dung tải về cần được giải nén trực tiếp vào `data/processed/`. Cấu trúc và
thống kê dataset được mô tả trong README chính của repository.

Kaggle Dataset private `minhgia2026/apkdetect-androzoo-10k-processed`, phiên bản 1,
chứa manifest đầy đủ và bản đặc trưng đã xử lý. Trong input mount, trỏ `--data`
đến `dataset/ml-fcg-by-split/` dưới thư mục gốc của dataset. [Kaggle Dataset](https://www.kaggle.com/datasets/minhgia2026/apkdetect-androzoo-10k-processed)
