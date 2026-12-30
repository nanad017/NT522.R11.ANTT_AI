# Repository layout

`src/android_models` và `src/android_pipeline` là implementation được giữ lại để
các run có thể tái lập. Các package `src/models`, `src/datasets`, `src/engine` và
`src/utils` cung cấp giao diện theo cấu trúc báo cáo, không sao chép logic train
lần thứ hai.

`data/processed/<split>/<year>/<label>/<sha256>` là bản sao vật lý của artifact
đã trích xuất. Catalog dùng đường dẫn tương đối nên toàn bộ repository có thể di
chuyển sang máy khác. `metadata/{train,validation,test}.csv` liệt kê chính xác APK
thuộc từng split.

Các run local cũ nằm ở `experiments/<model>/seed_<seed>`. Run Kaggle đặt tại `$K/xai-v2-collected/<collector>/v<version>/apkdetect`. Xem [bàn giao](../CONTINUE.md) để lấy K, collector và đường dẫn chấm bù. Mỗi run GNN mới giữ checkpoint cuối và `checkpoints/epochs/epoch_XX/` trong thư mục model/seed. Báo cáo giải thích nằm ở `xai_v2/` hoặc thư mục epoch tương ứng.

Để lấy checkpoint từ bản lưu GitHub, lọc `CHECKPOINT_INDEX.csv` theo `model`, `seed`, `epoch` hoặc `kaggle_ref`. Tải ZIP trong cột `asset` và giải nén thư mục trong cột `path`. Giữ trọng số cạnh `checkpoint.json` để dựng lại mô hình. [GitHub Releases](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/checkpoints-2026-12-20).

`RUN_INDEX.csv` liệt kê epoch đã lưu theo từng round, lượt và nguồn. `KAGGLE_COVERAGE.csv` tra tình trạng artifact theo phiên bản notebook, kể cả các ref trong `archive/`. [Chỉ mục lượt chạy](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/download/checkpoints-2026-12-20/RUN_INDEX.csv) · [Kiểm kê Kaggle](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/download/checkpoints-2026-12-20/KAGGLE_COVERAGE.csv).

Vòng 17 lưu so sánh validation tại `archive/results/fpr-17/final/`, danh sách epoch thiếu ban đầu tại `archive/results/{node,fpr}-17/missing-validation.csv` và khóa kiểm chứng tại `results/locked-17/lock.json`. Dữ liệu nặng và biên nhận nằm trên ORICO. Các thư mục `repair17-<model>` trong collector chỉ bổ sung validation. `locked17-cedar-bay` lưu kiểm chứng test riêng. Hai lượt cost dùng hai thư mục khác nhau để tránh gộp số đo khác host.

`archive/research/` giữ giao thức và quyết định của các vòng đã khép lại. `archive/results/` giữ bảng, manifest và khóa đánh giá tương ứng. `results/` giữ benchmark chung, phân tích nhóm và các đối chứng dùng tiếp. Các script tái lập vẫn nằm trong `scripts/`. Đường dẫn artifact nặng và collector ngoài Git giữ theo exact ref trong [lịch sử](../archive/research/README.md).
