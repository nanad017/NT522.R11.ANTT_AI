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

Vòng 17 lưu so sánh validation tại `results/fpr-17/final/`, danh sách epoch thiếu ban đầu tại `results/{node,fpr}-17/missing-validation.csv` và khóa kiểm chứng tại `results/locked-17/lock.json`. Dữ liệu nặng và biên nhận nằm trên ORICO. Các thư mục `repair17-<model>` trong collector chỉ bổ sung validation. `locked17-cedar-bay` lưu kiểm chứng test riêng. Hai lượt cost dùng hai thư mục khác nhau để tránh gộp số đo khác host.
