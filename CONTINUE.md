# Bàn giao apkdetect

Chốt ngày 06/12/2026 lúc 22:52 (UTC+7), trên nhánh `experiment/apk-explainability` với Conda env `apk`. Xem [bối cảnh](CONTEXT.md), [giao thức XAI](docs/research-kaggle-xai.md) và [kết quả đã xác minh](results/XAI.md).

## Tiến độ

- Đã xác minh 17/21 checkpoint trên cùng 903 APK test. Phần GNN đủ 12 checkpoint, Linear SVM đủ ba seed, Random Forest và XGBoost có seed 13. Kiểm tra lại SHA-256, nhãn, năm, cấu hình chấm, batch hiệu dụng, hash checkpoint và hash predictions. Chạy toàn bộ test local trong env `apk`, 23 test pass.
- Kaggle trả `CANCEL_ACKNOWLEDGED` cho `chuchimnon/apkdetect-xai-marble/1` (seed 42) và `dinhan25/apkdetect-xai-delta/1` (seed 2026). Hai phiên đã xuất Linear SVM trước khi dừng trong bước Random Forest. Đã tải log và sao chép hai JSON hợp lệ vào thư mục kết quả CPU. Còn thiếu Random Forest và XGBoost ở cả hai seed. Bảng xếp hạng chính thức chờ bốn kết quả này.
- Đã dừng công việc của phiên tại bước bàn giao Git. Job local `apkdetect-dynamic-xai-cpu` còn ghi `running` trong state cũ nhưng PID supervisor không còn. Phiên này truy vấn và thu hai output bị hủy trực tiếp theo version, chưa gửi thêm lượt Kaggle.

## Vị trí artifact

Các đường dẫn bên dưới tính từ `/run/media/odixe/ORICO/apkdetect`.

| Nội dung | Phiên hoặc đường dẫn |
| --- | --- |
| Catalog khóa | `ml-fcg-by-split/metadata/catalog.parquet` |
| Checkpoint và predictions | `experiments/` |
| Pilot T4 ×2 | `minhgia2026/apkdetect-t4-latency-pilot/2` · `kaggle/pilot-output-v2/apkdetect/pilot-gpu/run-summary.json` |
| 12 kết quả GNN | `minhgia2026/apkdetect-gnn-xai-temporal-test/1` · `kaggle/official-gpu-output/apkdetect/test-gpu/` |
| 5 kết quả CPU đạt kiểm tra | `kaggle/uniform-kaggle-cpu-output/` |
| Tệp gốc CPU seed 13 | `minhgia2026/apkdetect-xai-cedar/2` · `kaggle/uniform-kaggle-cpu-download-13-v2/apkdetect/test-cpu/run-summary.json` |
| Tệp gốc hai phiên bị hủy | `kaggle/dynamic-xai-download/<owner>/<slug>/<version>/` |
| Danh sách phiên CPU | `kaggle/dynamic-xai-cpu-versions.json` |
| Notebook bàn giao đã xác minh | `kaggle/chuchimnon-handoff-verify/apkdetect-kaggle-handoff.zip` |

Hai file Linear SVM thu từ phiên bị hủy có SHA-256 lần lượt là `3306886e34fbd8e0ce55fc82f024296f256e6d6bdcb097e0ded9acd942024950` (seed 42) và `bad1e6e8e85d4c40e440f62a00ada8c4fc412165a1b48b05cc8673e109f646f6` (seed 2026).

## Phần còn lại

1. Khi nối lại benchmark, chuẩn bị các lượt CPU riêng cho bốn cặp mô hình và seed còn thiếu. Giữ một mask mỗi forward, hai CPU thread và cấu hình chấm trong giao thức. Dùng [guard Kaggle](.agents/skills/apkdetect-kaggle-push/SKILL.md), xác minh slot và ghi đúng version khi Kaggle nhận. Guard đã mở quyền gửi cho `chuchimnon`, `dinhan25`, `annhannh331` và `emtrangtri`. Dùng hai đầu vào private đã chia sẻ, [AndroZoo processed v1](https://www.kaggle.com/datasets/minhgia2026/apkdetect-androzoo-10k-processed/versions/1) và [checkpoint, predictions và source v1](https://www.kaggle.com/datasets/minhgia2026/apkdetect-xai-run-artifacts/versions/1).
2. Khi đủ chín kết quả CPU, chạy [`rank_xai.py`](scripts/rank_xai.py) với catalog, checkpoint, thư mục CPU, thư mục GNN và `--gpu-pilot-report` trong bảng artifact. Xuất `leaderboard.md` và `leaderboard.json` vào `kaggle/dynamic-xai-report/`. Đọc lại cả hai trước khi công bố xếp hạng.
3. Dùng kết quả đầy đủ để hình thành giả thuyết cho GNN mới. Chốt thiết kế, metric chính và ablation trên train/validation. Ghi rõ benchmark baseline đã dùng test lịch sử.
