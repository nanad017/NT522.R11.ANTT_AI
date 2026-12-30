# Reproducibility

Bắt đầu trên máy mới bằng [hướng dẫn khôi phục](RESTORE.md).

1. Kiểm tra checksum nguồn theo `data/raw/source-checksums.sha256` nếu cần tải
   và trích xuất lại APK.
2. Kiểm tra artifact đã xử lý bằng `python scripts/verify_dataset.py
   --full-checksum`.
3. Dùng Python 3.12 và dependency khóa trong `pyproject.toml`/`uv.lock`.
4. Chạy đúng config và seed đã ghi trong `experiments/*/seed_*/logs/run.json`.
5. So sánh prediction/metric mới với file trong thư mục `metrics/`.

Các file cấu hình và catalog dùng đường dẫn tương đối. Metadata tải nguồn không
chứa token, password hoặc OAuth secret.

## Gói Drive đã xác minh

| Gói | Byte | MD5 từ Drive |
| --- | ---: | --- |
| `dataset.tar.gz` | 10.097.066.822 | `69d671e3fd83176fd81d5aa5e29d623c` |
| `android-malware-experiments-20261122.tar.zst` | 31.737.302 | `be45a5140ddaf9ae452d80ec7b9475d2` |

## Dựng lại vocabulary ML

Gói data lưu feature sparse theo tên; vocabulary của baseline ML được dựng lại từ đúng train split. Đặt `APK_DATA` là thư mục `ml-fcg-by-split` đã giải nén và `APK_WORK` là thư mục ghi được.

```bash
python - <<'PYCODE'
import os
from pathlib import Path
from android_models.catalog import load_catalog
from android_models.features.classical import fit_vectorizer, iter_named_records

root = Path(os.environ["APK_DATA"])
rows = load_catalog(root / "metadata/catalog.parquet", artifact_root=root)
train = [row for row in rows if row["split"] == "train" and row["classical_path"]]
fit_vectorizer(iter_named_records(train), Path(os.environ["APK_WORK"]) / "vocabulary")
PYCODE
```

## Kiểm kê và dựng lại kết quả GNN cố định

Chạy trên nhánh nghiên cứu, từ gốc repo với ORICO đã gắn. Các lệnh này chỉ đọc artifact và dựng báo cáo local.

```bash
conda activate apk
K=/run/media/odixe/ORICO/apkdetect/kaggle
python scripts/audit_fixed_artifacts.py "$K"
bash scripts/rebuild_residual.sh "$K"
bash scripts/rebuild_bounded.sh "$K"
```

Kiểm kê trả về mã khác 0 nếu còn thiếu artifact, kể cả khi kernel đang chạy. [Bàn giao](../CONTINUE.md) ghi exact ref và cách phục hồi. Kiểm tra header safetensors không thay cho thử tải lại mô hình. Vòng 2 dùng res32 v2. Vòng 3 lấy test seed 13 của s035 từ bounded-rescore, giữ nguyên dự đoán và checkpoint ở v1. Hai script dựng bảng không gửi notebook.
