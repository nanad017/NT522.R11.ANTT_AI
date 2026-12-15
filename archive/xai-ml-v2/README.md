# XAI v2 trên ML truyền thống (đã dừng 08/12/2026)

Từ 08/12/2026 dự án chỉ đánh giá khả năng giải thích của GNN; Linear SVM, Random Forest và XGBoost chỉ còn là baseline detection (`scripts/rank_detection.py`). Thư mục này giữ nguyên trạng mã XAI v2 có nhánh ML tại thời điểm dừng, để truy vết. Mã không còn chạy trực tiếp với `src/` hiện tại, vì `evaluate_tier2_ml` và `prepare_ml_explainer` đã bị gỡ khỏi `android_models.xai`.

| File | Nội dung |
| --- | --- |
| `explain_v2.py` | Chấm Tier 1 và Tier 2 cho cả ML (Linear contribution, TreeSHAP, tree-path) và GNN |
| `run_xai_v2_kaggle.py` | Launcher Kaggle với chế độ CPU cho ML |
| `tier2_native.py` | Tier 2 cho feature ML và node GNN |
| `test_xai_v2.py` | Test kèm `test_tier2_ml_end_to_end_all_three_models` |

Kết quả đã thu (9 báo cáo test, 3 mô hình × 3 seed) nằm ở `/run/media/odixe/ORICO/apkdetect/archive/xai-ml-v2/`. Ref Kaggle: `dinhan25/apkdetect-xai-v2-quiet-lattice/1`, `annhannh331/apkdetect-xai-v2-silver-ridge/1`, `emtrangtri/apkdetect-xai-v2-coral-brook/1`.

Lý do dừng: concept bảo mật gần như không tác động tới dự đoán ML (|Δp| 0,000–0,004); XGBoost có 87 % APK không có attribution concept; Linear SVM huấn luyện tất định nên độ ổn định giữa seed bằng 1 một cách tầm thường. Chi tiết ở [LESSON.md](../../LESSON.md).
