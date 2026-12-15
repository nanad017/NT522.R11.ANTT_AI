# Benchmark XAI v1 (thay thế bởi XAI v2 ngày 07/12/2026)

Giao thức v1 chấm cả ML và GNN bằng grouped feature ablation trên 12 kênh concept, xếp hạng theo tỷ lệ thắng đối chứng ngẫu nhiên. Chẩn đoán ngày 07/12/2026 cho thấy lỗi ngược dấu ở `retention_gap`, `win_rate` nhị phân chưa hiệu chỉnh và điểm ảo cho Linear SVM; giao thức hiện hành là [XAI v2 cho GNN](../../docs/RESEARCH_GAP_AND_XAI_V2.md).

| File | Nội dung |
| --- | --- |
| `research-kaggle-xai.md` | Giao thức v1, nguồn phương pháp, pilot phần cứng Kaggle |
| `XAI-results.md` | Kết quả v1 (17/21 checkpoint, 06/12/2026) |
| `explain.py`, `rank_xai.py`, `run_xai_kaggle.py` | Mã chấm, xếp hạng và launcher v1 |
| `test_xai_mask_batch.py` | Test batch mask của v1 |

Digest gói Drive và lệnh dựng vocabulary ML đã chuyển sang [docs/REPRODUCIBILITY.md](../../docs/REPRODUCIBILITY.md). Đầu ra v1 trên ORICO: `/run/media/odixe/ORICO/apkdetect/kaggle/` (các thư mục `xai-cpu-*`, `uniform-*`, `dynamic-xai-*`, `official-gpu-*`).
