# Kết quả XAI trên AndroZoo 10k

Ngày 06/12/2026 đã xác minh **17/21 checkpoint**. Mỗi checkpoint có đủ 903 APK test, gồm 487 benign và 416 malware. Lượt chấm dùng 12 kênh security concept, top-k 1/3/5 và 10 thứ tự ngẫu nhiên theo APK. [Giao thức và nguồn phương pháp](../docs/research-kaggle-xai.md)

Điểm XAI dưới đây là trung bình tỷ lệ thắng đối chứng ngẫu nhiên của deletion và retention ở k=3,5, tính nửa điểm khi hòa. Mỗi hàng lấy trung bình trên các seed đã xác minh của mô hình. Random Forest và XGBoost còn thiếu hai seed, nên bảng xếp hạng chính thức đang chờ đủ kết quả.

| Mô hình | Seed đã xác minh | Mask tối đa mỗi batch | Điểm XAI |
| --- | --- | ---: | ---: |
| Linear SVM | 13, 42, 2026 | 1 | 0,8841 |
| Random Forest | 13 | 1 | 0,6596 |
| XGBoost | 13 | 1 | 0,6429 |
| GCN | 13, 42, 2026 | 8 | 0,7325 |
| GAT | 13, 42, 2026 | 8 | 0,7810 |
| GIN | 13, 42, 2026 | 4 | 0,6801 |
| GINE | 13, 42, 2026 | 1 | 0,7468 |

CPU chấm một mask mỗi forward. T4 ×2 dùng batch động cho GNN. Mỗi seed có 18 APK lớn được giảm batch ở GCN, GAT và GIN. GINE dùng batch 1 cho cả 903 APK. Thời gian giải thích cần đọc cùng thiết bị và batch.

## Phiên Kaggle và độ phủ

| Phiên | Kết quả đã thu |
| --- | --- |
| `minhgia2026/apkdetect-gnn-xai-temporal-test/1` | 12/12 checkpoint T4 ×2 |
| `minhgia2026/apkdetect-xai-cedar/2` | 3/3 checkpoint CPU, seed 13 |
| `chuchimnon/apkdetect-xai-marble/1` | Linear SVM seed 42 đã hoàn tất trước khi phiên bị hủy |
| `dinhan25/apkdetect-xai-delta/1` | Linear SVM seed 2026 đã hoàn tất trước khi phiên bị hủy |

Kiểm tra từng tệp theo thứ tự SHA-256, nhãn, năm, danh sách concept, cấu hình chấm và hash của checkpoint cùng predictions. Cả hai phiên bị hủy có log xác nhận Linear SVM thoát với mã 0. Bốn kết quả còn thiếu là Random Forest và XGBoost ở seed 42 và 2026. [Vị trí artifact và bàn giao](../CONTINUE.md)
