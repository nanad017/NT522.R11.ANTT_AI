# Demo CoRe-GCN · dự đoán 10 APK

Notebook `demo.ipynb` nạp CoRe-GCN đã huấn luyện (seed 42, epoch 16) và chấm 10 APK của tập test 2023–2026: **5 mã độc, 5 lành tính**. Cả notebook chạy hết khoảng **2,5 giây** trên CPU. Kịch bản quay và lời nói nằm ở [script-demo.md](script-demo.md).

## Chạy

1. Mở VS Code tại thư mục repo: `code ~/project/apkdetect`.
2. Mở `report/demo/demo.ipynb`.
3. Chọn kernel ở góc trên bên phải: **Python Environments → apk**.
4. Bấm **Run All**.

Không cần GPU, mạng hay ổ ORICO: mọi thứ nằm trong thư mục này (2,2 MB). Notebook đã lưu sẵn kết quả của lần chạy gần nhất, nên mở ra là xem được ngay, kể cả khi kernel lỗi.

## Notebook gồm gì

| Bước | Nội dung | Kết quả |
|---|---|---|
| 1 · Nạp mô hình | Kiến trúc, α = 0,20, 31.041 tham số, 11 concept, ngưỡng | xác suất ≥ 0,999635 (logit ≥ 7,91) → malware |
| 2 · 10 APK | Bảng năm, nhãn thật, số node, số cạnh của từng đồ thị lời gọi hàm | 4 mã độc chỉ 157–216 node; 1 mã độc 32.249 node |
| 3 · Dự đoán | Logit, xác suất, dự đoán, đúng/sai, concept đẩy về mã độc | **9/10 đúng**, suy luận 10 APK khoảng 0,1 s |
| 4 · Giải thích | logit = phần GCN + phần concept, 4 concept tác động mạnh nhất | Mẫu 01 (bắt được), 03 (bỏ sót), 09 (lành tính) |

Kết quả dự đoán:

```text
 #  năm  nhãn thật   logit  xác suất  dự đoán  đúng  concept đẩy về mã độc
01  2024  malware  +17.81  1.000000  malware   ✓    location +0.03
02  2026  malware  +18.48  1.000000  malware   ✓    location +0.03
03  2023  malware   +0.86  0.703509  benign    ✗    device_identifiers +0.36, dynamic_loading +0.13
04  2023  malware  +18.08  1.000000  malware   ✓    location +0.03
05  2025  malware  +17.93  1.000000  malware   ✓    location +0.03
06  2023  benign    -4.35  0.012762  benign    ✓    dynamic_loading +0.13, process_execution +0.07
07  2023  benign    -4.39  0.012238  benign    ✓    dynamic_loading +0.13, process_execution +0.07
08  2024  benign    -4.33  0.013001  benign    ✓    dynamic_loading +0.13
09  2023  benign    -5.95  0.002602  benign    ✓    device_identifiers +0.22, process_execution +0.06
10  2023  benign    -5.44  0.004339  benign    ✓    location +0.04
```

## Thành phần

| Đường dẫn | Nội dung |
|---|---|
| `demo.ipynb` | Notebook demo; dùng `load_trained_gnn` và `ResidualGCN` của repo (`src/`), nên mô hình giống hệt lúc huấn luyện |
| `script-demo.md` | Kịch bản quay: thao tác, lời nói, phân tích kết quả, câu hỏi có thể gặp |
| `model/checkpoint.safetensors`, `model/checkpoint.json` | Trọng số và kiến trúc CoRe-GCN, seed 42, epoch 16 |
| `model/threshold.json` | Ngưỡng max-F1 khóa trên validation 2022 |
| `samples/NN_<sha256[:12]>/graph.npz` | Đồ thị lời gọi hàm đã trích xuất (node 274 chiều) |
| `samples.csv` | SHA-256, năm, nhãn thật và xác suất gốc trên Kaggle để đối chiếu |

## Nguồn gốc và lưu ý

- Checkpoint: `ORICO/apkdetect/kaggle/xai-v2-collected/bounded-gcn_res64_s02/v1/apkdetect/gcn_res64_s02/seed_42/`.
- Mẫu: `ORICO/apkdetect/ml-fcg-by-split/test/<năm>/<nhãn>/<sha256>/views/fcg/`.
  - Chọn ngẫu nhiên, không lọc theo kết quả: `random_state=2026`, 5 mẫu mỗi lớp.
  - Chỉ lấy trong số đồ thị nén dưới 1,5 MB để nạp nhanh.
- Bước 3 **kiểm tra xác suất khớp dự đoán gốc** của lượt huấn luyện trên Kaggle (sai số < 1e-4). Nếu lệch, notebook dừng.
- Đầu vào là **đồ thị đã trích xuất sẵn**. Phân tích tĩnh từ file APK mất vài giây đến vài phút mỗi APK, nên không đưa vào demo.
- 10 mẫu chỉ để minh họa. Số liệu chính thức là kết quả trên 903 APK của tập test (slide 26, 28).
