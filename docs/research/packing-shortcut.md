# Shortcut "đồ thị nhỏ = APK bị pack = malware" và hướng phát triển (10/12/2026)

Tái lập: `scripts/analyze_size_shortcut.py` (`stats`, `detection`, `xai`). Số liệu bên dưới lấy từ run early stopping, lưu ở [archive/early-stopping-v1/size-shortcut/](../../archive/early-stopping-v1/size-shortcut/); số liệu theo công thức epoch cố định ở [results/size-shortcut/](../../results/size-shortcut/) và `CONTINUE.md`. Mọi phép đo chạy local trên predictions và báo cáo XAI đã thu, không cần huấn luyện lại.

## 1. Bằng chứng

**Kích thước FCG một mình gần đủ để phân loại ở các năm cũ.** AUC của điểm `−log(nodes)`:

| Split | 2019 | 2020 | 2021 | val 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AUC(−log nodes) | 0,880 | 0,751 | 0,576 | **0,931** | 0,916 | 0,946 | 0,597 | 0,584 |

Đồ thị dưới 1k node có 86–96 % là malware ở mọi split. **93 % malware validation dưới 1k node** (train 54 %, test 50 %), nên validation 2022 thực chất chỉ đo shortcut. Đây là lý do PR-AUC validation đạt khoảng 0,98 ngay từ epoch 0 và không chọn được checkpoint ([LESSON.md](../../LESSON.md)).

**Đồ thị nhỏ là APK bị pack, không phải lỗi trích xuất.** Ví dụ `1d8a70d1…` (malware validation): APK 31 MB nhưng chỉ có một `classes.dex` với 7 class và 110 method, kèm 17 thư viện native và `dalvik.system.PathClassLoader`; quality report không ghi lỗi. Đây là stub của packer, còn mã thật được mã hóa. Aghakhani et al. (NDSS 2020) đã chỉ ra rằng classifier tĩnh học "bị pack" thành "độc hại".

**Detection sụp đổ ngoài shortcut** (PR-AUC test, điểm rank trung bình 3 seed; `large` = ≥ 5k node, gồm 619 APK với 186 malware, nên mức ngẫu nhiên là 0,30):

| Mô hình | Tất cả | small < 5k | **large ≥ 5k** | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: |
| chỉ dùng kích thước | 0,747 | 0,898 | 0,317 | 0,626 | 0,581 |
| Random Forest | 0,866 | 0,968 | 0,575 | 0,815 | 0,592 |
| GCN | 0,853 | 0,964 | 0,498 | 0,763 | 0,583 |
| ConceptGINE | 0,827 | 0,956 | 0,488 | 0,752 | 0,565 |
| GINE | 0,821 | 0,949 | 0,417 | 0,710 | 0,550 |
| MBFT-GCN / GINE / GAT | 0,77–0,80 | 0,91–0,94 | 0,32–0,39 | 0,68–0,73 | 0,52–0,56 |

Ở ngưỡng 1k, thứ hạng và kết luận giữ nguyên (`detection-cut1000.txt`). Năm 2025–2026, malware cũng là app lớn (trung vị khoảng 65k node), nên mọi mô hình về gần mức ngẫu nhiên.

**Giải thích cũng sụp đổ trên đồ thị lớn, trừ ConceptGINE** (trung bình theo APK, small/large ở ngưỡng 5k):

| Mô hình | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 |
| --- | --- | --- | --- | --- |
| GCN | 0,048 / 0,019 | 0,648 / 0,204 | **0,753 / 0,276** | 0,216 / 0,049 |
| GAT | 0,234 / 0,004 | 0,522 / 0,355 | 0,246 / 0,158 | 0,158 / 0,030 |
| MBFT-GINE | 0,098 / 0,089 | 0,172 / 0,014 | 0,239 / **0,433** | 0,090 / 0,039 |
| ConceptGINE (seed 13, 2026) | 0,561 / **0,639** | 0,338 / **0,853** | 0,392 / 0,151 | 0,079 / **0,185** |

Bảng xếp hạng toàn cohort đang thưởng cho giải thích trên APK bị pack: T1 κ@3 cao của GCN đến từ đồ thị nhỏ. Trên app lớn, ConceptGINE dẫn đầu ba trong bốn metric chính. Điểm yếu còn lại của nó là độ ổn định concept (T1 κ@3 trên app lớn chỉ 0,151).

### Định nghĩa thực tế của tầng "bị pack/stub" (chốt 10/12/2026)

Pack không xác định bằng dung lượng APK: APK bị pack có trung vị 13 MB, lớn hơn app 5–50k node (2–5 MB). Dấu hiệu đúng là **mã trong dex quá ít so với những gì app khai báo**. Mỗi activity/service/receiver trong manifest phải là một class, nên khi manifest khai báo nhiều component hơn số class có trong dex, phần mã thật đang bị giấu.

Quy tắc dùng trong dự án (không dùng nhãn, chỉ đọc `quality-report.json`): `packed_stub = components > dex_classes  hoặc  dex_classes < 100`. Phân bố `log10(dex_classes)` có hai đỉnh, và khoảng 30–100 class chỉ có 23/2.687 APK, nên ngưỡng 100 nằm đúng khe giữa hai đỉnh.

| Nhóm (theo ngưỡng 1k node) | Trung vị class dex | Component | Thư viện native | APK (MB) |
| --- | ---: | ---: | ---: | ---: |
| < 1k node | 7 | 49 | 8 | 13,1 |
| 1–5k | 170 | 15 | 6 | 9,9 |
| ≥ 5k | 1.446–11.923 | 5–33 | 0–4 | 2,3–14,0 |

Quy tắc trùng với ngưỡng "< 1k node" ở 99,5 % APK. Tỷ lệ malware trong tầng pack: train 0,87 · validation 0,96 · test 0,86. Ngoài tầng: 0,32 · 0,07 · 0,32. Giới hạn: quy tắc chỉ bắt **stub** (mã bị giấu gần hết). Packer chỉ mã hóa một phần method vẫn lọt; muốn tên packer cụ thể cần chạy APKiD trên APK gốc.

## 2. Hệ quả cho giao thức

1. Báo cáo detection và bốn metric XAI chính theo **hai tầng: app bị pack/stub và app có mã** bên cạnh số toàn cohort. Đánh giá chính của phương pháp đề xuất lấy trên tầng app có mã, vì đó là nơi detection và giải thích còn có ý nghĩa. Tiêu chí phân tầng phải độc lập với nhãn và cố định trước khi chấm test, ví dụ ngưỡng node của FCG, số class dex hoặc chỉ báo packer.
2. **Giữ nguyên validation 2022** (chủ dự án chốt 10/12/2026, vì bài báo đánh giá detection theo thời gian). **Không chọn checkpoint theo validation:** mọi mô hình mới huấn luyện một số epoch cố định, chốt trước khi chạy, và lấy checkpoint ở epoch cuối. Validation chỉ dùng để khóa ngưỡng max-F1 và để fit Platt calibration cho XAI.
3. Mọi kết luận về MBFT và ConceptGINE trong bảng toàn cohort phải được đọc lại theo tầng.

## Áp dụng hiện tại

Duy trì định nghĩa packed/stub bằng metadata và báo riêng TPR, FPR, XAI trên APK có mã. Kích thước đồ thị chỉ là dấu hiệu tương quan. Tỷ lệ malware có mã chuyển từ 21/284 trên validation sang 209/416 trên test. [ConceptGINE-PG đã dừng](../../archive/research/concept-pg.md). Xem [hướng kiểm soát FPR](directions.md).
