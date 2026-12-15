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

## 3. Hướng phát triển đề xuất: biến shortcut thành concept tường minh và huấn luyện bền theo nhóm

Tên tạm: **ConceptGINE-PG** (Packing-aware, Group-robust).

1. **Concept "packed/stub" tường minh.** Thêm một concept cấp đồ thị (ví dụ log số node, tỷ lệ class dex, chỉ báo `DexClassLoader`/`PathClassLoader` kèm thư viện native) vào đầu logit cộng tính của ConceptGINE. Shortcut khi đó không còn bị giấu trong embedding mà trở thành một đóng góp được giải thích ("bị gắn cờ vì bị pack"), và Tier 1 đo được mức mô hình dựa vào nó. Điểm này nối trực tiếp với hướng concept bottleneck (Koh et al., ICML 2020).
2. **Huấn luyện bền theo nhóm.** Dùng Group DRO (Sagawa et al., ICLR 2020) với nhóm = nhãn × tầng pack, hoặc phương án rẻ hơn là trọng số cân bằng nhãn trong từng tầng (JTT, Liu et al., ICML 2021, dùng khi không có nhãn nhóm). Mục tiêu là buộc nhánh concept hành vi học được trên app có mã.
3. **Readout bất biến kích thước.** ConceptGINE đã pool theo trung bình, nhưng `rho = tanh(log1p(count)/3)` dùng số node đếm tuyệt đối nên vẫn rò rỉ kích thước. Thay bằng tỷ lệ hoặc chỉ báo hiện diện. Nếu cần thêm, áp dụng regularizer kích thước (SizeShiftReg, Buffelli et al., NeurIPS 2022; Bevilacqua et al., ICML 2021).
4. **Ổn định concept.** Thêm loss nhất quán giải thích giữa hai lượt forward có nhiễu (ý tưởng Self-Consistency, ICLR 2026, đã có trong kế hoạch baseline) cho vector `concept_logits`, nhắm vào T1 κ@3 trên app lớn.

Ablation bắt buộc (chọn trên validation 2022 theo tiêu chí ở mục 2.2, chỉ mở test khi đã khóa cấu hình): ConceptGINE gốc; +concept pack; +Group DRO; +readout không dùng count; +SC. Mỗi ablation 3 seed; một seed ConceptGINE mất khoảng 3,9 h trên T4.

**Cài đặt (10/12/2026).** `src/android_models/training/concept_fixed.py` chạy cả ConceptGINE và ConceptGINE-PG trên công thức epoch cố định chung (16 epoch, AdamW 1e-3 / 1e-4, cosine, checkpoint epoch cuối). Mỗi thành phần PG có công tắc riêng trong `methods.concept_gine_pg` của `configs/models/fixed_epoch.yaml`: concept pack là logit cộng từ `log1p(số node)/10` và trung bình `node_type.internal`, `missing.code` của đồ thị; `rho_mode: presence`; Group DRO trực tuyến trên 4 nhóm nhãn × (đồ thị < 1k node), bước 0,01 theo Sagawa et al., trọng số lưu cùng checkpoint; loss nhất quán 0,1 × bình phương hiệu `concept_logits` giữa hai lượt forward có nhiễu. Siêu tham số đặt trước, không dò trên validation hay test. So với ConceptGINE cũ: bỏ label smoothing và weight decay riêng (1e-3) để optimizer giống baseline; GSAT, concept auxiliary, context L2 và opcode dropout giữ nguyên.

**Tiêu chí thành công đề xuất:** trên tầng app có mã, PR-AUC không kém GCN quá δ và lên Pareto front của bốn metric chính; trên toàn cohort, vẫn non-inferior. Đọc tiêu chí này cùng phần đánh giá theo năm 2025–2026.

## 4. Quyết định đã chốt (10/12/2026)

- Tầng bị pack/stub: `components > dex_classes` hoặc `dex_classes < 100`, theo mục 1.
- Split thời gian và validation 2022 giữ nguyên; huấn luyện số epoch cố định, không early stopping theo validation.
- δ non-inferiority = 0,01 PR-AUC.

Đã chốt 16 epoch từ đường loss train và đã huấn luyện lại GCN, GAT, GIN và GINE với cùng công thức, mỗi mô hình đủ ba seed.

## 5. Kết quả ConceptGINE-PG (12/12/2026)

ConceptGINE-PG đạt PR-AUC 0,8182 trên 903 APK test. Hiệu so với GCN là −0,0252, CI 95 % [−0,0468; −0,0044], nên chưa chứng minh được non-inferiority với biên 0,01. Trên 661 APK có mã theo quy tắc `packed_stub`, PG đạt 0,4441, ConceptGINE đạt 0,4396 và GCN đạt 0,4885. Hiệu PG − GCN trên tầng có mã là −0,0444 [−0,0944; +0,0102], và hiệu PG − ConceptGINE là +0,0045 [−0,0370; +0,0565]. Số liệu là trung bình PR-AUC từng seed, với CI 95 % bootstrap ghép cặp theo APK, phân tầng theo nhãn (2.000 lượt). [Detection](../../results/DETECTION.md)


Trên APK có mã, PG và ConceptGINE cùng nằm trên Pareto front của bốn metric XAI. PG có T1 κ@3 0,7307 so với 0,6297 của ConceptGINE, còn T2 ΔC với Grad×Input giảm từ 0,8696 xuống 0,4242. PR-AUC của PG dưới GCN trên tầng có mã ở cả năm 2025 (0,5249 so với 0,5366) và 2026 (0,5804 so với 0,6171). [Bảng theo tầng và năm](../../results/size-shortcut/conceptpg-packed-stub.txt)

## Nguồn

- Aghakhani et al., "When Malware is Packin' Heat: Limits of Machine Learning Classifiers Based on Static Analysis Features", NDSS 2020.
- Arp et al., "Dos and Don'ts of Machine Learning in Computer Security", USENIX Security 2022 (spurious correlation, sampling bias).
- Geirhos et al., "Shortcut Learning in Deep Neural Networks", Nature Machine Intelligence 2020.
- Sagawa et al., "Distributionally Robust Neural Networks for Group Shifts", ICLR 2020.
- Liu et al., "Just Train Twice: Improving Group Robustness without Training Group Information", ICML 2021.
- Bevilacqua, Zhou, Ribeiro, "Size-Invariant Graph Representations for Graph Classification Extrapolations", ICML 2021.
- Buffelli, Liò, Vandin, "SizeShiftReg: a Regularization Method for Improving Size-Generalization in Graph Neural Networks", NeurIPS 2022.
- Koh et al., "Concept Bottleneck Models", ICML 2020.
