# Thiết kế và kết quả ConceptGINE-PG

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
