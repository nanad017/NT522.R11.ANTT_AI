# Research Gap, Giao thức XAI v2 (2 tầng) và Đề xuất Thực nghiệm cho `apkdetect`

Tài liệu này chốt phần phân tích **Research Gap** dựa trên khảo sát nghiên cứu (2019–2026) kết hợp bằng chứng thực nghiệm trên bộ **AndroZoo 10k temporal split** (`8.368` train 2019–2021 · `584` validation 2022 · `903` test 2023–2026), định nghĩa **bộ metric XAI v2 cho GNN** (ML chỉ còn là baseline detection), và phác thảo hai phương án cải tiến để thử nghiệm đối chứng trước khi chốt đóng góp chính.

---

## 1. Phân tích Research Gap (Tránh làm nhầm bài toán)

### 1.1. Bức tranh nghiên cứu hiện tại (2019–2026)
1. **Android Malware Detection trên FCG & Temporal Drift:**
   - **TESSERACT** ([Pendlebury et al., USENIX Security 2019](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury)) chỉ rõ đánh giá trên random split gây ảo giác hiệu năng; đánh giá thực tế bắt buộc khóa split theo thời gian để phơi bày concept drift.
   - Các hệ thống GNN giải thích được cho Android FCG gần đây như **MsDroid** (TIFS 2022), **XGCN-GAT** ([MDPI 2024](https://www.mdpi.com/2624-800X/6/5/180)), **MaskDroid** (ASE 2024), **GSIDroid** (2025), **GRED** ([Applied Soft Computing 2026](https://doi.org/10.1016/j.asoc.2026.114689)) chủ yếu đi theo một trong hai hướng: *(i)* áp dụng **post-hoc explainers** (GNNExplainer, SHAP, GNN-LRP) lên mô hình đen đã huấn luyện, hoặc *(ii)* **cắt tỉa cứng (hard pre-pruning)** FCG trước khi huấn luyện để chỉ giữ vùng quanh API nhạy cảm.
2. **Đánh giá độ trung thực (Faithfulness) & GNN tự giải thích (Self-Explainable GNNs):**
   - **GraphFramEx** ([Amara et al., LoG 2022](https://proceedings.mlr.press/v198/amara22a.html)) và **ERASER** ([DeYoung et al., ACL 2020](https://aclanthology.org/2020.acl-main.408/)) chuẩn hóa cặp đo *Necessity* ($Fid_+$ / Comprehensiveness) và *Sufficiency* ($Fid_-$), gộp thành **Characterisation Score ($C_{\text{score}}$)**.
   - **GSAT** ([Miao et al., ICML 2022](https://proceedings.mlr.press/v162/miao22a.html)) áp dụng *Graph Information Bottleneck* qua stochastic attention để vừa tăng khả năng giải thích nội tại vừa cải thiện OOD generalization.
   - **Azzolin et al. (ICLR 2025, *"Reconsidering Faithfulness in Regular, Self-Explainable and Domain Invariant GNNs"*)** và **GraphCBM (2024–2025)** chứng minh các metric faithfulness không thể thay thế lẫn nhau; nhiều GNN (kể cả self-explainable) vẫn cho giải thích kém trung thực hoặc bất ổn theo seed khi gặp phân bố thực tế phức tạp.

### 1.2. Bằng chứng thực nghiệm về vấn đề trên AndroZoo 10k
Kiểm tra 12 checkpoint GNN baseline (`GCN, GAT, GIN, GINE` × 3 seed) và 5 checkpoint ML trên 903 APK test + 30 APK validation phát hiện **3 hiện tượng cốt lõi**:
1. **Opcode Shortcut Dominance:** Trên FCG gồm `274` đặc trưng node (`6` cấu trúc/node_type + `12` `security.*` + `256` opcode), việc xóa 256 opcode làm đổi xác suất trung bình **`0.165–0.361`**, trong khi xóa toàn bộ 12 kênh `security.*` chỉ làm đổi **`0.0014–0.0909`** (bỏ hết cạnh `no_edges`: `0.0185–0.0963`). Kênh `security.contacts` xuất hiện **0.0%** trên tập test.
2. **Sụp đổ ổn định giữa các seed, Concept Collapse & Graph-Size Temporal Drift:** Trên đồ thị FCG rất lớn (trung vị **44.555 node**, tối đa **243.964 node** ở tập test, nhưng chỉ **5.23%** node mang tag `security.*`), chúng tôi còn phát hiện hiện tượng **Graph-Size Temporal Drift** rất rõ rệt giữa các giai đoạn thời gian:
   - `train (2019–2021)`: trung bình `30.062` node, trung vị `21.123` node, trung bình `64.852` cạnh.
   - `validation (2022)`: trung bình `19.752` node, trung vị `5.639` node, trung bình `41.615` cạnh.
   - `test (2023–2026)`: trung bình **`54.386` node**, trung vị **`45.167` node** (tăng **2,1×–8×** so với 2019–2022 do phình to thư viện/SDK Android hiện đại), trung bình `131.684` cạnh.
   - Readout `global_mean_pool + global_max_pool` của `CommonGNN` **không bất biến theo kích thước đồ thị**: `global_mean_pool` bị pha loãng thêm 2,5× trên tập test, còn `global_max_pool` tăng đơn điệu theo số node và tập trung gradient vào vài node cực đại ngẫu nhiên theo seed:
   - Cross-seed Spearman $\rho$: `GCN = 0.217`, `GAT = 0.111`, `GINE = 0.081`, **`GIN = -0.054`**.
   - Effective concepts: chỉ **`1.23–1.60 / 12`** (`normalized_entropy = 0.07–0.17`), mỗi seed bám ngẫu nhiên vào 1 concept khác nhau.
   - Overfit thời gian rõ rệt (`GINE val PR-AUC ≈ 0.985 → test PR-AUC ≈ 0.799`).
3. **Lệch thang đo & lỗi dấu trong benchmark XAI cũ:**
   - Xếp hạng theo `score(orig) - score(mask)` dương làm hỏng `retention_gap` khi có concept dấu âm (đặc biệt trên benign: `RF ret_win = 0.17`, `GCN = 0.48`).
   - `win_rate` nhị phân + chưa hiệu chỉnh xác suất tạo điểm XAI ảo cho `Linear SVM` (`0.8841` dù `pos→neg flip = 0.00%` và $|\Delta| \approx 0.0002$).

### 1.3. Chốt 2 Research Gap cốt lõi
- **Gap 1 (Evaluation Gap):** Thiếu một **giao thức đánh giá giải thích GNN hai tầng, đã hiệu chỉnh xác suất và hiệu chỉnh mức ngẫu nhiên** trên FCG khổng lồ (~50k node) theo temporal split, đo cả *tầng concept bảo mật* lẫn *tầng node*, kèm độ ổn định xuyên seed trên toàn cohort và kiểm định non-inferiority về detection.
- **Gap 2 (Methodological Gap):** Trên FCG quy mô thực tế (chục đến trăm nghìn node) có đặc trưng dị thể (security tags thưa vs. 256 opcodes dày đặc), các GNN chuẩn bị **shortcut dominance**, **concept collapse**, và **bất ổn xuyên seed** dưới temporal drift; trong khi các phương pháp self-explainable (GSAT/ProtGNN/CBM) mới chủ yếu kiểm chứng trên đồ thị nhỏ (20–100 node), còn các phương pháp malware cắt tỉa cứng FCG (GRED/MsDroid) làm mất ngữ cảnh khi APK bị obfuscate/pack.

---

## 2. Giao thức XAI v2 cho GNN (cập nhật 08/12/2026)

Phạm vi: chỉ đánh giá khả năng giải thích của **GNN trên FCG**. ML truyền thống (Linear SVM, Random Forest, XGBoost) chỉ còn là **baseline detection**; mọi thử nghiệm XAI trên ML đã chuyển vào [archive/xai-ml-v2/](../archive/xai-ml-v2/README.md) và [archive/xai-v1/](../archive/xai-v1/README.md). Nguồn và định nghĩa gốc của từng metric: [docs/research/gnn-xai-evaluation.md](research/gnn-xai-evaluation.md). Lý do của từng lựa chọn: [LESSON.md](../LESSON.md).

### 2.1. Điều kiện so sánh (bắt buộc cho mọi mô hình)
- Cùng cohort (903 APK test, 584 validation), cùng seed **13, 42, 2026**; mô hình thiếu seed chỉ được báo kèm nhãn "thiếu seed", không vào xếp hạng.
- Cùng cấu hình chấm: 11 concept hoạt động (loại `contacts`), $k \in \{1,3,5\}$, 10 hoán vị ngẫu nhiên Tier 1, $r \in \{5,10,20\}\%$, 5 lần chọn node ngẫu nhiên Tier 2, `benchmark_seed = 42`. `scripts/rank_xai_v2.py` từ chối báo cáo lệch cohort hoặc cấu hình.
- Xác suất hiệu chỉnh Platt fit trên validation; mọi phép đo tính theo xác suất của lớp dự đoán $p_{\hat y}$ với ngưỡng max-F1 đã khóa trên validation.

### 2.2. Tầng 1 — 11 concept bảo mật
Xóa kênh concept $c$ trên mọi node, xếp hạng $\phi_c = p_{\hat y}(x) - p_{\hat y}(x \setminus c)$. Đo Fid+, Fid−, Characterisation Score $C$ ($w_+ = w_- = 0.5$) và DFR ở $k$, mỗi đại lượng trừ đi giá trị của tập concept ngẫu nhiên cùng kích thước ($\Delta$). Đo thêm modality reliance (xóa toàn khối `security_concepts`, `opcodes`, `graph_structure`, bỏ cạnh).

### 2.3. Tầng 2 — node
Grad×Input trên mọi GNN; với mô hình tự giải thích, chấm thêm gate nội tại bằng cùng giao thức. Xóa top-$r\%$ node (Fid+), giữ đồ thị con cảm sinh top-$r\%$ (Fid−), so với $r\%$ node ngẫu nhiên.

### 2.4. Bộ metric (chọn bằng thử nghiệm `scripts/analyze_xai_metrics.py` trên 12 checkpoint baseline + MBFT-GCN)
Tiêu chí chọn (theo Tomsett et al., AAAI 2020): phân biệt được mô hình vượt nhiễu seed (η² giữa mô hình), mức ngẫu nhiên bằng 0, CI hẹp, không trùng lặp.

| Vai trò | Metric | Bằng chứng (test, 08/12/2026) |
| --- | --- | --- |
| Chính — trung thực concept | **T1 ΔC** (k = 3, 5) | η² = 0,75; mọi metric T1 khác tương quan ρ ≥ 0,85 với nó nên chỉ báo phụ |
| Phân rã T1 | **Concept reliance** (thuộc tính mô hình) và **Capture** = ΔFid+ / mức giảm khi xóa toàn bộ concept (chất lượng xếp hạng) | T1 ΔC tương quan 0,93 với concept reliance; capture độc lập (ρ = 0,02) |
| Chính — trung thực node | **T2 ΔC** (trung bình r) | η² = 0,66; gần như độc lập với T1 (ρ ≈ 0) nên cần cả hai tầng |
| Chính — ổn định concept | **T1 κ@3** | η² = 0,98, tốt hơn τ-b (0,56) |
| Chính — ổn định node | **T2 κ@10** | η² = 0,70; τ-b không dùng cho Tier 2 vì danh sách top-K bị cắt không có mức ngẫu nhiên 0 |
| Phụ | T1 τ-b, κ@1/5, coverage; T2 ΔFid−, κ@50; effective concepts; khớp dự đoán giữa seed | — |
| Chẩn đoán | Opcode reliance, Sec-Enrich@10%, ΔDFR | Sec-Enrich (η² 0,37) và ΔDFR lớp malware (η² 0,21) phân biệt kém |

Định nghĩa ổn định: mọi cặp seed, toàn bộ cohort; κ@k = (J − J₀)/(1 − J₀) với J₀ tính chính xác bằng phân phối siêu bội theo số đơn vị của APK; giải thích không xếp hạng được gì nhận 0 (`cross_seed_stability`).

So sánh mô hình mới với backbone: CI 95 % bootstrap ghép cặp theo APK, phân tầng theo nhãn, cho từng metric chính (`--pair new=ref`). Xếp hạng tổng: **Pareto front** trên PR-AUC và bốn metric chính, không gộp thành một điểm.

### 2.5. Bổ sung theo khảo cứu (chưa triển khai, cần lượt Kaggle mới)
1. **Sanity check randomization** (Adebayo et al., NeurIPS 2018): chấm lại giải thích trên mô hình bị ngẫu nhiên hóa tham số; metric/giải thích không đổi thì không tin được.
2. **Robust fidelity** $Fid_{\alpha_1,+}$, $Fid_{\alpha_2,-}$ (Zheng et al., ICLR 2024) để giảm lệch phân phối do xóa node.
3. Thêm $r = 1\%$ và deletion-AUC trên lưới $r$; entropy chuẩn hóa theo $\log|V|$ cho độ tập trung node.

### 2.5b. Phân tầng app bị pack (chốt 10/12/2026)
Kích thước FCG là shortcut: APK bị pack (stub dưới 1k node) gần như luôn là malware, nên validation 2022 và phần lớn điểm toàn cohort chỉ đo shortcut này. Trên app ≥ 5k node, mọi GNN chỉ đạt PR-AUC 0,39–0,50 và chất lượng giải thích sụt mạnh. Đề xuất báo cáo detection và bốn metric chính theo tầng (bị pack/stub và app có mã), lấy tầng app có mã làm đánh giá chính, giữ nguyên validation 2022, huấn luyện số epoch cố định (không early stopping theo validation). Tầng bị pack/stub: `components > dex_classes` hoặc `dex_classes < 100`. Bằng chứng ở [packing-shortcut.md](research/packing-shortcut.md); công cụ đo là `scripts/analyze_size_shortcut.py`.

### 2.6. Detection và non-inferiority
`scripts/rank_detection.py` gộp ML, GNN baseline và phương pháp mới vào một bảng, kiểm tra cùng tập APK/nhãn ở mọi split và tái lập ngưỡng max-F1 trên validation cho từng run. Kỹ thuật giữ nguyên kiến trúc phải **không kém hơn** backbone: cận dưới CI 95 % của ΔPR-AUC (mới − gốc, bootstrap ghép cặp theo APK) lớn hơn −δ, với δ = 0,01 (chủ dự án chốt 10/12/2026).

---

## 3. Hai phương án cải tiến để thử nghiệm đối chứng (trên Train/Validation trước, khóa rồi mới chấm Test)

Tất cả thử nghiệm thiết kế và ablation chọn cấu hình đều chỉ dùng **train (2019–2021)** và **validation (2022)**, **luôn lưu và kéo về đầy đủ checkpoint (`checkpoint.safetensors` + `checkpoint.json` + cấu hình)**. Tiêu chí chấp nhận:
- **Phương án 1 (giữ kiến trúc):** non-inferior về PR-AUC so với đúng backbone (mục 2.6) và cải thiện có ý nghĩa (CI 95 % ghép cặp không chứa 0) ở ít nhất một metric chính mà không làm xấu đi có ý nghĩa các metric chính còn lại.
- **Phương án 2 (mô hình mới):** nằm trên Pareto front của toàn bộ GNN, PR-AUC không kém GNN baseline tốt nhất (GCN 0,8434 theo công thức cố định) quá δ.

Kết quả 12/12/2026 trên công thức cố định 16 epoch: ConceptGINE và ConceptGINE-PG đều nằm trên Pareto front. So với GCN (PR-AUC 0,8434), cả hai chưa đạt non-inferiority với δ = 0,01. ConceptGINE-PG đạt 0,8182 và tăng T1 κ@3 so với ConceptGINE (+0,0802), đồng thời giảm T2 ΔC (−0,2959). Kết quả MBFT theo công thức early stopping nằm trong [archive](../archive/early-stopping-v1/README.md). [Detection](../results/DETECTION.md) · [XAI](../results/xai-gnn/leaderboard_v2.md)

### Phương án 1 — Modality-Balanced Faithfulness Training (`MBFT`) cho các kiến trúc GNN hiện có
Giữ nguyên kiến trúc `CommonGNN` (`GCN, GAT, GIN, GINE`) — kiểm chứng tính tổng quát xuyên kiến trúc bằng 3 thành phần trong pipeline huấn luyện:
1. **Structured Modality Balancing & Opcode Dropout:** Trong lúc train, áp dụng structured block-dropout ngẫu nhiên lên khối 256 opcode (ví dụ $p_{\text{op}} \in \{0.3, 0.5\}$) kết hợp input-group normalization, ngăn 256 kênh opcode lấn át 12 kênh `security.*` và cạnh cấu trúc.
2. **Stochastic Concept/Feature Masking & Faithfulness Consistency Loss (lấy cảm hứng từ GSAT / GIB):** Với mỗi batch, tạo thêm một lượt forward bị nhiễu/mask ngẫu nhiên các kênh phi-nhạy-cảm (hoặc ngẫu nhiên che bớt concept) và thêm loss giữ ổn định dự đoán dưới nhiễu nền (`KL / MSE` consistency) đồng thời thưởng biên độ nhạy có ý nghĩa với các node security hiện diện.
3. **Temporal-Robust Optimization:** `AdamW` + `weight_decay` + `CosineAnnealingLR` + `label_smoothing` nhẹ để giảm chênh lệch `val → test`.

### Phương án 2 — Kiến trúc GNN mới tự giải thích: `ConceptGINE` (Concept-Guided Dual-Stream Attention GNN)
Giải quyết tận gốc nút thắt của FCG 50k node bằng một kiến trúc ante-hoc mới kết hợp các module mạnh nhất:
1. **Edge-Aware Residual Encoder:** `GINEConv` (hoặc `GINE + GATv2`) với 9 đặc trưng cạnh + residual skip connections + `LayerNorm` và tách nhánh chiếu riêng cho khối `security.*` vs `opcode/structure` ở lớp đầu để bảo toàn thông tin security qua message passing.
2. **Concept-Conditioned Attention Pooling + GSAT Node Gate (Dual-Stream):**
   - *Nhánh Security Concepts:* Học một **stochastic node-importance gate** $z_v \sim \text{Concrete}(\alpha_v)$ (kiểu GSAT với ràng buộc Information Bottleneck $\text{KL}(q(z|G) \| \text{Bern}(r))$ để tạo giải thích node/subgraph thưa và trung thực!), sau đó với mỗi security concept $c$, thực hiện attention pooling có điều kiện trên tập node mang concept $c$ và lân cận 1-hop của chúng để sinh ra **đóng góp logit cộng tính tường minh** $s_c(G)$!
   - *Nhánh Context cấu trúc/opcode có cổng kiểm soát:* Attention pooling toàn cục (có trọng số gate $z_v$) tạo $s_{\text{ctx}}(G)$ chịu penalty L2 / bottleneck gate $g(G) \in [0, 1]$ nhằm giữ nguyên năng lực phát hiện mã độc bị obfuscate/pack mà không lấn át nhánh security concept.
3. **Đầu ra minh bạch kép:** $\text{logit}(G) = b + \sum_{c} s_c(G) + g(G) \cdot s_{\text{ctx}}(G)$ → cung cấp đồng thời **giải thích cộng tính cấp Concept** (so trực tiếp ML ↔ GNN) và **giải thích Subgraph/Node nội tại $z_v$** (độ trễ gần bằng 0!).
