# MBFT và ConceptGINE, thiết kế lịch sử

Kết quả 12/12/2026 trên công thức cố định 16 epoch: ConceptGINE và ConceptGINE-PG đều nằm trên Pareto front. So với GCN (PR-AUC 0,8434), cả hai chưa đạt non-inferiority với δ = 0,01. ConceptGINE-PG đạt 0,8182 và tăng T1 κ@3 so với ConceptGINE (+0,0802), đồng thời giảm T2 ΔC (−0,2959). Kết quả MBFT theo công thức early stopping nằm trong [archive](../../archive/early-stopping-v1/README.md). [Detection](../../results/DETECTION.md) · [XAI](../../results/xai-gnn/leaderboard_v2.md)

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
