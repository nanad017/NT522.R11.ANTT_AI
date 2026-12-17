# Bảng xếp hạng XAI GNN — split `validation` (584 APK, 284 malware)

Sinh bởi `scripts/rank_xai_v2.py`. ★ = thuộc Pareto front trên PR-AUC và bốn metric chính, chỉ xét mô hình đủ 3 seed. Mọi Δ so với baseline ngẫu nhiên cùng kích thước; κ là đồng thuận top-k giữa các seed đã trừ mức ngẫu nhiên.

## Metric chính

| Mô hình | Seeds | PR-AUC | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 | Khớp dự đoán giữa seed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gcn_node_consistency ★ | 13,42,2026 | 0.9766 | 0.2613 ± 0.0499 | 0.4062 | 0.4836 | 0.2572 | 0.992 |
| gcn_node_control ★ | 13,42,2026 | 0.9768 | 0.0665 ± 0.0187 | 0.3948 | 0.5648 | 0.2637 | 0.992 |
| gcn_res64_s02 ★ | 13,42,2026 | 0.9811 | 0.0440 ± 0.0127 | 0.2536 | 0.3250 | 0.1390 | 0.993 |

## Tier 1 — concept bảo mật

Concept reliance là thuộc tính của mô hình (xóa toàn bộ concept làm xác suất đổi bao nhiêu). Capture là chất lượng xếp hạng (top-k mang bao nhiêu phần tác động đó). T1 ΔC phụ thuộc cả hai.

| Mô hình | Concept reliance | Opcode reliance | Capture | ΔFid+ | ΔFid− | ΔDFR | τ-b | κ@1 | κ@5 | Coverage | Eff. concepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gcn_node_consistency ★ | 0.2252 | 0.0969 | 0.889 | 0.1987 | 0.1411 | 0.2315 | 0.7341 | 0.7534 | 0.4742 | 0.999 | 3.94 |
| gcn_node_control ★ | 0.0516 | 0.3138 | 0.773 | 0.0390 | 0.0286 | 0.0790 | 0.6692 | 0.3140 | 0.4245 | 0.999 | 4.70 |
| gcn_res64_s02 ★ | 0.0310 | 0.4147 | 0.929 | 0.0267 | 0.0174 | 0.0062 | 0.3947 | 0.3516 | 0.2767 | 0.999 | 4.68 |

## Tier 2 — node

| Mô hình | Phương pháp | ΔC | ΔFid+ | ΔFid− | ΔDFR@10% | κ@10 | κ@50 | Tie bị cắt @50 | Sec-Enrich@10% | s/APK |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gcn_node_consistency ★ | grad_x_input | 0.4062 | 0.3573 | 0.2125 | 0.3862 | 0.2572 | 0.2032 | 0.314 | 2.69 | 0.130 |
| gcn_node_consistency ★ (intrinsic) | intrinsic | 0.4711 | 0.4482 | 0.1083 | 0.5192 | 0.2303 | 0.2478 | 0.248 | 2.95 | 0.126 |
| gcn_node_control ★ | grad_x_input | 0.3948 | 0.3220 | 0.1908 | 0.2398 | 0.2637 | 0.1825 | 0.236 | 3.13 | 0.127 |
| gcn_node_control ★ (intrinsic) | intrinsic | 0.3352 | 0.2703 | 0.1561 | 0.2358 | 0.1291 | 0.2862 | 0.338 | 4.30 | 0.122 |
| gcn_res64_s02 ★ | grad_x_input | 0.2536 | 0.1944 | 0.1943 | 0.1929 | 0.1390 | 0.2443 | 0.247 | 3.38 | 0.120 |
| gcn_res64_s02 ★ (intrinsic) | intrinsic | 0.1320 | 0.1183 | 0.1084 | 0.0999 | 0.1108 | 0.3014 | 0.003 | 3.94 | 0.116 |

## So với backbone gốc (Δ = mới − gốc, CI 95 % bootstrap ghép cặp theo APK)

| Mới | Gốc | T1 ΔC | T2 ΔC | T1 κ@3 | T2 κ@10 |
| --- | --- | --- | --- | --- | --- |
| gcn_node_consistency | gcn_node_control | +0.1949 [+0.1821, +0.2080] | +0.0114 [-0.0048, +0.0275] | -0.0812 [-0.1027, -0.0590] | -0.0065 [-0.0144, +0.0013] |
| gcn_node_consistency | gcn_res64_s02 | +0.2173 [+0.2039, +0.2310] | +0.1526 [+0.1392, +0.1656] | +0.1587 [+0.1428, +0.1752] | +0.1182 [+0.1110, +0.1257] |
| gcn_node_control | gcn_res64_s02 | +0.0224 [+0.0200, +0.0247] | +0.1412 [+0.1271, +0.1561] | +0.2398 [+0.2212, +0.2589] | +0.1247 [+0.1193, +0.1302] |
