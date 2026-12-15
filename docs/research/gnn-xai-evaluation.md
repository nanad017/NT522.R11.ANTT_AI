# Đánh giá explainability cho GNN: metric, baseline và cách chứng minh không hại độ chính xác

Ghi chú nghiên cứu cho `apkdetect`. Bối cảnh: phân loại đồ thị FCG Android bằng GCN, GAT, GIN, GINE. Không có ground-truth explanation. Đồ thị lớn (trung vị khoảng 45k node). Ba seed huấn luyện 13/42/2026. Split theo thời gian. Explanation được chấm ở hai tầng: Tầng 1 là 11 kênh security concept trên đặc trưng node, Tầng 2 là attribution mức node bằng grad×input.

Ngày khảo sát: 2026-12-08. Mọi định nghĩa bên dưới được đọc trực tiếp từ PDF gốc trên arXiv hoặc trang proceedings. Venue được đối chiếu với Crossref, PMLR, NeurIPS, ICLR, AAAI hoặc trang arXiv. Những chỗ chưa xác minh được ghi rõ ở [mục 9](#9-những-điểm-chưa-xác-minh-hoặc-cần-đính-chính).

Ký hiệu chung: $f$ là GNN đã huấn luyện, $G$ là đồ thị đầu vào, $\hat y = \arg\max f(G)$, $f(G)_y$ là xác suất lớp $y$. $m$ là mặt nạ explanation. $G_m$ là đồ thị chỉ giữ phần explanation, $G_{1-m}$ là đồ thị đã bỏ phần explanation.

---

## 1. Danh mục nguồn đã xác minh

| Bài | Tác giả | Venue (đã xác minh) | Link gốc | Code |
|---|---|---|---|---|
| GraphFramEx | Amara, Ying, Zhang, Han, Zhao, Shan, Brandes, Schemm, Zhang | LoG 2022, PMLR 198:44 | [PMLR](https://proceedings.mlr.press/v198/amara22a.html), [arXiv:2206.09677](https://arxiv.org/abs/2206.09677) | [GraphFramEx/graphframex](https://github.com/GraphFramEx/graphframex) (link trong bài) |
| Towards Robust Fidelity for Evaluating Explainability of GNNs | Zheng, Shirani, Wang, Cheng, Chen, Chen, Wei, Luo | ICLR 2024 | [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/34293d684b1012ed45c3274b4a7edc00-Abstract-Conference.html), [arXiv:2310.01820](https://arxiv.org/abs/2310.01820) | [trustai4s-lab.github.io/fidelity](https://trustai4s-lab.github.io/fidelity) (link trong bài) |
| GInX-Eval | Amara, El-Assady, Ying | Workshop XAI in Action, NeurIPS 2023. ICLR 2024: **không xác minh được** (xem mục 9) | [arXiv:2309.16223](https://arxiv.org/abs/2309.16223), [NeurIPS 2023 workshop](https://neurips.cc/virtual/2023/75169) | Không tìm thấy repo chính thức |
| BAGEL | Rathee, Funke, Anand, Khosla | arXiv 2022. Crossref có bản trong Springer CCIS (ECML PKDD workshops), DOI [10.1007/978-3-032-25305-7_3](https://doi.org/10.1007/978-3-032-25305-7_3) | [arXiv:2206.13983](https://arxiv.org/abs/2206.13983) | [Mandeep-Rathee/Bagel-benchmark](https://github.com/Mandeep-Rathee/Bagel-benchmark) |
| Zorro (nguồn gốc RDT-fidelity) | Funke, Khosla, Rathee, Anand | IEEE TKDE 2023 | [DOI 10.1109/TKDE.2022.3201170](https://doi.org/10.1109/TKDE.2022.3201170), [arXiv:2105.08621](https://arxiv.org/abs/2105.08621) | |
| ROAR | Hooker, Erhan, Kindermans, Kim | NeurIPS 2019 | [arXiv:1806.10758](https://arxiv.org/abs/1806.10758) (PDF ghi "33rd NeurIPS 2019") | |
| RISE (deletion/insertion) | Petsiuk, Das, Saenko | BMVC 2018 | [arXiv:1806.07421](https://arxiv.org/abs/1806.07421), [trang tác giả](https://cs-people.bu.edu/vpetsiuk/rise) | [eclique/RISE](https://github.com/eclique/RISE) |
| GraphXAI | Agarwal, Queen, Lakkaraju, Zitnik | Scientific Data 10:144 (2023) | [DOI 10.1038/s41597-023-01974-x](https://doi.org/10.1038/s41597-023-01974-x), [arXiv:2208.09339](https://arxiv.org/abs/2208.09339) | [mims-harvard/GraphXAI](https://github.com/mims-harvard/GraphXAI) |
| Evaluating Explanation Methods for Deep Learning in Security | Warnecke, Arp, Wressnegger, Rieck | IEEE EuroS&P 2020 | [DOI 10.1109/EuroSP48549.2020.00018](https://doi.org/10.1109/EuroSP48549.2020.00018), [arXiv:1906.02108](https://arxiv.org/abs/1906.02108) | |
| Can We Trust Your Explanations? Sanity Checks for Interpreters in Android Malware Analysis | Fan, Wei, Xie, Liu, Guan, Liu | IEEE TIFS 16:838–853 (2021) | [DOI 10.1109/TIFS.2020.3021924](https://doi.org/10.1109/TIFS.2020.3021924), [arXiv:2008.05895](https://arxiv.org/abs/2008.05895) | |
| Sanity Checks for Saliency Maps | Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim | NeurIPS 2018 | [arXiv:1810.03292](https://arxiv.org/abs/1810.03292) (PDF ghi "32nd NeurIPS 2018") | |
| Explainability in GNNs: A Taxonomic Survey | Yuan, Yu, Gui, Ji | IEEE TPAMI (bản online 2022) | [DOI 10.1109/TPAMI.2022.3204236](https://doi.org/10.1109/TPAMI.2022.3204236), [arXiv:2012.15445](https://arxiv.org/abs/2012.15445) | |
| Explaining the Explainers in GNNs: a Comparative Study | Longa, Azzolin, Santin, Cencetti, Liò, Lepri, Passerini | ACM Computing Surveys 57(5), Art. 120 (2025) | [DOI 10.1145/3696444](https://doi.org/10.1145/3696444), [arXiv:2210.15304](https://arxiv.org/abs/2210.15304) | |
| Evaluating and Aggregating Feature-based Model Explanations | Bhatt, Weller, Moura | IJCAI 2020 | [arXiv:2005.00631](https://arxiv.org/abs/2005.00631) (comment "Accepted at IJCAI 2020") | |
| Reconsidering Faithfulness in Regular, Self-Explainable and Domain Invariant GNNs | Azzolin, Longa, Teso, Passerini | ICLR 2025 | [arXiv:2406.15156](https://arxiv.org/abs/2406.15156), [ICLR 2025](https://iclr.cc/virtual/2025/poster/28564) | Có (theo abstract) |
| The Disagreement Problem in Explainable ML | Krishna, Han, Gu, Wu, Jabbari, Lakkaraju | TMLR (theo comment arXiv) | [arXiv:2202.01602](https://arxiv.org/abs/2202.01602) | |
| GSAT | Miao, Liu, Li | ICML 2022, PMLR 162:15524–15543 | [PMLR](https://proceedings.mlr.press/v162/miao22a.html), [arXiv:2201.12987](https://arxiv.org/abs/2201.12987) | [Graph-COM/GSAT](https://github.com/Graph-COM/GSAT) |
| PGExplainer | Luo, Cheng, Xu, Yu, Zong, Chen, Zhang | NeurIPS 2020 | [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2020/hash/e37b08dd3015330dcbb5d6663667b8b8-Abstract.html), [arXiv:2011.04573](https://arxiv.org/abs/2011.04573) | [flyingdoog/PGExplainer](https://github.com/flyingdoog/PGExplainer) |
| GNNExplainer | Ying, Bourgeois, You, Zitnik, Leskovec | NeurIPS 2019 | [arXiv:1903.03894](https://arxiv.org/abs/1903.03894) (PDF ghi "33rd NeurIPS 2019"), [poster](https://neurips.cc/virtual/2019/poster/13964) | [RexYing/gnn-model-explainer](https://github.com/RexYing/gnn-model-explainer) |
| CAL | Sui, Wang, Wu, Lin, He, Chua | KDD 2022, tr. 1696–1705 | [DOI 10.1145/3534678.3539366](https://doi.org/10.1145/3534678.3539366), [arXiv:2112.15089](https://arxiv.org/abs/2112.15089) | [yongduosui/CAL](https://github.com/yongduosui/CAL) |
| ProtGNN | Zhang, Liu, Wang, Lu, Lee | AAAI 2022, 36(8):9127–9135 | [DOI 10.1609/aaai.v36i8.20898](https://doi.org/10.1609/aaai.v36i8.20898), [arXiv:2112.00911](https://arxiv.org/abs/2112.00911) | [zaixizhang/protgnn](https://github.com/zaixizhang/protgnn) |
| CFGExplainer | Herath, Wakodikar, Yang, Yan | IEEE/IFIP DSN 2022, tr. 172–184 | [DOI 10.1109/DSN53405.2022.00028](https://doi.org/10.1109/DSN53405.2022.00028), [bản NSF PAR](https://par.nsf.gov/servlets/purl/10387655) | [dherath/CFGExplainer](https://github.com/dherath/CFGExplainer) |
| Statistical Comparisons of Classifiers over Multiple Data Sets | Demšar | JMLR 7:1–30 (2006) | [JMLR](https://www.jmlr.org/papers/v7/demsar06a.html) | |
| Accounting for Variance in ML Benchmarks | Bouthillier et al. | MLSys 2021 | [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html), [arXiv:2103.03098](https://arxiv.org/abs/2103.03098) | |
| Comparing the Areas under Two or More Correlated ROC Curves | DeLong, DeLong, Clarke-Pearson | Biometrics 44(3):837 (1988) | [DOI 10.2307/2531595](https://doi.org/10.2307/2531595) | |

---

## 2. Fidelity / faithfulness

### 2.1. Fid+ và Fid- (Yuan et al. TPAMI; GraphFramEx)

**Định nghĩa.** [Yuan et al.](https://arxiv.org/abs/2012.15445) (mục 7.2.1) định nghĩa, với mặt nạ cứng $m_i$ và $N$ đồ thị:

- $Fid^{+}_{acc} = \frac1N\sum_i \big(\mathbb 1(\hat y_i = y_i) - \mathbb 1(\hat y_i^{1-m_i} = y_i)\big)$
- $Fid^{+}_{prob} = \frac1N\sum_i \big(f(G_i)_{y_i} - f(G_i^{1-m_i})_{y_i}\big)$
- $Fid^{-}_{acc}$ và $Fid^{-}_{prob}$ có cùng dạng nhưng thay $1-m_i$ bằng $m_i$ (chỉ giữ explanation).

Trong Yuan et al., $y_i$ là *dự đoán gốc*. Fid+ cao là tốt (bỏ explanation làm đổi dự đoán). Fid- thấp là tốt (chỉ giữ explanation vẫn ra dự đoán cũ). Mặt nạ mềm phải được chuẩn hóa và cắt ngưỡng hoặc xếp hạng để thành mặt nạ cứng.

[GraphFramEx](https://arxiv.org/abs/2206.09677) (mục 4.2) phân biệt hai "focus". *Phenomenon focus* tính theo nhãn thật $y$. *Model focus* tính theo dự đoán $\hat y$: $Fid^+ = 1 - \frac1N\sum_i \mathbb 1(\hat y_i^{G_{C\setminus S}} = \hat y_i)$ và $Fid^- = 1 - \frac1N\sum_i \mathbb 1(\hat y_i^{G_S} = \hat y_i)$. Bài gọi explanation có $Fid^-\approx 0$ là *sufficient* và có $Fid^+\approx 1$ là *necessary*.

**Đo cái gì.** Necessity (Fid+) và sufficiency (Fid-) của explanation đối với chính mô hình. Không cần ground truth. GraphFramEx nói rõ: "Our evaluation method does not require groundtruth from synthetic datasets and can be applied to any graph datasets in practice" ([arXiv:2206.09677](https://arxiv.org/abs/2206.09677), mục 1).

**Hạn chế đã được công bố.**
- *OOD do xóa.* [Zheng et al. (ICLR 2024)](https://arxiv.org/abs/2310.01820) chứng minh Fid+, Fid- và Fid∆ thường không khớp với định nghĩa explainability dựa trên lý thuyết thông tin, vì "potential distribution shifts when subgraphs are removed" (abstract).
- *Phụ thuộc kích thước (sparsity).* Yuan et al. (mục 7.3) chỉ ra Sparsity và Fid+/Fid- tương quan mạnh. Với mặt nạ mềm, sparsity do ngưỡng quyết định, và đổi ngưỡng làm tăng Sparsity đồng thời giảm Fid+. Họ đề nghị chỉ so Fid ở *cùng mức Sparsity*.
- *Phải đặt cạnh baseline ngẫu nhiên.* Yuan et al. so mọi explainer với "random designation baseline" ở từng mức sparsity (Hình 6–7 và các bảng kèm theo).
- *Phạm vi gốc.* GraphFramEx tự giới hạn ở node classification ("We scope ourselves to node classification tasks", abstract). Phụ lục bài chỉ bàn mở rộng sang graph classification như hướng tiếp theo. Định nghĩa của Yuan et al. thì áp dụng trực tiếp cho graph classification.

**Áp dụng cho repo.** Không cần ground truth. Chi phí là 2 forward pass cho mỗi đồ thị và mỗi ngân sách, nên khả thi ở 45k node. Với Tầng 2 (node), "xóa" node phải có định nghĩa cố định, ví dụ zero đặc trưng và bỏ cạnh liên đới. Cách xóa này chính là nguồn OOD, nên cần đối chứng như ở mục 2.3 và 2.4.

### 2.2. Characterization score (GraphFramEx)

**Định nghĩa** ([GraphFramEx, Eq. 1](https://arxiv.org/abs/2206.09677)): trung bình điều hòa có trọng số của $Fid^+$ và $1-Fid^-$:

$$\text{charact} = \frac{w_+ + w_-}{\frac{w_+}{Fid^+} + \frac{w_-}{1-Fid^-}} = \frac{(w_++w_-)\,Fid^+(1-Fid^-)}{w_+(1-Fid^-) + w_-\,Fid^+},\quad w_++w_-=1.$$

Thực nghiệm của bài dùng $w_+=w_-=0.5$. Bài cũng nêu AUC của đường Fid+/(1−Fid-) là một cách gộp khác, và các metric $Fid^+@K$, $(1-Fid^-)@K$ cho người chỉ quan tâm một chiều.

**Đo cái gì.** Explanation vừa đủ vừa cần ("characterization"). Bài so sánh charact với F1 gộp precision và recall. Charact thấp ngay khi một trong hai thành phần thấp.

**Hạn chế.** Charact thừa hưởng toàn bộ vấn đề OOD và phụ thuộc kích thước của Fid+/Fid-. Bài đánh giá ở kích thước explanation cố định (10 cạnh) và ở bốn cấu hình (phenomenon/model × mặt nạ cứng/mềm). Tức là charact chỉ so được khi cố định kích thước. Với đồ thị phân loại nhị phân, $Fid^+_{acc}$ dạng chỉ báo thường rất thưa, nên nên dùng bản xác suất. Đây là suy luận của ghi chú này, không phải phát biểu của bài.

**Không cần ground truth. Rẻ.** Kết luận thực nghiệm của bài liên quan trực tiếp đến repo: trên dữ liệu thật có đặc trưng node giàu thông tin, nhóm gradient/feature-based tốt hơn nhóm perturbation-based, và Saliency vừa có charact tổng thể cao nhất vừa nhanh nhất (mục 5.2). Lưu ý kết luận này rút ra trên node classification.

### 2.3. Robust fidelity $Fid_{\alpha}$ (Zheng et al., ICLR 2024)

**Định nghĩa** ([arXiv:2310.01820](https://arxiv.org/abs/2310.01820), Eq. 5–6). Gọi $E_\alpha$ là hàm lấy mẫu đồ thị ngẫu nhiên giữ nguyên tập đỉnh và giữ hoặc xóa từng cạnh độc lập. $\Psi(G)$ là explanation.

- $Fid_{\alpha_1,+} = \mathbb E\big[\hat P(Y) - \hat P_{\alpha_1,+}(Y)\big]$, trong đó $\hat P_{\alpha_1,+}$ là đầu ra của $f(G - E_{\alpha_1}(\Psi(G)))$.
- $Fid_{\alpha_2,-} = \mathbb E\big[\hat P(Y) - \hat P_{\alpha_2,-}(Y)\big]$, trong đó $\hat P_{\alpha_2,-}$ là đầu ra của $f(E_{\alpha_2}(G-\Psi(G)) + \Psi(G))$.
- $Fid_{\alpha_1,\alpha_2,\Delta} = Fid_{\alpha_1,+} - Fid_{\alpha_2,-}$.

Khi $\alpha_1=1, \alpha_2=0$ ta thu lại Fid gốc. Khi $\alpha_1=0, \alpha_2=1$ thì không còn OOD nhưng metric bằng 0 với mọi explainer, nên vô dụng. Theo Algorithm 1–2 ở phụ lục, $\alpha_1$ là tỷ lệ cạnh được lấy mẫu *từ explanation* để xóa, và $\alpha_2$ là tỷ lệ cạnh lấy mẫu từ phần *ngoài explanation*. Mỗi đồ thị lấy $M$ mẫu, mặc định $M=50$. Thực nghiệm chính dùng $\alpha_1 = 1-\alpha_2 = 0.1$. Lưu ý: văn bản ở mục định nghĩa $E_\alpha$ mô tả "each edge is included with probability α", ngược chiều với cách dùng trong Algorithm. Khi cài đặt nên theo Algorithm và ghi rõ quy ước.

**Đo cái gì.** Fidelity nhưng chỉ xóa *một phần nhỏ* explanation (hoặc phần bù), để đồ thị bị nhiễu vẫn gần phân phối huấn luyện. Bài chứng minh độ bền với distribution shift trong một lớp kịch bản (Proposition 3). Trên dữ liệu tổng hợp, metric mới tương quan tốt hơn với chuẩn vàng (edit distance tới ground truth, Table 1).

**Hạn chế.** Cần chọn $\alpha$, và lựa chọn tối ưu phụ thuộc vào độ "trơn" của $P_{Y|G}$, điều không biết trước (bài thảo luận sau Eq. 6). Chi phí là $M$ forward pass cho mỗi đồ thị và mỗi metric. Kiểm chứng thực nghiệm dựa vào dữ liệu có ground truth (BA-2motifs, MUTAG, ...). Bài định nghĩa trên *cạnh*; áp dụng cho node là một mở rộng của repo.

**Áp dụng cho repo.** Không cần ground truth khi dùng. Với khoảng 900 đồ thị test, M=50, 3 seed và vài mức ngân sách thì số forward pass ở mức hàng trăm nghìn. Khả thi trên Kaggle T4 nếu batch tốt; có thể giảm M sau khi kiểm tra phương sai (bài báo cáo rằng số mẫu mặc định là đủ, mục thời gian chạy ở phụ lục).

### 2.4. GInX-Eval (Amara, El-Assady, Ying)

**Định nghĩa** ([arXiv:2309.16223](https://arxiv.org/abs/2309.16223), mục 3.3). Xếp hạng cạnh theo trọng số explanation. Ở mỗi mức $t\in\{0.1,\dots,1\}$, xóa top-$t$ cạnh khỏi *cả train lẫn test*, fine-tune mô hình đã huấn luyện trên train mới, rồi đo trên test mới:

- $\text{GInX}(t) = 1 - \text{TestAcc}(t) = 1 - \frac{1}{N_{test}}\sum_i \mathbb 1\big(f(G_i\setminus\chi(h(G_i),t)) = y_i\big)$ (Eq. 3)
- $\text{EdgeRank} = \sum_{t=0,0.1,\dots,0.8} (1-t)\,\big(\text{GInX}(t+0.1)-\text{GInX}(t)\big)$ (Eq. 4)

**Đo cái gì.** Lượng thông tin thật sự của các cạnh được chọn, sau khi đã loại hiệu ứng OOD bằng fine-tune. EdgeRank đo khả năng xếp đúng thứ tự.

**Hạn chế (do chính tác giả nêu).** Fine-tune là bước tốn kém nhất. Tác giả viết: "GInX-Eval is not proposed as a systematic evaluation metric" mà là công cụ để soi sức mạnh thông tin thật của explainer (abstract và mục 3.3). Các cạnh tương quan có thể khiến accuracy không giảm cho đến khi cả nhóm bị xóa. Mô hình sau fine-tune không còn là mô hình đã được giải thích. Phát hiện chính: nhiều phương pháp, kể cả gradient-based, không tốt hơn chọn cạnh ngẫu nhiên.

**Áp dụng cho repo.** Không cần ground truth. Chi phí là $|t| \times$ số seed $\times$ số explainer lần fine-tune trên 8k đồ thị lớn. Chỉ nên làm như một kiểm chứng giới hạn (2–3 mức $t$, so với baseline ngẫu nhiên), không đưa vào bộ metric chính.

### 2.5. ROAR (Hooker et al., NeurIPS 2019)

**Định nghĩa** ([arXiv:1806.10758](https://arxiv.org/abs/1806.10758), mục 3). Với mỗi mức $t$, thay top-$t$ đặc trưng quan trọng nhất ở cả train và test bằng một giá trị không mang thông tin (ảnh: trung bình theo kênh), *huấn luyện lại từ khởi tạo ngẫu nhiên*, rồi đo accuracy. Lặp 5 lần ở mỗi $(e,t)$ để kiểm soát phương sai. So với một baseline gán độ quan trọng ngẫu nhiên.

**Đo cái gì.** Đặc trưng bị xóa có mang thông tin dự đoán hay không, sau khi đã loại hiệu ứng "giá trị thay thế nằm ngoài phân phối". Bài lập luận: không huấn luyện lại thì không biết accuracy giảm vì artefact OOD hay vì mất thông tin, và thực nghiệm không huấn luyện lại cho mức suy giảm lớn hơn nhiều.

**Hạn chế (do tác giả nêu).** Mô hình sau huấn luyện lại không phải mô hình gốc. Accuracy không giảm có thể do đặc trưng thật sự vô ích *hoặc* do thông tin dư thừa ở đặc trưng khác. Chi phí huấn luyện lại rất cao. GInX-Eval là phiên bản ROAR cho đồ thị, dùng fine-tune thay vì huấn luyện lại từ đầu.

**Áp dụng cho repo.** Không cần ground truth. Có thể áp dụng tốt cho *Tầng 1*: 11 kênh concept là đặc trưng rời rạc, nên ROAR "xóa kênh concept top-k rồi huấn luyện lại" có số cấu hình nhỏ. Tuy vậy vẫn tốn 3 seed × vài k × số mô hình lần huấn luyện GNN.

### 2.6. Deletion / insertion AUC (RISE, Petsiuk et al., BMVC 2018)

**Định nghĩa** ([arXiv:1806.07421](https://arxiv.org/abs/1806.07421), mục 4.1 và phụ lục). Deletion: xóa dần các pixel theo thứ tự độ quan trọng, vẽ xác suất lớp theo tỷ lệ đã xóa, lấy diện tích dưới đường cong. AUC thấp là tốt. Insertion: thêm dần pixel vào một canvas (bài dùng ảnh đã làm mờ), AUC cao là tốt.

**Hạn chế (do tác giả nêu).** Cách xóa hoặc chèn (hằng số, làm mờ, cắt) ảnh hưởng kết quả và có thể đưa vào "spurious evidence" đánh lừa bộ phân loại. Bài chọn hằng số cho deletion và làm mờ cho insertion, và dùng cùng chiến lược cho mọi phương pháp. Với đồ thị không có khái niệm "làm mờ"; insertion bắt đầu từ đồ thị rỗng là OOD nặng.

**Áp dụng cho repo.** Không cần ground truth. Deletion-AUC theo tỷ lệ node $r$ là dạng liên tục của Fid+ theo ngân sách, nên tránh được việc chọn một $k$ duy nhất. Chi phí bằng số mức × forward pass. Phải báo cáo cùng với baseline xóa node ngẫu nhiên ở cùng tỷ lệ.

### 2.7. RDT-fidelity (Zorro → BAGEL)

**Định nghĩa** ([BAGEL, Eq. 2–3](https://arxiv.org/abs/2206.13983); metric gốc từ [Zorro, Funke et al.](https://arxiv.org/abs/2105.08621)):

$$\mathcal F(S) = \mathbb E_{Y_S|Z\sim\mathcal N}\big[\mathbb 1_{f(X)=f(Y_S)}\big],\qquad Y_S = X\odot M(S) + Z\odot(1-M(S)).$$

Phần ngoài explanation được thay bằng nhiễu $Z$ lấy từ *phân phối thực nghiệm toàn cục của đặc trưng*. BAGEL lập luận cách này giữ điểm bị nhiễu trong phân phối dữ liệu. BAGEL cũng nêu rằng theo Zorro, explanation có RDT-fidelity cao thì ổn định.

**Biến thể cho explanation chỉ có cấu trúc.** BAGEL (Eq. 4) dùng sufficiency $= f(G)_j - f(G')_j$ và comprehensiveness $= f(G)_j - f(G\setminus G')_j$, lấy trung bình trên các mức top-$k\in\{1,5,10,20,50\}\%$.

**Hạn chế.** Phải giả định phân phối nhiễu. Thay đặc trưng theo phân phối biên vẫn có thể tạo tổ hợp đặc trưng phi thực tế. BAGEL loại Zorro khỏi thực nghiệm graph classification vì Zorro không áp dụng được ("We leave out Zorro as it is not applicable for the graph classification task"); bản thân RDT-fidelity thì vẫn định nghĩa được.

**Áp dụng cho repo.** Không cần ground truth. Hợp với *Tầng 1*: thay 11 kênh concept của node ngoài explanation bằng giá trị lấy mẫu từ phân phối kênh đó trên train. Chi phí là số mẫu nhiễu × forward pass.

### 2.8. GEF (GraphXAI)

**Định nghĩa** ([Agarwal et al., Eq. 3](https://arxiv.org/abs/2208.09339)): $\text{GEF} = 1 - \exp\big(-\mathrm{KL}(f(S_u)\,\|\,f(S_u'))\big)$, với $S_u'$ chỉ giữ top-$k$ đặc trưng hoặc node theo explanation. Đây là *unfaithfulness*, nên thấp là tốt. Về bản chất đây là Fid- dạng KL, bị chặn trong [0,1]. Không cần ground truth. Hạn chế giống Fid-: OOD và phụ thuộc $k$.

### 2.9. Faithfulness dạng tương quan (Bhatt et al., IJCAI 2020)

**Định nghĩa** ([arXiv:2005.00631](https://arxiv.org/abs/2005.00631), Def. 3): $\mu_F = \mathrm{corr}_{S}\big(\sum_{i\in S} g(f,x)_i,\; f(x) - f(x_{[x_S=\bar x_S]})\big)$, lấy trên các tập con ngẫu nhiên $S$ có kích thước cố định. Đo xem tổng attribution của một tập có dự báo đúng mức thay đổi đầu ra hay không. Dùng được cho attribution có dấu như grad×input. Hạn chế: phụ thuộc baseline $\bar x$ (bài nêu các lựa chọn: $f(\bar x)\approx 0$, trung bình train, baseline học được) và ước lượng bằng lấy mẫu. Không cần ground truth.

### 2.10. Cảnh báo chung về faithfulness

[Azzolin et al. (ICLR 2025)](https://arxiv.org/abs/2406.15156) cho thấy các metric faithfulness không thay thế được cho nhau: explanation tốt theo metric này có thể kém theo metric khác. Với GNN thường có tính injective, explanation trung thực tuyệt đối lại không mang thông tin. Kiến trúc modular (self-explainable, domain-invariant) thoát được kết quả này. Hệ quả cho repo: phải báo cáo *nhiều* metric faithfulness, và so sánh một GNN tự giải thích với GNN thường bằng cùng một metric cần được diễn giải thận trọng.

---

## 3. Stability và consistency

### 3.1. GraphXAI: GEA, GEF, GES, GECF/GEGF (Scientific Data 2023)

Nguồn: [Agarwal et al.](https://arxiv.org/abs/2208.09339), mục "Evaluation metrics", Eq. 2–5.

- **GEA** (Eq. 2): $\max_{M_g\in\zeta}\mathrm{JAC}(M_g, M_p)$, Jaccard với ground truth. **Cần ground truth**, nên không áp dụng cho repo.
- **GEF**: xem mục 2.8.
- **GES** (Eq. 4): $\max_{S_u'\in B(S_u)} D(M_p^{S_u}, M_p^{S_u'})$ với $D$ là khoảng cách cosine, và $B$ là lân cận nhiễu nhỏ (đặc trưng node và cạnh) mà trong đó hành vi mô hình giữ nguyên (cùng nhãn, chênh logit hoặc embedding ≤ δ). Đây là *instability*, thấp là tốt. Không cần ground truth. Khó ở chỗ phải định nghĩa nhiễu "vô cùng nhỏ" trên đồ thị. Yuan et al. (mục 7.2.3) cũng nêu: "selecting a proper amount of perturbations may be challenging".
- **GECF / GEGF**: fairness theo thuộc tính được bảo vệ. Không có thuộc tính tương ứng trong bài toán malware, nên không áp dụng.

### 3.2. Warnecke et al. (EuroS&P 2020)

Nguồn: [arXiv:1906.02108](https://arxiv.org/abs/1906.02108), mục 4.

- **Descriptive accuracy** (Def. 2): $DA_k(x,f_N) = f_N(x\mid x_1=0,\dots,x_k=0)_c$, tức xác suất lớp gốc sau khi zero $k$ đặc trưng liên quan nhất. Đường DA giảm càng dốc thì explanation càng tốt. Bài tóm gọn bằng diện tích dưới đường DA (ADA, Bảng 7). Về bản chất đây là deletion curve.
- **Descriptive sparsity** (Def. 3): chuẩn hóa relevance về $[-1,1]$, lập histogram $h$, rồi tính $\text{MAZ}(r) = \int_{-r}^{r}h(x)\,dx$. Explanation thưa có MAZ tăng dốc gần 0. Bài nhấn mạnh DA và sparsity "are not correlated and must both" được xét cùng nhau.
- **Completeness** (Def. 4): phương pháp sinh được explanation không suy biến cho mọi đầu vào.
- **Stability** (Def. 5): explanation không thay đổi giữa các lần chạy, đo bằng intersection size $IS(i,j) = |T_i\cap T_j|/k$ của top-$k$. Bài dùng $k=10$, và $k=50$ cho DAMD.
- **Efficiency** (Def. 6): không làm chậm quy trình của chuyên gia. Ví dụ phản diện: LEMNA mất khoảng 1 giờ cho mẫu DAMD lớn nhất có 530.000 đặc trưng.
- **Robustness** (mục 4.6): khả năng chống tấn công nhắm vào explanation.

Lưu ý: "stability" của Warnecke là ổn định *giữa các lần chạy của cùng một explainer trên cùng một mô hình*. Với grad×input thì tất định, nên luôn bằng 1 và không mang thông tin. Nó vẫn hữu ích cho explainer ngẫu nhiên (GNNExplainer, PGExplainer, GSAT ở chế độ lấy mẫu).

### 3.3. Fan et al. (IEEE TIFS 2021): Android malware

Nguồn: [arXiv:2008.05895](https://arxiv.org/abs/2008.05895), mục III-C.

- **Similarity** (Eq. 6): Dice trên top-$k$: $\mathrm{sim}(e_i(g),e_j(g'),k) = \frac{2|e_i^k(g)\cap e_j^k(g')|}{|e_i^k(g)|+|e_j^k(g')|}$.
- **Stability** (Eq. 7–8): trung bình Dice giữa các explanation do *cùng một explainer* sinh ra trên *một tập mô hình tương tự* $F=\{f_p\}$ ($\alpha>2$ mô hình có hiệu năng xấp xỉ nhau). Bài dựng mô hình tương tự bằng cách đổi số cây RF (98–101). Bài cũng lặp lại với 4 RF *chỉ khác random seed* (100 cây) và thấy kết quả stability tương tự (mục IV, RQ2, Hình 7).
- **Robustness** (Eq. 9–14): $\mathrm{rob}(m,x_i) = \mathrm{avg}(x_i,S(x_i)) - \mathrm{avg}(x_i,D(x_i))$, tức chênh giữa độ giống explanation với các mẫu cùng nhãn dự đoán và với các mẫu khác nhãn.
- **Effectiveness** (Eq. 15–18): đột biến top-$k$ đặc trưng (ví dụ 1→0), rồi xem dự đoán có lật hay không. Đây là Fid+ dạng nhị phân.

**Liên quan trực tiếp đến repo.** Stability của Fan et al. chính là *cross-seed consistency* trong cùng một domain Android malware. Đây là tiền lệ đã công bố cho chỉ số cross-seed Spearman/top-k mà repo đang dùng. Hạn chế: bài làm trên đặc trưng vector (RF, MLP, ...), không phải GNN. Dice top-$k$ phụ thuộc $k$. Với node trên các đồ thị khác nhau giữa các mô hình thì vẫn so được, vì cùng một đồ thị đầu vào có cùng tập node.

### 3.4. Các công trình khác về consistency giữa seed hoặc mô hình

- [GSAT (Miao et al., mục 3.2, Hình 5)](https://arxiv.org/abs/2201.12987): post-hoc explainer chạy trên các mô hình pre-train với seed khác nhau cho kết quả interpretation (ROC AUC) dao động mạnh. Bài kết luận post-hoc "highly sensitive to the pre-trained model". Đây là bằng chứng đã công bố rằng phương sai theo seed của mô hình là một trục đánh giá riêng.
- [Krishna et al.](https://arxiv.org/abs/2202.01602) (mục 3) đề xuất 6 metric bất đồng giữa hai explanation: feature agreement, rank agreement, sign agreement, signed rank agreement, rank correlation, pairwise rank agreement. Có thể dùng nguyên các định nghĩa này để so explanation giữa seed, giữa kiến trúc hoặc giữa explainer. Bài làm trên dữ liệu bảng, văn bản và ảnh, không làm trên GNN.
- [Longa et al.](https://arxiv.org/abs/2210.15304) (mục 5) đề xuất một trực quan hóa *định tính* về độ ổn định explanation trên toàn tập dữ liệu, không đưa ra metric định lượng.

Không tìm thấy bài GNN đã công bố nào định nghĩa một metric chuẩn "cross-seed explanation consistency" cho graph classification. Dự án nên ghi rằng mình đang mượn định nghĩa của Fan et al. và Krishna et al.

---

## 4. Sanity checks (Adebayo et al., NeurIPS 2018)

Nguồn: [arXiv:1810.03292](https://arxiv.org/abs/1810.03292), mục 1–5.

- **Model parameter randomization test.** So explanation trên mô hình đã huấn luyện với explanation trên mạng *cùng kiến trúc* có trọng số ngẫu nhiên. Bài làm hai cách: cascading (ngẫu nhiên hóa dần từ lớp trên xuống) và independent (từng lớp riêng). Nếu hai explanation giống nhau thì phương pháp không phụ thuộc tham số mô hình.
- **Data randomization test.** So với cùng kiến trúc huấn luyện trên nhãn bị hoán vị ngẫu nhiên. Nếu explanation không đổi thì phương pháp không phụ thuộc quan hệ giữa đầu vào và nhãn.
- **Metric so sánh**: Spearman có và không lấy trị tuyệt đối, SSIM, Pearson trên HOG. Hai metric sau dành cho ảnh. Với đồ thị nên dùng Spearman hoặc top-$k$ overlap trên node.

**Áp dụng cho repo.** Không cần ground truth. Rất rẻ với model randomization (chỉ cần khởi tạo lại trọng số rồi chạy lại grad×input). Đặc biệt quan trọng với grad×input: vì attribution nhân với $x$, bản thân đặc trưng đầu vào có thể chi phối bản đồ attribution ngay cả khi trọng số ngẫu nhiên. Điểm này là lập luận của ghi chú, cần kiểm bằng chính test này. Data randomization tốn thêm một lần huấn luyện cho mỗi kiến trúc; có thể chỉ chạy với 1 seed.

---

## 5. Sparsity, concentration và các taxonomy

| Metric | Định nghĩa | Nguồn | Ghi chú |
|---|---|---|---|
| Sparsity (tỷ lệ) | $\frac1N\sum_i(1-\frac{|m_i|}{|M_i|})$ | [Yuan et al., Eq. 5](https://arxiv.org/abs/2012.15445) | Cần mặt nạ cứng. Với ngân sách cố định thì metric này hằng, nên chỉ dùng để *khớp mức* khi so Fid. |
| Complexity (entropy) | $P_g(i)=\frac{|g_i|}{\sum_j|g_j|}$, $\mu_C=-\sum_i P_g(i)\ln P_g(i)$ | [Bhatt et al., Def. 4](https://arxiv.org/abs/2005.00631) | Dùng được cho attribution mềm và có dấu (lấy trị tuyệt đối). Thấp nghĩa là tập trung. |
| Sparsity (entropy trên mặt nạ) | $H(p)=-\sum_{\phi\in M}p(\phi)\log p(\phi)$, chặn trên bởi $\log|M|$ | [BAGEL mục 3.2](https://arxiv.org/abs/2206.13983) (theo Zorro) | Giống Bhatt nhưng trên mặt nạ đã chuẩn hóa. |
| MAZ | $\int_{-r}^r h(x)dx$ | [Warnecke Def. 3](https://arxiv.org/abs/1906.02108) | Dạng đường cong, không cần chọn $k$. |
| Sensitivity (max / avg) | $\mu_M=\max_{z\in N_r}D(g(x),g(z))$, $\mu_A=\int D(g(x),g(z))P_x(z)dz$ | [Bhatt et al., Def. 1–2](https://arxiv.org/abs/2005.00631) | Cùng ý với GES. |

**Phụ thuộc kích thước, quan trọng với repo.** Entropy chưa chuẩn hóa tăng theo $\log|V|$. Vì trung vị số node test gấp khoảng 2× so với train, so entropy thô giữa các đồ thị hoặc giữa các split sẽ lẫn hiệu ứng kích thước. Nên chuẩn hóa $H/\log|V|$, hoặc dùng "mass của top-$r\%$ node". Đây là suy luận từ định nghĩa, không phải phát biểu của các bài.

**Taxonomy.**
- [Yuan et al.](https://arxiv.org/abs/2012.15445) chia explainer instance-level thành gradient/feature-based, perturbation-based, decomposition, surrogate, và có thêm model-level. Metric gồm Fidelity+/-, Sparsity, Stability, Accuracy. Bài nói rõ Accuracy chỉ dùng được trên dữ liệu tổng hợp có ground truth (mục 7.2.4).
- [Longa et al.](https://arxiv.org/abs/2210.15304) (mục 5) dùng hai chiến lược: *plausibility* = AUROC giữa mặt nạ mềm và ground truth (cần ground truth), và *fidelity* tách thành sufficiency và comprehensiveness, lấy trung bình trên $N_t=100$ ngưỡng $t_k=k/N_t$, có bản chuẩn hóa $F'_{suf}$ theo số lớp. Quy trình gồm chuyển mặt nạ cạnh sang mặt nạ node (trung bình cạnh liên đới), lọc mặt nạ gần hằng ($\tau=10^{-3}$), và chuẩn hóa về [0,1] theo từng mẫu. Bài chỉ tính trên các mẫu được phân loại đúng. Đây là quy trình tiền xử lý đáng mượn để so được giữa các explainer.

---

## 6. Baseline cho graph classification

| Phương pháp | Loại | Giữ nguyên backbone? | Code | Khả thi trên FCG khoảng 45k node |
|---|---|---|---|---|
| **GNNExplainer** ([Ying et al. 2019](https://arxiv.org/abs/1903.03894)) | Post-hoc, tối ưu mặt nạ cạnh và đặc trưng cho từng mẫu bằng mutual information | Có, không đụng mô hình | [repo](https://github.com/RexYing/gnn-model-explainer); có sẵn trong PyG | Trung bình: mỗi đồ thị cần vài trăm bước tối ưu, mặt nạ có kích thước bằng số cạnh. Khả thi trên GPU cho khoảng 900 đồ thị nhưng tốn. Có tính ngẫu nhiên, nên cần đo stability kiểu Warnecke. |
| **PGExplainer** ([Luo et al. 2020](https://arxiv.org/abs/2011.04573)) | Post-hoc, một MLP trên embedding cạnh, học chung cho mọi mẫu (inductive) | Có | [repo](https://github.com/flyingdoog/PGExplainer); có trong PyG | Tốt khi suy luận (1 lần chạy MLP), cần một pha huấn luyện explainer. CFGExplainer lưu ý đầu vào PGExplainer có thể lên tới $[N^2, 2f]$ trong cài đặt ma trận dày đặc của họ ([Herath et al., mục thời gian giải thích](https://par.nsf.gov/servlets/purl/10387655)). Với edge list thưa thì chỉ còn $O(|E|)$. |
| **GSAT** ([Miao et al. 2022](https://arxiv.org/abs/2201.12987)) | Inherently interpretable: extractor $g_\phi$ học stochastic attention Bernoulli để bỏ cạnh, predictor $f_\theta$ dự đoán trên $G_S$, mục tiêu theo information bottleneck | Giữ *loại* backbone (bài dùng GIN và PNA làm $f_\theta$) nhưng **thêm extractor và đổi cách huấn luyện**. Có thể khởi tạo từ GNN đã pre-train rồi fine-tune (mục 4.6) | [repo](https://github.com/Graph-COM/GSAT) | Tốt: chi phí khoảng 2 lần forward GNN, attention theo cạnh. Là baseline gần nhất với "kỹ thuật huấn luyện giữ kiến trúc". |
| **CAL** ([Sui et al. 2022](https://arxiv.org/abs/2112.15089)) | Inherently interpretable: MLP attention cho node và cạnh tách đồ thị thành phần causal và trivial, kèm causal intervention | **Đổi mô hình**: thêm hai nhánh và hai bộ phân loại | [repo](https://github.com/yongduosui/CAL) | Trung bình: attention mềm trên mọi node và cạnh, chi phí khoảng 2–3 lần forward. |
| **ProtGNN** ([Zhang et al. 2022](https://arxiv.org/abs/2112.00911)) | Self-explaining dựa trên prototype; ProtGNN+ thêm conditional subgraph sampling | **Đổi mô hình**: thêm prototype layer. Encoder có thể là GCN/GAT/GIN | [repo](https://github.com/zaixizhang/protgnn) (dựa trên DIG) | **Kém**: bước prototype projection dùng MCTS để tìm subgraph (mục "Prototype Projection"), không khả thi với đồ thị khoảng 45k node nếu không cắt giảm mạnh. |
| **CFGExplainer** ([Herath et al. 2022](https://par.nsf.gov/servlets/purl/10387655)) | Post-hoc cho malware CFG: một mạng học điểm cho embedding node của GNN đích (coi là hộp đen), một mạng surrogate phân loại trên embedding đã nhân điểm, sau đó tỉa node lặp để ra subgraph. Đánh giá bằng accuracy của subgraph top-$k\%$ node (so với GNNExplainer, SubgraphX, PGExplainer) | Có (post-hoc) | [repo](https://github.com/dherath/CFGExplainer) | Trung bình: đầu vào $[N,f]$. Cài đặt gốc dùng ma trận kề dày đặc với $N=7352$ là số node tối đa, nên phải viết lại sang dạng thưa cho FCG 45k–240k node. |

Bài đáng nhớ trong domain: CFGExplainer tự nhận là công trình đầu tiên giải thích phân loại malware bằng GNN (abstract), và dùng "accuracy của subgraph top-$k$%" làm metric chính. Metric đó tương đương sufficiency theo nhãn thật.

---

## 7. Cách các bài chứng minh "giải thích tốt hơn mà không hại độ chính xác"

| Bài | Cách so sánh | Thống kê |
|---|---|---|
| GSAT ([mục 5, Bảng 2](https://arxiv.org/abs/2201.12987)) | Cùng backbone (GIN, PNA), so GSAT với backbone thường. Trung bình 10 lần với 10 seed. Explainer post-hoc chạy trên mô hình pre-train độc lập, chọn theo validation, không "cherry pick" | Không có kiểm định chính thức. Bài in đậm khi "mean−1·std của phương pháp > mean của backbone". Với fine-tune từ mô hình pre-train, bài viết "almost never hurts the original prediction performance" (mục 4.6) |
| ProtGNN ([mục Evaluations, Bảng 1](https://arxiv.org/abs/2112.00911)) | Cùng encoder (GCN/GAT/GIN), so với GNN gốc. 3 lần chạy với split ngẫu nhiên, báo cáo mean ± std | Không kiểm định. Kết luận "comparable" dựa trên bảng và Theorem 1 |
| CAL ([Bảng 2](https://arxiv.org/abs/2112.15089)) | Cắm CAL vào nhiều backbone, so với chính backbone đó. 10-fold CV trên TUDataset, split cố định cho MNIST/CIFAR-10 | mean ± std, không kiểm định |

**Nhận xét.** Các bài GNN self-explainable chủ chốt *không* dùng kiểm định non-inferiority chính thức. Họ dựa vào cùng backbone, nhiều seed hoặc fold, và mean ± std. Muốn chặt chẽ hơn thì có các nguồn phương pháp luận chính:
- [Bouthillier et al. (MLSys 2021)](https://arxiv.org/abs/2103.03098) khuyến nghị ngẫu nhiên hóa càng nhiều nguồn biến thiên càng tốt (khởi tạo, lấy mẫu dữ liệu, augmentation, cả HPO). Họ cũng khuyến nghị không kết luận chỉ từ trung bình mà dùng $P(A>B) = \frac1k\sum_i\mathbb 1\{R_i^A > R_i^B\}$ trên các cặp run, kèm kiểm định dựa trên Mann-Whitney. Kết luận "tốt hơn" khi kết quả vừa có ý nghĩa thống kê ($P(A>B)-CI_{min}>0.5$) vừa có ý nghĩa thực tế ($P(A>B)+CI_{max}>\gamma$).
- [DeLong et al. (1988)](https://doi.org/10.2307/2531595): kiểm định phi tham số cho hiệu của hai ROC AUC *tương quan*, tức hai mô hình trên cùng tập test. Áp dụng trực tiếp cho cặp (baseline, mô hình mới) trên cùng 903 APK test.
- [Demšar (JMLR 2006)](https://www.jmlr.org/papers/v7/demsar06a.html): so nhiều bộ phân loại trên nhiều dataset (Wilcoxon, Friedman + post-hoc). Repo chỉ có một dataset, nên chỉ phần phương pháp luận chung là áp dụng được.

---

## 8. Khuyến nghị cho `apkdetect`

Bối cảnh: chỉ GNN, không có ground truth, đồ thị lớn, 3 seed, ba nhóm cần so sánh: (A) GNN baseline, (B) kỹ thuật huấn luyện giữ kiến trúc, (C) GNN self-explainable mới.

### 8.1. Bộ metric chính (bắt buộc, chạy cho mọi mô hình × 3 seed)

1. **Sanity check trước tiên** ([Adebayo](https://arxiv.org/abs/1810.03292)). Chạy model-parameter randomization cho grad×input và cho trọng số nội tại của (C). Báo cáo Spearman và top-$r\%$ overlap giữa explanation của mô hình thật và mô hình khởi tạo ngẫu nhiên. Explainer không qua test này thì không đưa vào bảng so sánh. Data randomization: 1 seed cho mỗi kiến trúc.
2. **Fidelity theo ngân sách, có baseline ngẫu nhiên và khớp sparsity** ([Yuan](https://arxiv.org/abs/2012.15445), [GraphFramEx](https://arxiv.org/abs/2206.09677), [RISE](https://arxiv.org/abs/1806.07421)). Với Tầng 2, dùng ngân sách node $r\in\{1,5,10,20\}\%$ giống nhau cho mọi mô hình:
   - $Fid^+_{prob}$ và $Fid^-_{prob}$ theo *model focus* (theo $\hat y$, tức lớp dự đoán đã hiệu chỉnh), cùng charact với $w_+=w_-=0.5$ ở từng $r$.
   - Deletion-AUC trên lưới $r$ để không phụ thuộc vào một ngân sách duy nhất.
   - Mỗi số đều kèm *random-node baseline cùng $r$* (≥5 lần rút ngẫu nhiên) và báo cáo *chênh so với random*. Đây là cách duy nhất để so được giữa các kiến trúc có độ nhạy với xóa node khác nhau.
3. **Robust fidelity $Fid_{\alpha_1,+}$, $Fid_{\alpha_2,-}$** ([Zheng et al.](https://arxiv.org/abs/2310.01820)) với $\alpha_1=0.1$, $\alpha_2=0.9$ như thực nghiệm của bài, M=50 (giảm nếu phương sai cho phép), viết lại cho node. Đây là metric chính để trả lời phản biện "xóa node làm đồ thị ra ngoài phân phối".
4. **Tầng 1 (11 concept):** Fid+/Fid- ở mức concept, cộng **RDT-fidelity** ([BAGEL](https://arxiv.org/abs/2206.13983)/[Zorro](https://arxiv.org/abs/2105.08621)): thay các kênh concept ngoài explanation bằng mẫu từ phân phối kênh trên train, thay vì zero, để giảm OOD.
5. **Cross-seed consistency** ([Fan et al. stability](https://arxiv.org/abs/2008.05895), [Krishna et al.](https://arxiv.org/abs/2202.01602)). Với mỗi APK test và mỗi cặp seed, tính Dice/feature agreement của top-$r\%$ node, cùng Spearman (rank correlation) trên attribution node. Ở Tầng 1, dùng rank agreement trên 11 concept. Đây là trục mà (B) và (C) muốn cải thiện, và có tiền lệ đã công bố trong Android malware.
6. **Concentration**: entropy chuẩn hóa $H/\log|V|$ ([Bhatt](https://arxiv.org/abs/2005.00631) Def. 4, có chuẩn hóa để bỏ phụ thuộc kích thước), cùng tỷ lệ mass trong top-$r\%$ node. Luôn đặt cạnh Fid, vì sparsity mà không faithful thì vô nghĩa ([Warnecke](https://arxiv.org/abs/1906.02108): DA và sparsity phải xét cùng nhau).
7. **Efficiency**: thời gian và bộ nhớ của explanation cho mỗi APK ([Warnecke Def. 6](https://arxiv.org/abs/1906.02108); GraphFramEx gộp efficiency vào đánh giá).

### 8.2. Bổ sung (chạy giới hạn, không đưa vào bảng chính)

- **GInX-Eval / ROAR rút gọn** ([GInX-Eval](https://arxiv.org/abs/2309.16223), [ROAR](https://arxiv.org/abs/1806.10758)): 1 seed, 2 mức $t$ (ví dụ 10% và 20% node, hoặc top-1 và top-3 concept ở Tầng 1), so với random. Mục đích là kiểm tra kết luận fidelity không phải artefact OOD. Chính các tác giả nói đây không phải metric hệ thống.
- **Stability với nhiễu đầu vào (GES)** ([GraphXAI](https://arxiv.org/abs/2208.09339)): chỉ làm nếu định nghĩa được một nhiễu "giữ nguyên dự đoán" có ý nghĩa với FCG, ví dụ thêm vài node lá thư viện. Nếu không thì bỏ, vì Yuan et al. cũng thừa nhận việc chọn nhiễu là khó.
- **Bỏ qua** GEA, plausibility và GECF/GEGF vì cần ground truth hoặc thuộc tính bảo vệ.

### 8.3. Quy tắc công bằng khi so (A), (B), (C)

- Cùng cohort test, cùng ngưỡng và hiệu chỉnh khóa trên validation, cùng định nghĩa "xóa node", cùng lưới ngân sách, cùng số mẫu ngẫu nhiên, cùng 3 seed.
- Với (C), báo cáo **hai** loại explanation: trọng số nội tại *và* grad×input trên cùng mô hình. Như vậy so sánh với (A)/(B) không bị lẫn giữa "mô hình tốt hơn" và "explainer khác". Lý do: [Azzolin et al.](https://arxiv.org/abs/2406.15156) cho thấy faithfulness phụ thuộc kiến trúc, và các metric không thay thế nhau.
- Theo quy trình của [Longa et al.](https://arxiv.org/abs/2210.15304): chuẩn hóa mặt nạ về [0,1] theo từng mẫu, lọc mặt nạ gần hằng và báo cáo số mẫu bị lọc. Báo cáo tách theo mẫu dự đoán đúng hoặc sai, hoặc theo lớp malware/benign.

### 8.4. Chứng minh không hại độ chính xác cho (B) và (C)

- Cùng backbone, cùng 3 seed, cùng split thời gian. Báo cáo mean ± std theo seed, như GSAT, ProtGNN và CAL đang làm.
- Vì chỉ có 3 seed, kiểm định ở mức seed thiếu sức mạnh. Thêm kiểm định *trên mẫu* cho từng cặp seed: DeLong ([1988](https://doi.org/10.2307/2531595)) cho ROC-AUC, và paired bootstrap trên 903 APK cho PR-AUC/F1. Paired bootstrap là khuyến nghị của ghi chú này, không phải của một bài cụ thể.
- Khai báo trước một biên non-inferiority $\delta$ (ví dụ ΔPR-AUC ≥ −0.01) và kết luận khi cận dưới CI 95% của hiệu (mới − baseline) > −δ. Ngưỡng δ là lựa chọn của dự án, không có trong các bài đã đọc. Bổ sung $P(A>B)$ trên các cặp run theo [Bouthillier et al.](https://arxiv.org/abs/2103.03098).

### 8.5. Baseline GNN nên thêm (theo thứ tự khả thi)

1. **GSAT**: khả thi nhất và gần (B) nhất. Giữ loại backbone (GIN/GINE), có thể fine-tune từ checkpoint hiện có (mục 4.6 của bài), có code chính thức, cho attention theo cạnh. Dùng làm đối chứng trực tiếp cho cả (B) và (C).
2. **PGExplainer**: post-hoc, inductive, rẻ khi suy luận. Dùng làm explainer thay thế grad×input trên cùng checkpoint (A)/(B). Có trong PyG.
3. **GNNExplainer**: post-hoc chuẩn mực, tốn hơn. Chạy trên tập con test nếu cần, và đo stability giữa các lần chạy.
4. **CAL**: self-explainable thứ hai để so với (C). Đổi kiến trúc nên chỉ xếp vào nhóm (C).
5. **CFGExplainer**: post-hoc đặc thù malware. Đáng có vì gần domain, nhưng phải viết lại sang dạng thưa.
6. **ProtGNN**: không khuyến nghị cho đồ thị cỡ này vì bước MCTS projection.

---

## 9. Những điểm chưa xác minh hoặc cần đính chính

1. **GInX-Eval ở ICLR 2024: không xác minh được.** arXiv ghi "Preprint, Submitted to ICLR2024". Không tìm thấy bài trong proceedings ICLR 2024 (tìm trên `proceedings.iclr.cc` không có kết quả). Venue xác minh được là workshop XAI in Action, NeurIPS 2023 ([trang NeurIPS](https://neurips.cc/virtual/2023/75169)). Trang tác giả chỉ ghi "Dec, 2023". Nên trích là "arXiv 2023 / NeurIPS 2023 XAIA workshop".
2. **GraphFramEx và graph classification.** Bài tự giới hạn ở node classification. Áp dụng Fid/charact cho graph classification thì dựa trên định nghĩa của Yuan et al. và Zheng et al., không dựa trên kết luận thực nghiệm của GraphFramEx.
3. **BAGEL**: bản arXiv không ghi venue. Crossref có bản Springer CCIS (ECML PKDD workshop) năm 2026, nhưng ghi chú này không mở được trang Springer để đối chiếu nội dung. RDT-fidelity thuộc về Zorro (TKDE), BAGEL chỉ dùng lại.
4. **Krishna et al. ở TMLR**: chỉ dựa vào comment arXiv, chưa mở trang OpenReview/TMLR.
5. **Yuan et al. TPAMI**: Crossref cho DOI và năm 2022 (bản early access). Chưa xác minh số volume/issue.
6. **RISE ở BMVC 2018**: xác nhận qua trang tác giả và file supplementary trên BMVA archive. Chưa mở được trang bài chính trên BMVA archive.
7. **Repo code của Robust Fidelity**: chỉ có link trang `trustai4s-lab.github.io/fidelity` trong bài, chưa mở để kiểm repo bên dưới.
8. **Mâu thuẫn ký hiệu trong Zheng et al.**: định nghĩa $E_\alpha$ (giữ cạnh với xác suất α) ngược với Algorithm 1–2 (α là tỷ lệ cạnh *bị xóa* khỏi explanation). Ghi chú này theo Algorithm.
9. Không tìm thấy metric "cross-seed explanation consistency" *đã công bố cho GNN graph classification*. Định nghĩa gần nhất là stability của Fan et al. (TIFS 2021, mô hình không phải GNN) và các metric agreement của Krishna et al.
