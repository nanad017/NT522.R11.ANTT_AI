# Danh mục Tài liệu Tham khảo (References) cho `apkdetect`

Tài liệu này tổng hợp đầy đủ các bài báo khoa học và tài liệu kỹ thuật gốc được sử dụng làm nền tảng cho **dữ liệu, baseline phát hiện, giao thức đánh giá XAI v2 (2 tầng)** và **hai phương án cải tiến GNN (Phương án 1: MBFT & Phương án 2: ConceptGINE)**.

---

## 1. Dữ liệu & Giao thức đánh giá theo thời gian (Temporal Malware Evaluation)

1. **Allix, K., Bissyandé, T. F., Klein, J., & Le Traon, Y. (2016).** *AndroZoo: Collecting Millions of Android Apps for the Research Community.* MSR 2016. [PDF](https://androzoo.uni.lu/static/papers/androzoo-msr.pdf)
   - *Vai trò:* Nguồn APK cho cohort AndroZoo 10k (`9.855` mẫu usable).
2. **Pendlebury, F., Pierazzi, F., Jordaney, R., Kinder, J., & Cavallaro, L. (2019).** *TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time.* USENIX Security 2019. [USENIX](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury)
   - *Vai trò:* Cơ sở của temporal split (`2019–2021` train · `2022` val · `2023–2026` test) nhằm phản ánh concept drift thực tế.

---

## 2. Các Baseline ML & GNN

3. **Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008).** *LIBLINEAR: A Library for Large Linear Classification.* JMLR 9, 1871–1874. [JMLR](https://jmlr.org/papers/v9/fan08a.html) (`LinearSVC`)
4. **Breiman, L. (2001).** *Random Forests.* Machine Learning 45(1), 5–32. [DOI](https://doi.org/10.1023/A:1010933404324)
5. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* KDD 2016. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
6. **Kipf, T. N., & Welling, M. (2017).** *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907) (`GCN`)
7. **Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018).** *Graph Attention Networks.* ICLR 2018. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903) (`GAT`)
8. **Brody, S., Alon, U., & Yahav, E. (2022).** *How Attentive are Graph Attention Networks?* ICLR 2022. [arXiv:2105.14491](https://arxiv.org/abs/2105.14491) (`GATv2Conv`)
9. **Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019).** *How Powerful are Graph Neural Networks?* ICLR 2019. [arXiv:1810.00826](https://arxiv.org/abs/1810.00826) (`GIN`)
10. **Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., & Leskovec, J. (2020).** *Strategies for Pre-training Graph Neural Networks.* ICLR 2020. [arXiv:1905.12265](https://arxiv.org/abs/1905.12265) (`GINEConv` với đặc trưng cạnh)

---

## 3. Hiệu chỉnh xác suất, Phương pháp Giải thích & Metrics XAI v2

11. **Platt, J. (1999).** *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* Advances in Large Margin Classifiers, 61–74.
    - *Vai trò:* Platt scaling fit trên validation để đưa Linear SVM (margin) và toàn bộ ML/GNN về chung thang xác suất hiệu chỉnh $[0,1]$.
12. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
    - *Vai trò:* Cơ sở cho Temperature/Platt calibration và chỉ số ECE/Brier cho các GNN bị overconfident logit.
13. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
14. **Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020).** *From Local Explanations to Global Understanding with Explainable AI for Trees.* Nature Machine Intelligence 2, 56–67. [DOI](https://doi.org/10.1038/s42256-019-0138-9)
    - *Vai trò:* Exact TreeSHAP (`pred_contribs=True` trên XGBoost) và giải thích cây quyết định ở Tầng 2 ML.
15. **Saabas, A. (2014).** *Interpreting Random Forests.* (`treeinterpreter` exact decision-path feature contribution).
    - *Vai trò:* Đóng góp chính xác theo đường đi cây trên Random Forest thưa `2,25M` chiều ở Tầng 2 ML (thời gian chạy khả thi cho 903 APK × 300 cây).
16. **Shrikumar, A., Greenside, P., & Kundaje, A. (2017).** *Learning Important Features Through Propagating Activation Differences.* ICML 2017. [arXiv:1704.02685](https://arxiv.org/abs/1704.02685) (`Input × Gradient`)
    - *Vai trò:* Attribution cấp node/subgraph mở rộng được tới FCG 240k node ở Tầng 2 GNN.
17. **DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020).** *ERASER: A Benchmark to Evaluate Rationalized NLP Models.* ACL 2020. [ACL Anthology](https://aclanthology.org/2020.acl-main.408/)
    - *Vai trò:* Định nghĩa Comprehensiveness ($Fid_+$) và Sufficiency ($Fid_-$) theo lớp dự đoán $\hat{y}$.
18. **Amara, K., Ying, R., Zhang, Z., Han, Z., Shan, Y., Brandes, U., Schemm, S., & Zhang, C. (2022).** *GraphFramEx: Towards Systematic Evaluation of Explainability Methods for Graph Neural Networks.* Learning on Graphs (LoG 2022), PMLR 198. [PMLR](https://proceedings.mlr.press/v198/amara22a.html)
    - *Vai trò:* Chuẩn hóa $Fid_+$, $Fid_-$, **Characterisation Score ($C_{\text{score}}$)**, đánh giá induced-subgraph isolation và phát hiện ưu thế của gradient attribution trên đồ thị thực tế lớn.
19. **Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017).** *Evaluating the Visualization of What a Deep Neural Network Has Learned.* IEEE TNNLS 28(11), 2660–2673. [arXiv:1509.06321](https://arxiv.org/abs/1509.06321) (`AOPC`)
20. **Bhatt, U., Weller, A., & Moura, J. M. F. (2020).** *Evaluating and Aggregating Feature-based Model Explanations.* IJCAI 2020. [DOI](https://doi.org/10.24963/ijcai.2020/417) (Entropy & độ tập trung attribution)
21. **Hedström, A., Weber, L., Krakowczyk, D., Bareeva, D., Motzkus, F., Samek, W., Lapuschkin, S., & Höhne, M. M.-C. (2023).** *Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations and Beyond.* JMLR 24(34), 1–11. [JMLR](https://www.jmlr.org/papers/v24/22-0142.html)
22. **Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018).** *Sanity Checks for Saliency Maps.* NeurIPS 2018. [NeurIPS](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)
23. **Azzolin, S., Longa, A., Barbiero, P., Liò, P., & Passerini, A. (2025).** *Reconsidering Faithfulness in Regular, Self-Explainable and Domain Invariant GNNs.* ICLR 2025. [OpenReview](https://openreview.net/forum?id=1J7m7g0f2q) · [arXiv:2410.03382](https://arxiv.org/abs/2410.03382)
    - *Vai trò:* Cơ sở lý thuyết cho Research Gap: các thước đo faithfulness không thể thay thế lẫn nhau; cần kiểm định cả tính trung thực lẫn tính ổn định xuyên seed trên cả regular và self-explainable GNNs.

---

## 4. Nền tảng cho Phương án 1 (Faithfulness-Aware Training) & Phương án 2 (Ante-Hoc Interpretable GNN)

24. **Miao, S., Liu, M., & Li, P. (2022).** *Interpretable and Generalizable Graph Learning via Stochastic Attention Mechanism (GSAT).* ICML 2022, PMLR 162. [PMLR](https://proceedings.mlr.press/v162/miao22a.html) · [arXiv:2201.12987](https://arxiv.org/abs/2201.12987)
    - *Vai trò:* Nền tảng *Graph Information Bottleneck (GIB)* qua Concrete/Gumbel-Sigmoid stochastic attention gate và KL sparsity penalty $D_{\text{KL}}(q(z|G) \| \text{Bern}(r))$ — được điều chỉnh cho cả Phương án 1 (stochastic masking regularization) và Phương án 2 (node-level stochastic attention gate).
25. **Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020).** *Concept Bottleneck Models (CBM).* ICML 2020, PMLR 119. [PMLR](https://proceedings.mlr.press/v119/koh20a.html)
    - *Vai trò:* Nền tảng thiết kế nhánh cộng tính tường minh theo 11 security concepts trong Phương án 2 (`ConceptGINE`).
26. **Ying, R., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019).** *GNNExplainer: Generating Explanations for Graph Neural Networks.* NeurIPS 2019. [NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/d80b7040b773199015de6d3b4293c8ff-Abstract.html)
27. **Wu, Y.-X., Wang, X., Zhang, A., He, X., & Chua, T.-S. (2022).** *Discovering Invariant Rationales for Graph Neural Networks (DIR).* ICLR 2022. [arXiv:2201.12872](https://arxiv.org/abs/2201.12872)
    - *Vai trò:* Cảm hứng về tách tín hiệu nhân quả (security behaviors) khỏi môi trường/shortcut (opcode distribution) để chống suy giảm theo thời gian.
28. **He, Y., Liu, Y., Wu, L., Yang, Z., Ren, K., & Qin, Z. (2022).** *MsDroid: Identifying Malicious Snippets for Android Malware Detection.* IEEE TIFS 18, 2248–2263. [DOI](https://doi.org/10.1109/TIFS.2022.3231757)
    - *Vai trò:* Đối chiếu hướng cắt tỉa cứng FCG quanh sensitive API (làm rõ ưu điểm giữ nguyên đồ thị + soft dual-stream bottleneck của Phương án 2).
29. **XGCN-GAT (2024).** *Explainable Android Malware Detection with Hybrid GCN-GAT, SHAP, and GNNExplainer.* MDPI Machine Learning and Knowledge Extraction 6(5), 180. [MDPI](https://www.mdpi.com/2624-800X/6/5/180)
    - *Vai trò:* Tham chiếu kết hợp nhánh GNN + đánh giá định lượng faithfulness & stability cho APK.
30. **GRED (2026).** *GRED: GNN-based Robust and Explainable Android Malware Detection via Top-K Region Pooling.* Applied Soft Computing, 114689. [DOI](https://doi.org/10.1016/j.asoc.2026.114689)
    - *Vai trò:* Cảm hứng cho cơ chế gom vùng nhạy cảm theo concept (cải tiến từ `GREDApprox` trong `src/android_models/models/gred.py` thành **Concept-Conditioned Attention Pooling** có thể huấn luyện end-to-end không cần tiền xử lý vùng cứng).

---

## 5. Shortcut APK bị pack và huấn luyện bền theo nhóm (10/12/2026, [packing-shortcut.md](research/packing-shortcut.md))

31. **Aghakhani, H., et al. (2020).** *When Malware is Packin' Heat: Limits of Machine Learning Classifiers Based on Static Analysis Features.* NDSS 2020.
    - *Vai trò:* Giải thích vì sao FCG dưới 1k node gần như luôn là malware: classifier tĩnh học "bị pack" thành "độc hại". Là cơ sở để phân tầng app bị pack/stub.
32. **Arp, D., et al. (2022).** *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.
    - *Vai trò:* Các lỗi spurious correlation và sampling bias; là lý do bắt buộc báo cáo baseline shortcut (`−log nodes`).
33. **Geirhos, R., et al. (2020).** *Shortcut Learning in Deep Neural Networks.* Nature Machine Intelligence 2.
    - *Vai trò:* Khung khái niệm cho shortcut kích thước đồ thị.
34. **Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020).** *Distributionally Robust Neural Networks for Group Shifts.* ICLR 2020.
    - *Vai trò:* Group DRO với nhóm = nhãn × tầng pack, đề xuất cho ConceptGINE-PG.
35. **Liu, E. Z., et al. (2021).** *Just Train Twice: Improving Group Robustness without Training Group Information.* ICML 2021.
    - *Vai trò:* Phương án thay thế khi tiêu chí tầng pack không chắc chắn.
36. **Bevilacqua, B., Zhou, Y., & Ribeiro, B. (2021).** *Size-Invariant Graph Representations for Graph Classification Extrapolations.* ICML 2021.
    - *Vai trò:* Readout bất biến kích thước.
37. **Buffelli, D., Liò, P., & Vandin, F. (2022).** *SizeShiftReg: a Regularization Method for Improving Size-Generalization in Graph Neural Networks.* NeurIPS 2022.
    - *Vai trò:* Regularizer kích thước tùy chọn cho ConceptGINE-PG.
38. **Koh, P. W., et al. (2020).** *Concept Bottleneck Models.* ICML 2020.
    - *Vai trò:* Cơ sở cho việc đưa "packed/stub" thành concept tường minh trong đầu logit cộng tính.


## Thử nghiệm readout GCN trên FCG ngày 14/12/2026

- [Kipf & Welling, ICLR 2017](https://openreview.net/forum?id=SJU4ayYgl). Dùng lại encoder GCN hai tầng của baseline, gồm các đối chứng thu hẹp chiều.
- [Interpretable and Parameter Efficient Graph Neural Additive Models with Random Fourier Features, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8caa0e69d7e5bef025e118da9ff35a6c-Abstract-Conference.html). Tham khảo nguyên lý cộng tính. Phép chiếu điểm node, nhánh concept tuyến tính và cách chia trọng số mean/top-k là [thiết kế thử nghiệm nội bộ](../archive/research/fcg-node-evidence.md). Các lượt này không sử dụng RFF.

## GCN vòng 2 ngày 14/12/2026

Giữ encoder GCN của Kipf & Welling như vòng 1. [RankNet, Burges và cộng sự, ICML 2005](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) là cơ sở của pairwise logistic loss. Quy tắc ghép cặp theo log2 kích thước FCG, hệ số 0,5 và nhánh trung bình theo 11 concept khởi tạo 0 là lựa chọn nội bộ trong [R1–R9](../archive/research/residual-gcn.md).

### GCN với nhánh concept có giới hạn

[Vòng 3](research/bounded-residual-gcn.md) giữ GCN và nhánh concept vòng 2. Nhân logit nhánh với α hoặc dùng b × tanh(logit/b) là hai điều chỉnh nội bộ để kiểm soát tỷ trọng nhánh. Giải thích Grad×Input dùng chung giao thức, phân rã nội tại báo riêng. Đề xuất nhất quán đóng góp node giữa hai lần dropout là giả thuyết nội bộ tiếp nối đối chứng Self-Consistency, chưa có kết quả thực nghiệm.

## Nhất quán đóng góp node (17/12/2026)

[Đề xuất nội bộ trên B2](research/bounded-residual-gcn.md) dùng hai lượt dropout để đo dao động trên cùng FCG. [Cách triển khai](../archive/research/node-17.md) mở rộng phân rã tuyến tính cục bộ của ResidualGCN sang batch và mặt nạ dropout, thêm khoảng cách L2 giữa đóng góp có dấu đã chuẩn hóa. Đối chứng hai lượt BCE tách ảnh hưởng của số lượt tính khỏi ảnh hưởng của loss. Giữ Grad×Input để so sánh ngoài phương pháp, intrinsic để kiểm tra cơ chế.

## Xếp hạng ở vùng FPR thấp, đề xuất 17/12/2026

[Zhu và cộng sự, ICML 2022](https://proceedings.mlr.press/v162/zhu22g.html) nghiên cứu tối ưu partial AUC bằng các hàm mục tiêu DRO. Dùng làm cơ sở để tập trung vào mẫu âm có điểm cao. [Thử nghiệm FPR-17](../archive/research/fpr-17.md) giữ BCE của B2 và thêm loss logistic theo cặp kiểu RankNet trên mẫu âm khó của train. Đây là xấp xỉ thăm dò, không tuyên bố tái lập thuật toán hay kết quả của bài báo. Khác Group DRO của recall-16 ở cách xác định rủi ro.

## HardCons-18 và đối chứng xếp hạng (20/12/2026)

[HardCons-18](../archive/research/hardcons-18.md) kế thừa loss nhất quán đóng góp node của Node-17 và lấy cặp âm khó của FPR-17. GIN mean là ablation nội bộ thay tổng láng giềng bằng trung bình trong GINConv, giữ MLP và ε học được. GAT, GraphSAGE và B2 giảm hệ số nhất quán xuống 0,01 hoặc 0,02. Để đo riêng tác dụng xếp hạng, [so sánh bổ sung](../scripts/report_hard_increment.py) ghép hai lượt dropout cùng backbone và cùng trọng số nhất quán, thay trọng số xếp hạng từ 0 lên 0,1.

## Late B2 (20/12/2026)

[Thử nghiệm nội bộ](../archive/results/late-b2-20/README.md) ghép B2 với hai lượt dropout và khoảng cách đóng góp node của Node-17 trong 4 epoch cuối. Mốc 12/16 là giả thuyết về thời điểm áp dụng, giữ lịch cosine và tổng ngân sách epoch. Đối chứng cùng lịch tách tác dụng của dropout lần hai khỏi hệ số phạt 0,01.
