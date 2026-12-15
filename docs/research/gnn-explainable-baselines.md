# Baseline GNN hướng giải thích cho phát hiện malware Android trên FCG

Cập nhật 13/12/2026. Khảo cứu chọn ba ứng viên từ tài liệu nghiên cứu. Benchmark chính gồm GSAT-GINE + Self-Consistency và Dual-Channel GINE. G-NAMRFF được gác sau pilot vì vượt ngân sách huấn luyện. GCN/GAT/GIN/GINE là baseline phát hiện. ConceptGINE và ConceptGINE-PG là phương pháp nội bộ đã thử; cả hai chưa đạt mục tiêu detection so với GCN. GCN + nhánh concept là phương pháp mới đang được xem xét.

## 1. Baseline ưu tiên từ 2025

| Ưu tiên | Phương pháp | Vai trò và khả năng chuyển sang FCG |
|---|---|---|
| 1 | **GSAT-GINE + Self-Consistency** (ICLR 2026, ICORE A*) | SC là loss tinh chỉnh của Tai và cộng sự, áp dụng trên GSAT. Giữ GINE với đặc trưng cạnh và lịch 16 epoch. Đánh giá cả biến thể có SC trên FCG. [Bài báo](https://proceedings.iclr.cc/paper_files/paper/2026/hash/32f227c41a0b4e36f65bebb4aeda94a2-Abstract-Conference.html) · [ICORE](https://portal.core.edu.au/conf-ranks/2273/) |
| 2 | **G-NAMRFF** (NeurIPS 2025, ICORE A*) | Đối chứng cộng tính cho cả node và concept. Chuyển Laplacian dense sang sparse, kiểm tra logit và gradient trên đồ thị nhỏ. Code gốc dùng liên kết và đặc trưng node, bỏ qua thuộc tính cạnh. [Bài báo](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8caa0e69d7e5bef025e118da9ff35a6c-Abstract-Conference.html) · [Code](https://github.com/FujitsuResearch/GNAM-RFF) · [ICORE](https://portal.core.edu.au/conf-ranks/?by=all&search=NeurIPS&source=ICORE2026) |
| 3 | **Dual-Channel GNN** (ICML 2025, ICORE A*) | Kết hợp SE-GNN chọn cấu trúc với nhánh luật trên đặc trưng toàn cục. Dùng cấu hình GSAT và chuyển backbone sang GINE cho FCG dự án. Giữ hai kênh gốc; đặc trưng tổng hợp phải lấy từ đầu vào FCG chung, khóa trước và ghi rõ cách chuyển thể. Đối chiếu với GSAT-GINE thuần. [Bài báo](https://proceedings.mlr.press/v267/azzolin25a.html) · [Code GOOD](https://github.com/steveazzolin/beyond-topo-segnns) · [ICORE](https://portal.core.edu.au/conf-ranks/1121/) |

**Đối chứng Android.** ANAKIN (2026) dùng đồ thị API và GNNExplainer hậu kiểm. Tạp chí *Cybersecurity* là Q1 trong Computer Networks and Communications theo SJR 2025. Nếu tái hiện ANAKIN, giữ chung split và cohort cho detection, ghi rõ biểu diễn đầu vào khác và báo XAI API graph riêng vì node và concept khác FCG chung. [Bài báo](https://link.springer.com/article/10.1186/s42400-026-00552-z) · [SJR](https://www.scimagojr.com/journalsearch.php?clean=0&q=21101019779&tip=sid)

**Dự phòng.** CIFlow-GNN (*Pattern Recognition*, 2026, SJR 2025 Q1) có mã graph classification nhưng dựng adjacency và Laplacian dense. Một ma trận FP32 cho 245k node đã khoảng 240 GB, nên ưu tiên các ứng viên thưa trước. LogiX-GIN (NeurIPS 2025) cho luật logic và attribution node, với nhị phân hóa đầu vào và teacher distillation làm thay đổi ngân sách. GSAT thuần (2022) là đối chứng cho SC và Dual-Channel. GMT-lin (2024) là phương án dự phòng. [Bài CIFlow-GNN](https://www.sciencedirect.com/science/article/pii/S0031320326001433) · [Mã CIFlow-GNN](https://github.com/YJYTJ/CIFlow-GNN) · [SJR](https://www.scimagojr.com/journalsearch.php?clean=0&q=24823&tip=sid) · [Bài LogiX-GIN](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a8c893712cb7858e49631fb03c941f8d-Abstract-Conference.html)

### Kiểm toán lịch sử chạy ngày 13/12/2026

- Rà mã, config, báo cáo, archive, log Git, registry Kaggle local và các artifact theo tên trong `/run/media/odixe/ORICO/apkdetect`. Chưa tìm thấy pilot, checkpoint hay báo cáo cho GSAT thuần, GSAT + SC, Dual-Channel, G-NAMRFF, GMT-lin, LogiX-GIN hoặc CIFlow-GNN. Các lượt ConceptGINE/PG dùng thành phần lấy ý tưởng GSAT và consistency thuộc phương pháp nội bộ.
- ANAKIN đã có smoke của bản tái hiện trên **7 đồ thị, 99 transitions** và có config/train entry point. Smoke mới ở giai đoạn `raw_pre_fit`. Thư mục ORICO `experiments/anakin/` chỉ có `STATUS.md` ghi chưa có run hoàn chỉnh trên cohort. [Báo cáo smoke](../APK_EXTRACTION_IMPLEMENTATION_REPORT.md#consumers-and-transport) · [Config](../../configs/models/anakin.yaml)
- GRED và SIGDroid có artifact chuyển đổi đồ thị ở mức xấp xỉ cấu trúc. Hai thư mục ORICO tương ứng chỉ có `STATUS.md` ghi chưa có run hoàn chỉnh. Bản GRED còn thiếu các từ điển đặc trưng chính xác của bài gốc. [Báo cáo triển khai](../APK_EXTRACTION_IMPLEMENTATION_REPORT.md)
- Đã chạy đủ GCN/GAT/GIN/GINE và ConceptGINE/PG theo 16 epoch. MBFT đã chạy theo công thức cũ. Xem exact ref, seed và artifact trong [CONTINUE.md](../../CONTINUE.md).

### Lượt benchmark trên FCG

**GSAT-GINE + SC** được chọn làm đại diện họ GSAT. Lượt GSAT-GINE thuần đã xóa khi còn QUEUED. Bản SC dùng node extractor, mặt nạ cạnh bằng tích hai cổng node, BCE cộng KL Bernoulli với prior giảm từ 0,9 xuống 0,5. Thêm L1 giữa attention cạnh tái tính từ embedding gốc và embedding đã che cạnh ở bốn epoch cuối, với gradient qua embedding bị chặn trong thành phần SC. Backbone vẫn cập nhật theo BCE và KL. Đây là chuyển thể cố định 16 epoch. [GSAT](https://proceedings.mlr.press/v162/miao22a.html) · [Self-Consistency](https://proceedings.iclr.cc/paper_files/paper/2026/hash/32f227c41a0b4e36f65bebb4aeda94a2-Abstract-Conference.html)

**Dual-Channel GINE** đã gửi đủ ba seed. Giữ GSAT-GINE làm kênh cấu trúc, dùng linear trên global mean đặc trưng FCG làm kênh thứ hai, và kết hợp bốn điểm khái niệm qua lớp có trọng số từ chuẩn của các cột tham số. Global mean thay sum mặc định để hạn chế đường dẫn trực tiếp từ số node vào score. [Mã tác giả](https://github.com/steveazzolin/beyond-topo-segnns)

**G-NAMRFF** dừng ở pilot. Giữ độ rộng 100 RFF và 5 hạng Laplacian, với tích sparse đúng hướng phép nhân trong code gốc. Mean pooling giữ logit cộng tính. Tính theo khối đặc trưng và tái tính activation khi backward để giới hạn bộ nhớ. Pilot mất 5.659,8 s mỗi epoch trên T4 với đỉnh cấp phát GPU khoảng 2,7 GiB. Chi phí RFF tăng theo số node nhân số đặc trưng đầu vào và số RFF. Đã gác mô hình khỏi benchmark chính. [Mã tác giả](https://github.com/FujitsuResearch/GNAM-RFF)

Exact ref, overlay và thứ tự thu ghi trong [CONTINUE.md](../../CONTINUE.md).

## 2. Ứng viên khuyến nghị

### 2.1. GSAT + Self-Consistency (ICLR 2026), gồm cả nền GSAT (ICML 2022)

**Trích dẫn.**
- Wenxin Tai, Ting Zhong, Goce Trajcevski, Fan Zhou. *Self-Consistency Improves the Trustworthiness of Self-Interpretable GNNs.* ICLR 2026. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/32f227c41a0b4e36f65bebb4aeda94a2-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10008008)
- Siqi Miao, Mia Liu, Pan Li. *Interpretable and Generalizable Graph Learning via Stochastic Attention Mechanism.* ICML 2022, PMLR 162. [PMLR](https://proceedings.mlr.press/v162/miao22a.html) · [arXiv:2201.12987](https://arxiv.org/abs/2201.12987)
- Liên quan, cùng nhóm: Tai, Zhong, Trajcevski, Zhou. *Redundancy Undermines the Trustworthiness of Self-Interpretable GNNs.* ICML 2025, PMLR 267. [PMLR](https://proceedings.mlr.press/v267/tai25a.html). Bản mở rộng: Tai, Zhou, Azzolin, Trajcevski, Zhong, Zhang, Yu. *Consensus-Driven Distillation for Trustworthy Explanations in Self-Interpretable GNNs.* IEEE TPAMI 2026, [DOI 10.1109/TPAMI.2026.3722391](https://doi.org/10.1109/tpami.2026.3722391) (metadata xác minh qua Crossref).

**Venue và rank.** ICLR và ICML: CORE A* (CORE2023 và ICORE2026, [CORE portal](https://portal.core.edu.au/conf-ranks/?search=ICLR&by=all&source=ICORE2026)). TPAMI: quartile SJR chưa xác minh trực tiếp.

**Cơ chế.** GSAT gắn một extractor MLP lên embedding của GNN để sinh xác suất giữ cho từng cạnh (hoặc từng node). Nó lấy mẫu mask Bernoulli bằng concrete relaxation, rồi chạy lại GNN có mask để phân loại. Một số hạng information bottleneck (KL tới prior Bernoulli r) ép mask thưa. SC (ICLR 2026) thêm loss `|att_old − att_new|`. Hai mask so sánh là mask tính từ embedding gốc và mask tính lại từ embedding của đồ thị đã nhân mask. Loss này buộc giải thích ổn định với chính nó, và theo tác giả, liên hệ trực tiếp với faithfulness. Trong code, `train_ft` nạp checkpoint GSAT đã huấn luyện, đóng băng các lớp conv, rồi tinh chỉnh extractor và đầu phân loại với loss `CE + reg + SC`.

**Backbone.** Giữ backbone chuẩn. Repo GSAT có sẵn `GINEConv` có đặc trưng cạnh ([src/models/gin.py](https://github.com/Graph-COM/GSAT/blob/main/src/models/gin.py)). Như vậy so sánh trực tiếp được với baseline GINE.

**Đầu ra giải thích.** Điểm attention trong [0, 1] cho mỗi cạnh (`learn_edge_att=true`) hoặc mỗi node (`learn_edge_att=false`, explainer MLP chạy trên embedding node). Điểm này được dùng ngay trong forward, nên deletion/insertion theo node là đánh giá trên chính cơ chế quyết định. Tier 1 dùng phép xóa từng kênh trong 11 concept được chấm, cùng cách áp dụng cho mọi GNN.

**Độ phức tạp.** Thưa, O(L·E·d) mỗi forward, cộng extractor O(N·d²) hoặc O(E·d²). GSAT gồm hai forward GNN mỗi bước (`get_emb` và forward có mask). SC thêm forward thứ ba. Không có adjacency dense, không liệt kê subgraph, không MCTS, không tối ưu riêng từng đồ thị.

**Code và license.** GSAT: [Graph-COM/GSAT](https://github.com/Graph-COM/GSAT), MIT. SC: [ICDM-UESTC/SelfConsistencyXGNN](https://github.com/ICDM-UESTC/SelfConsistencyXGNN), **không có file license** (mặc định giữ toàn quyền). Ensemble ICML 2025: [ICDM-UESTC/TrustworthyExplanation](https://github.com/ICDM-UESTC/TrustworthyExplanation), không có license. Distillation TPAMI: [ICDM-UESTC/ConsensusDistillation](https://github.com/ICDM-UESTC/ConsensusDistillation), không có license. Đề xuất viết lại loss SC theo bài báo trên nền code GSAT (MIT). Phần SC ngắn, khoảng mười dòng (`trainer.py`, `GSATSCTrainer.__loss__` và `_train_batch`), nên tránh được vướng license.

**Chuyển sang FCG.** Dùng GINE có mặt nạ node được ánh xạ vào các cạnh có hướng, giữ đặc trưng cạnh và loader của dự án. Bản benchmark chính huấn luyện từ đầu 16 epoch. Nếu đánh giá SC, khóa trước lịch và ngân sách của cả GSAT đối chứng lẫn biến thể SC. Pilot T4 đo thời gian, VRAM và kiểm tra checkpoint đầy đủ.

**Rủi ro.** Loss information bottleneck có thể làm giảm PR-AUC so với GINE. Đây là đánh đổi đúng với vai trò "mô hình giải thích tốt". Ghi nhận và báo cáo đủ, không tinh chỉnh trên test.

### 2.2. G-NAMRFF (NeurIPS 2025)

**Trích dẫn.** Thummaluru Siddartha Reddy, Vempalli Naga Sai Saketh, Mahesh Chandran. *Interpretable and Parameter Efficient Graph Neural Additive Models with Random Fourier Features.* NeurIPS 2025, Main Track. [Proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/8caa0e69d7e5bef025e118da9ff35a6c-Abstract-Conference.html)

**Venue và rank.** NeurIPS: CORE A* (CORE2023 và ICORE2026).

**Cơ chế.** Mở rộng GNAN (Graph Neural Additive Network). Trước tiên, đặc trưng node được lọc bằng một đa thức Laplacian học được (FIR filter, R hệ số). Sau đó mỗi đặc trưng j qua một hàm một biến f_j, xấp xỉ Gaussian process bằng Random Fourier Features với một basis RFF dùng chung. Đầu ra node là Σ_j f_j(x̃_ij). Đồ thị dùng sum/mean/max pooling (mặc định `add`). Như vậy với sum pooling, logit = Σ_i Σ_j f_j(x̃_ij), một phân rã chính xác.

**Backbone.** Kiến trúc mới, không phải message passing kiểu GIN. Không dùng đặc trưng cạnh.

**Đầu ra giải thích.** Ma trận đóng góp node × đặc trưng (`forward(..., visualize=True)` trả về đóng góp từng đặc trưng ở cấp node) và độ quan trọng toàn cục từng đặc trưng (`get_feature_importance`). Từ đó lấy trực tiếp điểm node (tổng theo đặc trưng) và điểm kênh concept (tổng trên 12 cờ concept hoặc nhóm opcode). Các đóng góp này cho phép giải thích nội tại ở cả hai tầng. Giữ phép chấm chung và báo các đóng góp nội tại ở bảng bổ sung. Lưu ý: x̃ là đặc trưng đã lọc, trộn thông tin láng giềng R-hop. Vì vậy điểm node không hoàn toàn cục bộ, và khi xóa node cần chạy lại bộ lọc. Protocol deletion của ta vẫn làm được việc này.

**Độ phức tạp.** Code chính thức (`models/gnamrff_graph.py`) dựng Laplacian **dense** bằng `to_dense_adj` cho cả batch, rồi nhân ma trận lũy thừa (O(N³), bộ nhớ O(N²)). Với N = 45k, riêng ma trận đã khoảng 8 GB, còn 245k thì không chạy được. Cần thay bằng lan truyền thưa L^k·X (O(R·E·F)). Đây là phép biến đổi tương đương về toán, không đổi mô hình. Phần RFF tốn O(N·F·M) với F = 274, M = 100. Autograd giữ khoảng N·F·M số thực, tức khoảng 5 GB cho 45k node. Đồ thị 245k node cần gradient checkpointing theo đặc trưng hoặc giảm M xuống khoảng 32.

**Code và license.** [FujitsuResearch/GNAM-RFF](https://github.com/FujitsuResearch/GNAM-RFF), BSD-3-Clause.

**Chuyển sang FCG.** Tính tuần tự các tích Laplacian thưa với đặc trưng, cùng chuẩn hóa và hướng phép nhân như mã gốc. Giữ preprocessing đầu vào chung. Nếu dùng mean pooling để hạn chế ảnh hưởng kích thước, ghi rõ khác biệt với mặc định sum của code gốc; mean vẫn giữ phân rã cộng tính với hệ số (1/N). Kiểm tra logit, attribution và gradient giữa dense và sparse trên đồ thị nhỏ có hướng và đồ thị có node cô lập. Pilot trên FCG lớn kiểm tra bộ nhớ của RFF. Tách khối đặc trưng hoặc tái tính activation khi backward nếu cần giữ nguyên chiều RFF. [Mã phân loại đồ thị](https://raw.githubusercontent.com/FujitsuResearch/GNAM-RFF/main/models/gnamrff_graph.py)

**Rủi ro.** Mô hình cộng tính một lớp thường phát hiện kém GNN sâu trên FCG lớn. Bài báo báo cáo ngang hoặc hơn GNN và GNAN, nhưng chỉ trên benchmark chuẩn, nên điều này chưa được kiểm chứng trên malware. Vai trò của nó là điểm neo "giải thích đúng theo cấu trúc".

### 2.3. MaskDroid (ASE 2024), tùy chọn hướng phát hiện

**Trích dẫn.** Jingnan Zheng, Jiaohao Liu, An Zhang, Jun Zeng, Ziqi Yang, Zhenkai Liang, Tat-Seng Chua. *MaskDroid: Robust Android Malware Detection with Masked Graph Representations.* ASE 2024. [arXiv:2409.19594](https://arxiv.org/abs/2409.19594) · DOI 10.1145/3691620.3695008

**Venue và rank.** ASE: CORE A* (CORE2023 và ICORE2026). **Năm 2024, không thỏa ưu tiên 2025–2026.**

**Cơ chế.** Đầu vào là các subgraph của FCG lấy quanh sensitive API (seed node, độ sâu cố định, theo MsDroid). Node mang đặc trưng opcode và permission. Encoder kiểu GCN được huấn luyện với masked graph autoencoding (che khoảng 80% node rồi tái tạo) cộng proxy-based contrastive loss, mục tiêu là bền với tấn công đối kháng. Bài có thí nghiệm concept drift theo năm. Dữ liệu từ AndroZoo, 2016–2020.

**Backbone.** Encoder GCN thưa, cộng decoder và module contrastive.

**Đầu ra giải thích.** Không có giải thích tích hợp. Cần dùng Input × Gradient hoặc gradient attribution như các GNN khác.

**Độ phức tạp.** Thưa, O(L·E·d). Thêm chi phí decoder tái tạo. Bài gốc chạy trên subgraph quanh sensitive API (nhỏ). Ta có thể dùng 12 cờ concept làm seed để trích ego-subgraph, hoặc chạy trên FCG đầy đủ.

**Code và license.** [SophieZheng998/MaskDroid](https://github.com/SophieZheng998/MaskDroid), MIT.

**Chi phí ước lượng mỗi seed trên một T4.** Trên FCG đầy đủ, khoảng 1,5× GCN vì có decoder. Trên ego-subgraph, nhỏ hơn nhiều. Chưa đo.

## 3. Các ứng viên 2025–2026 đã sàng lọc nhưng không chọn

| Bài báo (đã xác minh tiêu đề, tác giả, venue) | Venue, rank | Code, license | Vì sao không chọn |
|---|---|---|---|
| Alessio Ragno, Marc Plantevit, Céline Robardet. *On Logic-based Self-Explainable Graph Neural Networks* (LogiX-GIN). [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a8c893712cb7858e49631fb03c941f8d-Abstract-Conference.html) | NeurIPS, A* | [spideralessio/LogiX-GIN](https://github.com/spideralessio/LogiX-GIN), không license | Dự phòng hợp lý thứ ba. `GINConv` với `LogicalLayer` thưa, O(E·d), mở rộng được. Đầu vào phải nằm trong [0, 1] (ghép x và 1 − x). Không dùng đặc trưng cạnh. Giải thích là luật logic, còn giải thích cấp node lấy qua notebook `InstanceLevelExpl.ipynb`. Không có license. |
| Steve Azzolin, Sagar Malhotra, Andrea Passerini, Stefano Teso. *Beyond Topological Self-Explainable GNNs: A Formal Explainability Perspective* (Dual-Channel GNN). [ICML 2025, PMLR 267](https://proceedings.mlr.press/v267/azzolin25a.html) | ICML, A* | [steveazzolin/beyond-topo-segnns](https://github.com/steveazzolin/beyond-topo-segnns), không license | Ghép SE-GNN (GSAT/GiSST/SMGNN) với một kênh luật white-box trên đặc trưng toàn cục. Có thể nối 12 cờ concept vào kênh này. Repo dựa trên GOOD, nặng và khó tách. Có thể làm biến thể sau GSAT. |
| Cheng Xin, Fan Xu, Xin Ding, Jie Gao, Jiaxin Ding. *TopInG: Topologically Interpretable Graph Learning via Persistent Rationale Filtration.* [ICML 2025, PMLR 267](https://proceedings.mlr.press/v267/xin25b.html) | ICML, A* | [unlimitedshaver/TopoEx](https://github.com/unlimitedshaver/TopoEx), không license, README chỉ có hướng dẫn cài | Dùng persistent homology và backbone cell complex (CWN, CIN++, `utils/cell_complex.py`). Lifting cell complex cần liệt kê vòng, rủi ro cao trên 45k–245k node. Độ phức tạp chính xác chưa đọc hết, **chưa xác minh**. |
| Jie Yang, Yuwen Wang, Kaixuan Chen, Tongya Zheng, Yihe Zhou, Zhenbang Xiao, Ji Cao, Mingli Song, Shunyu Liu. *From GNNs to Trees: Multi-Granular Interpretability for Graph Neural Networks* (TIF). ICLR 2025. [arXiv:2505.00364](https://arxiv.org/abs/2505.00364) | ICLR, A* | [dutyj2020/TIF](https://github.com/dutyj2020/TIF), không license | Code kiểu DiffPool: `nx.to_numpy_array` và adjacency dense đệm tới `max_num_nodes` (`graph_sampler.py`). Với 245k node thì không khả thi. |
| Fanzhen Liu và cộng sự. *Toward Faithful Class-Level Self-Explainability in Graph Neural Networks by Subgraph Dependencies* (GraphOracle). IEEE TKDE 2026, [DOI 10.1109/TKDE.2026.3730527](https://doi.org/10.1109/tkde.2026.3730527). [arXiv:2508.11513](https://arxiv.org/abs/2508.11513) | TKDE, quartile chưa xác minh | [FanzhenLiu/GraphOracle](https://github.com/FanzhenLiu/GraphOracle): README ghi "NOT FOR DISTRIBUTION OR USE", "Coming Soon" | Code cấm dùng. Giải thích ở mức lớp. |
| Tai và cộng sự, Ensemble (ICML 2025) và Consensus Distillation (TPAMI 2026), xem 2.1 | A* / TPAMI | Repo ICDM-UESTC, không license | Ensemble cần nhiều mô hình khi suy luận, và không chấm được fidelity trên một mô hình. Distillation tăng thêm một vòng huấn luyện. SC (ICLR 2026) rẻ hơn và cùng hướng. |

Đã thấy trong danh mục nhưng **chưa thẩm định** code hoặc khả năng mở rộng: Huang, Kasai. *Self-Interpretable Subgraph Neural Network with Deep Reinforcement Walk Exploration*, AAAI 2026, [DOI 10.1609/aaai.v40i26.39352](https://doi.org/10.1609/aaai.v40i26.39352). Có RL walk, khả năng cao là tốn theo từng đồ thị. Jeon, Park, Jang. *ProgNet: Program-Grounded Evidence Composition for Interpretable Graph Classification*, KDD 2026, [DOI 10.1145/3770855.3817844](https://doi.org/10.1145/3770855.3817844). Li và cộng sự. *A unified self-explainable graph neural network framework for multi-level graph tasks*, Information Sciences 2026, [DOI 10.1016/j.ins.2026.124352](https://doi.org/10.1016/j.ins.2026.124352). Metadata của ba bài này đã xác minh qua Crossref. Cơ chế, code và độ phức tạp chưa kiểm.

## 4. GNN phát hiện malware Android 2025–2026

| Bài báo | Venue | Code | Đánh giá |
|---|---|---|---|
| Ning Xi, Yuchen Zhang, Pengbin Feng, Siqi Ma, Jianfeng Ma, Yulong Shen, Yale Yang. *GNNDroid: Graph-Learning Based Malware Detection for Android Apps With Native Code.* IEEE TDSC 22(2), 1460–1476, 2025. [DOI 10.1109/TDSC.2024.3444913](https://doi.org/10.1109/tdsc.2024.3444913) | TDSC, quartile chưa xác minh | Có repo [ylyangElle/gnndroid](https://github.com/ylyangElle/gnndroid) (tài khoản có thể của tác giả Yale Yang). Repo chỉ có phần ghép đồ thị Java/native (androguard, radare2), không thấy mô hình GNN. **Chưa xác minh là code chính thức.** | Cần FCG native code, mà pipeline của ta không trích. Không chọn. |
| Giuseppina Andresini, Annalisa Appice, Vincenzo Belvedere, Giuseppe Fiameni, Donato Malerba. *Anakin: explainable android malware detection with graph neural networks.* Cybersecurity 9, 2026. [DOI 10.1186/s42400-026-00552-z](https://doi.org/10.1186/s42400-026-00552-z) | Springer *Cybersecurity*, [SJR 2025 Q1](https://www.scimagojr.com/journalsearch.php?clean=0&q=21101019779&tip=sid) | [TheBlakeOmega/ANAKIN](https://github.com/TheBlakeOmega/ANAKIN), CC BY-NC-SA 4.0 | Phân tích tĩnh, đồ thị API trích từ FCG, GNN nhị phân kèm thuật toán giải thích. Repo đã có `configs/models/anakin.yaml` (bản tái hiện, `fidelity: reimplementation`), nhưng theo archive XAI v1 chưa có checkpoint hoàn chỉnh trên cohort. Hoàn thiện checkpoint này là con đường rẻ nhất để có một GNN Android 2026 trong bảng. |
| MaskDroid (ASE 2024), xem 2.3 | ASE, A* | MIT | Chọn nếu cần venue A* và code sạch license. |

Không tìm thấy GNN phát hiện malware Android năm 2025–2026 tại CCS, USENIX Security, S&P, NDSS, ACSAC, RAID hoặc TIFS qua tìm kiếm web. Điều này không chứng minh là không có. Nên tra trực tiếp proceedings các hội nghị đó nếu cần chắc chắn.

## 5. Phương án nền đã ổn định (dự phòng)

| Phương pháp | Trích dẫn, venue | Rank | Code, license | Giải thích | Khả năng mở rộng trên FCG |
|---|---|---|---|---|---|
| **GSAT** | Miao, Liu, Li. ICML 2022. [PMLR](https://proceedings.mlr.press/v162/miao22a.html) | A* | [Graph-COM/GSAT](https://github.com/Graph-COM/GSAT), MIT | Attention node/cạnh | Tốt, O(E), có GINE. Dự phòng số 1. |
| **CAL** | Yongduo Sui, Xiang Wang, Jiancan Wu, Min Lin, Xiangnan He, Tat-Seng Chua. *Causal Attention for Interpretable and Generalizable Graph Classification.* KDD 2022. [DOI 10.1145/3534678.3539366](https://doi.org/10.1145/3534678.3539366) | A* | [yongduosui/CAL](https://github.com/yongduosui/CAL), không license | Soft mask node và cạnh (causal/trivial) | O(E), nhưng khoảng 3 nhánh GNN mỗi bước. Intervention ghép biểu diễn trivial ngẫu nhiên trong batch. Khả thi, đắt hơn GSAT. |
| **GMT** | Yongqiang Chen, Yatao Bian, Bo Han, James Cheng. *How Interpretable Are Interpretable Graph Neural Networks?* ICML 2024. [PMLR](https://proceedings.mlr.press/v235/chen24b.html) | A* | [LFhase/GMT](https://github.com/LFhase/GMT), MIT | Attention cạnh/node, xấp xỉ subgraph multilinear tốt hơn GSAT | Biến thể lấy mẫu (GMT-sam) nhân chi phí theo số mẫu, khó vừa 12 h. Biến thể tuyến tính (GMT-lin) rẻ hơn. |
| **ProtGNN** | Zaixi Zhang, Qi Liu, Hao Wang, Chengqiang Lu, Cheekong Lee. *ProtGNN: Towards Self-Explaining Graph Neural Networks.* AAAI 2022. [DOI 10.1609/aaai.v36i8.20898](https://doi.org/10.1609/aaai.v36i8.20898) | A* | [zaixizhang/ProtGNN](https://github.com/zaixizhang/ProtGNN), không license | Prototype và subgraph gần prototype | **Không khả thi.** Bước chiếu prototype dùng MCTS tìm subgraph trên từng đồ thị. |
| **PGExplainer** | Dongsheng Luo, Wei Cheng, Dongkuan Xu, Wenchao Yu, Bo Zong, Haifeng Chen, Xiang Zhang. *Parameterized Explainer for Graph Neural Network.* NeurIPS 2020. [arXiv:2011.04573](https://arxiv.org/abs/2011.04573) | A* | [flyingdoog/PGExplainer](https://github.com/flyingdoog/PGExplainer), không license (TensorFlow). PyG có `torch_geometric.explain.algorithm.PGExplainer` (PyG MIT). | Mask cạnh hậu kiểm, amortized | O(E) khi suy luận, chỉ train một MLP trên checkpoint GINE có sẵn. Là explainer, không phải baseline mô hình. Dùng được để so "giải thích hậu kiểm" và "tự giải thích" trên cùng backbone. |

## 6. So sánh chung

1. Khóa cohort AndroZoo đã chia theo thời gian, cùng FCG có hướng, đặc trưng nguồn, seed 13/42/2026, 16 epoch, AdamW, cosine, batch policy và checkpoint cuối. Ghi mọi khác biệt kiến trúc, số tham số, số lượt forward, runtime và VRAM. Validation 2022 chỉ dùng cho khóa ngưỡng và hiệu chỉnh xác suất. Pilot trên Kaggle T4 ×2 chỉ để kiểm tra khả thi. Lưu đầy đủ checkpoint mỗi epoch. Dùng lại GCN/GIN/GINE đã lưu khi giao thức khớp.
2. Detection báo PR-AUC trên toàn test và từng tầng `packed_stub`; tầng có mã là đánh giá chính. Báo CI bootstrap ghép cặp. Với phương pháp nội bộ, giữ biên non-inferiority δ = 0,01 so với GCN. Baseline bên ngoài vẫn được báo đầy đủ nếu detection kém.
3. XAI chung dùng Tier 1 xóa kênh concept và Tier 2 Grad×Input trên cùng ngân sách. Báo T1 ΔC, T2 ΔC, T1 κ@3, T2 κ@10, cùng concept reliance và capture để đọc T1. Báo mask/đóng góp nội tại riêng, chấm bằng cùng perturbation. Với GMT-lin nếu chỉ có mask cạnh, khóa trước phép tổng hợp cạnh về node cho báo cáo bổ sung. AUROC khớp rationale của bài gốc cần nhãn rationale và khác phép chấm XAI v2.
4. Xét Pareto trên PR-AUC và bốn metric XAI cùng chiều. Kết quả công bố trên benchmark khác chỉ làm căn cứ chọn ứng viên. [Giao thức XAI v2](../RESEARCH_GAP_AND_XAI_V2.md)

## 7. Điểm chưa xác minh

- Quartile SJR của TPAMI, TKDE, TDSC, Information Sciences: chưa truy cập được SJR. TPAMI, TKDE và TDSC thường được xếp Q1, nhưng tài liệu này chưa kiểm trực tiếp.
- Mọi ước lượng thời gian và VRAM là suy luận, chưa đo.
- Khả năng mở rộng của TopInG: mới suy ra từ cấu trúc repo, chưa đọc đủ bài.
- Cách LogiX-GIN sinh điểm cấp node: mới thấy tên notebook, chưa đọc code.
- Repo GNNDroid có phải code chính thức không: chưa xác minh.
- Ba bài AAAI 2026, KDD 2026 và Information Sciences 2026 ở mục 3: mới xác minh metadata.
- Kết quả phát hiện của G-NAMRFF trên FCG lớn: chưa có bằng chứng.
- Nhận định "SC liên hệ trực tiếp với faithfulness" là tuyên bố của tác giả. Chi tiết đóng băng encoder đọc từ `train_ft` trong code chính thức.
