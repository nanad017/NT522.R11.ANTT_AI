# Kaggle và benchmark explainability cho AndroZoo 10k

> **Cập nhật 07/12/2026:** Xem phân tích nguyên nhân gốc rễ, **Research Gap**, giao thức **XAI v2 (2 tầng, đã hiệu chỉnh Platt)** và hai phương án cải tiến GNN (`MBFT` & `ConceptGINE`) tại [RESEARCH_GAP_AND_XAI_V2.md](../../docs/RESEARCH_GAP_AND_XAI_V2.md), cùng danh mục đầy đủ tài liệu tham khảo tại [REFERENCES.md](../../docs/REFERENCES.md).

## Dữ liệu và kết quả hiện có

AndroZoo 10k là tập APK Android có nhãn benign hoặc malware theo manifest đã khóa. Hai file Drive phục vụ cùng cohort. README bên trong gói dữ liệu xác nhận 9.855 APK usable (8.368 train, 584 validation, 903 test). Gói experiment có checkpoint và prediction cho Linear SVM, Random Forest, XGBoost, GCN, GAT, GIN, GINE qua các seed `13`, `42`, `2026`. [Giao thức](../../docs/EVALUATION_PROTOCOL.md) · [Sáu baseline](../../results/RESULTS.md) · [GINE](../../results/GINE.md)

| Gói | Byte | MD5 từ Drive |
| --- | ---: | --- |
| `dataset.tar.gz` | 10.097.066.822 | `69d671e3fd83176fd81d5aa5e29d623c` |
| `android-malware-experiments-20261122.tar.zst` | 31.737.302 | `be45a5140ddaf9ae452d80ec7b9475d2` |

## Nguồn phương pháp

| Phương pháp | Vai trò trong nghiên cứu | Nguồn gốc |
| --- | --- | --- |
| AndroZoo | Nguồn APK của cohort temporal 10k. Thành phần cohort và split lấy từ manifest của repo. | [Allix et al., 2016](https://androzoo.uni.lu/static/papers/androzoo-msr.pdf) · [Dataset card của repo](../../data/raw/dataset-card.md) |
| Linear SVM (`LinearSVC`) | Baseline kế thừa. Checkpoint gồm bộ phân loại tuyến tính và MaxAbs scaling đã fit trên train. | [Fan et al., LIBLINEAR, 2008](https://jmlr.org/papers/v9/fan08a.html) |
| Random Forest | Baseline cây quyết định kế thừa. | [Breiman, 2001](https://doi.org/10.1023/A:1010933404324) |
| XGBoost | Baseline gradient boosted trees kế thừa. | [Chen và Guestrin, 2016](https://arxiv.org/abs/1603.02754) |
| GCN | Baseline FCG kế thừa. | [Kipf và Welling, 2017](https://arxiv.org/abs/1609.02907) |
| GAT | Baseline FCG kế thừa. | [Veličković et al., 2018](https://arxiv.org/abs/1710.10903) |
| GIN | Baseline FCG kế thừa. | [Xu et al., 2019](https://arxiv.org/abs/1810.00826) |
| GINE | Baseline FCG kế thừa với chín đặc trưng cạnh. Triển khai dùng toán tử `GINEConv` của PyG. | [Hu et al., 2020](https://arxiv.org/abs/1905.12265) · [PyG GINEConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GINEConv.html) |
| Grouped feature ablation | Baseline XAI đã triển khai trong repo. Từng nhóm security concept được gán 0, sau đó xếp hạng theo mức giảm score malware. Captum là nguồn tham chiếu cho nguyên lý thay nhóm feature bằng baseline. Script dùng adapter riêng cho CSR và FCG. | [Captum Feature Ablation](https://captum.ai/api/feature_ablation.html) · Triển khai trong repo (đường dẫn lịch sử `../scripts/explain.py`) |
| Deletion và retention | Quy tắc chấm của repo lấy cảm hứng từ phép đo deletion và cặp necessity/sufficiency. Triển khai áp dụng cho kênh concept trên APK với cùng ngân sách và đối chứng ngẫu nhiên. | [Petsiuk et al., RISE, 2018](https://petsi.uk/publications/rise) · [Amara et al., GraphFramEx, 2022](https://proceedings.mlr.press/v198/amara22a.html) |
| Temporal evaluation | Dùng split theo thời gian đã có trong repo. TESSERACT là nguồn về thiên lệch thời gian và không gian trong đánh giá malware. | [Pendlebury et al., 2019](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury) · [Giao thức của repo](../../docs/EVALUATION_PROTOCOL.md) |
| SHAP và GNNExplainer | Ứng viên đối chứng cho giai đoạn tiếp theo. Pilot hiện chạy grouped ablation. | [Lundberg và Lee, 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) · [Ying et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/d80b7040b773199015de6d3b4293c8ff-Abstract.html) |
| Stacking và concept-level interpretation | Cơ sở thiết kế cho ứng viên kết hợp ML và GNN. Đề xuất của repo ghép các score theo nhóm bằng chứng bằng một bộ kết hợp cộng tính. Việc kết hợp và kiểm chứng cải thiện thuộc giai đoạn sau benchmark. | [Wolpert, 1992](https://doi.org/10.1016/S0893-6080(05)80023-1) · [Koh et al., 2020](https://proceedings.mlr.press/v119/koh20a.html) |

## Skill và workflow Kaggle

| Skill | Phạm vi phù hợp với `apkdetect` |
| --- | --- |
| [`kaggle-cli`](https://github.com/Kaggle/kaggle-cli/tree/main/skills) chính thức | Đọc metadata notebook, quản lý phiên bản dataset, kiểm tra trạng thái, quota và tải output. Dùng CLI trong Conda `apk` để làm việc từ máy local. |
| `kaggle-training-notebook` tại `/home/odixe/project/experiment/.agents/skills/` | Tham khảo cách đóng gói mã và checkpoint, xác minh artifact và thu output theo phiên bản notebook. Cấu hình và tài khoản ghi trong skill thuộc repo `experiment`. |
| `kaggle-push` tại cùng thư mục | Tham khảo cách theo dõi trạng thái và gắn kết một phiên notebook với mã run khi cần push từ máy này. |
| `kaggle-mcp` tại cùng thư mục | Tham khảo khi cần truy vấn qua Kaggle MCP. CLI đã có thao tác cần thiết cho workflow hiện tại. |

Gắn feature, FCG và checkpoint đã xác minh làm input của notebook private. Dùng đường dẫn thực tế của input trên Kaggle và lưu artifact sinh ra dưới `/kaggle/working`. Lưu mã băm manifest, commit mã, cấu hình, thư viện đã cài, thiết bị, seed và chính xác phiên bản notebook trong từng output. Chạy smoke trên một nhóm SHA-256 nhỏ với checkpoint của mỗi họ mô hình trước khi lên lịch đầy đủ. Khi dùng CLI, metadata notebook khai báo `dataset_sources`, `is_private` và accelerator. Khi cần xác thực, dùng luồng `kaggle auth login` hoặc cơ chế token của Kaggle. [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) · [Kaggle CLI skill](https://github.com/Kaggle/kaggle-cli/blob/main/skills/SKILL.md)

Repo chính thức `Kaggle/kaggle-skills` tập hợp thêm các skill chung. Với dự án này, benchmark là chương trình đánh giá độc lập chạy trong Kaggle Notebook. Notebook, dataset và output là ba nhóm thao tác trực tiếp cần dùng trong CLI. [Kaggle skills](https://github.com/Kaggle/kaggle-skills) · [Tham chiếu kernels](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md)

## Thiết kế so sánh

1. **Khóa cohort và split.** Ghép theo SHA-256, lưu lý do loại mẫu và kiểm tra APK trùng giữa các split. Dùng cùng tập APK có đủ đầu vào cho tất cả mô hình trong bảng đối chiếu chính. Khóa train/validation/test theo thời gian khi có timestamp đáng tin cậy. Fit vocabulary, scaler và các phép biến đổi dùng dữ liệu chỉ trên train. Chọn hyperparameter, checkpoint, threshold và các thiết lập explainer trên validation. Ghi prevalence và coverage theo split. [Giao thức hiện có](../../docs/EVALUATION_PROTOCOL.md) · [TESSERACT](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury)
2. **Chuẩn hóa cơ hội tinh chỉnh và chỉ số.** Dùng cùng seeds, giới hạn số cấu hình thử và quy tắc chọn theo validation. Tham số nội bộ và accelerator có thể theo kiến trúc. Báo thiết bị, thời gian và bộ nhớ; nếu so latency, đo trên cùng thiết bị với cùng batch và phần tiền xử lý. Báo average precision làm metric chính vì khóa `pr_auc` hiện tại dùng `average_precision_score`. Bổ sung ROC-AUC, F1, MCC và recall ở ngưỡng FPR vận hành nếu validation đủ mẫu. Ngưỡng chọn trên validation và báo FPR thực đo trên test. Báo trung bình và độ lệch chuẩn theo seed, cùng khoảng tin cậy bootstrap theo cặp SHA-256 cho chênh lệch chính. Nếu dùng cùng APK cho nhiều seed, bootstrap APK cùng chỉ số qua các seed để tránh xem các lần chạy như mẫu độc lập. [Metrics trong repo](../../src/android_models/metrics.py)
3. **Giữ rõ mục tiêu giải thích.** Dùng cùng một danh sách SHA-256 test, định trước từ manifest với phân tầng theo nhãn và thời gian nếu đủ mẫu. Báo riêng malware và benign. Đo tín hiệu theo lớp malware, cố định lớp mục tiêu trong các lần chấm một APK. Ghi coverage theo từng mô hình, lỗi, timeout và thống kê trên giao tập giải thích được. Phân tích TP, FP và FN như lớp kết quả bổ sung sau khi chấm. Faithfulness đo độ khớp với phản ứng của mô hình. Để chấm định vị mã độc thật sự cần ground truth độc lập ở cấp API hoặc đoạn mã. [GraphFramEx](https://proceedings.mlr.press/v198/amara22a.html)
4. **Đối chiếu hai họ mô hình trên cùng đơn vị.** Nếu artifact giữ được ánh xạ feature và node về cùng nhóm bằng chứng, ví dụ nhóm API có tên và quan sát được trong cả hai đầu vào, chốt tập nhóm dùng chung và quy tắc mask cho từng nhóm trước khi đo. Mask một nhóm trên cả hai biểu diễn từ cùng bằng chứng, bảo toàn shape/kiểu dữ liệu đầu vào và các bất biến cần cho mô hình. Nếu thiếu ánh xạ, báo fidelity trong từng biểu diễn, kèm random baseline cùng ngân sách. Kết luận so sánh trực tiếp ML và GNN cần phép mask cùng ý nghĩa ở cả hai đầu vào. GraphFramEx nghiên cứu node classification. Phép đo bên dưới dùng cho graph classification và được định nghĩa riêng. [GraphFramEx](https://proceedings.mlr.press/v198/amara22a.html) · [PyG Explain](https://pytorch-geometric.readthedocs.io/en/latest/modules/explain.html)

Với artifact compact, `mapping.json` có tên cột feature và thống kê kích thước, còn danh tính node, edge và raw callsite đã bị lược bỏ. Vẫn có thể mask theo cột feature hoặc theo vị trí node/edge trong tensor để đo fidelity trong biểu diễn. Muốn quy các chỉ số tensor về method/callsite cần provenance đầy đủ hoặc trích xuất lại đúng phiên bản pipeline cho cohort giải thích. Với benchmark theo bằng chứng chung, một can thiệp ở cấp bằng chứng phải sinh lại nhất quán các feature bị ảnh hưởng trong cả hai view, gồm counts, thống kê đồ thị và tensor khi liên quan. Đặc tả compact (đường dẫn lịch sử `../archive/docs/ML_FCG_COMPACT_HANDOFF_CONTEXT.md#compact-mapping`)

## Phép đo giải thích

- **Explainer theo mô hình.** Dùng Linear SHAP hoặc đóng góp tuyến tính sau scaler cho Linear SVM. Dùng TreeSHAP cho Random Forest và XGBoost, kiểm tra đúng lớp đầu ra, nền tham chiếu lấy từ train và số cây ở checkpoint tốt nhất. Với GCN, GAT, GIN, dùng GNNExplainer hoặc phép mask theo nhóm nếu implementation thực tế chưa có adapter PyG. Kiểm tra luôn `eval()` và score adapter khớp prediction danh nghĩa trước khi áp mask. [Linear SHAP](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html) · [TreeSHAP](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [PyG Explain](https://pytorch-geometric.readthedocs.io/en/latest/modules/explain.html)
- **Faithfulness trên cùng ngân sách.** Dùng xác suất malware đã hiệu chỉnh nếu so trực tiếp mức thay đổi giữa mô hình. Fit phép hiệu chỉnh với train OOF hoặc tập calibration trong validation. Dùng mức `k` cố định theo số nhóm và báo riêng tỷ lệ `k / số nhóm hợp lệ`, hoặc dùng lưới tỷ lệ giống nhau kèm số nhóm thực tế. Gọi `p(x)` là điểm gốc, `p(remove_top_k)` là điểm sau khi bỏ top-k, `p(keep_top_k)` là điểm khi chỉ giữ top-k. Đo `p(x) - p(remove_top_k)` cho necessity và `abs(p(x) - p(keep_top_k))` cho sufficiency gap. Báo hướng tăng/giảm và đường cong theo ngân sách. So với thứ tự ngẫu nhiên cùng APK/cùng ngân sách. Kiểm tra cả zero-mask và baseline ước lượng từ train khi tương thích vì masking có thể đưa mẫu ra ngoài phân phối. [GraphFramEx](https://proceedings.mlr.press/v198/amara22a.html)
- **Độ ổn định và chi phí.** Báo τ-b và κ@k (xem bảng dưới) giữa seed explainer trên checkpoint cố định, rồi giữa checkpoint với seed mô hình khác nhau. Báo tỷ lệ nhóm giữ lại, median/p95 thời gian giải thích và số lần gọi model. Kiểm tra explainer trên các mô hình ngẫu nhiên hóa hoặc fit với nhãn tráo trong smoke riêng để xem kết quả còn phụ thuộc model và nhãn huấn luyện hay không. [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)

## Phương pháp mới để kiểm chứng

Thử **kết hợp ML và GNN theo nhóm bằng chứng** khi có ánh xạ chung. Đầu vào của bộ kết hợp là các tín hiệu theo nhóm lấy từ hai mô hình nền, với số nhóm nhỏ và trọng số thưa. Với từng nhóm `g`, dùng một điểm dự đoán của ML và một điểm của GNN trên biểu diễn chỉ giữ nhóm đó, trừ đi điểm khi dùng đầu vào nền tương ứng. Dùng hồi quy logistic regularized trên các tín hiệu đó, giữ intercept và đóng góp từng nhóm để tổng các đóng góp khớp logit đầu ra. Báo cùng bảng performance, fidelity, sparsity và latency. Có thể chọn giai đoạn đầu thử late fusion trên điểm gốc để đo xem hai mô hình nền có bổ sung cho nhau hay không trước khi chịu chi phí tính điểm theo nhóm. Train bộ kết hợp trên prediction OOF của train, mỗi fold giữ thứ tự thời gian nếu đủ dữ liệu. Validation chọn cấu hình và test chỉ dùng sau khi khóa toàn bộ thiết kế. [TESSERACT](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury) · [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html)

Bảng ablation nên gồm mô hình đơn tốt nhất, trung bình hai xác suất đã hiệu chỉnh, stacking trên hai điểm toàn mẫu, và stacking theo nhóm bằng chứng. Với phương án cuối, thử cả hai nhánh và từng nhánh để tách lợi ích của hợp nhất khỏi lợi ích của biểu diễn theo nhóm. Nếu chỉ có ánh xạ nhóm cho một nhánh, có thể kiểm tra mô hình cộng theo nhóm ở nhánh đó như một ứng viên cải thiện explainability. Ghi trước khi chạy test tiêu chí thành công, chẳng hạn tăng AP với khoảng tin cậy của chênh lệch lớn hơn 0, hoặc fidelity tốt hơn ở cùng ngân sách với mức giảm AP tối đa đã thỏa thuận.

GRED đã dùng Top-K pooling để diễn giải GNN trên call graph. XGCN-GAT đã dùng SHAP và GNNExplainer cùng với faithfulness và stability định lượng cho APK. Stacking các GNN với giải thích theo cạnh cũng đã xuất hiện cho malware định dạng PE. Phần đóng góp cần kiểm chứng ở đây là phép đối chiếu theo nhóm bằng chứng chung và bộ kết hợp cộng tính theo nhóm trên cohort AndroZoo theo thời gian. Chỉ kết luận cải thiện sau khi có kết quả đối chứng và ablation. [GRED](https://doi.org/10.1016/j.asoc.2026.114689) · [XGCN-GAT](https://www.mdpi.com/2624-800X/6/5/180) · [Explainable Attention-Guided Stacked GNNs](https://arxiv.org/abs/2508.09801)

## Chạy baseline độ nhạy

`explain.py` dùng cùng các security concept có tên trong FCG và feature ML, cùng ngân sách `1, 3, 5` và cùng 10 thứ tự ngẫu nhiên cho mỗi APK. Xếp hạng theo mức giảm score khi ablate riêng từng concept. Khi đo retention, các feature ngoài tập concept vẫn có mặt. Mức ngân sách 1 phản ánh trực tiếp quy tắc xếp hạng. Kết quả là pilot độ nhạy của các kênh feature tương ứng. Việc đo faithfulness ở cấp API hoặc callsite cần phép can thiệp nhất quán và provenance như mô tả ở trên.

Chạy thử một checkpoint GNN trên validation rồi thay `--model` và `--seed` cho những checkpoint còn lại. Khi đã khóa giao thức, bỏ `--limit` và dùng `--split test`. Với ML, thêm `--vectorizer` theo phần bên dưới. Chạy các lệnh bằng Python trong env `apk` ở local hoặc Python của Kaggle Notebook sau khi cài project.

```bash
python scripts/explain.py --data "$APK_DATA" --experiments "$APK_RUNS" \
  --model gcn --seed 13 --split validation --limit 4 --device cuda \
  --output /kaggle/working/gcn-13-validation.json
```

Đọc `deletion` và `retention_gap` cùng giá trị random tương ứng. Score của Linear SVM là margin. Các checkpoint còn lại dùng xác suất malware. Báo độ thay đổi score trong từng model. Chốt cách hiệu chỉnh trước khi dùng độ lớn score để đối chiếu giữa các model. Test đã có kết quả detection trong repo. Khi thử phương pháp mới, dùng validation để ra quyết định và ghi rõ việc test từng được công bố.

### Chuẩn bị vocabulary ML

Gói data có feature sparse theo tên, còn vocabulary đã fit được lưu ngoài gói. Dựng lại vocabulary từ đúng train split bằng code hiện có. `explain.py` kiểm tra hash của vocabulary và danh sách train SHA trước khi chấm. Thiết lập `APK_DATA` thành thư mục `ml-fcg-by-split` đã giải nén và `APK_WORK` thành thư mục có thể ghi.

```bash
python - <<'PYCODE'
import os
from pathlib import Path
from android_models.catalog import load_catalog
from android_models.features.classical import fit_vectorizer, iter_named_records

root = Path(os.environ["APK_DATA"])
rows = load_catalog(root / "metadata/catalog.parquet", artifact_root=root)
train = [row for row in rows if row["split"] == "train" and row["classical_path"]]
fit_vectorizer(iter_named_records(train), Path(os.environ["APK_WORK"]) / "vocabulary")
PYCODE
```

## Pilot phần cứng trên Kaggle

Notebook mặc định chạy `pilot-gpu` trên validation seed 13. Mỗi T4 nhận một tiến trình inference độc lập, mỗi tiến trình lần lượt xử lý các checkpoint được gán. Dùng FP32. Thử batch `1`, `4`, `8` mask trên cùng 16 APK, gồm hai FCG có file nén lớn nhất và một mẫu ngẫu nhiên tái lập. Kích thước file là chỉ dấu dùng để chọn ca tải cao. Báo số node/cạnh thực đo, độ lệch score, số lượt forward, median/p95 thời gian mỗi APK, peak allocated VRAM và peak reserved VRAM. Chọn cấu hình nhanh nhất còn khớp kết quả batch 1 và đáp ứng mức VRAM đã cấu hình. Giá trị khởi điểm là 80% peak reserved để dự phòng các đồ thị lớn hơn khi chạy test. [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) · [PyTorch CUDA memory](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)

`test-gpu` đọc `run-summary.json` của pilot và chấm trên test đủ ba seed. `pilot-cpu` và `test-cpu` dùng thiết bị CPU cho Linear SVM, Random Forest và XGBoost. Hai thiết bị phục vụ throughput của benchmark. Khi so latency theo họ model, ghi kèm thiết bị và số tiến trình đang chạy.

Pilot T4 ×2 phiên bản 2 có 11/12 cấu hình chạy thành công. Bảng ghi cấu hình nhanh nhất khớp score batch 1 trong ngưỡng sai số và dùng tối đa 80% VRAM dự trữ. [Kaggle pilot](https://www.kaggle.com/code/minhgia2026/apkdetect-t4-latency-pilot)

| GNN | Mask mỗi batch | Peak reserved VRAM | Thời gian cho 16 APK |
| --- | ---: | ---: | ---: |
| GCN | 8 | 42,0% | 7,30 s |
| GAT | 8 | 42,0% | 8,32 s |
| GIN | 4 | 34,9% | 8,75 s |
| GINE | 1 | 24,0% | 13,26 s |

GINE batch 4 dùng 81,6% VRAM dự trữ và batch 8 hết VRAM. Trong test có 18 đồ thị vượt kích thước lớn nhất quan sát trong pilot theo số node hoặc số cạnh. `test-gpu` lấy ngân sách node và cạnh từ batch đã đạt của mỗi model. Với đồ thị lớn, chương trình giảm số bản sao xử lý mỗi lượt để tôn trọng ngân sách, với tối thiểu một mask. Ngân sách top-k và thứ tự ngẫu nhiên của benchmark được giữ nguyên.

## Benchmark và bảng xếp hạng

Bảng chính dùng 2 CPU thread, cùng 903 APK test, cùng ba seed checkpoint, cùng các kênh concept, `k ∈ {1, 3, 5}` và 10 thứ tự ngẫu nhiên theo APK. GNN dùng Kaggle T4 ×2 với một worker mỗi GPU. Benchmark dùng lại 12 kết quả từ `minhgia2026/apkdetect-gnn-xai-temporal-test/1`, với batch mask động đã được pilot xác nhận và giới hạn 8/8/4/1 cho GCN/GAT/GIN/GINE. Các checkpoint GNN được train với ngân sách động 50.000 node và 200.000 cạnh cho mỗi batch đồ thị. Ngân sách inference lấy từ pilot vì mỗi forward XAI gom các bản sao mask của cùng một FCG. ML dùng Kaggle CPU, một mask mỗi forward và một seed mỗi notebook. GRED, SigDroid và ANAKIN thiếu checkpoint hoàn chỉnh trên cohort này. Xem trạng thái ở `experiments/<model>/STATUS.md` trong gói experiment.

| Nhóm | Chỉ số công bố | Phương pháp tham chiếu và điều chỉnh |
| --- | --- | --- |
| Fidelity | Deletion, retention gap, đối chứng ngẫu nhiên, tỷ lệ thắng/hòa, hiệu ứng tương đối, tỷ lệ đổi score và đường cong theo top-k | Deletion và retention là phép đo tương tự comprehensiveness và sufficiency, áp dụng mask nhóm concept và giữ phần ngoài tập concept. Retention dùng chênh lệch tuyệt đối. [ERASER, DeYoung et al.](https://aclanthology.org/2020.acl-main.408/) · [GraphFramEx, Amara et al.](https://proceedings.mlr.press/v198/amara22a.html) |
| Đường cong | Mean deletion và gain so với random trên ba mức (k), retention gain và tỷ lệ bước thay đổi theo hướng kỳ vọng | AOPC trên lưới lấy mẫu là biến thể của phép đo perturbation theo thứ tự. Báo số liệu thô theo đơn vị score của từng model. [Samek et al.](https://arxiv.org/abs/1509.06321) |
| Ổn định | Kendall τ-b (chính), κ@k hiệu chỉnh theo mức ngẫu nhiên (phụ) và coverage, giữa ba cặp seed checkpoint trên toàn bộ cohort | Định nghĩa ở [giao thức XAI v2](../../docs/RESEARCH_GAP_AND_XAI_V2.md). Không phá hòa theo tên concept và không lọc APK theo từng mô hình; lý do ở [LESSON.md](../../LESSON.md). |
| Độ tập trung | Tỷ lệ concept được giữ, entropy chuẩn hóa trên trị tuyệt đối attribution, số concept hiệu dụng và tỷ lệ APK/seed có tín hiệu | Entropy và số concept hiệu dụng tính trên attribution vượt điều kiện coverage. [Bhatt et al.](https://doi.org/10.24963/ijcai.2020/417) |
| Detection | AP, ROC-AUC, F1, MCC, precision, recall, specificity, FPR, balanced accuracy, confusion matrix và tỷ lệ deletion làm dự đoán dương chuyển âm. Báo thêm AP và ROC-AUC sau top-k deletion và sau khi lấy trung bình score qua các random mask | Đọc score đã lưu và ngưỡng checkpoint đã khóa trên validation. Kiểm tra SHA-256 tệp predictions trước khi ghép. [Metrics của repo](../../src/android_models/metrics.py) |
| Chi phí | Median/p95 giây mỗi APK trong vòng giải thích và số lượt forward | Báo kèm thiết bị. Xem latency CPU và GPU theo thiết bị chạy. |

Điểm XAI chính là trung bình tỷ lệ thắng có tính nửa điểm khi hòa cho deletion và retention ở k=3,5. So mỗi APK với trung bình random của chính mô hình tại cùng k. Báo k=1 riêng vì deletion ở k=1 dùng chính hiệu ứng đã dùng để xếp concept. Hiệu ứng tương đối lấy chênh lệch top và random chia cho tổng độ lớn hai giá trị với hướng ưu tiên hợp lý cho từng metric. Các so sánh số gần nhau dùng `atol=1e-5` và `rtol=1e-4`. Các kiểm tra độ lớn tuyệt đối dùng `1e-5`. Khoảng tin cậy XAI bootstrap phân tầng nhãn, theo cặp SHA-256, chung chỉ số mẫu qua các model và seed, 2.000 lần. Đây là khoảng mô tả so với mô hình đầu bảng quan sát được. Phân tích thêm theo benign và malware. [Quantus, Hedström et al.](https://www.jmlr.org/papers/v24/22-0142.html)

`scripts/rank_xai.py` xuất Markdown và JSON sau khi kiểm tra đủ 21 checkpoint, đúng thiết bị, batch, cohort và cấu hình. Truyền `--gpu-pilot-report` để kiểm tra batch khai báo và tính lại batch hiệu dụng cho từng APK từ số node, số cạnh và ngân sách đã xác nhận. Giữ bộ chỉ số rộng để rà soát sau khi chạy. Ghi các lựa chọn metric sau test là phân tích thăm dò. Phép đo hiện đánh giá phản ứng với feature mask. Đánh giá định vị cần nhãn ở cấp concept/API, còn độ bền đối với đầu vào tương đương cần thêm các cặp APK hoặc phép biến đổi hợp lệ. Khi đề xuất GNN mới, chọn cấu hình trên validation và ghi tiêu chí đánh giá trước lượt test của mô hình mới.
