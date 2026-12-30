# Ý trình bày từng slide

Deck: [Canva, bản sửa](https://www.canva.com/d/icd9kmrsY619GCc) · [bản xem](https://www.canva.com/d/cYJMoG9tU1CHq2S). 33 trang trình bày cộng 2 trang dự phòng về hiệu quả (cần ẩn), Nhóm 4, môn Phương pháp học máy trong an toàn thông tin, GVHD TS. Phan Thế Duy.

Mỗi slide liệt kê các ý cần nói, không phải lời dẫn. Từ in đậm là từ khóa nên nhấn khi nói. Speaker notes trong Canva giống nội dung dưới đây.

Quy ước số liệu: trung bình 3 seed (13, 42, 2026), tập test 2023–2026 gồm 903 APK, ngưỡng max-F1 khóa trên validation 2022.

---

## 1 · Bìa

- **Đề tài**: phát hiện mã độc Android theo thời gian bằng GNN có khả năng giải thích.
- **Đề xuất**: CoRe-GCN, tức GCN thêm một nhánh concept bảo mật, vừa phát hiện vừa giải thích.
- Kiểm chứng trên **APK 2023–2026** mà mô hình chưa từng thấy.

## 2 · Nội dung

- Mạch trình bày: bối cảnh → nghiên cứu liên quan → dữ liệu → phương pháp → cách đánh giá → kết quả.
- **Trọng tâm**: học trên APK 2019–2021, kiểm tra trên 2023–2026.
- **Câu hỏi xuyên suốt**: một GNN có vừa phát hiện tốt vừa giải thích đáng tin được không?

## I. Bối cảnh

### 3 · APK là gì?

- **APK**: gói cài đặt của ứng dụng Android, thực chất là một tệp nén.
- **Manifest**: khai báo quyền, thành phần, intent.
- **DEX**: chứa bytecode, nơi thể hiện hành vi thật của ứng dụng.
- **Phân tích tĩnh**: đọc Manifest và DEX mà không chạy ứng dụng, nên an toàn và nhanh.

### 4 · GNN là gì?

- **GNN**: mạng nơ-ron học trực tiếp trên đồ thị gồm node và cạnh.
- **Truyền thông điệp**: mỗi node tổng hợp thông tin từ láng giềng, lặp qua nhiều lớp.
- **Gộp đồ thị**: mean và max gom mọi node thành một vector cho cả đồ thị.
- **Phân loại**: MLP gán nhãn mã độc hay lành tính cho cả đồ thị.

### 5 · Vì sao dùng GNN để phát hiện APK?

- **Đồ thị lời gọi hàm**: node là method, cạnh là lời gọi giữa các method.
- **Vector đặc trưng** đếm quyền, API, opcode nhưng **mất quan hệ ai gọi ai**.
- GNN học trên chính cấu trúc gọi hàm nên nắm được **ngữ cảnh hành vi**.
- **Giải thích tới từng method**, analyst lần theo được.

### 6 · Vì sao cần khả năng giải thích?

- Hình: cùng một cảnh báo, **GNN hộp đen** chỉ trả nhãn và xác suất, còn **GNN có giải thích** kèm thêm bằng chứng.
- Analyst cần **lý do** để tin và xử lý cảnh báo, không chỉ một nhãn.
- Mô hình hộp đen có thể học **đường tắt**: đặc điểm trùng hợp trong dữ liệu, không phải hành vi độc hại thật.
- Có giải thích: chỉ ra hành vi (gửi SMS, nạp mã động) và **method đóng góp nhiều nhất**, nên analyst mở đúng chỗ trong mã.
- Giải thích phải **trung thực** (đúng thứ mô hình dùng) và **ổn định** (giống nhau giữa các lần huấn luyện).

### 7 · Mã độc thay đổi theo thời gian

- **Trôi khái niệm (concept drift)**: cả mã độc lẫn ứng dụng lành tính đổi theo năm vì thư viện, SDK, **kỹ thuật né** và họ mã độc mới.
- Mô hình đã triển khai thì cố định, dữ liệu càng mới càng khác dữ liệu huấn luyện, nên **hiệu năng giảm dần**.
- **Chia ngẫu nhiên** để mẫu tương lai lọt vào tập huấn luyện, cho **kết quả lạc quan giả** (TESSERACT, USENIX Security 2019).
- Cần **đánh giá theo thời gian**: huấn luyện trên quá khứ, kiểm tra trên tương lai.

### 8 · Bài toán

- Huấn luyện 2019–2021, **khóa ngưỡng trên 2022**, kiểm tra 2023–2026.
- Đầu vào: đồ thị lời gọi hàm của một APK mới.
- Đầu ra 1, **phát hiện**: bền theo thời gian, cạnh tranh với các GNN phổ biến.
- Đầu ra 2, **giải thích**: trung thực và ổn định giữa các lần huấn luyện.
- Chốt: **một GNN làm được cả hai**, kiểm chứng trên dữ liệu tương lai.

### 9 · Câu hỏi nghiên cứu

- **RQ1 · Phát hiện**: CoRe-GCN có phát hiện mã độc 2023–2026 tốt hơn các GNN phổ biến không? Đo bằng **PR-AUC, TPR, FPR**.
- **RQ2 · Giải thích**: giải thích của CoRe-GCN có **trung thực và ổn định** hơn GCN không? Đo bằng ΔC, κ ở tầng concept và tầng node.
- **RQ3 · Nhánh concept**: nhánh concept ảnh hưởng thế nào đến phát hiện và giải thích? Trả lời bằng **ablation** (bỏ nhánh, không giới hạn nhánh).

### 10 · Phạm vi, giả định và mô hình tấn công

- **Phạm vi**: APK Android, phân loại nhị phân mức APK; phân tích tĩnh Manifest + DEX; AndroZoo 10k, 2019–2026; giải thích chỉ chấm trên GNN.
- **Giả định**: nhãn VirusTotal là chuẩn (lành 0, độc 4–45 engine); năm DEX phản ánh thời điểm xuất hiện; trích được đồ thị lời gọi hàm (loại 145 APK lỗi); ngưỡng khóa trên validation 2022.
- **Đối tượng tấn công**: tác giả mã độc phát tán APK qua chợ ứng dụng, đổi họ mã độc và kỹ thuật né theo thời gian, dùng **đóng gói, làm rối, nạp mã động**. Ngoài phạm vi: tấn công đối kháng, đầu độc dữ liệu.
- **Giới hạn**: không phân tích động; APK đóng gói/stub có rất ít mã; mô hình cố định, không huấn luyện lại; một bộ dữ liệu, 3 seed.

## II. Các nghiên cứu liên quan

### 11 · Bảng nghiên cứu liên quan

- **Nhóm theo thời gian**: TESSERACT (2019) chỉ ra thiên lệch khi chia ngẫu nhiên; Transcending (2022) và DREAM (2025) xử lý mẫu trôi; LAMDA (2026) là benchmark dài hạn. Các công trình này **không dùng GNN**.
- **Nhóm GNN cho APK**: MsDroid (2022) cắt đồ thị quanh API nhạy cảm; XGCN-GAT (2024) giải thích hậu kiểm bằng SHAP, GNNExplainer. **Không đánh giá theo năm**.
- **Nhóm GNN tự giải thích**: GSAT (2022), Dual-Channel (2025), Self-Consistency (2026) chủ yếu thử trên đồ thị nhỏ.
- **Khoảng trống**: chưa có GNN vừa phát hiện vừa giải thích, kiểm chứng trên dữ liệu tương lai. CoRe-GCN nhắm vào khoảng trống này.

### 12 · Hai hướng gần nhất và lý do chọn phương pháp

- **MsDroid** (IEEE TIFS 2022): cắt đồ thị lời gọi hàm quanh API nhạy cảm, GNN phân loại từng đoạn mã, giải thích ở mức đoạn mã. **Khoảng trống**: cắt cứng làm mất ngữ cảnh khi APK bị đóng gói hoặc làm rối.
- **XGCN-GAT** (MDPI 2024): lai GCN + GAT, giải thích hậu kiểm bằng SHAP và GNNExplainer. **Khoảng trống**: giải thích tách khỏi mô hình, phải chạy thêm sau khi dự đoán.
- Cả hai **không kiểm chứng theo năm**.
- **Lý do chọn CoRe-GCN**: giữ đồ thị đầy đủ; giải thích nội tại bằng concept, cộng đúng vào logit; đo độ trung thực và ổn định của giải thích trên dữ liệu tương lai.

## III. Dataset

### 13 · Tổng quan dữ liệu

- **10.000 APK** từ AndroZoo, cân bằng 5.000 lành tính và 5.000 mã độc.
- Năm DEX **2019–2026**, dùng để chia theo thời gian.
- Không trùng SHA-256 và package name; **145 APK** lỗi trích xuất bị loại, còn **9.855**.
- Nhãn VirusTotal: lành tính có 0 engine báo độc, mã độc có 4–45 engine. Đây là **giá trị quan sát** trong tập đã chọn, không phải quy tắc gán nhãn chung của AndroZoo.

### 14 · Chia dữ liệu theo thời gian

- Chia ngẫu nhiên để mẫu tương lai lọt vào huấn luyện, kết quả bị thổi phồng.
- **Huấn luyện 2019–2021**: 8.368 APK.
- **Validation 2022**: 584 APK, 284 mã độc; dùng chọn ngưỡng và kiểm tra hội tụ.
- **Test 2023–2026**: 903 APK, 416 mã độc; khóa trước, chỉ chấm một lần.
- Theo năm: 2023 có 372, 2024 có 97, 2025 có 256, 2026 có 178 APK. Cho phép **đo suy giảm theo thời gian**.

### 15 · Phân tích tĩnh: hai nguồn đặc trưng

- **Phân tích tĩnh**: không cần chạy APK, an toàn, chạy được số lượng lớn.
- **AndroidManifest.xml**: quyền, thành phần, intent, cấu hình.
- **DEX bytecode**: opcode, lời gọi API, method, đồ thị lời gọi hàm.
- Hai nhánh đầu ra: **vector cổ điển** cho ML truyền thống, **đồ thị lời gọi hàm** cho GNN.

### 16 · Đặc trưng cổ điển cho ML truyền thống

- Mỗi APK thành một bản ghi tên đặc trưng → giá trị số.
- 9 nhóm: quyền (0/1), thành phần, intent, cấu hình, 256 opcode, API ngoài, concept bảo mật, thống kê đồ thị, độ phủ trích xuất.
- **DictVectorizer chỉ fit trên tập huấn luyện** để tránh rò rỉ dữ liệu.
- Đầu vào cho LinearSVM, Random Forest, XGBoost; **chỉ là baseline phát hiện**, không chấm giải thích.

### 17 · Thống kê cấu trúc đồ thị · 34 chiều

- Cho ML truyền thống khai thác **cấu trúc chương trình** mà không cần xử lý cả đồ thị.
- **13 chiều cấu trúc**: số node, số cạnh, mật độ, tỷ lệ method nội bộ và bên ngoài, thành phần liên thông mạnh và yếu, node cô lập, cạnh tự gọi, cạnh hai chiều, node và cạnh nhạy cảm.
- **Bậc vào, bậc ra, số vị trí gọi**: mỗi nhóm 7 thống kê (mean, std, max, Q25, Q50, Q75, Q95).
- Tổng 13 + 7 + 7 + 7 = **34 chiều**.

### 18 · Dựng đồ thị lời gọi hàm

- **Node**: mọi method nội bộ và method bên ngoài trong bảng đích gọi.
- **Cạnh**: caller → callee; các callsite cùng cặp gộp thành **một cạnh**.
- Ví dụ: A gọi B ba lần, gọi C một lần, B gọi C: 3 node, 3 cạnh, 5 callsite.
- Callsite là **vị trí gọi trong mã tĩnh**, không phải số lần thực thi.

### 19 · Đặc trưng node và cạnh

- **Node 274 chiều**: loại node (2), thiếu mã (1), cấu trúc gồm số lệnh, lời gọi vào, ra (3), concept bảo mật (12), opcode (256).
- **Concept bảo mật**: cờ nhóm hành vi từ chữ ký method, như SMS, mạng, nạp mã động, reflection, mã hóa.
- **Cạnh 9 chiều**: số callsite (log1p) và 8 cờ kiểu gọi (direct, static, virtual, interface, super, custom, polymorphic, unknown).
- Giá trị đếm dùng **x' = log(1 + x)**.

## IV. Phương pháp đề xuất

### 20 · CoRe-GCN · Concept-Residual GCN

- Giữ **GCN làm xương sống phát hiện**, thêm **nhánh dư** đọc trực tiếp 11 concept bảo mật trên từng node.
- Nhánh GCN: 2 lớp, 64 chiều, gộp mean và max, MLP cho logit gốc.
- Nhánh concept: cờ concept của node chia cho số node cùng concept trong đồ thị, nhân với biểu diễn node.
- **α = 0,20**: nhánh concept điều chỉnh, không lấn át GCN.
- **Giải thích nội tại**: logit tách chính xác thành đóng góp của từng node và từng concept, không cần phương pháp hậu kiểm.

### 21 · Kiến trúc CoRe-GCN

- Đầu vào: đồ thị lời gọi hàm, node 274 chiều.
- Nhánh trên: 2 lớp GCN → gộp mean + max → MLP → **logit GCN**.
- Nhánh dưới: cờ 11 concept (đã chuẩn hóa) nhân với điểm h · Wᵀ của node, cộng trên mọi node.
- **logit = logit GCN + 0,20 · phần concept** → sigmoid → xác suất mã độc.
- **W khởi tạo bằng 0**: điểm xuất phát trùng GCN gốc, nhánh concept học dần.

### 22 · Đầu ra giải thích

- Hình là **minh họa định dạng đầu ra**, không phải một APK cụ thể.
- **Mức APK**: xác suất mã độc và nhãn theo ngưỡng đã khóa.
- **Mức concept**: hành vi bảo mật đóng góp nhiều nhất, ví dụ SMS, nạp mã động.
- **Mức node**: các method đóng góp lớn nhất, analyst mở đúng chỗ trong mã.
- Có ngay trong **một lần suy luận**, không chạy thêm GNNExplainer hay SHAP.

## V. Tiêu chí và cấu hình thực nghiệm

### 23 · Tiêu chí đánh giá phát hiện

Mỗi chỉ số gồm định nghĩa (là gì) và ý nghĩa (dùng để đánh giá điều gì). Lớp dương là mã độc.

- **PR-AUC (chỉ số chính)**
  - Định nghĩa: diện tích dưới đường Precision–Recall khi thử mọi ngưỡng.
  - Ý nghĩa: mô hình có đặt mã độc lên trên ứng dụng lành tính hay không, tập trung vào lớp mã độc. Mức đoán bừa bằng tỷ lệ mã độc trong tập (≈ 0,46 trên test).
- **ROC-AUC**
  - Định nghĩa: xác suất một mã độc bất kỳ được chấm điểm cao hơn một ứng dụng lành tính bất kỳ.
  - Ý nghĩa: khả năng tách hai lớp nói chung; 0,5 là đoán bừa, 1 là tách hoàn hảo.
- **TPR (Recall)**
  - Định nghĩa: tỷ lệ mã độc bị bắt được.
  - Ý nghĩa: bao nhiêu mã độc lọt qua; TPR 50% là bỏ sót một nửa.
- **FPR**
  - Định nghĩa: tỷ lệ ứng dụng lành tính bị báo nhầm là mã độc.
  - Ý nghĩa: số cảnh báo giả analyst phải xử lý; càng thấp càng tốt.
- **F1**
  - Định nghĩa: trung bình điều hòa giữa Precision (báo đúng) và Recall (bắt đủ).
  - Ý nghĩa: chỉ cao khi mô hình vừa báo đúng vừa bắt đủ mã độc.
- **MCC**
  - Định nghĩa: hệ số tương quan giữa nhãn dự đoán và nhãn thật, từ −1 đến 1.
  - Ý nghĩa: đánh giá cân bằng cả hai lớp; 0 là đoán bừa.

TPR, FPR, F1, MCC tính tại ngưỡng chọn trên validation 2022 rồi khóa. Kết quả lấy trung bình 3 seed; chênh lệch giữa hai mô hình được coi là thật khi khoảng tin cậy 95% (bootstrap ghép cặp) không chứa 0.

### 24 · Tiêu chí đánh giá giải thích

Chỉ chấm trên 8 GNN. Đo ở hai tầng: **T1** là 11 concept hành vi (SMS, mạng, nạp mã động…), **T2** là từng node (method) trong đồ thị.

- **ΔC: độ trung thực**
  - Định nghĩa: xóa phần được chỉ ra là quan trọng thì dự đoán đổi nhiều, chỉ giữ phần đó thì dự đoán vẫn như cũ; gộp hai điều này thành một điểm rồi trừ điểm của lựa chọn ngẫu nhiên.
  - Ý nghĩa: giải thích có đúng là thứ mô hình dựa vào để quyết định không. ΔC = 0 là không hơn chọn bừa; càng cao càng tốt.
- **κ@k: độ ổn định**
  - Định nghĩa: độ trùng nhau của top-k bằng chứng giữa các lần huấn luyện với seed khác nhau, đã trừ phần trùng do ngẫu nhiên.
  - Ý nghĩa: huấn luyện lại thì mô hình có còn chỉ ra cùng bằng chứng không. 1 là trùng hoàn toàn, 0 là như ngẫu nhiên.

Bốn chỉ số chính: **T1 ΔC, T1 κ@3** (top-3 concept), **T2 ΔC, T2 κ@10** (top 10% node). Cùng tập APK, cùng 3 seed, cùng cách chấm cho cả 8 GNN.

### Dự phòng (sau slide 23) · Tiêu chí hiệu quả

Trang ẩn, chỉ mở khi được hỏi về chi phí suy luận.

- **p95 độ trễ (ms/APK)**
  - Định nghĩa: 95% APK được phân loại nhanh hơn mức thời gian này (tính từ đồ thị/vector đã trích xuất đến nhãn, không gồm phân tích tĩnh).
  - Ý nghĩa: tốc độ xử lý, kể cả với APK có đồ thị lớn.
- **Peak RSS (MiB)**
  - Định nghĩa: lượng RAM lớn nhất detector chiếm khi chạy.
  - Ý nghĩa: máy triển khai cần bao nhiêu bộ nhớ.

Đo trên CPU Xeon 2 GHz, 2 luồng, batch 1, trung bình 3 seed. Chỉ để tham khảo, không dùng để xếp hạng.

### 25 · Cấu hình thực nghiệm

- **16 epoch cố định**, không dừng sớm theo test; lấy checkpoint epoch 16.
- AdamW, lr 1e-3, weight decay 1e-4, cosine về 0, cắt gradient 2,0.
- **3 seed** 13, 42, 2026; báo cáo trung bình.
- Kaggle 2×T4; lô tối đa 50 nghìn node, 200 nghìn cạnh.
- Baseline ML: LinearSVM, Random Forest, XGBoost. Baseline GNN: GCN, GAT, GIN, GINE, GraphSAGE, GSAT-GINE + Self-Consistency, Dual-Channel GINE; cùng 64 chiều ẩn.

## VI. Kết quả

### 26 · Kết quả phát hiện · test 2023–2026

- Màu cột tên mô hình theo nhóm (dùng chung cho bảng giải thích và bảng chi phí): be = ML truyền thống (LinearSVM, RF, XGBoost); xanh ngọc = GNN thiên về phát hiện (GCN, GAT, GraphSAGE, GIN, GINE); tím = GNN thiên về giải thích (GSAT-GINE+SC, Dual-Channel GINE); cam = CoRe-GCN đề xuất.
- Bảng đủ 6 tiêu chí: PR-AUC, ROC-AUC, F1, MCC, TPR, FPR (F1, MCC, TPR, FPR tại ngưỡng khóa từ validation 2022).
- RF và XGBoost dẫn đầu PR-AUC; **CoRe-GCN đứng thứ 3, cao nhất trong 8 GNN** (0,8534). ROC-AUC 0,8492 cũng đứng thứ 3; MCC 0,5583 đứng thứ 2, chỉ sau XGBoost.
- RF tốt nhất PR-AUC, ROC-AUC, FPR; XGBoost tốt nhất F1, MCC, TPR.
- So với GCN: **PR-AUC cao hơn 0,0100**; khoảng tin cậy bootstrap ghép cặp [−0,0006; +0,0213] vẫn chứa 0, nên chênh lệch **chưa có ý nghĩa thống kê**.
- **FPR 1,78%**, gần RF (1,64%), khoảng một nửa GCN (3,49%).
- **TPR quanh 50% ở mọi mô hình**: chỉ bắt được khoảng một nửa mã độc tương lai, dấu hiệu concept drift.

### Dự phòng (sau slide 26) · Chi phí suy luận

Trang ẩn, chỉ mở khi được hỏi về tốc độ hoặc bộ nhớ.

- **ML nhẹ nhất**: LinearSVM 1,4 ms, XGBoost 2,1 ms mỗi APK; Random Forest 334 ms.
- **GCN 470 ms** là GNN nhanh nhất trên test. GINE, GSAT-GINE+SC và Dual-Channel GINE tốn **1,4–3,1 s** và trên 4 GiB RAM.
- **CoRe-GCN chỉ có số đo trên validation** 584 APK (309 ms, 1.596 MiB), và chỉ 1/3 seed khớp nhãn với dự đoán gốc, nên **không so trực tiếp** với các mô hình đo trên test.
- Kết luận về efficiency không đổi: chỉ là thông tin tham khảo.

### 27 · Phát hiện theo năm

- Biểu đồ: F1 từng năm test ở ngưỡng khóa từ 2022; chú thích ghi **AUT(F1)**, diện tích dưới đường F1 theo thời gian (TESSERACT).
- F1 CoRe-GCN: 0,893 → 0,810 → 0,418 → 0,250 (2023 → 2026). **Càng xa thời điểm huấn luyện càng giảm**.
- PR-AUC CoRe-GCN theo năm: 0,956 / 0,948 / 0,789 / 0,611; nhỉnh hơn GCN ở 2024–2026.
- AUT(F1): XGBoost 0,632 · GCN 0,601 · CoRe-GCN 0,600 · RF 0,580. **XGBoost bền nhất**.
- Đây là giới hạn chung của mô hình tĩnh, không riêng CoRe-GCN.

### 28 · Kết quả giải thích · 8 GNN

- **Tầng concept**: so với GCN, T1 ΔC **+0,0399** [+0,0351; +0,0449] và T1 κ@3 **+0,1108**, đều có ý nghĩa thống kê.
- **Tầng node**: T2 ΔC chỉ +0,0049, không có ý nghĩa; T2 κ@10 **kém GCN 0,0344**, có ý nghĩa.
- Hạng CoRe-GCN: **4 · 4 · 2 · 3** trên 8 GNN; không đứng đầu cột nào.
- **Dual-Channel GINE** dẫn ba cột giải thích nhưng PR-AUC thấp nhất (0,7894): giải thích tốt trên một mô hình phát hiện kém.

### 29 · Giải thích: CoRe-GCN so với 8 GNN

- Hình vẽ bằng matplotlib (`report/scripts/plot_xai.py` → `figures/xai-vs-gnn.png`), số liệu lấy từ `results/locked-17/leaderboard_v2.md` và `docs/research/bounded-residual-gcn.md`.
- **Bên trái**: mỗi hàng một chỉ số giải thích, mỗi chấm một GNN. CoRe-GCN hạng **4 (T1 ΔC) · 2 (T1 κ@3) · 4 (T2 ΔC) · 3 (T2 κ@10)** trên 8 GNN.
- **Bên phải**: chênh lệch CoRe-GCN − GCN kèm khoảng tin cậy 95%. Khoảng nằm hẳn bên phải 0 là tốt hơn có ý nghĩa thống kê.
- **Tầng concept tốt hơn GCN**: T1 ΔC +0,040 [+0,035; +0,045], T1 κ@3 +0,111 [+0,084; +0,137].
- **Tầng node**: T2 ΔC +0,005 [−0,016; +0,025] chưa khác biệt; T2 κ@10 −0,034 [−0,041; −0,028] kém hơn.
- Dual-Channel GINE đứng đầu ba chỉ số nhưng PR-AUC thấp nhất (0,7894).

### 30 · Ablation: vai trò của nhánh concept

- Câu hỏi (RQ3): **nhánh concept ảnh hưởng thế nào đến phát hiện và giải thích?**
- **Bỏ nhánh concept** (≡ GCN): PR-AUC 0,8434, TPR 50,8%, **FPR 3,49%**. PR-AUC thấp hơn CoRe-GCN 0,0100 nhưng **chưa có ý nghĩa thống kê**; FPR gần gấp đôi; giải thích yếu hơn ở 3/4 chỉ số.
- **Nhánh không giới hạn** (α = 1): nhánh concept chiếm ~97% |logit|; giải thích tăng mạnh (T1 ΔC 0,4858, T2 ΔC 0,8381) nhưng **PR-AUC giảm 0,0458** [0,0292; 0,0629], có ý nghĩa.
- **α = 0,20**: nhánh concept chiếm ~20% |logit|, giải thích tốt hơn GCN ở tầng concept mà không mất khả năng phát hiện.

### 31 · Kết luận

- CoRe-GCN trả lời bài toán: một GNN **vừa phát hiện vừa giải thích**, kiểm chứng trên 2023–2026.
- ✓ Phát hiện: PR-AUC 0,8534, cao nhất trong nhóm GNN; **FPR 1,78%**, khoảng một nửa GCN.
- ✓ Giải thích: **tầng concept trung thực và ổn định hơn GCN**.
- ✗ Tầng node chưa tốt hơn GCN; κ@10 còn kém.
- ✗ Concept drift: năm 2026 mọi mô hình chỉ đạt F1 0,20–0,32; RF, XGBoost vẫn nhỉnh hơn về PR-AUC tổng.
- → Hướng tiếp: ổn định giải thích tầng node; huấn luyện lại định kỳ hoặc thêm cơ chế phát hiện trôi; kiểm chứng trên dữ liệu mới hơn.


### 32 · Hạn chế của phương pháp

- **Bỏ sót mã độc có mã thật**: ở ngưỡng khóa, TPR trên mã độc có mã chỉ **4,63%**, trên mã độc đóng gói/stub **94,69%**; mô hình chủ yếu học dấu hiệu đóng gói.
- **Suy giảm theo thời gian**: F1 0,893 → 0,810 → 0,418 → 0,250; năm 2026 mọi mô hình chỉ 0,20–0,32.
- **Giải thích tầng node**: T2 κ@10 kém GCN 0,034; biến thể ép nhất quán node cải thiện cả 4 chỉ số giải thích nhưng mất 0,037 PR-AUC.
- **Quy mô đánh giá**: 9.855 APK từ một nguồn (AndroZoo); tập kiểm tra chỉ 903 APK, nên chênh lệch PR-AUC với GCN (khoảng tin cậy [−0,0006; +0,0213]) chưa có ý nghĩa thống kê. Cần thêm dữ liệu và nguồn khác để xác nhận.

### 33 · Hướng phát triển

- **Nhìn xuyên lớp đóng gói**: giải nén động, kết hợp phân tích động.
- **Thích ứng theo thời gian**: phát hiện trôi dữ liệu, cập nhật mô hình định kỳ hoặc học liên tục.
- **Giải thích tầng node**: ràng buộc nhất quán node mềm để nâng T2 mà giữ PR-AUC.
- **Đánh giá độc lập**: cohort APK mới chưa dùng; đo chi phí suy luận CoRe-GCN trên tập kiểm tra đủ 3 seed.

---

## Nguồn số liệu trong repo

| Nội dung | Nguồn |
|---|---|
| Bảng phát hiện, ΔPR-AUC | `results/locked-17/DETECTION.md` |
| Ablation (bỏ nhánh, không giới hạn) | `results/locked-17/DETECTION.md`, `results/locked-17/leaderboard_v2.md` |
| Mã có mã thật / đóng gói (hạn chế) | `docs/research/directions.md` |
| Ép nhất quán node −0,037 PR-AUC (hạn chế) | `archive/results/fpr-17/final/paired-xai-vs-b2.csv` |
| Bảng giải thích, hạng, so sánh ghép cặp | `results/locked-17/leaderboard_v2.md`, `leaderboard_v2.json` |
| F1 và AUT theo năm | `report/figures/f1-by-year.csv` (dựng từ `results/detection-rates/per-seed.csv`, `results/bounded-16/rates/per-seed.csv`) |
| PR-AUC theo năm | `results/bounded-16/by-stratum.md` |
| Chi phí suy luận (dự phòng) | `results/detector-cost/DETECTOR_COST.md` (test), `results/cost-17/README.md` (CoRe-GCN, validation) |
| Thiên lệch thời gian (slide 7) | TESSERACT, `docs/REFERENCES.md` |
| Kiến trúc CoRe-GCN | `src/android_models/models/residual_gcn.py`, `docs/research/bounded-residual-gcn.md` |
| Cấu hình huấn luyện | `configs/models/fixed_epoch.yaml` |
| Dataset, đặc trưng | `docs/EVALUATION_PROTOCOL.md` |
| Tài liệu tham khảo | `docs/REFERENCES.md` |
