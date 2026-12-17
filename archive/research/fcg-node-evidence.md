# GCN với pooling bằng chứng theo node

Đề xuất 13/12/2026 sau khi gác loss điều chỉnh theo năm train. Mô hình dùng cùng FCG, đặc trưng và nhãn với GCN hiện có. Thay readout mean/max trên embedding bằng readout cộng tính trên điểm bằng chứng của từng node. Năm chỉ dùng để chia tập và báo kết quả theo năm.

- GCN sinh embedding (h_v); một đầu dùng chung sinh điểm có dấu (s_v) cho từng node. Graph logit là bias cộng hai thành phần: trung bình điểm trên đồ thị và trung bình điểm ở một tỷ lệ node bằng chứng mạnh. Khóa trước tỷ lệ, và dùng luôn cùng phép chấm chuẩn trên logit cuối. Có thể kiểm tra mức ảnh hưởng của một node cực trị bằng cách dùng trung bình top-k thay cho max. Chuẩn hóa theo số node thực sự dùng trong mỗi thành phần và ghi rõ quy tắc xử lý hòa.
- Mỗi điểm node tham gia trực tiếp vào logit. Điểm gộp theo concept có thể cộng từ node đã gắn concept; node nhiều nhãn được chia đóng góp theo tỷ lệ đều và node không có nhãn vào nhóm riêng để tổng các nhóm khớp logit sau khi trừ bias. Đây là phân rã điểm trên FCG hiện tại. Khi bỏ node, embedding và tập top-k có thể đổi nên vẫn cần kiểm tra perturbation. [G-NAMRFF, đối chứng cộng tính](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8caa0e69d7e5bef025e118da9ff35a6c-Abstract-Conference.html)
- Giả thuyết là giảm độ nhạy của readout với một node cực trị hoặc số lượng node. Chuẩn hóa theo kích thước vẫn cần kiểm chứng thực nghiệm và chưa đủ để kết luận bền với temporal drift. Kết quả kích thước là một phần của robustness, bên cạnh PR-AUC trên tập có mã và theo năm. [SizeShiftReg, NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/ceeb3fa5be458f08fbb12a5bb783aac8-Abstract-Conference.html)

Đối chứng đầu tiên giữ GCN encoder, loss BCE, dữ liệu, seed 13/42/2026, 16 epoch và checkpoint cuối. Chỉ thay readout. Khóa cấu hình trên train trước khi mở test và lấy GCN đã lưu làm mốc. Báo PR-AUC toàn test và tầng có mã với biên 0,01, PR-AUC từng năm có CI, bốn metric XAI v2 và bảng native node importance bổ sung, p95 latency và peak RSS. Giữ năm ngoài đầu vào của mô hình và objective. Mã nguồn nằm trong `src/android_models/models/evidence_gcn.py` và `training/evidence_fixed.py`.

## Căn cứ chọn GCN (13/12/2026)

Trên cùng 903 APK test và ba seed, GCN đạt PR-AUC 0,8434. GraphSAGE, GSAT-GINE + Self-Consistency và Dual-Channel GINE đạt lần lượt 0,8332, 0,8140 và 0,7894. Cận dưới CI của cả ba hiệu so với GCN đều dưới biên −0,01. Trên 156 APK có mã năm 2026, GCN đạt 0,6171 và GraphSAGE đạt 0,5717. Cả hai có PR-AUC gần nhau khi gộp toàn bộ 661 APK có mã. GSAT-GINE + Self-Consistency tăng T1 ΔC và T2 ΔC so với GCN nhưng giảm T1 κ@3 và T2 κ@10. Kiểm soát detection bằng GCN và thay readout là bước phù hợp để thử cân bằng cả hai mục tiêu. [Detection](../../results/DETECTION.md) · [XAI v2](../../results/xai-gnn/leaderboard_v2.md)

Dual-Channel GINE ổn định cao với Grad×Input (T2 κ@10 0,8351), trong khi gate nội tại của nhánh đồ thị có T2 ΔC −0,0011 và κ@10 0,0000 trên logit kết hợp. Readout đề xuất quy mỗi điểm node về logit cuối và vẫn phải qua phép kiểm tra xóa/giữ node của XAI v2. [XAI v2](../../results/xai-gnn/leaderboard_v2.md)

## Thử nghiệm đầu tiên

So sánh GCN gốc với hai readout cùng encoder. Readout A lấy trung bình điểm có dấu của toàn bộ node. Readout B cộng thêm trung bình điểm có dấu của một tỷ lệ node có điểm tuyệt đối cao nhất để giữ tín hiệu cục bộ. Dùng A để đo tác động của phân rã cộng tính. Dùng B để kiểm tra liệu tín hiệu từ các nhóm hàm nhỏ có giúp giữ PR-AUC trên APK có mã. Khóa tỷ lệ và trọng số của hai thành phần theo train trước khi chấm. Mỗi node được gán đúng hệ số của các thành phần nó tham gia để tổng đóng góp tái lập logit sau khi trừ bias.

Khi đọc kết quả theo năm, so ΔPR-AUC với GCN trên đúng APK của năm đó và báo số APK cùng số malware. Tỷ lệ malware thay đổi giữa các năm, nên độ chênh PR-AUC tuyệt đối giữa hai năm có cả ảnh hưởng của thành phần cohort.

## Mục tiêu thứ hạng đề xuất ngày 14/12/2026

So từng ứng viên độc lập với tập baseline cố định. Detection và chi phí gồm 3 ML và 7 GNN đã đo chi phí. XAI chỉ gồm 7 GNN. Báo thêm thứ hạng XAI có cả hai thử nghiệm ConceptGINE đã gác. Đây là mốc mô tả từ các bảng lịch sử, dùng số chưa làm tròn khi xếp hạng.

| Chỉ tiêu | Mốc cần vượt |
| --- | --- |
| PR-AUC hạng 3 | 0,8434 |
| p95 và peak RSS hạng 4 từng cột | thấp hơn 469,82 ms và 1.924,4 MiB |
| p95 và peak RSS hạng 3 từng cột | thấp hơn 333,72 ms và 909,9 MiB |
| XAI hạng 3 từng cột theo thứ tự T1 ΔC, T2 ΔC, T1 κ@3, T2 κ@10 | 0,0886 / 0,4435 / 0,2171 / 0,0894 |
| XAI hạng 3 nếu tính cả hai ConceptGINE | 0,1276 / 0,4709 / 0,6989 / 0,2269 |

Để tránh mất ổn định dù vẫn đạt hạng, kiểm tra thêm cả bốn hiệu XAI so với GCN và CI. Mốc GCN cho hai κ là 0,2823 và 0,1452. Giữ kiểm tra non-inferiority riêng trên tầng có mã. Đo ứng viên cùng checkpoint GCN gốc trong cùng phiên CPU để kiểm tra sai lệch máy. Nếu thứ hạng sát nhau, đo lại các đối chứng cạnh tranh cùng phiên.

## Ma trận thực nghiệm khóa ngày 14/12/2026

Chạy cả ba phương án và các ablation song song theo yêu cầu. Mỗi hàng mới có 3 seed 13, 42, 2026 và 16 epoch. Dùng checkpoint GCN-64 có sẵn cho B0. Chấm validation ở từng epoch, test ở epoch 16. Tất cả dùng BCE, cùng optimizer và FCG. Năm chỉ dùng cho split và phân tích. Chưa có kết luận về hiệu quả hay tính mới học thuật.

| Mã | Kind | Chiều | Readout | Nhánh concept | Đối chứng chính |
|---|---|---:|---|---|---|
| B0 | gcn | 64 | mean/max embedding | Không | Mốc cũ |
| A1 | gcn_mean | 64 | mean | Không | B0 |
| A2 | gcn_top | 64 | mean + top 5% | Không | A1 |
| A3 | gcn_concept | 64 | mean + top 5% | Có | A2 |
| A4 | gcn_concept48 | 48 | mean + top 5% | Có | B1 và A3 |
| B1 | gcn48 | 48 | mean/max embedding | Không | B0 |
| A5 | gcn_concept32 | 32 | mean + top 5% | Có | B2 và A3 |
| B2 | gcn32 | 32 | mean/max embedding | Không | B0 |
| A6 | gcn_concept_mean | 64 | mean | Có | A1 và A3 |
| A7 | gcn_concept01 | 64 | mean + top 1% | Có | A3 |
| A8 | gcn_concept10 | 64 | mean + top 10% | Có | A3 |

Điểm node bằng phép chiếu tuyến tính embedding không bias, cộng tích vô hướng giữa 11 kênh security của XAI v2 và trọng số học được từ 0 nếu bật concept. Mọi encoder vẫn nhận đầy đủ feature. Logit cộng bias riêng. Readout kết hợp lấy 50% trung bình chung và 50% trung bình nhóm có độ lớn điểm cao nhất, giữ dấu. Làm tròn số node lên và chia đều khối lượng còn lại ở biên hòa. Tổng đóng góp nội tại bằng logit trừ bias. Chấm Grad×Input trên mọi mô hình, chấm thêm đóng góp có dấu hướng về lớp dự đoán trên A1–A8. T1 vẫn đo bằng xóa kênh trên toàn mô hình.

A3 là ứng viên chính. Các ablation nhằm kiểm tra cơ chế và chi phí. Báo toàn bộ kết quả, CI ghép cặp và phân tầng theo năm, tránh chọn biến thể tốt nhất trên test rồi coi đây là bằng chứng xác nhận độc lập. Đo p95 và peak RSS với cùng ba seed, cùng máy với GCN và các đối chứng gần ngưỡng. Giữ bảng gốc.

## Phân tích tạm thời 14/12

[Bảy cấu hình đầu](../../results/evidence-16/interim-7.md) đều dưới PR-AUC 0,8434 của GCN. A2 đạt 0,8334 nhưng T2 ΔC Grad×Input chỉ 0,2478. A5 tăng PR-AUC từ 0,8182 (B2) lên 0,8329 và T2 ΔC từ 0,3230 lên 0,3819, trong khi T1 ΔC giảm từ 0,0701 xuống 0,0352. Không thể quy toàn bộ hiệu ứng cho nhánh concept vì A5 cũng thay pooling.

Giả thuyết tiếp theo là giữ readout mean/max của GCN làm đường dự đoán chính, cộng phần hiệu chỉnh concept nhỏ khởi tạo bằng 0 sau pooling. Đối chứng cùng chiều chỉ đổi một thành phần. Phải báo tỷ lệ logit do nhánh phụ đóng góp và tiếp tục chấm trên logit đầy đủ. Chưa chạy, cần đọc đủ các ablation còn lại và chi phí trước khi khóa thử nghiệm. Kết quả trên test đã xem mang tính thăm dò.

## Sau đủ 10 cấu hình ngày 14/12

[Chẩn đoán ROC](../../results/evidence-16/roc-diagnostic.csv) trên 17 GNN, theo seed và nhóm. Lấy TPR lớn nhất trên các điểm ROC thực nghiệm có FPR không vượt 1%, 3%, 5%, không nội suy, sau đó trung bình ba seed. Dùng test để mô tả khả năng xếp hạng, tuyệt đối không chuyển ngưỡng sang vận hành. Trên 661 APK có mã tại trần 5%, GAT đạt 14,67%, GCN 9,41%, Concept GCN-48 9,57%. Tại ngưỡng khóa validation, hai GCN này đạt TPR 6,22% và 27,91%, FPR 1,84% và 13,05%.

Đề xuất vòng tiếp theo với GCN-64 và bốn ô đối chứng. B0 giữ checkpoint gốc. R1 giữ mean/max embedding, cộng nhánh tuyến tính trên trung bình embedding theo từng concept hiện diện, chia cho số node mang concept, đặt 0 khi vắng. Trọng số nhánh khởi tạo 0. R2 chỉ thêm loss xếp hạng cặp malware và benign cùng khoảng log2 số node trong batch, tránh cả hai lớp chỉ phân biệt bằng kích thước. R3 kết hợp R1 và R2. Kiểm tra tỷ lệ batch có cặp trên train trước khi chốt hệ số. Không dùng năm hay trạng thái pack để train. Kiểm tra logit đầy đủ và báo riêng phần nhánh concept. Đã gửi đủ [R1–R9](residual-gcn.md) lên Kaggle ngày 14/12. Đây là thiết kế nội bộ thăm dò, cần kiểm định độc lập do đã xem test.
