# GCN với nhánh concept cộng tính và điều chuẩn rủi ro theo năm

Ngày 13/12/2026. Đã gác sau khi rà tính đồng nhất về thông tin huấn luyện. Hướng ưu tiên hiện tại là [GCN với readout bằng chứng node](fcg-node-evidence.md). Đề xuất trước đó cho phát hiện và giải thích trên FCG. Đây là thiết kế cần kiểm chứng trên cohort AndroZoo. Bài báo về Dual-Channel GNN gợi ý kết hợp thông tin cấu trúc với một kênh giải thích bổ sung. NeGo gợi ý khai thác sự khác biệt giữa môi trường khi học trên đồ thị. Thiết kế dưới đây dùng các năm train đã biết và một nhánh concept có tên cố định. [Dual-Channel GNN, ICML 2025](https://proceedings.mlr.press/v267/azzolin25a.html) · [NeGo, ICML 2025](https://proceedings.mlr.press/v267/yang25aw.html)

## Kiến trúc đề xuất

Giữ encoder, pooling và đầu logit GCN. Từ embedding node đã tính, thêm một đóng góp có dấu cho từng concept trong 11 concept bảo mật của XAI v2. Với concept (c), dùng (s_c = N^{-1} \sum_v 1[c_v] w_c^T h_v), rồi cộng các (s_c) vào logit gốc. Khởi tạo các (w_c) bằng 0 để điểm xuất phát có logit GCN. Mô hình dùng một lượt encoder và công bố cả logit GCN còn lại lẫn đóng góp concept. Đóng góp node × concept phân rã chính xác phần logit của nhánh này. Độ trung thực của toàn mô hình vẫn đo qua XAI v2.

ConceptGINE-PG tăng độ ổn định concept nhưng hụt PR-AUC so với GCN, đồng thời giảm mạnh độ trung thực node so với ConceptGINE. Vì vậy lượt đầu giữ đường dự đoán GCN và chỉ bổ sung nhánh cộng tính, để có thể tách hiệu ứng của thiết kế. [Kết quả PG](../../results/size-shortcut/conceptpg-packed-stub.txt)

## Đối chứng robustness

Train 2019–2021 lần lượt có 2.792, 2.781 và 2.795 APK, với tỷ lệ malware 49,96%, 49,87% và 50,30%. Cân bằng trọng số theo số mẫu sẽ gần như giữ nguyên objective. Thử một đối chứng có trọng số năm **dựa trên loss train của epoch trước**. Khởi đầu bằng ERM, tính mean BCE riêng từng năm sau mỗi epoch và dùng trọng số mềm, trộn với trọng số đều để giới hạn việc dồn trọng số. Dùng năm để tính loss trong lúc train. Khi suy luận, chỉ cung cấp FCG.

Thiết kế factorial gồm GCN hiện có, GCN + concept, GCN + trọng số năm, và biến thể kết hợp. Chốt trước hệ số, giới hạn và lịch cập nhật bằng phân tích bên trong train. Cả bốn cấu hình giữ split nguồn, feature schema, seed 13/42/2026, 16 epoch, batch policy và checkpoint cuối. Validation 2022 khóa ngưỡng và Platt calibration. Nhánh concept và loss theo năm cần được đánh giá riêng trước khi kết luận mô hình kết hợp có lợi.

## Tiêu chí đánh giá

- PR-AUC toàn test và tầng APK có mã. Giữ biên non-inferiority 0,01 so với GCN và bootstrap ghép cặp.
- PR-AUC từng năm với số APK, tỷ lệ malware và CI. Tập trung 2025–2026. Test hiện tại đã được dùng trong các lượt nghiên cứu trước nên kết quả trên đó là đánh giá hồi cứu. Nếu có cohort tương lai chưa xem, dùng nó để xác nhận robustness. [TESSERACT](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury)
- Bốn metric XAI v2 trên cùng cohort, cùng ngân sách perturbation, cùng đối chứng ngẫu nhiên. Báo capture và concept reliance cạnh T1 ΔC. Báo riêng đóng góp node × concept của nhánh cộng tính.
- P95 latency và peak RSS trong cùng phép đo CPU batch 1. [Giao thức latency và cost](../../docs/research/detection-latency.md)
