# Latency phát hiện cho benchmark apkdetect

Đã chốt **p95 latency từ đầu vào đã trích xuất đến nhãn dự đoán, tính bằng ms/APK** (13/12/2026), một APK mỗi lượt. Đây là phạm vi của bảng so sánh detector trên cohort AndroZoo đã xử lý. MalNet-Tiny có một phép đo tương tự về ranh giới, báo riêng preprocessing và model inference. MLPerf Single Stream dùng một mẫu mỗi truy vấn và chọn percentile đuôi p90. Chọn p95 cho apkdetect để phản ánh các FCG xử lý chậm. [Nghiên cứu FCG năm 2026, mục 4.7](https://www.mdpi.com/2076-3417/16/6/2670#sec4dot7-applsci-16-02670) · [MLPerf Inference, mục 3](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc#3-scenarios)

## Cách đo

- Dùng cùng 903 APK test, cùng thứ tự hoặc thứ tự đã khóa, và checkpoint cuối của ba seed GNN. Nạp mô hình và đưa đầu vào đã xử lý vào RAM trước khi đo. Với GNN, đầu vào là FCG và đặc trưng đã dựng. Với ML, đầu vào là vector đặc trưng của cùng APK.
- Bắt đầu đồng hồ khi detector nhận một đầu vào ở RAM. Tính chuẩn bị tensor/vector còn lại, chuyển thiết bị nếu có, forward hoặc predict, và áp ngưỡng đến khi nhãn có thể đọc trên CPU. Dùng batch 1, cùng chính sách luồng, dtype, warm-up và số lượt lặp. So sánh kiến trúc GNN trên một T4 tại một thời điểm. Nếu công bố một bảng CPU chung cho GNN và ML, đo cả hai trên cùng CPU và số luồng đã khóa. Đồng bộ GPU tại biên đo. [PyTorch Benchmark Utils](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- Lấy trung vị qua các lượt lặp của từng APK để giảm nhiễu đo. Tính p95 trên 903 APK cho từng seed rồi tóm tắt qua ba seed. Lưu thời gian thô theo SHA và báo thêm p95 trên tầng APK có mã bằng cùng cách đo. Ghi số mẫu lỗi hoặc OOM.
- Đồng hồ bắt đầu sau bước trích xuất FCG. Công bố tên cột có cụm “đầu vào đã trích xuất”. Nếu phạm vi sau này mở rộng đến quét APK thô, mốc đo của nghiên cứu đó sẽ bắt đầu từ tệp APK local và tính cả phân tích tĩnh. MaMaDroid minh họa vì sao hai mốc có thể chênh lệch lớn. [MaMaDroid, mục Runtime Performance](https://seclab.bu.edu/papers/mamadroid-ndss2017.pdf#page=10)

## Trạng thái

XAI v2 hiện ghi giây/APK cho phép chấm Tier 1 và Tier 2, tổng thời gian lượt chấm và đỉnh VRAM CUDA. Bảng XAI đang báo median Tier 2. Phép chấm bao gồm các lượt can thiệp và baseline ngẫu nhiên, nên số đó phản ánh chi phí đánh giá XAI. P95 inference-to-verdict được đo ở lượt cost riêng. Chỉ đo latency chính ở checkpoint epoch cuối; đường cong validation theo từng epoch có thể báo thời gian chấm XAI như thống kê phân tích. [Bảng XAI](../../results/xai-gnn/leaderboard_v2.md)

## Cost suy luận

Bảng detection dùng **bộ nhớ đỉnh khi suy luận (MiB)**, cùng phạm vi từ đầu vào đã trích xuất đến nhãn và batch 1. P95 latency trả lời thời gian chờ; bộ nhớ đỉnh cho biết ngân sách bộ nhớ cần để xử lý cả APK lớn. Đo trong tiến trình riêng cho mỗi mô hình, gồm trọng số đã nạp và bộ nhớ phát sinh khi dự đoán. Để đối chiếu ML và GNN bằng một cột, chạy cùng CPU và cùng số luồng, báo peak RSS của tiến trình detector. Các số VRAM trong XAI v2 thuộc phiên chấm XAI và có phạm vi đo khác. Đã kiểm tra luồng đo trên checkpoint GCN và Random Forest với ba APK thực, đối chiếu score đã lưu. Benchmark đầy đủ dùng một host Kaggle, mỗi model/seed một tiến trình, với hai luồng CPU. Có ba lượt lặp cho mỗi APK. Lượt `trietbackup/apkdetect-detector-cost-willow-vale/1` đã thu ngày 14/12/2026. Bảng báo kết quả của 10 mô hình trên 903 APK và p95 riêng trên 661 APK có mã. [Bảng cost](../../results/detector-cost/DETECTOR_COST.md) · [CSV theo seed](../../results/detector-cost/detector-cost-per-seed.csv)

## Kiểm toán 15/12/2026

[Evidence cost v2](../../results/evidence-16/cost-v2-audit.csv) có 34/45 báo cáo và 19 quyết định khác nhãn gốc. Chạy `python scripts/audit_evidence_cost.py "$K/xai-v2-collected" --output results/evidence-16/cost-v2-audit.csv` để đối chiếu. Dùng logit float32 chuyển sang float64 trước sigmoid như lúc tạo predictions. Giữ đầy đủ số đo ngay cả khi có sai lệch để chẩn đoán. Bảng tổng hợp nghiêm ngặt yêu cầu sai số ≤ 1e-4 và nhãn trùng khi có reference_verdict. Với báo cáo cũ thiếu trường này, đối chiếu trực tiếp với parquet. Không coi v2 cộng v3 là phép đo cùng phiên.

Ngày 16/12 đã kiểm tra [11 báo cáo v3](../../results/evidence-16/cost-v3-audit.csv) bằng `python scripts/audit_cost_recovery.py "$K/xai-v2-collected" --output results/evidence-16/cost-v3-audit.csv`. Cả 9 lượt ML khớp nhãn gốc. Với gcn_concept10, seed 42 có một sai số 0,001263 nhưng không đổi nhãn, seed 2026 có ba nhãn thay đổi dù sai số tối đa chỉ 5,71×10⁻⁶. V3 dùng sigmoid cũ, chưa kiểm chứng bản sửa float64. Đã thu đủ 45 lượt qua hai phiên, chưa đủ điều kiện công bố bảng chi phí chung.

## Cost-17, số liệu bổ sung ngày 17/12/2026

Theo quyết định của chủ dự án, vẫn đo latency và RAM nhưng tạm bỏ efficiency khỏi tiêu chí xếp hạng, xét đạt và lựa chọn phương pháp. Chi phí không dùng để phân xử khi bằng điểm. Các job training vẫn lưu runtime và đỉnh VRAM theo epoch.

Riêng vòng này dùng 584 APK validation của 12 cấu hình trong [ma trận FPR-17](../../archive/research/fpr-17.md), mỗi cấu hình ba seed, checkpoint cuối. Một phiên Kaggle T4 ×2 dùng CPU hai luồng, batch 1, warm-up tám APK, lấy trung vị ba lượt mỗi APK từ FCG trong RAM đến nhãn. Lưu p95 latency, p95 nhóm có mã và peak RSS. Tách khỏi bảng 903 APK test. Đối chiếu SHA, nhãn, năm, quyết định và sai số điểm với dự đoán đã lưu. Nếu kiểm toán không đạt, giữ số đo thô để chẩn đoán, không dùng để xếp hạng.

Đợt đo trước cedar-hill/1 ngày 17/12 có [18 lượt chẩn đoán](../../results/cost-17-early/diagnostics.csv). [Năm quyết định đổi nhãn](../../results/cost-17-early/differences.csv) đều có xác suất gốc bằng đúng ngưỡng. [Bảng đạt kiểm toán](../../results/cost-17-early/DETECTOR_COST.md) chỉ gồm B3 và FPR hard_single. Không gộp với phiên đủ 12 cấu hình.

[Phiên chung olive-hill/1](../../results/cost-17/README.md) đã đo 12 cấu hình × 3 seed. 24/36 lượt đạt tiêu chí khớp quyết định, 12 lượt còn lại mỗi lượt đổi một quyết định tại ngưỡng. Chỉ [Hard Single và B3](../../results/cost-17/DETECTOR_COST.md) đạt đủ ba seed. Hard Consistent và B2 đều chỉ đạt một seed, vì vậy không dùng số đo để kết luận mô hình nào hiệu quả hơn.
