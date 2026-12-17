# Chi phí suy luận detector trên CPU

584 APK validation, batch 1, 2 luồng trên Intel(R) Xeon(R) CPU @ 2.00GHz. Đo từ đầu vào đã trích xuất trong RAM đến nhãn dự đoán. Mỗi seed chạy trong tiến trình riêng. Báo trung bình ± SD qua ba seed.

| Mô hình | p95 latency từ đầu vào đã trích xuất (ms/APK) | Peak RSS (MiB) | p95 latency trên 311 APK có mã (ms/APK) |
| --- | ---: | ---: | ---: |
| gcn_fpr_hard_single | 305.09 ± 3.07 | 1593.2 ± 7.2 | 377.10 ± 3.67 |
| gcn_res64_s035 | 305.88 ± 6.35 | 1603.5 ± 12.1 | 370.21 ± 8.43 |
