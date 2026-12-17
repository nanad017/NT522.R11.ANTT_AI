# Chi phí suy luận detector trên CPU

584 APK validation, batch 1, 2 luồng trên Intel(R) Xeon(R) CPU @ 2.00GHz. Đo từ đầu vào đã trích xuất trong RAM đến nhãn dự đoán. Mỗi seed chạy trong tiến trình riêng. Báo trung bình ± SD qua ba seed.

| Mô hình | p95 latency từ đầu vào đã trích xuất (ms/APK) | Peak RSS (MiB) | p95 latency trên 311 APK có mã (ms/APK) |
| --- | ---: | ---: | ---: |
| gcn_fpr_hard_single | 313.09 ± 2.67 | 1594.3 ± 2.1 | 388.19 ± 12.87 |
| gcn_res64_s035 | 303.38 ± 2.12 | 1596.4 ± 1.6 | 368.04 ± 5.99 |
