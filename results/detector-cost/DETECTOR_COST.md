# Chi phí suy luận detector trên CPU

903 APK test, batch 1, 2 luồng trên Intel(R) Xeon(R) CPU @ 2.00GHz. Đo từ đầu vào đã trích xuất trong RAM đến nhãn dự đoán. Mỗi seed chạy trong tiến trình riêng. Báo trung bình ± SD qua ba seed.

| Mô hình | p95 latency từ đầu vào đã trích xuất (ms/APK) | Peak RSS (MiB) | p95 latency trên 661 APK có mã (ms/APK) |
| --- | ---: | ---: | ---: |
| dual_channel_gine | 3140.90 ± 34.70 | 4270.9 ± 69.5 | 3408.94 ± 27.39 |
| gat | 602.86 ± 7.03 | 1986.6 ± 56.5 | 662.39 ± 8.70 |
| gcn | 469.82 ± 3.26 | 1924.4 ± 1.6 | 519.54 ± 6.44 |
| gin | 733.22 ± 37.22 | 2338.5 ± 129.8 | 800.58 ± 29.84 |
| gine | 1394.64 ± 3.34 | 4200.8 ± 0.1 | 1496.05 ± 14.69 |
| graphsage | 660.85 ± 31.90 | 2526.2 ± 61.6 | 737.13 ± 10.99 |
| gsat_gine_sc | 3106.93 ± 42.58 | 4298.7 ± 84.5 | 3309.31 ± 72.00 |
| linear_svm | 1.40 ± 0.01 | 817.8 ± 1.2 | 1.42 ± 0.02 |
| random_forest | 333.72 ± 11.51 | 909.9 ± 0.7 | 335.14 ± 9.72 |
| xgboost | 2.08 ± 0.06 | 352.2 ± 0.2 | 2.09 ± 0.06 |
