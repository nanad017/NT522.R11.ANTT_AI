# Transfer-17 · Kiểm tra khả năng áp dụng loss trên năm GNN

[Danh sách 75 lượt](../results/transfer-17/jobs.csv) ghi từng model, seed, exact ref, collector, GPU dự kiến, thứ tự chạy trên GPU và SHA-256 mã đóng gói. Có 36 notebook riêng tư T4 ×2. Mỗi GPU xử lý một seed tại một thời điểm. Ba notebook có lượt thứ ba trên GPU 0. Trạng thái RUNNING xác nhận notebook đã khởi động, chưa chứng minh huấn luyện thành công.

## Giả thuyết

[Hard Consistent trên B2](../../results/locked-17/README.md) tăng XAI nhưng giảm PR-AUC trên test. Vòng này giữ nguyên kiến trúc GCN, GAT, GIN, GINE và GraphSAGE để tách ảnh hưởng của cách huấn luyện khỏi nhánh residual concept. Đây là phân tích thăm dò trên validation sau khi đã biết kết quả test lịch sử. Cần cohort độc lập để kiểm chứng tiếp.

| Hậu tố | Lượt BCE với dropout | Cặp âm khó | Nhất quán node |
|---|---:|---:|---:|
| Baseline gốc | 1 | 0 | 0 |
| double | 2 | 0 | 0 |
| hard_single | 1 | 0,1 | 0 |
| consistent | 2 | 0 | 0,05 |
| hard_double | 2 | 0,1 | 0 |
| hard_consistent | 2 | 0,1 | 0,05 |

[Triển khai](../../src/android_models/training/transfer_fixed.py) dùng BCE trung bình qua các lượt. [Cách lấy cặp FPR-17](fpr-17.md) dùng softplus của logit lành trừ logit malware theo RankNet. Từ epoch 2, lấy 128 cặp mỗi epoch từ malware có mã và 5% APK lành có logit cao nhất của train ở cuối epoch trước. [Nhất quán Node-17](node-17.md) dùng nửa bình phương khoảng cách L2 giữa hai vector đóng góp có dấu đã chuẩn hóa theo đồ thị. Phân rã readout mean/max dùng trọng số classifier và mask dropout thực tế, chia đều các node đồng cực đại, bỏ nhánh residual của B2. GINE giữ edge_attr. Không thêm tham số suy luận. GSAT và Dual-Channel không thuộc năm backbone này.

## Phạm vi và kiểm toán

Giữ công thức 16 epoch và seed 13, 42, 2026. Mỗi lượt lưu 16 checkpoint epoch gồm trạng thái huấn luyện và một checkpoint cuối. Dự đoán train và validation, chấm XAI v2 epoch cuối trên 584 APK validation. Dùng lại 15 lượt gốc đã đối chiếu cấu hình, dự đoán và XAI validation từ fixed-gnn-s13, fixed-gnn-s42, fixed-gnn-s2026 và graphsage-fixed v1. Dự kiến 1.275 checkpoint và 75 báo cáo mới. Không dùng test để chọn hệ số.

Sau khi thu trên ORICO, kiểm tra marker theo jobs.csv rồi chạy trong Conda apk từ gốc repository.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
K=/run/media/odixe/ORICO/apkdetect/kaggle
python scripts/audit_transfer.py "$K"
python scripts/audit_transfer.py "$K" $(tail -n +2 archive/results/transfer-17/jobs.csv | cut -d, -f1 | sort -u)
```

So từng biến thể với backbone cùng seed. So consistent với double và hard_consistent với hard_double để tách phạt node. Dùng CI ghép cặp theo APK, biên PR-AUC 0,01, bốn metric chính XAI v2 và recall tại trần FPR 1/3/5% trên toàn bộ validation và nhóm có mã. Không chọn bằng cost.

## Kết quả ngày 18/12

Cả 36 notebook đều COMPLETE và kiểm toán đạt 90/90 lượt. [Kết quả và CI](../results/transfer-17/README.md) cho thấy phạt nhất quán node tăng XAI trên GAT và GraphSAGE nhưng làm giảm XAI trên GIN và GINE. Xếp hạng mẫu âm khó không cho mức tăng ổn định. GAT Hard Consistent là cấu hình duy nhất vừa tăng cả bốn chỉ số XAI vừa đạt biên PR-AUC 0,01 so với GAT, nhưng recall có mã ở trần FPR 3% giảm từ 19,05% xuống 9,52%, chỉ dựa trên 21 mẫu. Chưa mở test.
