# Thực nghiệm GNN và XAI v2

Đọc [giao thức](EVALUATION_PROTOCOL.md), [bàn giao](../CONTINUE.md) và [lựa chọn nghiên cứu](research/directions.md). Bộ AndroZoo 10k đã khóa có 9.855 APK hợp lệ. Hướng dẫn preflight và pilot của giai đoạn đầu nằm trong [archive](../archive/docs/MODELING_QUICKSTART.md).

## Kiểm tra local

Từ thư mục gốc trên máy nghiên cứu, dùng Conda apk. Cần ORICO đã mount để kiểm tra hiện vật Kaggle. Marker của kernel đang chạy có thể chưa xuất hiện, đối chiếu với bàn giao trước khi kết luận thất lạc.

```bash
conda activate apk
python -m pytest -o addopts='' -q
K=/run/media/odixe/ORICO/apkdetect/kaggle
PYTHONPATH=src python scripts/audit_fixed_artifacts.py "$K"
```

## Huấn luyện và đánh giá

Dùng [cấu hình cố định](../configs/models/fixed_epoch.yaml), 16 epoch, ba seed 13, 42 và 2026. Dựng notebook bằng [stage_fixed_epoch_kernel.py](../scripts/stage_fixed_epoch_kernel.py). Dùng [guard Kaggle](../.agents/skills/apkdetect-kaggle-push/SKILL.md) để gửi private T4 ×2. Lưu trọng số, cấu hình và metadata kiến trúc từng epoch và cuối. Khóa ngưỡng max-F1 trên validation. [Node-17](../archive/research/node-17.md) chỉ dự đoán train và validation. Không dùng test để chọn cấu hình.

Thu theo [exact ref và collector](../.agents/skills/apkdetect-resume/SKILL.md). Sau kiểm toán, dùng `bash scripts/rebuild_bounded.sh "$K" --recall` cho [Recall-16](../archive/research/recall-16-protocol.md). Chỉ chạy `bash scripts/rebuild_node_validation.sh "$K"` khi có cả hai kernel node và đủ seed. Báo cáo validation tách khỏi test.

## Tái lập vòng 17

Dùng K ở trên. Để tái lập bảng epoch cuối từ tám kernel gốc cùng các đối chứng, chạy hai lệnh đầu. Hai lệnh tiếp cần đủ sáu nguồn chấm bù. Lệnh cuối cần output test khớp lock.json. Các lệnh chỉ đọc artifact và ghi bảng local.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/report_fpr_ablation.py "$K" --output archive/results/fpr-17/final
python scripts/report_balanced_validation.py "$K" archive/results/fpr-17/final
bash scripts/rebuild_node_validation.sh "$K"
bash scripts/rebuild_fpr_validation.sh "$K"
bash scripts/rebuild_bounded.sh "$K" --recall --locked-test
```

[Script chấm bù](../scripts/stage_validation_repair.py) dùng danh sách thiếu của kernel gốc. [Script kiểm chứng](../scripts/stage_locked_test.py) dùng đúng mã huấn luyện và checkpoint gốc. Chỉ stage ở thư mục mới. Không gửi lại kernel đã có biên nhận.
