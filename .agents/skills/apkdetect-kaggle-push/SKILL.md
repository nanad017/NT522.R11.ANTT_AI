---
name: apkdetect-kaggle-push
description: Submit apkdetect Kaggle notebooks through the experiment repo's shared push guard. Use when checking CPU or GPU slots, spacing pushes, verifying accepted notebook versions, or handling a queued submission.
---

# Push notebook apkdetect lên Kaggle

1. Đọc `/home/odixe/project/experiment/.agents/skills/kaggle-push/SKILL.md` trước khi gửi. Được dùng mọi tài khoản Kaggle lưu ở local (`~/.kaggle/accounts/` và `~/.kaggle/accounts-veremi/`), không chỉ nhóm tài khoản ban đầu của dự án (quyết định của chủ dự án, 10/12/2026). Tài khoản chưa có quyền READER trên hai dataset private của `minhgia2026` phải được cấp quyền trước khi push (`/run/media/odixe/ORICO/apkdetect/kaggle/grant-chuchimnon-access.py`, đổi biến `reader`). Chọn tài khoản đọc được đúng các input private. Dùng `kernel_registry.py slots --owner <owner> --refresh` và kiểm tra quota GPU khi cần. Tính cả notebook của dự án khác trên tài khoản. Khi Kaggle báo đã đủ 5 phiên CPU, đợi registry xác nhận có slot CPU trống trước khi gửi lại qua guard. Nếu registry báo thiếu xác minh, xác minh các ref đang mở trước khi chọn slot.
2. Kiểm tra metadata notebook private, slug riêng cho từng run hoặc shard, accelerator phù hợp và đường dẫn staging. Dùng Kaggle CPU cho ML truyền thống và T4 ×2 cho GNN.
3. Gửi bằng launcher bên dưới. Launcher dùng khóa, thời gian chờ và registry chung với `experiment`. Guard chờ 10 phút giữa các push cùng tài khoản. Việc giãn giữa tài khoản do guard áp dụng theo loại lượt chạy. Đọc trạng thái và thu kết quả trong thời gian chờ. Nếu repo `experiment` không khả dụng, báo lỗi phụ thuộc để khôi phục đường dẫn guard.
4. Sau khi Kaggle trả số version, kiểm tra `kernel_registry.py status <owner/slug/version>` rồi gắn đúng một collector bằng `note <ref> --collector <job>`. Ghi exact ref và log vào [CONTINUE.md](../../../CONTINUE.md). Nếu phản hồi push mơ hồ, tra registry với `show` và xác minh trạng thái trước mọi lần thử lại. Với `QUEUED`, tiếp tục theo dõi đúng version đã nhận.
5. Tải kết quả theo exact version bằng collector. Kiểm tra cohort, seed, batch và kết quả mong đợi trước khi cập nhật báo cáo. Xem [skill Kaggle](../apkdetect-kaggle/SKILL.md) khi cần chuẩn bị notebook hoặc dữ liệu.

```bash
experiment_skills=/home/odixe/project/experiment/.agents/skills

conda run --no-capture-output -n apk python \
  "$experiment_skills/kaggle-push/scripts/kernel_registry.py" \
  slots --owner "$owner" --refresh

KAGGLE_KERNEL_TAG="apkdetect:$run_tag" conda run --no-capture-output -n apk python \
  "$experiment_skills/kaggle-training-notebook/scripts/kaggle_as.py" "$owner" -- \
  kaggle kernels push -p "$staged_notebook"
```

Với T4 ×2, thêm `--accelerator NvidiaTeslaT4` vào lệnh push và kiểm tra cả hai GPU trong notebook. Metadata của notebook CPU giữ `enable_gpu: false`.
