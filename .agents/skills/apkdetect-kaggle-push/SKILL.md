---
name: apkdetect-kaggle-push
description: Submit apkdetect Kaggle notebooks through this repo's push guard. Use when setting up Kaggle on a new machine, checking CPU or GPU slots, spacing pushes, verifying accepted notebook versions, or handling a queued submission.
---

# Push notebook apkdetect lên Kaggle

Mọi công cụ nằm trong [scripts/](scripts/) của skill này. Máy chưa có token hoặc registry thì làm theo [cài đặt skill](../../../docs/RESTORE.md#4-skill-và-kaggle) trước.

1. **Chọn tài khoản.** Được dùng mọi tài khoản Kaggle lưu ở local (`~/.kaggle/accounts/` và `~/.kaggle/accounts-veremi/`), quyết định của chủ dự án 10/12/2026. Xem slot bằng `kaggle.sh slots <owner>` và quota bằng `kaggle.sh as <owner> quota`. Tài khoản sẵn sàng khi dòng của nó không có `UNVERIFIED` hay `NO_BACKFILL`. Tính cả notebook của dự án khác trên tài khoản. Tài khoản phải đọc được input private của `minhgia2026`, cấp quyền READER trên trang Settings của dataset.
2. **Kiểm tra notebook.** Metadata private, slug riêng cho từng run hoặc shard, title sinh đúng slug. Dùng Kaggle CPU cho ML truyền thống và T4 ×2 cho GNN.
3. **Gửi bằng** `kaggle.sh push`. Guard chờ 10 phút giữa hai push cùng tài khoản và tự giãn cách giữa các tài khoản. Trong lúc chờ vẫn đọc trạng thái và thu kết quả được.
4. **Xác nhận version.** Push chỉ tính khi `kaggle.sh status` hiện exact `owner/slug/version`. Phản hồi mơ hồ thì tra `kernel_registry.py show` và `status` trước mọi lần thử lại. Gắn đúng một collector bằng `kernel_registry.py note <exact> --collector <job>`, thêm ref vào [kernel_refs.json](scripts/kernel_refs.json) và ghi vào [CONTINUE.md](../../../CONTINUE.md). Với `QUEUED`, tiếp tục theo dõi đúng version đã nhận.
5. **Thu** bằng `kaggle.sh collect <tên>` theo exact version. Kiểm tra cohort, seed, batch và kết quả mong đợi trước khi cập nhật báo cáo.

```bash
conda activate apk
S="$(git rev-parse --show-toplevel)/.agents/skills/apkdetect-kaggle-push/scripts"
export APKDETECT_ROOT=/duong/dan/apkdetect        # nơi chứa kaggle/, xem docs/RESTORE.md

"$S/kaggle.sh" slots "$owner"
"$S/kaggle.sh" push "$owner" "$staged_notebook" --accelerator NvidiaTeslaT4
"$S/kaggle.sh" status
"$S/kaggle.sh" collect "$ten"
```

Với T4 ×2, kiểm tra cả hai GPU trong notebook. Notebook CPU bỏ `--accelerator` và giữ `enable_gpu: false`.

Quy tắc chạy nhiều lượt, chạy nối tiếp, `QUEUED` lâu và cách registry hoạt động: [vận hành kernel](references/operations.md). Hủy kernel: [skill hủy](../apkdetect-kaggle-cancel/SKILL.md).
