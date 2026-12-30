---
name: apkdetect-kaggle-cancel
description: Cancel an apkdetect Kaggle kernel by deleting it, then close its ref in the shared registry and the project ledger. Use when the owner decides to stop a QUEUED or RUNNING kernel, or to drop a duplicate or wrong push.
---

# Hủy kernel Kaggle apkdetect

`S` là thư mục [scripts/](../apkdetect-kaggle-push/scripts/) của skill push. Hủy kernel nghĩa là xóa kernel, vì API và MCP không hủy được kernel đã push bằng CLI. Lệnh xóa xóa luôn mọi version.

1. Chỉ hủy khi chủ dự án đã quyết định và đã nêu exact ref `owner/slug/version`. Nếu có kernel thay thế, push kernel đó trước và chờ Kaggle nhận version.
2. Xác minh trạng thái bằng `kernel_registry.py status <exact>`. Nếu kernel đã chạy, thu đầu ra bằng `"$S/kaggle.sh" collect <tên>` (hoặc collector đã gắn bằng `note`) trước khi xóa. Lượt huấn luyện phải có đủ `checkpoint.safetensors`, `checkpoint.json`, `predictions.parquet` trên ORICO. Lượt `QUEUED` không có đầu ra.
3. Xóa và xác minh:

   ```bash
   "$S/kaggle.sh" as "$owner" kernels delete -y "$owner/$slug"
   ```

   Bước này hoàn tất khi lệnh trả về `deleted successfully`, `kaggle kernels status` của chính owner trả về `Permission 'kernels.get' was denied` và quota GPU (`"$S/kaggle.sh" as "$owner" quota`) trở lại mức trước lúc push.
4. Đóng ref trong `~/.kaggle/kernel-registry/events.jsonl` bằng một dòng `{"at": ..., "exact": "<owner>/<slug>/<v>", "kind": "status", "status": "CANCELLED", "note": "<lý do>"}`. Kiểm tra `kernel_registry.py slots --owner "$owner"` không còn tính ref này.
5. Cập nhật ledger: gỡ ref khỏi bảng Kaggle trong [CONTINUE.md](../../../CONTINUE.md), bỏ ref khỏi [kernel_refs.json](../apkdetect-kaggle-push/scripts/kernel_refs.json), và ghi vào [archive/](../../../archive/README.md) exact ref đã hủy, lý do, thời điểm và exact ref thay thế.
