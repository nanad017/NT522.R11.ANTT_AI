---
name: apkdetect-kaggle-cancel
description: Cancel an apkdetect Kaggle kernel by deleting it, then close its ref in the shared registry and the project ledger. Use when the owner decides to stop a QUEUED or RUNNING kernel, or to drop a duplicate or wrong push.
---

# Hủy kernel Kaggle apkdetect

Quy trình gốc nằm ở mục **Cancel a kernel** trong `/home/odixe/project/experiment/.agents/skills/kaggle-push/SKILL.md`. Đọc mục đó trước. Hủy kernel nghĩa là xóa kernel, vì API và MCP không hủy được kernel đã push bằng CLI. Lệnh xóa xóa luôn mọi version.

1. Chỉ hủy khi chủ dự án đã quyết định và đã nêu exact ref `owner/slug/version`. Nếu có kernel thay thế, push kernel đó trước và chờ Kaggle nhận version.
2. Xác minh trạng thái bằng `kernel_registry.py status <exact>`. Nếu kernel đã chạy, thu đầu ra bằng `/run/media/odixe/ORICO/apkdetect/kaggle/collect_xai_v2.py` (hoặc collector đã gắn bằng `note`) trước khi xóa. Lượt huấn luyện phải có đủ `checkpoint.safetensors`, `checkpoint.json`, `predictions.parquet` trên ORICO. Lượt `QUEUED` không có đầu ra.
3. Xóa và xác minh như skill gốc:

   ```bash
   S=/home/odixe/project/experiment/.agents/skills
   conda run --no-capture-output -n apk python "$S/kaggle-training-notebook/scripts/kaggle_as.py" "$owner" -- \
     kaggle kernels delete -y "$owner/$slug"
   ```

   Bước này hoàn tất khi lệnh trả về `deleted successfully`, `kaggle kernels status` của chính owner trả về `Permission 'kernels.get' was denied` và quota GPU (`kaggle_quota.py --users "$owner" --out <file>`) trở lại mức trước lúc push.
4. Đóng ref trong `~/.kaggle/kernel-registry/events.jsonl` bằng một dòng `{"at": ..., "exact": "<owner>/<slug>/<v>", "kind": "status", "status": "CANCELLED", "note": "<lý do>"}`. Kiểm tra `kernel_registry.py slots --owner "$owner"` không còn tính ref này.
5. Cập nhật ledger: gỡ ref khỏi bảng Kaggle trong [CONTINUE.md](../../../CONTINUE.md), bỏ ref khỏi `REFS` của collector, và ghi vào [archive/](../../../archive/README.md) exact ref đã hủy, lý do, thời điểm và exact ref thay thế.
