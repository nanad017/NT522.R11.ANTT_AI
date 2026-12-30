# Vận hành kernel

`S` là thư mục `scripts/` của skill push.

## Registry

Mỗi push qua `kaggle_as.py` hoặc `guarded_cli.py` tự ghi exact ref, accelerator, dự án và `KAGGLE_KERNEL_TAG` vào `~/.kaggle/kernel-registry/events.jsonl`. Push từ giao diện web, MCP hoặc máy khác không được ghi; dùng `backfill` trước khi tin `slots`.

| Lệnh `kernel_registry.py` | Việc |
| --- | --- |
| `slots --owner A B --refresh --quota quota.json` | GPU x/2, số phiên CPU, quota và cờ của từng tài khoản |
| `active --kind gpu --refresh` | Kernel đang mở: exact ref, trạng thái, tuổi, collector |
| `show <slug hoặc exact>` | Lịch sử một kernel |
| `status <exact> ...` | Làm mới đúng các ref nêu tên |
| `note <exact> --collector <job>` | Gắn collector |

`--refresh` chỉ hỏi ref đang mở, một lệnh mỗi giây. Quét hàng loạt làm Kaggle bóp băng thông và trả 404 cho mọi kernel. Gặp chuỗi 404 thì chờ hồi phục rồi mới push.

Chính chủ nhận `Permission 'kernels.get' was denied` nghĩa là kernel chưa được tạo hoặc đã xóa.

## Nhiều lượt cùng lúc

- Mỗi tài khoản có tối đa 2 phiên GPU. Gửi một kernel cho mỗi tài khoản đủ điều kiện trước. Slot thứ hai chỉ gửi khi kernel đầu đã `RUNNING` và quota đủ cho cả hai.
- Đặt slug từ các gốc từ khác nhau (`amber-harbor`, `quiet-lattice`). Ngày 30/11/2026, 28 push trong 3 phút với slug gần giống nhau phần lớn kẹt `QUEUED` rồi phải hủy.
- [Điều khoản Kaggle](https://www.kaggle.com/terms) giới hạn mỗi người một tài khoản. Mỗi cộng tác viên gửi bằng tài khoản của chính mình. Tài khoản bị hạn chế thì ngừng dùng cho tới khi Kaggle Support xử lý.
- Tài khoản trong `~/.kaggle/kernel-push-locks/paused-accounts.txt` bị guard từ chối push. Kernel đang chạy ở đó vẫn thu bình thường.

## Chạy nối tiếp

Khi kernel trước `COMPLETE`, thu và kiểm toán ngay. Thu checkpoint cho mọi kernel `COMPLETE` hoặc `ERROR`; output chỉ nằm trên Kaggle sẽ mất cùng tài khoản. Gửi lượt nối tiếp sau khi kiểm toán đạt và cách lúc hoàn tất ít nhất 15 phút.

## QUEUED lâu

Ghi giờ push, trạng thái đầu tiên, accelerator, quota và số phiên đang mở. So với kernel cùng khung giờ và accelerator. Giữ một version đã được nhận; thời gian chờ không phải lý do để hủy, gửi lại hoặc đổi tài khoản.
