# apkdetect

1. Đầu mỗi phiên, đọc [CONTEXT.md](CONTEXT.md) để biết phạm vi và [CONTINUE.md](CONTINUE.md) để biết việc đang chạy, kết quả đã xác minh và bước tiếp theo.
2. Thực hiện trên nhánh nghiên cứu và dùng Conda `apk` cho các lệnh local. Giữ dữ liệu nặng trên ORICO hoặc Kaggle private. Dùng bộ AndroZoo 10k đã khóa split.
3. Khi benchmark explainability, đọc [giao thức XAI](docs/research-kaggle-xai.md) và [skill XAI](.agents/skills/apkdetect-xai/SKILL.md). Dùng cùng cohort, seed và cấu hình chấm. Chạy toàn bộ các lượt pilot và benchmark trên Kaggle. Dùng Kaggle T4 ×2 cho GNN và Kaggle CPU cho ML truyền thống. Ghi nguồn gốc, vai trò và cách điều chỉnh mọi phương pháp được dùng.
4. Khi gửi notebook, dùng [skill push Kaggle](.agents/skills/apkdetect-kaggle-push/SKILL.md) và guard chung của repo `experiment`.
5. Khi chuyển phiên, cập nhật [CONTINUE.md](CONTINUE.md) với phiên bản run, đường dẫn artifact, bằng chứng kiểm tra và việc còn lại. Chuyển ghi chú theo phiên đã hết hiệu lực vào [archive/](archive/README.md). Mở archive khi truy vết quyết định hoặc artifact lịch sử.
