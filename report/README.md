# report/

Tài liệu cho slide môn Phương pháp học máy trong an toàn thông tin (Nhóm 4): deck Canva `DAHeBT78K30`, 33 trang hiển thị và 2 trang dự phòng, giới thiệu phương pháp CoRe-GCN.

| Đường dẫn | Nội dung |
|---|---|
| `report.md` | Ý trình bày từng slide và bảng file nguồn của số liệu |
| `canva-assets.md` | Ánh xạ từ PNG sang media_id trên Canva |
| `diagrams/` | 15 sơ đồ draw.io (14, 15 là hình bối cảnh chung cho slide 6, 7), mỗi sơ đồ có `.drawio.png` nhúng XML nên mở lại sửa được |
| `figures/` | `f1-by-year.png` kèm CSV, `xai-vs-gnn.png` (slide 29, dựng bằng `scripts/plot_xai.py`), `reliance.png`, `graph-size.png` (hai hình cuối đã gỡ khỏi deck vì slide bối cảnh chỉ dùng thông tin chung) |
| `scripts/` | Các script dựng hình |
| `demo/` | Notebook `demo.ipynb`: CoRe-GCN dự đoán 10 APK test trong vài giây; hướng dẫn ở `demo/demo.md`, kịch bản quay ở `demo/script-demo.md` |

Dựng lại hình:

```bash
conda run --no-capture-output -n apk python report/scripts/build_diagrams.py
bash report/scripts/export_diagrams.sh
conda run --no-capture-output -n apk python report/scripts/plot_f1_by_year.py
conda run --no-capture-output -n apk python report/scripts/plot_context.py
```

Sau khi dựng lại một hình, tải PNG mới lên Canva và cập nhật media_id trong `canva-assets.md`. Đặt kích thước ảnh theo đúng tỷ lệ của PNG để Canva không cắt ảnh.
