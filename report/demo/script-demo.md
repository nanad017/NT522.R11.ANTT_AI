# Kịch bản quay demo CoRe-GCN

Thời lượng dự kiến **2–3 phút** quay màn hình. Phần chạy máy chỉ mất **khoảng 3 giây**; thời gian còn lại dành cho giải thích kết quả. Mỗi cảnh ghi: **thao tác** (làm gì trên màn hình), **màn hình** (người xem thấy gì) và **lời nói** (gợi ý, nói tự nhiên, không cần đọc nguyên văn).

## Mục tiêu của demo

Cho người xem thấy ba điều, khớp ba câu hỏi nghiên cứu:

1. **Mô hình chạy thật**: nạp checkpoint đã huấn luyện, dự đoán APK của năm tương lai trong tích tắc.
2. **Phát hiện**: đúng 9/10; bắt chắc mã độc đóng gói; không báo nhầm APK lành tính nào.
3. **Giải thích nội tại**: logit tách ngay thành phần GCN và phần từng concept bảo mật, không cần chạy thêm công cụ. Có cả một ca **bỏ sót**, để trung thực về hạn chế.

## Chuẩn bị trước khi quay

- [ ] Mở VS Code tại `~/project/apkdetect`, mở `report/demo/demo.ipynb`.
- [ ] Chọn kernel **apk** (góc trên bên phải). Chạy thử **Run All** một lần cho nóng máy: lần đầu nạp PyTorch chậm hơn.
- [ ] **Clear All Outputs** để khi quay, kết quả hiện ra trước mắt người xem.
- [ ] Phóng to chữ (Ctrl + `+`, khoảng 130–150%). Đóng sidebar và terminal, tắt thông báo.
- [ ] Mở sẵn slide 31 (Hạn chế) trong tab khác nếu muốn chuyển sang ở cuối.
- [ ] Phương án dự phòng: nếu kernel lỗi lúc quay, mở lại file từ git hoặc bản sao. Notebook gốc đã lưu sẵn kết quả, chỉ cần cuộn và giải thích.

## Cảnh 1 · Giới thiệu (0:00–0:15)

**Thao tác:** để màn hình ở ô tiêu đề notebook.

**Màn hình:** tiêu đề "Demo CoRe-GCN · phát hiện mã độc Android theo thời gian" và mục tiêu.

**Lời nói:**
> "Phần demo này nạp mô hình CoRe-GCN đã huấn luyện trên APK 2019–2021, rồi cho nó dự đoán 10 APK của 2023 đến 2026, tức dữ liệu tương lai mà mô hình chưa từng thấy. Năm mẫu là mã độc, năm mẫu lành tính, chọn ngẫu nhiên từ tập test."

## Cảnh 2 · Chạy notebook (0:15–0:25)

**Thao tác:** bấm **Run All**. Chờ khoảng 3 giây đến khi mọi ô có dấu ✓.

**Màn hình:** các ô lần lượt chạy xong; ô Bước 3 in dòng "Đúng 9/10 · suy luận 10 APK: 0,1 s".

**Lời nói:**
> "Toàn bộ notebook chạy xong trong khoảng ba giây trên CPU, không cần GPU. Riêng phần dự đoán 10 APK chỉ mất khoảng một phần mười giây."

## Cảnh 3 · Mô hình (0:25–0:45)

**Thao tác:** cuộn lên ô **Bước 1**, dừng ở phần in cấu hình.

**Màn hình:** kiến trúc `residual_gcn`, 2 lớp GCN, 64 chiều, đầu vào 274 chiều, α = 0,2, 31.041 tham số, 11 concept, ngưỡng.

**Lời nói:**
> "Mô hình rất nhỏ, chỉ khoảng 31 nghìn tham số. Nhánh GCN đọc cấu trúc đồ thị lời gọi hàm; nhánh concept đọc 11 hành vi bảo mật như SMS, mạng, nạp mã động, định danh thiết bị, với trọng số α bằng 0,2. Ngưỡng quyết định được khóa trên validation năm 2022: logit từ 7,91 trở lên thì kết luận là mã độc."

**Điểm nhấn:** ngưỡng **chọn trên validation, không chỉnh trên test**.

## Cảnh 4 · Dữ liệu đầu vào (0:45–1:00)

**Thao tác:** cuộn xuống bảng **Bước 2**. Chỉ chuột vào cột "số node".

**Màn hình:** 10 dòng với năm, nhãn thật, số node, số cạnh.

**Lời nói:**
> "Mỗi APK đã được phân tích tĩnh thành đồ thị lời gọi hàm: mỗi node là một method, mỗi cạnh là một lời gọi. Có thể thấy bốn mã độc chỉ khoảng 150 đến 220 node: đây là APK bị đóng gói, mã thật bị giấu đi. Mẫu 03 là mã độc nhưng có hơn 32 nghìn node, tức là có mã thật."

## Cảnh 5 · Kết quả dự đoán (1:00–1:35)

**Thao tác:** cuộn xuống bảng **Bước 3**. Lần lượt chỉ chuột vào nhóm 01, 02, 04, 05; rồi nhóm 06–10; cuối cùng là mẫu 03.

**Màn hình:**

| Nhóm | Logit | Xác suất | Kết quả |
|---|---|---|---|
| Mã độc 01, 02, 04, 05 | +17,8 đến +18,5 | 1,000000 | ✓ bắt được |
| Lành tính 06–10 | −4,3 đến −6,0 | 0,003–0,013 | ✓ không báo nhầm |
| Mã độc 03 | +0,86 | 0,70 | ✗ bỏ sót |

**Lời nói:**
> "Kết quả: đúng 9 trên 10. Bốn mã độc đóng gói được bắt với logit khoảng 18, rất xa ngưỡng 7,91. Năm APK lành tính đều có logit âm, không báo nhầm mẫu nào. Mẫu 03 là ca sai: xác suất 0,70 nhưng vẫn dưới ngưỡng, nên bị xếp là lành tính."
>
> "Các xác suất này trùng với dự đoán gốc khi chấm trên Kaggle, notebook có kiểm tra tự động."

**Phân tích:**
- Ngưỡng cao (0,9996) vì mô hình rất tự tin với APK đóng gói. Chọn ngưỡng max-F1 trên validation nên ít báo nhầm (FPR thấp: 1,78% trên toàn test).
- Đổi lại, mã độc có mã thật dễ bị bỏ sót. Đó chính là mẫu 03.

## Cảnh 6 · Giải thích (1:35–2:15)

**Thao tác:** cuộn xuống **Bước 4**. Dừng ở từng khối mẫu 01, 03, 09.

**Màn hình:** mỗi mẫu có dòng `logit = GCN + concept` và 4 concept tác động mạnh nhất, kèm thanh độ lớn.

**Lời nói:**
> "Điểm khác của CoRe-GCN: logit tách chính xác thành phần GCN cộng phần concept, ngay trong lần suy luận, không cần chạy thêm SHAP hay GNNExplainer."
>
> "Mẫu 01: GCN cho +19, phần concept −1,3, tổng +17,8. Quyết định chủ yếu đến từ cấu trúc đồ thị của APK đóng gói."
>
> "Mẫu 03, ca bỏ sót: phần GCN chỉ +2,3, thấp hơn ngưỡng rất xa. Concept duy nhất kéo về phía mã độc là `device_identifiers`, đọc định danh thiết bị, +0,36. Concept quản lý gói và mạng kéo về phía lành tính. Nhìn vào đây analyst biết ngay tín hiệu nghi ngờ nằm ở đâu, dù mô hình chưa đủ tự tin."
>
> "Mẫu 09, lành tính: cả hai phần đều âm. Các concept mạnh nhất đều kéo về phía lành tính; `device_identifiers` có kéo lên +0,22 nhưng không đủ."

**Điểm nhấn:** phần concept nhỏ (khoảng ±1,5) vì α = 0,2: nhánh concept **điều chỉnh và giải thích**, không lấn át GCN. Ablation ở slide 29 cho thấy để nhánh không giới hạn thì giải thích mạnh hơn nhưng PR-AUC giảm 0,046.

## Cảnh 7 · Kết luận (2:15–2:40)

**Thao tác:** cuộn xuống ô **Kết luận**. Có thể chuyển sang slide 31 (Hạn chế).

**Lời nói:**
> "Tóm lại, mô hình chạy nhanh, bắt chắc mã độc đóng gói, không báo nhầm trong 10 mẫu, và mỗi dự đoán kèm giải thích theo hành vi bảo mật. Ca bỏ sót mẫu 03 phản ánh đúng hạn chế lớn nhất: trên toàn tập test, CoRe-GCN chỉ bắt được 4,63% mã độc có mã thật. Đây là hướng phát triển tiếp: nhìn xuyên lớp đóng gói và kết hợp phân tích động."

## Câu hỏi có thể gặp

| Câu hỏi | Trả lời ngắn |
|---|---|
| 10 mẫu có được chọn cho đẹp không? | Không. Chọn ngẫu nhiên, `random_state=2026`, 5 mẫu mỗi lớp, chỉ giới hạn kích thước file dưới 1,5 MB để nạp nhanh. Vẫn giữ ca sai. |
| Sao không đưa file APK vào trực tiếp? | Phân tích tĩnh (giải nén, dựng đồ thị) mất vài giây đến vài phút mỗi APK. Demo dùng đồ thị đã trích xuất sẵn bằng đúng pipeline của bộ dữ liệu. |
| Sao ngưỡng cao như vậy? | Ngưỡng max-F1 chọn trên validation 2022. Mô hình rất tự tin với APK đóng gói nên điểm F1 tốt nhất nằm ở xác suất cao. |
| Sao phần concept thường âm? | Phần concept là điều chỉnh có dấu: concept phổ biến ở app lành (quản lý gói, mạng, file) kéo logit xuống; concept như định danh thiết bị, nạp mã động kéo lên. |
| 9/10 có nghĩa độ chính xác 90%? | Không. 10 mẫu chỉ minh họa. Số liệu chính thức trên 903 APK: PR-AUC 0,853, TPR 49,4%, FPR 1,78% (slide 26). |
| Có chạy được trên máy khác không? | Có. Thư mục `report/demo/` tự chứa mô hình và dữ liệu; cần repo (`src/`) và môi trường có PyTorch + PyTorch Geometric. |
