# Tài liệu lịch sử

Mở khi cần truy vết quyết định hoặc artifact cũ. Bối cảnh và bàn giao đang dùng nằm ở [CONTEXT.md](../CONTEXT.md) và [CONTINUE.md](../CONTINUE.md).

- [research/](research/README.md) và [results/](results/): thiết kế, kết luận và bảng của các vòng đã khép lại.
- [docs/](docs/): kế hoạch extraction cũ và [đặc tả mô hình ban đầu](docs/MODEL_DETECTOR_REQUIREMENTS.md), [hướng dẫn pilot cũ](docs/MODELING_QUICKSTART.md) và hai handoff của workstation trước (cách tạo cohort, schema compact, các lượt train cũ).
- [xai-v1/](xai-v1/README.md): benchmark XAI v1 cho ML và GNN, thay thế bởi XAI v2.
- [xai-ml-v2/](xai-ml-v2/README.md): nhánh ML của XAI v2, dừng ngày 08/12/2026 khi dự án chỉ đánh giá giải thích của GNN.
- [early-stopping-v1/](early-stopping-v1/README.md): bảng detection, XAI và phân tích theo kích thước của các run chọn checkpoint theo validation (gồm MBFT, ConceptGINE), thay bởi công thức epoch cố định ngày 10/12/2026.

## Nghiên cứu đã khép lại

[Xem quyết định, thiết kế và dấu vết kernel](research/README.md).

## Kernel đã hủy

- `trietbackup/apkdetect-xai-rescore-hazel-ford/1` (chấm bù XAI test seed 42 của ConceptGINE và MBFT-GAT): xóa 10/12/2026 khi còn QUEUED, không có đầu ra, quota không đổi (4,23 h). Lý do: chủ dự án chuyển sang huấn luyện epoch cố định nên checkpoint chọn bằng early stopping không còn vào bảng. Không có kernel thay thế. Dataset `trietbackup/apkdetect-xai-rescore-hazel-ford-runs` vẫn còn (bản sao checkpoint đã có trên ORICO).

- **13/12/2026.** Đã xóa `nguyenminhtran060113/apkdetect-gsat-fixed-cedar-stream/1` khi `QUEUED` theo quyết định của chủ dự án. Dùng `hiulhuy/apkdetect-gsat-sc-fixed-larch-bend/1` làm đại diện họ GSAT. Sau khi xóa, registry không còn tính slot và quota tài khoản là 30 giờ.

- **13/12/2026, 17:16 UTC+7.** Xóa `fuocs2k6/apkdetect-epoch-graphsage-quartz-meadow/1` khi còn QUEUED theo yêu cầu chủ dự án. Kernel thay thế `minhtriethihi/apkdetect-epoch-graphsage-elm-terrace/1` đã RUNNING trước khi xóa. Cả hai dùng cùng checkpoint của `fuocs2k6/apkdetect-graphsage-fixed-indigo-marsh/1` và cùng 45 lượt chấm validation.
