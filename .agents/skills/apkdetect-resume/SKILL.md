---
name: apkdetect-resume
description: Resume apkdetect work from the last handoff: find open Kaggle kernels, collect finished ones, audit every seed, re-score seeds that lost their XAI report, and rebuild the detection and XAI tables. Use at the start of a session, when asked to pull or check kernels, or when a model is "thiếu seed".
---

# Nối phiên apkdetect

Nguồn sự thật cho trạng thái là [CONTINUE.md](../../../CONTINUE.md) (exact ref, đường dẫn đầu ra, lệnh tái lập bảng) cùng registry chung `~/project/experiment/.agents/skills/kaggle-push/scripts/kernel_registry.py`. Mỗi lần nối phiên, đi đủ các bước sau theo thứ tự.

1. **Đọc bàn giao.** Đọc `CONTEXT.md`, `CONTINUE.md`, `LESSON.md` và `LESSON_OP.md`. Bước xong khi đã có danh sách exact ref chưa thu và việc tiếp theo đang dở.
2. **Kiểm kê kernel.** Chạy `kernel_registry.py active --refresh` để lấy trạng thái ref của dự án `apkdetect`; ref ngoài registry thì tra bằng `status <exact>`. Không quét hàng loạt, vì Kaggle sẽ throttle và trả 404 cho mọi kernel. Bước xong khi mỗi ref trong `CONTINUE.md` có trạng thái mới.
3. **Thu.** Chạy `conda run -n apk python /run/media/odixe/ORICO/apkdetect/kaggle/collect_xai_v2.py [tên]`. Ref mới phải nằm trong `REFS` của collector. Collector truyền exact ref `owner/slug/version` khi tải và thu cả `COMPLETE`, `ERROR` và `CANCEL_ACKNOWLEDGED`, vì kernel bị cắt vẫn giữ các seed đã xong.
4. **Kiểm toán theo seed.** Với mỗi `<model>/seed_<seed>/` cần có `checkpoints/checkpoint.safetensors`, `checkpoints/checkpoint.json`, `fit.json` và `metrics/predictions.parquet`. Trong `xai_v2/` cần `<model>-<seed>-validation-v2.json` (584 dòng) và `<model>-<seed>-test-v2.json` (903 dòng). Đọc file theo seed, không đọc file tổng hợp. Khi kernel báo `ERROR`, tìm nguyên nhân gốc trong log `.log` (dạng JSON, nối các trường `data`). Bước xong khi mỗi seed được ghi là đủ hoặc thiếu kèm lý do.
5. **Chấm bù seed thiếu báo cáo XAI** (chỉ khi seed có checkpoint nhưng thiếu `*-v2.json`):
   1. Stage notebook bằng `scripts/stage_xai_rescore.py`, dùng `--code-from` là notebook huấn luyện gốc của mô hình đó để giữ nguyên mã và cấu hình chấm. Xem `--help` của script.
   2. Smoke test trên máy local: giải nén overlay, chấm `--split validation --limit 2` trên CPU, rồi so với báo cáo validation Kaggle của cùng seed. Kết quả phải lệch ≤ 1e-5 và cùng tập node top.
   3. Tạo dataset `<owner>/<slug>-runs` từ `<out>/dataset`, đợi `ready`, rồi push qua guard ([apkdetect-kaggle-push](../apkdetect-kaggle-push/SKILL.md)).
6. **Dựng lại bảng.** Chạy `scripts/rank_detection.py`, `scripts/rank_xai_v2.py` và khi có mô hình mới thì chạy thêm `scripts/analyze_xai_metrics.py`, với danh sách root và reports-dir ghi trong `CONTINUE.md`. Mỗi seed chỉ đưa một bản; khi có bản trùng, giữ bản trong kernel gốc. Bước xong khi mọi mô hình đủ 3 seed được xếp hạng; mô hình còn thiếu seed chỉ được báo kèm nhãn.
7. **Bàn giao.** Cập nhật `CONTINUE.md`, gồm exact ref, trạng thái, seed thu được, số liệu đã kiểm tra và việc tiếp theo. Ghi bài học mới vào `LESSON.md` hoặc `LESSON_OP.md` kèm bằng chứng.

**Huấn luyện mới** dùng công thức epoch cố định: `scripts/stage_fixed_epoch_kernel.py` dựng notebook, `scripts/train_fixed_gnn.py` chạy job. Không dùng `train_xai_gnn.py` hay `train_common_gnn` (early stopping theo validation) cho run mới. Baseline ML chạy trên Kaggle CPU bằng `scripts/stage_classical_kernel.py` (XGBoost không early stopping). ConceptGINE và ConceptGINE-PG là kind `concept_gine`, `concept_gine_pg` của cùng launcher (tùy chọn ở `methods:` trong `configs/models/fixed_epoch.yaml`).

**Local hay Kaggle.** Chạy trên máy local (RTX 3050 4 GB, 16 nhân, 15 GB RAM) mọi tác vụ ngắn và nhẹ: thu, kiểm toán, dựng bảng, meta-evaluation, `pytest`, smoke test và parity trên vài APK validation. Chạy trên Kaggle T4 ×2 việc huấn luyện, chấm XAI đủ cohort và mọi lượt pilot hay benchmark, để số liệu so sánh được với các run đã có.

**Sau khi ngắt phiên** đặt `K=/run/media/odixe/ORICO/apkdetect/kaggle`, kiểm tra mount và chạy `python scripts/audit_fixed_artifacts.py "$K"` trong Conda apk. Kiểm tra trạng thái monitor ở CONTINUE trước khi thu. Đối chiếu biên nhận với registry và marker, không suy ra phiên bản từ slug. Với residual-gcn_res32 dùng v2. Bounded s035 giữ v1 và ghép báo cáo thiếu từ bounded-rescore theo SHA-256 predictions. Dựng bảng bằng `bash scripts/rebuild_bounded.sh "$K"`. Không đưa seed thiếu vào CI ghép cặp hoặc meta-evaluation. Cost v2 và v3 lưu riêng, kiểm tra môi trường, sai số và nhãn trước khi tổng hợp.
