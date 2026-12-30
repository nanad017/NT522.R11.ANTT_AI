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

Vòng recall-16 dùng kế hoạch RECALL_VARIANTS, 10 notebook × 3 seed. Đối chiếu `$K/recall-16/gcn*.accepted` với registry và collector trước khi thu. Job apkdetect-pull-1216b đã thu đủ 10 kernel gốc. Không tải lại khi chỉ lỗi dựng bảng. Kiểm kê mở rộng tính đủ 132 lượt, 2.244 checkpoint, 264 XAI cuối và 1.800 XAI trung gian. Khi còn notebook đang chạy, phân biệt ref chưa gửi và output đang chờ với lỗi sau thu. Xem [thiết kế](../../../archive/research/recall-16-protocol.md).

Chấm bù recall-16 lấy 43 báo cáo recall-repair/v1 và epoch 13, 15, 16 seed 2026 từ recall-replay/v1. Job apkdetect-replay-1217 đã hoàn tất. Khi kiểm tra lại, đối chiếu recovery3.accepted, status.json và hai dòng tier1.batch_replay ở epoch 13 và 16. Dùng scripts/audit_bounded_rescore.py --recall và scripts/audit_fixed_artifacts.py trước khi chạy bash scripts/rebuild_bounded.sh "$K" --recall. Giữ dự đoán cuối gốc.

[Node-17](../../../archive/research/node-17.md) chỉ dự đoán train và validation, XAI validation 584 APK, không chấm bù test. Đã thu qua apkdetect-node-1217c, biên nhận trong $K/node-17. Kiểm toán riêng hai model bằng $K/node-17/audit.py, dựng bảng qua scripts/rebuild_node_validation.sh. Tách khỏi panel test chính thức.

[FPR-17](../../../archive/research/fpr-17.md) chạy song song với Node-17, sáu kernel × ba seed × 16 epoch. Chỉ dự đoán train và validation, XAI validation 584 APK. Không chấm bù test. Đã thu qua apkdetect-fpr-1217c. Giữ các biên nhận ở $K/fpr-17. Dùng scripts/rebuild_fpr_validation.sh sau kiểm toán cả hai vòng. Giữ detection và explainability ngang nhau, thêm điều kiện cải thiện recall tại FPR tương đương. Đọc paired-xai-vs-b2.csv và paired-rates-vs-b2.csv cho toàn bộ validation và nhóm có mã trước khi đề xuất.

Cost-17 chỉ là số liệu bổ sung validation. Đã thu olive-hill/1, dùng scripts/audit_cost17.py với $K/cost-17 và results/cost-17. Giữ bảng chẩn đoán riêng cho seed lệch quyết định. Dùng --split validation --gnn-only cho 12 cấu hình. Không dùng latency hoặc RAM để xếp hạng hay trì hoãn chọn phương pháp.

Node và FPR vòng 17 có đủ XAI cuối. Sáu kernel repair17 bổ sung 110 báo cáo validation trung gian theo hai CSV missing-validation ban đầu. Xem job apkdetect-repair17-pull và scripts/audit_validation_repair.py. Test duy nhất của Hard Consistent đã khóa riêng theo results/locked-17/lock.json, collector locked17-cedar-bay, job apkdetect-locked17-pull đã hoàn tất và kiểm toán. Không gửi lại. Kiểm tra trạng thái job, exact ref, marker và artifact theo CONTINUE.md trước khi nối. Dựng bảng theo [hướng dẫn](../../../docs/MODELING_QUICKSTART.md).

Transfer-17 dùng [jobs.csv](../../../archive/results/transfer-17/jobs.csv) làm ánh xạ 75 cặp model/seed đến 36 ref. Cả 36 ref đã được thu và kiểm toán đạt 90/90. Tái lập bằng [audit_transfer.py](../../../scripts/audit_transfer.py), sau đó chạy `scripts/report_transfer.py "$K"`, phải in TRANSFER_PANEL 30 40. Chỉ dùng `--backbones` để chạy thử. Giữ validation riêng, xem [kết quả](../../../archive/results/transfer-17/README.md). Monitor chạy qua đêm phải khởi động bằng setsid nohup (LESSON_OP 29).

HardCons-18 đã thu 17/17 kernel. Tái lập theo [hướng dẫn](../../../archive/research/hardcons-18.md). Chỉ locked18-gat-birch-cove có test, 33 lượt hc18 dùng validation. Giữ so sánh bổ sung ranking và sage riêng với bảng chính. Khi đọc screen.csv, kiểm tra thêm paired-rates.csv vì passes_ap_xai chưa xét recall và FPR.

Late B2 dùng [6 lượt](../../../archive/results/late-b2-20/jobs.csv), job apkdetect-resume20-pull đã hoàn thành và scripts/report_late_b2.py đã kiểm toán đủ. Chỉ validation. Kiểm tra hash 12 epoch đầu kế thừa từ B2 và 4 epoch cuối hai lượt trong history cùng checkpoint mọi epoch. Xem CONTINUE.md trước khi chạy lại.

Khi cần khôi phục checkpoint từ GitHub, xem mục bản lưu checkpoint trong [CONTINUE.md](../../../CONTINUE.md). Lọc theo model, seed, epoch và exact ref, giữ cấu trúc thư mục trong ZIP và kiểm tra SHA-256 sau khi giải nén.
