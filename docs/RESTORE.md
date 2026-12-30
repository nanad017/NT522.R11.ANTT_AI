# Dựng lại toàn bộ dự án trên máy khác

Mã nguồn, tài liệu và bảng kết quả nằm trong Git, nhánh `experiment/apk-explainability`. Phần nặng nằm trong hai GitHub Release. Script khôi phục dựng lại đúng cây thư mục từng ở `ORICO/apkdetect` và kiểm tra SHA-256 từng file.

## Chỉ mục

| Cần gì | Nằm ở đâu |
| --- | --- |
| Mã, cấu hình, script, test, bảng kết quả, báo cáo và demo | Git, xem [cấu trúc repo](REPOSITORY_LAYOUT.md) |
| Checkpoint mọi model, seed, epoch | Release [`checkpoints-2026-12-20`](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/checkpoints-2026-12-20), tra bằng `CHECKPOINT_INDEX.csv` |
| Báo cáo XAI, prediction, metric, log, notebook đã gửi, biên nhận, collector, run cũ | Release [`artifacts-2026-12-30`](https://github.com/nanad017/NT522.R11.ANTT_AI/releases/tag/artifacts-2026-12-30), các gói `collected-*.tar.zst` và `workspace.tar.zst` |
| Dataset đã xử lý (9.855 APK, feature ML và FCG) | Cùng release, `dataset.tar.gz.part-*`. Bản trùng byte ở [Drive](../data/processed/DRIVE_LINK.md) |
| File nào nằm trong gói nào | `ARTIFACT_MANIFEST.csv` của release artifacts: `path`, `size`, `sha256`, `asset`, `member` |
| Môi trường | [environment.yml](../environment.yml) và [requirements-lock.txt](../requirements-lock.txt) (đúng phiên bản đã dùng), hoặc `uv.lock` |
| APK gốc | Không phát hành. Xem mục cuối |

## 1. Mã và môi trường

```bash
git clone -b experiment/apk-explainability https://github.com/nanad017/NT522.R11.ANTT_AI.git apkdetect
cd apkdetect
conda env create -f environment.yml
conda activate apk
pip install --no-deps -e .
python -m pytest -o addopts='' -q
```

Bản PyTorch trong lock chạy CPU, đủ cho kiểm toán, dựng bảng, test và demo. Huấn luyện chạy trên Kaggle T4 ×2 với môi trường của Kaggle.

## 2. Khôi phục dữ liệu và artifact

Cần [GitHub CLI](https://cli.github.com) đã `gh auth login`. Bản đầy đủ cần khoảng 90 GB trống: 60 GB artifact, 10 GB archive dataset, 16 GB dataset giải nén và chỗ cho gói đang tải.

```bash
R=/duong/dan/apkdetect                                        # thay cho ORICO/apkdetect
python scripts/restore_release_artifacts.py "$R" --dataset    # toàn bộ
python scripts/restore_release_artifacts.py "$R" --dataset-only
python scripts/restore_release_artifacts.py "$R" --match 'bounded-gcn_res64_s02/'   # chỉ B2
python scripts/verify_dataset.py --root "$R/ml-fcg-by-split" --full-checksum
```

Script tải từng gói, kiểm tra SHA-256, ghi file rồi xóa gói. Lượt chạy đạt khi in `RESTORE_OK` và `DATASET_OK`.

## 3. Dựng lại bảng

Tài liệu cũ ghi `K=/run/media/odixe/ORICO/apkdetect/kaggle`. Trên máy mới đặt `K="$R/kaggle"` rồi chạy các lệnh trong [REPRODUCIBILITY.md](REPRODUCIBILITY.md) và [MODELING_QUICKSTART.md](MODELING_QUICKSTART.md). Mọi script dựng bảng nhận `$K` làm tham số. Các `audit.py` đã lưu trong `$K` ghi cứng đường dẫn ORICO; chạy chúng qua `scripts/run_artifact_audit.py`. Script khác trong `$K/*.py` chỉ để tham khảo.

## 4. Skill và Kaggle

Skill của dự án nằm sẵn trong [.agents/skills/](../.agents/skills/), clone xong là có. Không cần repo `experiment`.

| Skill | Dùng khi |
| --- | --- |
| `apkdetect-resume` | Nối phiên, kiểm tra và thu kernel |
| `apkdetect-data`, `apkdetect-xai` | Chuẩn bị dữ liệu, chấm giải thích |
| `apkdetect-kaggle` | Chuẩn bị notebook |
| `apkdetect-kaggle-push`, `apkdetect-kaggle-cancel` | Gửi, theo dõi, thu và hủy kernel |

Codex đọc trực tiếp `.agents/skills/`. Với Claude Code, tạo liên kết một lần:

```bash
mkdir -p .claude && ln -sfn ../.agents/skills .claude/skills
```

Chỉ khi cần gửi hoặc thu notebook, cài thêm token Kaggle. Chạy trên Linux, macOS hoặc WSL.

```bash
install -d -m 700 ~/.kaggle/accounts
install -m 600 /dev/stdin ~/.kaggle/accounts/<username>.mcp-token    # dán token KGAT_..., Enter, Ctrl-D
export APKDETECT_ROOT="$R"
S=.agents/skills/apkdetect-kaggle-push/scripts
python $S/kernel_registry.py backfill --owner <username>             # nhận kernel đang chạy vào registry mới
$S/kaggle.sh slots <username>
```

Khóa và registry nằm ở `~/.kaggle`, mỗi máy một bản. Khi đổi máy, chạy lại `backfill` và chỉ gửi từ một máy cho mỗi tài khoản.

Skill ngoài repo, không cần để tái lập kết quả: bộ skill Canva (sửa slide) và plugin `drawio` (sửa sơ đồ trong `report/diagrams/`).

## Phần không nằm trong Git hoặc Release

- **APK gốc.** Điều khoản AndroZoo không cho phát hành lại. Tải theo SHA-256 trong [final-manifest.csv](../data/raw/final-manifest.csv) theo [hướng dẫn](../data/raw/download-instructions.md). Kiểm tra ngày 30/12/2026: 14/16 archive riêng trên Drive còn truy cập được. `test-2024-malware` và `test-2026-malware` trả về 404, chỉ còn cách tải lại từ AndroZoo. Chỉ cần APK gốc khi trích xuất lại feature.
- **Token Kaggle** (`~/.kaggle`) và quyền đọc dataset private của `minhgia2026`. Chỉ cần khi gửi notebook mới.
- **Skill Canva** ở `~/Tools/canva-skills`. Chỉ cần khi sửa slide.
- Huấn luyện lại trên GPU khác có thể lệch nhỏ về số học. Để tái lập đúng số đã báo cáo, dùng checkpoint và prediction đã lưu.
