---
name: apkdetect-data
description: Prepare, locate, and verify the AndroZoo 10k feature, FCG, and checkpoint archives used by apkdetect, including temporary storage on ORICO.
---

# APK dataset and checkpoints

- Use the locked temporal AndroZoo 10k manifest at `data/raw/final-manifest.csv`. The processed ML/FCG catalog has 9,855 APKs, with 8,368 train, 584 validation, and 903 test. Join by SHA-256 and use the recorded split. Read [the evaluation protocol](../../../docs/EVALUATION_PROTOCOL.md) for coverage and leakage rules.
- Locate the Drive archives through [processed data](../../../data/processed/DRIVE_LINK.md) and [checkpoints](../../../experiments/DRIVE_LINK.md). The data archive contains `ml-fcg-by-split/`. The checkpoint archive contains `experiments/` with seven models and three seeds each. [Reproducibility](../../../docs/REPRODUCIBILITY.md#gói-drive-đã-xác-minh) records the verified archive digests.
- For large local files, use a project-specific directory on ORICO when mounted. On the project workstation it is `/run/media/odixe/ORICO/apkdetect`. Check mount and free space before downloading or extracting. Supply actual extracted roots to scripts and keep the archives outside Git.
- Validate the extracted catalog and paths with `conda run -n apk python scripts/verify_dataset.py --root <ml-fcg-by-split>`. Add `--full-checksum` when verifying the complete archive contents. The data archive contains saved named features and graphs. Recreate the classical vectorizer from train and check the resulting vocabulary hash against the checkpoint predictions. Use [the reproduction commands](../../../docs/REPRODUCIBILITY.md#dựng-lại-vocabulary-ml).
