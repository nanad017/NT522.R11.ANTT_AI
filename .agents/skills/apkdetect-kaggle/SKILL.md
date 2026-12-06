---
name: apkdetect-kaggle
description: Prepare, run, and collect apkdetect Kaggle notebooks with versioned AndroZoo inputs, checkpoint artifacts, and reproducible notebook outputs.
---

# Kaggle for apkdetect

1. Use `conda run -n apk kaggle` for local CLI operations. Consult the [official Kaggle kernel reference](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md) for metadata and command flags. For staging inputs, use [apkdetect-data](../apkdetect-data/SKILL.md) and confirm the selected account can read the exact input versions.
2. Attach approved processed features, FCGs and checkpoints to a private notebook. Resolve the root from the attached files under `/kaggle/input` and write generated vocabulary and results under `/kaggle/working`. Set the input paths in [the XAI notebook](../../../notebooks/explainability.ipynb). Record the actual dataset versions and Git revision in the run output.
3. Verify imports and versions on the selected Kaggle image. Use its CUDA PyTorch build for GPU inference. The local `apk` environment uses CPU PyTorch for smoke tests. Run `pilot-gpu` and `test-gpu` on Kaggle T4 ×2 for graph checkpoints. Run `pilot-cpu` and `test-cpu` on Kaggle CPU for classical ML. Let the pilot qualify mask batch sizes by score parity, throughput and VRAM. Attach `run-summary.json` to the official `test-gpu` run. Use [apkdetect-xai](../apkdetect-xai/SKILL.md) for the benchmark.
4. When authorized to submit a notebook, use [apkdetect-kaggle-push](../apkdetect-kaggle-push/SKILL.md) for account and slot selection, shared guard, version tracking and collector handoff.
