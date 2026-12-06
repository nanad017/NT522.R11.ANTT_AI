---
name: apkdetect-xai
description: Benchmark explanations for apkdetect ML and FCG models and compare candidate model combinations on the locked temporal AndroZoo cohort.
---

# APK explainability benchmark

1. Use the archived checkpoints and predictions for Linear SVM, Random Forest, XGBoost, GCN, GAT, GIN, and GINE at seeds 13, 42, and 2026. See [apkdetect-data](../apkdetect-data/SKILL.md) for inputs. Require matching SHA, label, year, input schema, and unmasked score before measuring a model.
2. Call `scripts/explain.py` using a validation subset for the first smoke. Review [the protocol and invocation](../../../docs/research-kaggle-xai.md) before opening the test split. Use the same test SHA list, budgets, random permutations and concept names across checkpoints. Report any failed or missing run with its coverage.
3. Interpret the current zero-mask results as sensitivity of explicit security-concept channels. Counts in ML and node annotations in FCG carry different information, and the compact artifacts omit raw callsite provenance. Summarize deletion and retention against the model's own random baseline. Report raw score changes within a model because Linear SVM yields a margin and the other models yield probabilities.
4. For a new method, lock the tuning budget, acceptance criterion and ablation matrix on validation. Compare detection AP and explanation metrics with single-model baselines and simple score fusion on the same cohort. Fit any learned combiner on temporal out-of-fold train predictions, then select it on validation. The [research notes](../../../docs/research-kaggle-xai.md#phương-pháp-mới-để-kiểm-chứng) outline the grouped candidate and required evidence for a claim.
5. Cite the original paper or official documentation for every method used in the report. Update the [method references](../../../docs/research-kaggle-xai.md#nguồn-phương-pháp) with the exact role, project adaptation, and implementation status before reporting a new run.
