"""Offline completeness check for the fixed GNN panel on ORICO. Never downloads or submits."""
import argparse
import ast
import json
from pathlib import Path

from safetensors import safe_open
from android_models.training.residual_fixed import RECALL_VARIANTS

SEEDS = (13, 42, 2026)


def panel(k):
    for seed in SEEDS:
        for model in ("gcn", "gat", "gin", "gine"):
            yield f"fixed-gnn-s{seed}", model, seed, f"epoch-s{seed}"
        yield f"concept-fixed-s{seed}", "concept_gine", seed, None
        for name, model in (("conceptpg-fixed", "concept_gine_pg"), ("graphsage-fixed", "graphsage"),
                            ("dual-fixed", "dual_channel_gine"), ("gsat-sc-fixed", "gsat_gine_sc")):
            yield name, model, seed, "epoch-graphsage" if model == "graphsage" else None
        for group, count in (("evidence", 10), ("residual", 9), ("bounded", 6)):
            models = [line.split()[1] for line in (k / f"{group}-16/all-plan").read_text().splitlines() if line.strip()]
            if len(set(models)) != count or len(models) != count:
                raise ValueError(f"Invalid plan for {group}")
            for model in models:
                yield f"{group}-{model}", model, seed, f"{group}-{model}"
        for model in RECALL_VARIANTS:
            yield f"recall-{model}", model, seed, f"recall-{model}"


def check(k):
    tree = ast.parse((k / "collect_xai_v2.py").read_text())
    refs, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "REFS"]
    issues = []
    roots = {}
    for name, ref in refs.items():
        folder = k / "xai-v2-collected" / name / ("v" + ref.split("/")[-1])
        roots[name] = folder / "apkdetect"
        try:
            marker = json.loads((folder / ".collected.json").read_text())
            if marker["ref"] != ref:
                issues.append(f"{name} wrong version")
            for key in ("checkpoints", "xai_v2_reports"):
                for path in marker.get(key, []):
                    if not (folder / path).is_file():
                        issues.append(f"{name} missing {path}")
        except (OSError, ValueError, KeyError) as err:
            issues.append(f"{name} {err}")
    print(f"{len(refs)} collector refs, {len(issues)} marker issues", flush=True)
    runs = weights = reports = epochs = expected_epochs = 0
    for name, model, seed, source in panel(k):
        runs += 1
        if source:
            expected_epochs += 15
        if name not in roots:
            issues.append(f"{name} seed {seed} missing collector ref")
            continue
        root = roots[name]
        run = root / model / f"seed_{seed}"
        for item in ("fit.json", "metrics/predictions.parquet", "history.json"):
            if not (run / item).is_file():
                issues.append(str(run / item))
        for i in range(17):
            path = run / "checkpoints"
            if i < 16:
                path = path / "epochs" / f"epoch_{i:02d}"
            try:
                meta = json.loads((path / "checkpoint.json").read_text())
                if meta["seed"] != seed or meta["best_epoch"] != min(i, 15) or not meta["model"]:
                    raise ValueError("checkpoint metadata")
                if i < 16 and not (path / "training_state.pt").stat().st_size:
                    raise ValueError("empty optimizer state")
                with safe_open(path / "checkpoint.safetensors", framework="np") as state:
                    if not state.keys():
                        raise ValueError("empty weights")
                weights += 1
            except Exception as err:
                issues.append(f"{path} {err}")
        for split in ("validation", "test"):
            rel = f"xai_v2/{model}-{seed}-{split}-v2.json"
            path = root / rel
            if model == "gcn_res64_s035" and seed == 13 and split == "test" and not path.exists():
                path = roots["bounded-rescore"] / rel
            if (model == "gcn_s035_sqrt_memory" and seed == 2026 and split == "validation"
                    and not path.exists() and "recall-repair" in roots):
                path = roots.get("recall-replay", roots["recall-repair"]) / rel
            if path.is_file() and path.stat().st_size:
                reports += 1
            else:
                issues.append(str(path))
        if source:
            missing = []
            for i in range(1, 16):
                base = roots["bounded-rescore" if model == "gcn_res64_s035" else source]
                if model == "gcn_s035_sqrt_memory" and "recall-repair" in roots:
                    base = roots["recall-repair"]
                    if seed == 2026 and i in (13, 15):
                        base = roots.get("recall-replay", base)
                d = base / f"epoch_{i:02d}" / model / f"seed_{seed}"
                if all((d / f).is_file() and (d / f).stat().st_size for f in
                       ("metrics/predictions.parquet", f"{model}-{seed}-validation-v2.json")):
                    epochs += 1
                else:
                    missing.append(i)
            if missing:
                issues.append(f"{model} {seed} validation epochs {missing}")
    print(f"{runs} GNN runs, {weights}/{17*runs} checkpoints, {reports}/{2*runs} final reports, "
          f"{epochs}/{expected_epochs} intermediate reports")
    for issue in issues:
        print(issue)
    return bool(issues)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kaggle", type=Path)
    raise SystemExit(check(parser.parse_args().kaggle))
