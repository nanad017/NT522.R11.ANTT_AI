#!/usr/bin/env python3
"""Run the unified two-tier calibrated XAI v2 benchmark on the locked AndroZoo 10k split.

Tier 1: Shared active security concepts (11 concepts) + Modality Reliance (ML <-> GNN)
        with validation-fitted Platt calibration and predicted-class alignment.
Tier 2: Native full-input attribution at matched sparsity ratios r in {5%, 10%, 20%}
        (Linear/TreeSHAP/Tree-Path for ML; Grad*Input and optional intrinsic gate for GNN).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from android_models.catalog import load_catalog
from android_models.contracts import canonical_hash, sha256_file
from android_models.features.classical import (
    iter_named_records,
    load_vectorizer,
    vectorize_features,
)
from android_models.features.graph import load_graph
from android_models.models.classical import load_classical, model_scores
from android_models.registry import write_json_atomic
from android_models.reproducibility import environment_metadata
from android_models.training.gnn import load_trained_gnn
from android_models.xai import (
    ACTIVE_SECURITY_CONCEPTS,
    CONCEPT_BUDGETS,
    CONCEPT_RANDOM_TRIALS,
    NATIVE_RANDOM_TRIALS,
    NATIVE_SPARSITY_RATIOS,
    evaluate_tier1_concepts,
    evaluate_tier2_gnn,
    evaluate_tier2_ml,
    fit_platt_calibrator,
    prepare_ml_explainer,
)

CLASSICAL = ("linear_svm", "random_forest", "xgboost")
BENCHMARK_SEED = 42


def _prob_to_logit(p: float) -> float:
    clipped = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(clipped / (1.0 - clipped)))


def _load_any_gnn(checkpoint: Path, device: str):
    """Load either baseline CommonGNN or any registered custom GNN architecture."""
    import json

    meta = json.loads((checkpoint / "checkpoint.json").read_text())
    arch = meta.get("architecture", "common_gnn")
    if arch == "common_gnn":
        return load_trained_gnn(checkpoint, device)
    from android_models.models.concept_gnn import load_trained_concept_gnn

    return load_trained_concept_gnn(checkpoint, device)


def _classical_modality_scorers(
    model: Any,
    kind: str,
    row,
    feature_names: list[str],
) -> dict[str, Callable[[], float]]:
    active_indices = row.indices
    sec_mask = np.array([feature_names[i].startswith("security.concept::") for i in active_indices], dtype=bool)
    op_mask = np.array([feature_names[i].startswith("opcode") for i in active_indices], dtype=bool)
    struct_mask = np.array([feature_names[i].startswith("graph.fcg.") for i in active_indices], dtype=bool)

    def _masked(mask: np.ndarray) -> float:
        m = row.copy()
        m.data[mask] = 0.0
        return float(model_scores(model, kind, m)[0][0])

    return {
        "security_concepts": lambda: _masked(sec_mask),
        "opcodes": lambda: _masked(op_mask),
        "graph_structure": lambda: _masked(struct_mask),
    }


def _classical_concept_batch_scorer(model: Any, kind: str, row, concept_cols: dict[str, int]):
    from scipy import sparse

    def scores(masks: list[frozenset[str]]) -> list[float]:
        rows = []
        for mask in masks:
            if not mask:
                rows.append(row)
            else:
                masked = row.copy()
                cols = [concept_cols[name] for name in mask if concept_cols[name] >= 0]
                if cols:
                    masked.data[np.isin(masked.indices, cols)] = 0.0
                rows.append(masked)
        batch = sparse.vstack(rows, format="csr")
        return [float(v) for v in model_scores(model, kind, batch)[0]]

    return scores


def _classical_concept_scorer(model: Any, kind: str, row, concept_cols: dict[str, int]):
    def score(mask: frozenset[str]) -> float:
        if not mask:
            return float(model_scores(model, kind, row)[0][0])
        masked = row.copy()
        cols = [concept_cols[name] for name in mask if concept_cols[name] >= 0]
        if cols:
            masked.data[np.isin(masked.indices, cols)] = 0.0
        return float(model_scores(model, kind, masked)[0][0])

    return score


def _graph_raw_scorer(model: torch.nn.Module, graph, columns: dict[str, int], use_edge_attr: bool, device: str):
    x_dev = graph.x.to(device)
    e_dev = graph.edge_index.to(device)
    ea_dev = graph.edge_attr.to(device) if (use_edge_attr and getattr(graph, "edge_attr", None) is not None) else None

    @torch.inference_mode()
    def score(mask: frozenset[str]) -> float:
        x = x_dev
        if mask:
            x = x_dev.clone()
            x[:, [columns[name] for name in sorted(mask)]] = 0.0
        return float(model(x, e_dev, edge_attr=ea_dev).item())

    return score


def _graph_raw_batch_scorer(model: torch.nn.Module, graph, columns: dict[str, int], use_edge_attr: bool, device: str):
    x_dev = graph.x.to(device)
    e_dev = graph.edge_index.to(device)
    ea_dev = graph.edge_attr.to(device) if (use_edge_attr and getattr(graph, "edge_attr", None) is not None) else None
    nodes = x_dev.shape[0]

    @torch.inference_mode()
    def scores(masks: list[frozenset[str]]) -> list[float]:
        count = len(masks)
        x = x_dev.repeat(count, 1).view(count, nodes, -1)
        for i, mask in enumerate(masks):
            if mask:
                x[i, :, [columns[name] for name in sorted(mask)]] = 0.0
        ids = torch.arange(count, device=device)
        offsets = (ids * nodes).view(count, 1, 1)
        edges = (e_dev.unsqueeze(0) + offsets).transpose(0, 1).reshape(2, -1)
        attrs = ea_dev.repeat(count, 1) if ea_dev is not None else None
        logits = model(x.flatten(0, 1), edges, batch=ids.repeat_interleave(nodes), edge_attr=attrs)
        return logits.tolist()

    return scores


def _graph_modality_scorers(
    model: torch.nn.Module,
    graph,
    node_feature_names: list[str],
    use_edge_attr: bool,
    device: str,
) -> dict[str, Callable[[], float]]:
    x_dev = graph.x.to(device)
    e_dev = graph.edge_index.to(device)
    ea_dev = graph.edge_attr.to(device) if (use_edge_attr and getattr(graph, "edge_attr", None) is not None) else None
    sec_cols = [i for i, n in enumerate(node_feature_names) if n.startswith("security.")]
    op_cols = [i for i, n in enumerate(node_feature_names) if n.startswith("opcode.")]
    struct_cols = [
        i for i, n in enumerate(node_feature_names)
        if n.startswith("structure.") or n.startswith("node_type.") or n == "missing.code"
    ]

    @torch.inference_mode()
    def _mask_cols(cols: list[int]) -> float:
        x = x_dev.clone()
        x[:, cols] = 0.0
        return float(model(x, e_dev, edge_attr=ea_dev).item())

    @torch.inference_mode()
    def _no_edges() -> float:
        empty_e = torch.empty((2, 0), dtype=torch.long, device=device)
        empty_ea = (
            torch.empty((0, ea_dev.shape[1]), dtype=ea_dev.dtype, device=device)
            if ea_dev is not None
            else None
        )
        return float(model(x_dev, empty_e, edge_attr=empty_ea).item())

    return {
        "security_concepts": lambda: _mask_cols(sec_cols),
        "opcodes": lambda: _mask_cols(op_cols),
        "graph_structure": lambda: _mask_cols(struct_cols),
        "no_edges": _no_edges,
    }


def graph_mask_batch_size(
    requested: int, nodes: int, edges: int, node_budget: int, edge_budget: int
) -> int:
    edge_limit = edge_budget // edges if edges else requested
    return max(1, min(requested, node_budget // nodes, edge_limit))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Extracted ml-fcg-by-split root")
    parser.add_argument("--experiments", required=True, type=Path, help="Experiments root")
    parser.add_argument("--model", required=True, help="Model directory name under experiments")
    parser.add_argument("--seed", type=int, required=True, choices=(13, 42, 2026))
    parser.add_argument("--vectorizer", type=Path, help="Required for classical checkpoints")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, help="Deterministic subset for validation smoke")
    parser.add_argument("--device", default="cpu", help="PyTorch device used for GNN inference")
    parser.add_argument("--mask-batch-size", type=int, default=1, help="GNN Tier 1 masks/forward")
    parser.add_argument("--mask-graph-budget", type=int, nargs=2, metavar=("NODES", "EDGES"))
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--skip-tier2", action="store_true", help="Run Tier 1 only")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.limit is not None and (args.limit < 1 or args.split != "validation"):
        parser.error("--limit requires a positive size and the validation split")
    is_classical = args.model in CLASSICAL
    if is_classical and args.vectorizer is None:
        parser.error("--vectorizer is required for classical models")
    device = torch.device(args.device)
    if is_classical and device.type != "cpu":
        parser.error("classical models require --device cpu")
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    catalog_path = args.data / "metadata/catalog.parquet"
    all_rows = load_catalog(catalog_path, artifact_root=args.data)
    cohort = sorted(
        (r for r in all_rows if r["split"] == args.split),
        key=lambda row: row["apk_sha256"],
    )
    run_dir = args.experiments / args.model / f"seed_{args.seed}"
    predictions_path = run_dir / "metrics/predictions.parquet"
    if not predictions_path.exists():
        # Support flat layout from direct training runs (train_common_gnn outputs predictions.parquet at root).
        predictions_path = run_dir / "predictions.parquet"
    all_saved = pq.read_table(predictions_path).to_pylist()
    val_saved = [r for r in all_saved if r["split"] == "validation"]
    split_saved = [r for r in all_saved if r["split"] == args.split]
    by_sha = {r["apk_sha256"]: r for r in split_saved}
    if len(by_sha) != len(split_saved) or set(by_sha) != {r["apk_sha256"] for r in cohort}:
        raise ValueError("saved predictions and catalog contain different APKs")

    # Fit validation-only Platt calibrator on full frozen validation predictions.
    thresholds = {float(r["threshold"]) for r in val_saved}
    if len(thresholds) != 1:
        raise ValueError("Expected one frozen validation threshold in predictions.parquet")
    stored_threshold = thresholds.pop()

    if is_classical:
        score_kind = "margin" if args.model == "linear_svm" else "probability"
        raw_field = "score"
        raw_threshold = stored_threshold
    else:
        score_kind = "logit"
        raw_field = "logit"
        raw_threshold = _prob_to_logit(stored_threshold)

    val_raw = np.array([float(r[raw_field]) for r in val_saved], dtype=np.float64)
    val_y = np.array([int(r["label"]) for r in val_saved], dtype=np.int64)
    calibrator = fit_platt_calibrator(val_raw, val_y, score_kind=score_kind, raw_threshold=raw_threshold)

    benchmark_rows = cohort
    if args.limit is not None:
        rng_sub = np.random.default_rng(BENCHMARK_SEED)
        idx = sorted(rng_sub.permutation(len(cohort))[: args.limit].tolist())
        benchmark_rows = [cohort[i] for i in idx]

    checkpoint = run_dir / "checkpoints"
    if not (checkpoint / "checkpoint.json").exists():
        checkpoint = run_dir

    reference_graph = load_graph(benchmark_rows[0], "fcg")
    node_features = list(reference_graph.feature_names)
    all_graph_sec = {
        name.removeprefix("security."): index
        for index, name in enumerate(node_features)
        if name.startswith("security.")
    }
    concepts = tuple(c for c in ACTIVE_SECURITY_CONCEPTS if c in all_graph_sec)
    excluded_concepts = sorted(set(all_graph_sec) - set(concepts))
    sec_col_indices = [all_graph_sec[c] for c in concepts]

    use_edge_attr = False
    has_intrinsic = False
    if is_classical:
        model, metadata = load_classical(checkpoint)
        if args.model == "xgboost":
            model.set_params(device="cpu")
        if args.cpu_threads is not None and args.model in {"xgboost", "random_forest"}:
            model.set_params(n_jobs=args.cpu_threads)
        vectorizer, vocabulary = load_vectorizer(args.vectorizer)
        if (
            {r["view_hash"] for r in split_saved} != {vocabulary["feature_hash"]}
            or metadata["train_sha_hash"] != vocabulary["fit_train_sha_hash"]
            or metadata["feature_count"] != len(vocabulary["feature_names"])
        ):
            raise ValueError("vectorizer identity differs from the training artifact")
        feature_names = list(vocabulary["feature_names"])
        concept_cols = {
            c: int(vectorizer.vocabulary_.get(f"security.concept::{c}", -1)) for c in concepts
        }
        ml_explainer_ctx = prepare_ml_explainer(model, args.model)
        examples = iter_named_records(benchmark_rows)
    else:
        model, metadata = _load_any_gnn(checkpoint, args.device)
        if (
            metadata["seed"] != args.seed
            or metadata["view"] != "fcg"
            or metadata["node_feature_names"] != node_features
        ):
            raise ValueError("GNN checkpoint feature schema or identity differs from catalog")
        view_hash = canonical_hash(
            {
                "view": "fcg",
                "features": node_features,
                "edges": metadata["edge_feature_names"],
                "directedness": metadata["directedness"],
            }
        )
        if {r["view_hash"] for r in split_saved} != {view_hash}:
            raise ValueError("GNN feature schema differs from stored predictions")
        use_edge_attr = bool(metadata.get("edge_use", getattr(model, "kind", "") == "gine"))
        has_intrinsic = hasattr(model, "node_importance")
        examples = iter(benchmark_rows)

    rows_out: list[dict[str, Any]] = []
    for sample in examples:
        sha = sample["apk_sha256"]
        expected = by_sha[sha]
        if (sample["year"], sample["label"]) != (expected["year"], expected["label"]):
            raise ValueError(f"prediction metadata mismatch for {sha}")
        expected_raw = float(expected[raw_field])
        rng_t1 = np.random.default_rng([BENCHMARK_SEED, int(sha[:8], 16), 1])
        rng_t2 = np.random.default_rng([BENCHMARK_SEED, int(sha[:8], 16), 2])

        if is_classical:
            csr_row = vectorize_features(vectorizer, [sample["features"]])
            scorer = _classical_concept_scorer(model, args.model, csr_row, concept_cols)
            batch_scorer = _classical_concept_batch_scorer(model, args.model, csr_row, concept_cols)
            mod_scorers = _classical_modality_scorers(model, args.model, csr_row, feature_names)
            tier1 = evaluate_tier1_concepts(
                scorer,
                calibrator,
                concepts,
                rng_t1,
                expected_raw_score=expected_raw,
                score_raw_batch=batch_scorer,
                mask_batch_size=128,
                modality_scorers=mod_scorers,
            )
            tier2 = (
                None
                if args.skip_tier2
                else evaluate_tier2_ml(
                    model,
                    args.model,
                    ml_explainer_ctx,
                    csr_row,
                    feature_names,
                    calibrator,
                    orig_raw=tier1["raw_score"],
                    rng=rng_t2,
                )
            )
            tier2_intrinsic = None
            extra_meta: dict[str, Any] = {"effective_mask_batch_size": 1}
        else:
            graph = load_graph(sample, "fcg")
            mask_batch = args.mask_batch_size
            if args.mask_graph_budget:
                mask_batch = graph_mask_batch_size(
                    mask_batch, graph.num_nodes, graph.num_edges, *args.mask_graph_budget
                )
            scorer = _graph_raw_scorer(model, graph, all_graph_sec, use_edge_attr, args.device)
            batch_scorer = (
                _graph_raw_batch_scorer(model, graph, all_graph_sec, use_edge_attr, args.device)
                if mask_batch > 1
                else None
            )
            mod_scorers = _graph_modality_scorers(
                model, graph, node_features, use_edge_attr, args.device
            )
            tier1 = evaluate_tier1_concepts(
                scorer,
                calibrator,
                concepts,
                rng_t1,
                expected_raw_score=expected_raw,
                score_raw_batch=batch_scorer,
                mask_batch_size=mask_batch,
                modality_scorers=mod_scorers,
            )
            if cuda:
                torch.cuda.empty_cache()
            tier2 = (
                None
                if args.skip_tier2
                else evaluate_tier2_gnn(
                    model,
                    graph,
                    sec_col_indices,
                    calibrator,
                    orig_raw_logit=tier1["raw_score"],
                    device=args.device,
                    rng=rng_t2,
                    use_edge_attr=use_edge_attr,
                    attribution_mode="grad_x_input",
                )
            )
            if cuda:
                torch.cuda.empty_cache()
            tier2_intrinsic = None
            if has_intrinsic and not args.skip_tier2:
                rng_t2_int = np.random.default_rng([BENCHMARK_SEED, int(sha[:8], 16), 2])
                tier2_intrinsic = evaluate_tier2_gnn(
                    model,
                    graph,
                    sec_col_indices,
                    calibrator,
                    orig_raw_logit=tier1["raw_score"],
                    device=args.device,
                    rng=rng_t2_int,
                    use_edge_attr=use_edge_attr,
                    attribution_mode="intrinsic",
                )
            extra_meta = {
                "effective_mask_batch_size": mask_batch,
                "nodes": int(graph.num_nodes),
                "edges": int(graph.num_edges),
            }

        row_record: dict[str, Any] = {
            "apk_sha256": sha,
            "year": int(sample["year"]),
            "label": int(sample["label"]),
            **extra_meta,
            "tier1": tier1,
            "tier2": tier2,
        }
        if tier2_intrinsic is not None:
            row_record["tier2_intrinsic"] = tier2_intrinsic
        rows_out.append(row_record)

    weights = sorted(checkpoint.glob("checkpoint.*"))
    runtime: dict[str, Any] = {"seconds": perf_counter() - started, "cpu_threads": args.cpu_threads}
    if cuda:
        runtime["cuda"] = {
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "total_bytes": torch.cuda.get_device_properties(device).total_memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }

    write_json_atomic(
        args.output,
        {
            "protocol": "xai_v2_two_tier_calibrated",
            "model": args.model,
            "seed": args.seed,
            "split": args.split,
            "device": "cpu" if is_classical else args.device,
            "mask_batch_size": args.mask_batch_size,
            "mask_graph_budget": args.mask_graph_budget,
            "runtime": runtime,
            "calibration": calibrator.to_dict(),
            "concepts": list(concepts),
            "excluded_concepts": excluded_concepts,
            "tier1_budgets": list(CONCEPT_BUDGETS),
            "tier1_random_trials": CONCEPT_RANDOM_TRIALS,
            "tier2_ratios": list(NATIVE_SPARSITY_RATIOS),
            "tier2_random_trials": NATIVE_RANDOM_TRIALS,
            "benchmark_seed": BENCHMARK_SEED,
            "cohort_sha_hash": canonical_hash([r["apk_sha256"] for r in benchmark_rows]),
            "predictions_sha256": sha256_file(predictions_path),
            "checkpoints_sha256": {p.name: sha256_file(p) for p in weights},
            "environment": environment_metadata(Path(__file__).resolve().parents[1]),
            "rows": rows_out,
        },
    )


if __name__ == "__main__":
    main()
