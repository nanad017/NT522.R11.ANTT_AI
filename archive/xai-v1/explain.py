#!/usr/bin/env python3
"""Benchmark sensitivity to shared security-concept channels on the temporal split."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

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

CLASSICAL = ("linear_svm", "random_forest", "xgboost")
GRAPH = ("gcn", "gat", "gin", "gine")
BUDGETS = (1, 3, 5)
RANDOM_TRIALS = 10
BENCHMARK_SEED = 42
Score = Callable[[frozenset[str]], float]
ScoreBatch = Callable[[list[frozenset[str]]], list[float]]


def explain(
    score: Score,
    concepts: tuple[str, ...],
    rng: np.random.Generator,
    expected_score: float,
    score_batch: ScoreBatch | None = None,
    mask_batch_size: int = 1,
) -> dict:
    """Measure deletion and retention of concept channels with other inputs intact."""
    started = perf_counter()
    universe = frozenset(concepts)
    scores: dict[frozenset[str], float] = {}
    forward_passes = 0

    def fill(masks: list[frozenset[str]]) -> None:
        nonlocal forward_passes
        pending = list(dict.fromkeys(mask for mask in masks if mask not in scores))
        if not pending:
            return
        for start in range(0, len(pending), mask_batch_size):
            chunk = pending[start : start + mask_batch_size]
            values = score_batch(chunk) if score_batch else [score(mask) for mask in chunk]
            forward_passes += 1 if score_batch else len(values)
            for mask, value in zip(chunk, values, strict=True):
                if not np.isfinite(value):
                    raise ValueError("non-finite score in concept benchmark")
                scores[mask] = value

    def masked_score(mask: frozenset[str]) -> float:
        fill([mask])
        return scores[mask]

    original = masked_score(frozenset())
    if not np.isclose(original, expected_score, rtol=1e-4, atol=1e-5):
        raise ValueError(f"checkpoint score {original} differs from stored score {expected_score}")
    single_masks = {name: frozenset((name,)) for name in concepts}
    fill(list(single_masks.values()))
    effects = {name: original - scores[mask] for name, mask in single_masks.items()}
    ranked = sorted(concepts, key=lambda name: (-effects[name], name))
    random_orders = [rng.permutation(concepts).tolist() for _ in range(RANDOM_TRIALS)]
    curves = []
    for k in BUDGETS:
        top = frozenset(ranked[:k])
        random_sets = [frozenset(order[:k]) for order in random_orders]
        masks = [top, universe - top, *random_sets, *(universe - s for s in random_sets)]
        fill(masks)
        deletion = original - masked_score(top)
        retention = abs(original - masked_score(universe - top))
        curves.append(
            {
                "k": k,
                "deletion": deletion,
                "retention_gap": retention,
                "random_deletion": float(
                    np.mean([original - masked_score(s) for s in random_sets])
                ),
                "random_retention_gap": float(
                    np.mean([abs(original - masked_score(universe - s)) for s in random_sets])
                ),
            }
        )
    return {
        "score": original,
        "absolute_score_error": abs(original - expected_score),
        "ranked_concepts": ranked,
        "single_deletion": effects,
        "curves": curves,
        "model_calls": len(scores),
        "forward_passes": forward_passes,
        "seconds": perf_counter() - started,
    }


def classical_scorer(model, kind, vectorizer, features, concepts) -> Score:
    matrix = vectorize_features(vectorizer, [features])
    columns = {
        name: vectorizer.vocabulary_.get(f"security.concept::{name}", -1) for name in concepts
    }

    def score(mask: frozenset[str]) -> float:
        if not mask:
            return float(model_scores(model, kind, matrix)[0][0])
        masked = matrix.copy()
        # Keep the indices for XGBoost's sparse input. Removing entries would use its
        # missing-value branch instead of representing an explicit zero.
        masked.data[np.isin(masked.indices, [columns[name] for name in mask])] = 0.0
        return float(model_scores(model, kind, masked)[0][0])

    return score


def graph_scorer(model, graph, columns: dict[str, int], device: str) -> Score:
    graph = graph.to(device)
    edge_attr = graph.edge_attr if model.kind == "gine" else None

    @torch.inference_mode()
    def score(mask: frozenset[str]) -> float:
        x = graph.x
        if mask:
            x = x.clone()
            x[:, [columns[name] for name in sorted(mask)]] = 0.0
        return float(model(x, graph.edge_index, edge_attr=edge_attr).sigmoid().item())

    return score


def graph_batch_scorer(model, graph, columns: dict[str, int], device: str) -> ScoreBatch:
    graph = graph.to(device)
    nodes = graph.x.shape[0]

    @torch.inference_mode()
    def scores(masks: list[frozenset[str]]) -> list[float]:
        count = len(masks)
        x = graph.x.repeat(count, 1).view(count, nodes, -1)
        for i, mask in enumerate(masks):
            x[i, :, [columns[name] for name in sorted(mask)]] = 0.0
        ids = torch.arange(count, device=device)
        offsets = (ids * nodes).view(count, 1, 1)
        edges = (graph.edge_index.unsqueeze(0) + offsets).transpose(0, 1).reshape(2, -1)
        attrs = graph.edge_attr.repeat(count, 1) if model.kind == "gine" else None
        logits = model(x.flatten(0, 1), edges, batch=ids.repeat_interleave(nodes), edge_attr=attrs)
        return logits.sigmoid().tolist()

    return scores


def graph_mask_batch_size(
    requested: int, nodes: int, edges: int, node_budget: int, edge_budget: int
) -> int:
    edge_limit = edge_budget // edges if edges else requested
    return max(1, min(requested, node_budget // nodes, edge_limit))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Extracted ml-fcg-by-split root")
    parser.add_argument(
        "--experiments", required=True, type=Path, help="Extracted experiments root"
    )
    parser.add_argument("--model", required=True, choices=CLASSICAL + GRAPH)
    parser.add_argument("--seed", type=int, required=True, choices=(13, 42, 2026))
    parser.add_argument("--vectorizer", type=Path, help="Required for classical checkpoints")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, help="Deterministic subset for validation smoke")
    parser.add_argument("--stress-graphs", type=int, default=0, help="Include largest FCG files")
    parser.add_argument("--device", default="cpu", help="PyTorch device used for GNN inference")
    parser.add_argument("--mask-batch-size", type=int, default=1, help="GNN masks per forward")
    parser.add_argument("--mask-graph-budget", type=int, nargs=2, metavar=("NODES", "EDGES"))
    parser.add_argument("--cpu-threads", type=int, help="Limit PyTorch and ML predictor threads")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.split != "validation"):
        parser.error("--limit requires a positive size and the validation split")
    is_classical = args.model in CLASSICAL
    if is_classical and args.vectorizer is None:
        parser.error("--vectorizer is required for classical models")
    if args.mask_batch_size < 1 or (is_classical and args.mask_batch_size != 1):
        parser.error("--mask-batch-size must be positive and only GNN supports batching")
    if args.mask_graph_budget and (is_classical or min(args.mask_graph_budget) < 1):
        parser.error("--mask-graph-budget requires positive GNN node and edge limits")
    if args.stress_graphs < 0 or (
        args.stress_graphs and not 0 < args.stress_graphs <= (args.limit or 0)
    ):
        parser.error("--stress-graphs requires --limit and must fit within it")
    device = torch.device(args.device)
    if is_classical and device.type != "cpu":
        parser.error("classical models require --device cpu")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("--cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    cuda = device.type == "cuda"
    if cuda:
        # Each benchmark worker starts with its own uninitialized CUDA runtime.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    catalog = args.data / "metadata/catalog.parquet"
    cohort = sorted(
        (r for r in load_catalog(catalog, artifact_root=args.data) if r["split"] == args.split),
        key=lambda row: row["apk_sha256"],
    )
    run = args.experiments / args.model / f"seed_{args.seed}"
    predictions_path = run / "metrics/predictions.parquet"
    saved = pq.read_table(predictions_path, filters=[("split", "=", args.split)]).to_pylist()
    by_sha = {row["apk_sha256"]: row for row in saved}
    if len(by_sha) != len(saved) or set(by_sha) != {row["apk_sha256"] for row in cohort}:
        raise ValueError("saved predictions and catalog contain different APKs")
    if not cohort or any(not r.get("classical_path") or not r.get("fcg_path") for r in cohort):
        raise ValueError("each benchmark APK must have classical and FCG artifacts")
    benchmark_rows = cohort
    if args.limit is not None:
        rng = np.random.default_rng(BENCHMARK_SEED)
        indices: set[int] = set()
        if args.stress_graphs:
            by_size = sorted(
                range(len(cohort)), key=lambda i: -Path(cohort[i]["fcg_path"]).stat().st_size
            )
            indices.update(by_size[: args.stress_graphs])
        remaining = [i for i in rng.permutation(len(cohort)).tolist() if i not in indices]
        indices.update(remaining[: args.limit - len(indices)])
        benchmark_rows = [cohort[i] for i in sorted(indices)]

    checkpoint = run / "checkpoints"
    reference = load_graph(benchmark_rows[0], "fcg")
    node_features = reference.feature_names
    graph_columns = {
        name.removeprefix("security."): index
        for index, name in enumerate(node_features)
        if name.startswith("security.")
    }
    concepts = tuple(sorted(graph_columns))
    if len(concepts) < max(BUDGETS):
        raise ValueError(
            "FCG lacks the security-concept feature channels required by the benchmark"
        )

    if is_classical:
        model, metadata = load_classical(checkpoint)
        if args.model == "xgboost":
            model.set_params(device="cpu")
        if args.cpu_threads is not None and args.model in {"xgboost", "random_forest"}:
            model.set_params(n_jobs=args.cpu_threads)
        vectorizer, vocabulary = load_vectorizer(args.vectorizer)
        if metadata["model_kind"] != args.model or metadata["seed"] != args.seed:
            raise ValueError("unexpected classical checkpoint identity")
        if (
            {r["view_hash"] for r in saved} != {vocabulary["feature_hash"]}
            or metadata["train_sha_hash"] != vocabulary["fit_train_sha_hash"]
            or metadata["feature_count"] != len(vocabulary["feature_names"])
        ):
            raise ValueError("vectorizer identity differs from the training artifact")
        examples = iter_named_records(benchmark_rows)
    else:
        model, metadata = load_trained_gnn(checkpoint, args.device)
        if (
            model.kind != args.model
            or metadata["seed"] != args.seed
            or metadata["view"] != "fcg"
            or metadata["node_feature_names"] != node_features
        ):
            raise ValueError("GNN checkpoint feature schema or identity differs from the catalog")
        view_hash = canonical_hash(
            {
                "view": "fcg",
                "features": node_features,
                "edges": metadata["edge_feature_names"],
                "directedness": metadata["directedness"],
            }
        )
        if {r["view_hash"] for r in saved} != {view_hash}:
            raise ValueError("GNN feature schema differs from stored predictions")
        examples = iter(benchmark_rows)

    rows = []
    for sample in examples:
        sha = sample["apk_sha256"]
        expected = by_sha[sha]
        if (sample["year"], sample["label"]) != (expected["year"], expected["label"]):
            raise ValueError(f"prediction metadata mismatch for {sha}")
        score_batch = None
        mask_batch_size = args.mask_batch_size
        graph_size = {}
        if is_classical:
            score = classical_scorer(model, args.model, vectorizer, sample["features"], concepts)
        else:
            graph = load_graph(sample, "fcg")
            if (
                graph.feature_names != node_features
                or graph.edge_feature_names != metadata["edge_feature_names"]
            ):
                raise ValueError(f"FCG feature schema mismatch for {sha}")
            score = graph_scorer(model, graph, graph_columns, args.device)
            if args.mask_graph_budget:
                mask_batch_size = graph_mask_batch_size(
                    mask_batch_size, graph.num_nodes, graph.num_edges, *args.mask_graph_budget
                )
            if mask_batch_size > 1:
                score_batch = graph_batch_scorer(model, graph, graph_columns, args.device)
            graph_size = {"nodes": graph.num_nodes, "edges": graph.num_edges}
        score_field = "score" if is_classical else "probability"
        rng = np.random.default_rng([BENCHMARK_SEED, int(sha[:8], 16)])
        try:
            explanation = explain(
                score, concepts, rng, expected[score_field], score_batch, mask_batch_size
            )
        except ValueError as error:
            raise ValueError(f"{sha}: {error}") from error
        rows.append(
            {
                "apk_sha256": sha,
                "year": sample["year"],
                "label": sample["label"],
                "effective_mask_batch_size": mask_batch_size,
                **graph_size,
                **explanation,
            }
        )

    weights = sorted(checkpoint.glob("checkpoint.*"))
    runtime = {"seconds": perf_counter() - started, "cpu_threads": args.cpu_threads}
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
            "model": args.model,
            "seed": args.seed,
            "split": args.split,
            "device": "cpu" if is_classical else args.device,
            "mask_batch_size": args.mask_batch_size,
            "mask_graph_budget": args.mask_graph_budget,
            "runtime": runtime,
            "score_kind": "margin" if args.model == "linear_svm" else "malware_probability",
            "scope": "security_concept_channels_zero_mask",
            "concepts": concepts,
            "budgets": BUDGETS,
            "random_trials": RANDOM_TRIALS,
            "benchmark_seed": BENCHMARK_SEED,
            "cohort_sha_hash": canonical_hash([r["apk_sha256"] for r in benchmark_rows]),
            "predictions_sha256": sha256_file(predictions_path),
            "checkpoints_sha256": {p.name: sha256_file(p) for p in weights},
            "environment": environment_metadata(Path(__file__).resolve().parents[1]),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
