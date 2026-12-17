"""Replay one frozen validation decision alone and in its original graph batch."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Batch

from android_models.catalog import load_catalog
from android_models.features.graph import DynamicGraphBatchSampler, load_graph
from android_models.training.gnn import load_trained_gnn


@torch.inference_mode()
def validation_batch(data, run, sha, stats, device, meta):
    rows = {r["apk_sha256"]: r for r in load_catalog(data / "metadata/catalog.parquet", artifact_root=data)
            if r["split"] == "validation" and r.get("fcg_path")}
    saved = pd.read_parquet(run / "metrics/predictions.parquet")
    val = saved[saved.split == "validation"].sort_values("apk_sha256")
    sizes = stats[stats.split == "validation"].sort_values("apk_sha256")
    keys = sorted(rows)
    if len(keys) != 584 or keys != val.apk_sha256.tolist() or keys != sizes.apk_sha256.tolist():
        raise ValueError("Validation cohort mismatch")
    policy = meta["batch_policy"]
    batches = DynamicGraphBatchSampler(list(zip(sizes.nodes, sizes.edges)),
                                       policy["max_nodes"], policy["max_edges"])
    index = keys.index(sha)
    group = next(b for b in batches if index in b)
    graphs = [load_graph(rows[keys[i]], "fcg") for i in group]
    for i, graph in zip(group, graphs, strict=True):
        if (graph.num_nodes, graph.num_edges) != (sizes.nodes.iloc[i], sizes.edges.iloc[i]):
            raise ValueError(keys[i])
    position = group.index(index)
    batch = Batch.from_data_list(graphs).to(device)
    return batch, position, graphs[position].to(device), float(val.logit.iloc[index])


@torch.inference_mode()
def probe(data, run, sha, stats, device):
    model, meta = load_trained_gnn(run / "checkpoints", device)
    model.eval()
    batch, position, graph, saved_score = validation_batch(data, run, sha, stats, device, meta)
    result = dict(apk_sha256=sha, saved=saved_score, device=device, batch_size=batch.num_graphs,
                  position=position, batch_nodes=batch.num_nodes, batch_edges=batch.num_edges)
    for dtype in (torch.float32, torch.float64):
        model.to(dtype)
        single = model(graph.x.to(dtype), graph.edge_index).item()
        replay = model(batch.x.to(dtype), batch.edge_index, batch.batch)[position].item()
        result[str(dtype)] = dict(single=single, batch=replay, batch_minus_saved=replay-saved_score)
    return result


def replay_scorer(model, batch, position, columns):
    start, end = batch.ptr[position:position + 2].tolist()

    @torch.inference_mode()
    def score(mask):
        x = batch.x
        if mask:
            x = x.clone()
            x[start:end, [columns[name] for name in sorted(mask)]] = 0
        return model(x, batch.edge_index, batch.batch)[position].item()

    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stats", type=Path, default=Path("results/size-shortcut/graph-stats.parquet"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(probe(args.data, args.run, args.sha, pd.read_parquet(args.stats), args.device), indent=2))
