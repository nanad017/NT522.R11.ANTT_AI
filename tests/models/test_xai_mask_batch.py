import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from android_models.models.common_gnn import CommonGNN
from scripts.explain import explain, graph_batch_scorer, graph_mask_batch_size, graph_scorer


@pytest.mark.parametrize("kind", ["gcn", "gat", "gin", "gine"])
def test_packed_concept_masks_match_independent_forward_passes(kind):
    torch.manual_seed(17)
    model = CommonGNN(6, kind=kind, hidden_dim=8, edge_dim=2 if kind == "gine" else None).eval()
    graph = Data(
        x=torch.randn(5, 6),
        edge_index=torch.tensor([[0, 1, 3, 3], [1, 2, 1, 0]]),
        edge_attr=torch.randn(4, 2),
    )
    columns = {chr(ord("a") + i): i for i in range(6)}
    masks = [frozenset(), frozenset("a"), frozenset("bc"), frozenset(columns)]
    scalar = graph_scorer(model, graph, columns, "cpu")
    batch = graph_batch_scorer(model, graph, columns, "cpu")
    assert batch(masks) == pytest.approx([scalar(mask) for mask in masks], abs=1e-6)


def test_batching_preserves_perturbation_budget_and_reduces_forward_calls():
    concepts = tuple("abcdef")
    weights = dict(zip(concepts, (6.0, 5.0, 4.0, 3.0, 2.0, 1.0), strict=True))
    seen_batch_sizes = []

    def scalar(mask):
        return sum(value for name, value in weights.items() if name not in mask)

    def batch(masks):
        seen_batch_sizes.append(len(masks))
        return [scalar(mask) for mask in masks]

    baseline = explain(scalar, concepts, np.random.default_rng(42), 21.0)
    packed = explain(scalar, concepts, np.random.default_rng(42), 21.0, batch, 4)
    for key in ("score", "curves", "model_calls", "ranked_concepts"):
        assert packed[key] == baseline[key]
    assert max(seen_batch_sizes) == 4
    assert packed["forward_passes"] == len(seen_batch_sizes) < baseline["forward_passes"]


def test_graph_budget_reduces_batch_for_large_graphs_without_dropping_any():
    assert graph_mask_batch_size(8, 178_570, 406_041, 8 * 178_570, 8 * 406_041) == 8
    assert graph_mask_batch_size(8, 243_964, 711_793, 8 * 178_570, 8 * 406_041) == 4
    assert graph_mask_batch_size(1, 243_964, 711_793, 178_570, 406_041) == 1
    assert graph_mask_batch_size(8, 100, 0, 800, 1) == 8
