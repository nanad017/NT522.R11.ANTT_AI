from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from android_models.models.common_gnn import CommonGNN
from android_models.xai import (
    chance_jaccard,
    characterisation_score,
    cross_seed_stability,
    effective_concepts_and_entropy,
    evaluate_tier1_concepts,
    evaluate_tier2_gnn,
    fit_platt_calibrator,
)


def test_platt_calibration_is_monotonic_and_bounded():
    rng = np.random.default_rng(7)
    y = np.array([0] * 30 + [1] * 30)
    margins = np.where(y == 1, rng.normal(1.2, 0.5, 60), rng.normal(-1.2, 0.5, 60))
    cal = fit_platt_calibrator(margins, y, score_kind="margin", raw_threshold=0.0)
    assert cal.coef > 0.0
    probs = cal.transform_array(np.array([-2.0, 0.0, 2.0]))
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert probs[0] < probs[1] < probs[2]
    assert np.isclose(cal.transform_scalar(0.0), cal.calibrated_threshold)


def test_characterisation_score_and_stability_metrics():
    assert np.isclose(characterisation_score(0.8, 0.2), 0.8)
    assert np.isclose(characterisation_score(0.0, 0.1), 0.0)
    assert np.isclose(characterisation_score(0.5, 1.0), 0.0)

    vecs = np.tile(np.array([[0.5, 0.1, -0.2, 0.0], [-0.4, 0.3, 0.2, 0.0]]), (3, 1, 1))
    conc = effective_concepts_and_entropy(vecs)
    assert conc["coverage_1e5"] == 1.0 and conc["effective_count"] > 1.0


def _dense(vecs: np.ndarray) -> tuple[list, list, list]:
    ids = np.arange(vecs.shape[-1])
    return [[ids] * vecs.shape[1] for _ in vecs], [list(v) for v in vecs], [vecs.shape[-1]] * vecs.shape[1]


def test_chance_jaccard_matches_simulation():
    rng = np.random.default_rng(0)
    sims = [
        len(set(a) & set(b)) / len(set(a) | set(b))
        for a, b in (
            (rng.choice(11, 3, replace=False), rng.choice(11, 3, replace=False)) for _ in range(20000)
        )
    ]
    assert abs(chance_jaccard(11, 3) - np.mean(sims)) < 0.005
    assert chance_jaccard(5, 5) == 1.0


def test_stability_identical_rankings_score_one_even_with_ties():
    vecs = np.tile(np.array([[0.5, 0.1, 0.1, 0.0], [-0.4, 0.3, 0.2, 0.0]]), (3, 1, 1))
    out = cross_seed_stability(*_dense(vecs), ks=(1,))
    assert np.isclose(out["tau_b"], 1.0) and np.isclose(out["kappa"][1], 1.0) and out["coverage"] == 1.0


def test_stability_uninformative_explanations_score_chance_not_one():
    # All-zero attributions on every seed: no alphabetical tie-break may turn them into agreement.
    vecs = np.zeros((3, 4, 11))
    out = cross_seed_stability(*_dense(vecs), ks=(1, 3))
    assert out["tau_b"] == 0.0 and out["kappa"] == {1: 0.0, 3: 0.0} and out["coverage"] == 0.0


def test_stability_keeps_full_cohort_and_reports_coverage():
    informative = np.array([0.9, 0.5, 0.1, 0.0])
    vecs = np.zeros((2, 2, 4))
    vecs[:, 0] = informative  # APK 0 identical and informative, APK 1 empty on both seeds
    out = cross_seed_stability(*_dense(vecs), ks=(1,))
    assert np.isclose(out["tau_b"], 0.5) and np.isclose(out["kappa"][1], 0.5) and out["coverage"] == 0.5


def test_stability_top_lists_of_different_units_use_the_same_definition():
    # Native units (ML features or FCG nodes): only top lists are recorded, absent units tie last.
    ids = [[np.array([7, 3, 9])], [np.array([7, 3, 9])]]
    scores = [[np.array([0.9, 0.5, 0.2])], [np.array([0.8, 0.4, 0.1])]]
    out = cross_seed_stability(ids, scores, [1000], ks=(2,))
    assert np.isclose(out["tau_b"], 1.0) and np.isclose(out["kappa"][2], 1.0)
    disjoint = cross_seed_stability(
        [[np.array([1, 2, 3])], [np.array([4, 5, 6])]], scores, [1000], ks=(2,)
    )
    assert disjoint["tau_b"] < 0.0 and disjoint["kappa"][2] < 0.0


def test_tier1_concepts_handles_negative_benign_direction_correctly():
    # Linear additive toy model: concepts c0 (+2.0), c1 (+1.0), c2 (-2.5), c3 (0.0), c4 (-0.5)
    weights = {"c0": 2.0, "c1": 1.0, "c2": -2.5, "c3": 0.0, "c4": -0.5}
    concepts = tuple(weights)
    cal = fit_platt_calibrator(
        np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]),
        np.array([0, 0, 0, 1, 1, 1]),
        score_kind="logit",
        raw_threshold=0.0,
    )
    # Benign sample: raw = -0.5 < 0 -> predicted_class == 0; c2 (-2.5) strongly SUPPORTS benign!
    base_bias = -0.5
    def score_raw(mask: frozenset[str]) -> float:
        return base_bias + sum(w for k, w in weights.items() if k not in mask)

    orig = score_raw(frozenset())
    assert orig < 0.0
    res = evaluate_tier1_concepts(
        score_raw,
        cal,
        concepts,
        np.random.default_rng(42),
        expected_raw_score=orig,
        budgets=(1, 3),
        random_trials=4,
    )
    assert res["predicted_class"] == 0
    # c2 must be ranked #1 as strongest supporter of benign class (positive attribution!)
    assert res["ranked_concepts"][0] == "c2"
    assert res["attributions"]["c2"] > 0.0
    # Removing c2 should drop P(benign) -> fid_pos > 0 and beat random.
    c1 = res["curves"][0]
    assert c1["fid_pos"] > c1["random_fid_pos"]
    # Retaining c2 (removing c0, c1 which pushed toward malware) makes P(benign) even higher -> fid_neg == 0.0!
    assert c1["fid_neg"] == 0.0


def test_tier2_gnn_end_to_end_including_gine_and_sparse_subgraphs():
    torch.manual_seed(13)
    x = torch.rand(12, 16)
    x[:3, 6:9] = 1.0  # security columns
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long)
    edge_attr = torch.rand(5, 9)
    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    cal = fit_platt_calibrator(
        np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]),
        np.array([0, 0, 0, 1, 1, 1]),
        score_kind="logit",
        raw_threshold=0.0,
    )
    for kind in ("gcn", "gat", "gin", "gine"):
        model = CommonGNN(16, kind=kind, hidden_dim=8, layers=2, edge_dim=9 if kind == "gine" else None)
        model.eval()
        ea = edge_attr if kind == "gine" else None
        with torch.inference_mode():
            orig_logit = float(model(x, edge_index, edge_attr=ea).item())
        res = evaluate_tier2_gnn(
            model,
            graph,
            sec_cols=[6, 7, 8],
            calibrator=cal,
            orig_raw_logit=orig_logit,
            device="cpu",
            rng=np.random.default_rng(42),
            use_edge_attr=(kind == "gine"),
            ratios=(0.10, 0.25),
            random_trials=2,
        )
        assert res["method"] == "grad_x_input"
        assert len(res["curves"]) == 2
        assert len(res["probe_node_scores"]) == 12
        assert all(np.isfinite(c["c_score"]) for c in res["curves"])


def test_evidence_xai_v2_on_connected_graph():
    from android_models.models.evidence_gcn import EvidenceGCN

    torch.manual_seed(42)
    x = torch.rand(52, 16)
    graph = Data(x=x, edge_index=torch.stack([torch.arange(51), torch.arange(1, 52)]))
    model = EvidenceGCN(input_dim=16, hidden_dim=64, concept_indices=list(range(11)),
                        top_fraction=0.05, mean_weight=0.5).eval()
    with torch.no_grad():
        model.concept.weight.fill_(0.1)
        orig = model(x, graph.edge_index).item()
    cal = fit_platt_calibrator(np.array([-2., -1., -.5, .5, 1., 2.]), np.array([0, 0, 0, 1, 1, 1]),
                               score_kind="logit", raw_threshold=0.)
    for method in ("grad_x_input", "intrinsic"):
        res = evaluate_tier2_gnn(model, graph, list(range(11)), cal, orig, "cpu",
                                 np.random.default_rng(42), attribution_mode=method)
        assert res["method"] == method
        assert all(np.isfinite(c["c_score"]) for c in res["curves"])


def test_score_rounding_guard():
    from types import SimpleNamespace
    from android_models.xai.tier1_concepts import _score_matches

    cal = SimpleNamespace(score_kind="logit", raw_threshold=0, transform_scalar=lambda x: x / 4 + .5)
    assert _score_matches(-.02884102, -.02873755, cal)
    assert not _score_matches(-.00006, .00006, cal)
    assert not _score_matches(.4, .4003, cal)
    cal.transform_scalar = lambda x: x
    assert not _score_matches(.01, .01015, cal)
