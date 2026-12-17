import torch
from torch_geometric.nn import global_add_pool

from android_models.models.residual_gcn import ResidualGCN
from android_models.training.node_consistency import distance, view


def test_signed_distance_equal_graph_weight_and_zero():
    batch = torch.tensor([0, 0, 1, 1, 1, 2])
    a = torch.tensor([1., -2., 3., 1., 2., 0.], requires_grad=True)
    b = a.detach() * torch.tensor([2., 2., -1., -1., -1., 1.])
    d = distance(a, b, batch)
    torch.testing.assert_close(d, torch.tensor(2/3))
    d.backward()
    assert torch.isfinite(a.grad).all()


def test_training_decomposition_and_eval_parity():
    torch.manual_seed(13)
    m = ResidualGCN(input_dim=4, hidden_dim=8, layers=2, dropout=.2, add_self_loops=True,
                    kind="gcn", concept_indices=[0, 1], residual_scale=.2)
    with torch.no_grad():
        m.weights.normal_()
    x = torch.randint(2, (9, 4)).float()
    x[1] = x[0]
    edges = torch.empty((2, 0), dtype=torch.long)
    batch = torch.tensor([0]*4+[1]*5)
    for training in (True, False):
        m.train(training)
        state = torch.get_rng_state()
        logits, nodes, bias = view(m, x, edges, batch)
        torch.set_rng_state(state)
        torch.testing.assert_close(logits, m(x, edges, batch))
        torch.testing.assert_close(global_add_pool(nodes[:, None], batch).flatten()+bias, logits)
        if not training:
            for i in range(2):
                torch.testing.assert_close(nodes[batch == i], m.node_importance(x[batch == i], edges))
