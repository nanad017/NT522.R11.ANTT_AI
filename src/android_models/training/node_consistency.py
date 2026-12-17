"""Two dropout views of a mean/max GNN with signed, graph-normalized node contributions."""
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool


def view(model, x, edge_index, batch, edge_attr=None):
    """Decompose the actual dropout logit, splitting max ties as in ResidualGCN.decompose."""
    if getattr(model, "residual_bound", 0):
        raise ValueError("Only the linear residual is supported")
    h = model.encode(x, edge_index, edge_attr)
    maximum = global_max_pool(h, batch)
    mean = global_mean_pool(h, batch)
    first, relu, dropout, last = model.classifier
    hidden = relu(first(torch.cat((mean, maximum), dim=1)))
    mask = dropout(torch.ones_like(hidden))
    base = last(hidden * mask).flatten()
    scale = last.weight * mask * (hidden > 0)
    mean_w, max_w = (scale @ first.weight).chunk(2, dim=1)
    counts = torch.bincount(batch)
    ties = (h == maximum[batch]).to(h.dtype)
    multiplicity = global_add_pool(ties, batch).clamp_min(1)
    nodes = (h * mean_w[batch]).sum(1) / counts[batch]
    nodes = nodes + (ties * (maximum * max_w / multiplicity)[batch]).sum(1)
    bias = last.bias[0] + scale @ first.bias
    if not hasattr(model, "residual_nodes"):
        return base, nodes, bias
    residual = model.residual_nodes(x, h, batch)
    logits = base + model.residual_scale * global_add_pool(residual[:, None], batch).flatten()
    return logits, nodes + model.residual_scale * residual, bias


def distance(a, b, batch):
    """Half squared L2 distance of signed unit vectors, averaged over graphs."""
    both = torch.stack((a, b), dim=1)
    norms = global_add_pool(both.square(), batch).clamp_min(1e-12).sqrt()
    u, v = (both / norms[batch]).unbind(dim=1)
    return 0.5 * global_add_pool((u - v).square()[:, None], batch).mean()


def paired_forward(model, t):
    edge_attr = t["edge_attr"] if model.kind == "gine" else None
    args = t["x"], t["edge_index"], t["batch"], edge_attr
    if not model.training:
        return model(*args)
    first, a, _ = view(model, *args)
    second, b, _ = view(model, *args)
    return torch.stack((first, second)), distance(a, b, t["batch"])


def paired_bce(model, t, outputs):
    logits, _ = outputs
    return binary_cross_entropy_with_logits(logits.float(), t["y"].expand_as(logits))


def paired_hooks(weight):
    def penalty(model, t, outputs, epoch):
        return weight * outputs[1]

    return dict(forward=paired_forward, main_loss=paired_bce, extra_loss=penalty)
