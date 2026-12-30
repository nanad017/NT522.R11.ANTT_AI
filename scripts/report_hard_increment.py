"""Isolate adding hard ranking at fixed node weight on validation only."""
import sys
import tempfile
from pathlib import Path

from android_models.training.transfer_fixed import BACKBONES
from report_hardcons18 import link_view
from report_node_validation import compare
from report_transfer import paired


def contrasts():
    pairs = [(f"transfer_{b}_hard_consistent", f"transfer_{b}_consistent") for b in BACKBONES]
    pairs.append(("gcn_fpr_hard_consistent", "gcn_node_consistency"))
    for weight in ("001", "002"):
        pairs.append((f"hc18_b2_hard_consistent_w{weight}", f"hc18_b2_consistent_w{weight}"))
    return pairs


def sage_pairs():
    light = "hc18_graphsage_consistent_w001"
    medium = "hc18_graphsage_consistent_w002"
    return [(light, "gcn_res64_s02"), (medium, "gcn_res64_s02"), (medium, light)]


def main(k: Path, out: Path, pairs):
    out.mkdir(parents=True, exist_ok=True)
    models = sorted({model for pair in pairs for model in pair})
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        link_view(k.resolve(), models, view)
        compare(dict.fromkeys(models, view), out, pairs)
        paired(view, models, pairs, out)


if __name__ == "__main__":
    k, out = map(Path, sys.argv[1:])
    main(k, out, contrasts())
    main(k, out.parent / "sage", sage_pairs())
