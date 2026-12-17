import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_transfer import pairs  # noqa: E402

from android_models.training.transfer_fixed import BACKBONES, VARIANTS  # noqa: E402


def test_every_treatment_is_paired_within_its_backbone():
    contrasts = pairs()
    assert len(contrasts) == len(set(contrasts)) == 40
    assert {new for new, _ in contrasts} == set(VARIANTS)
    for new, ref in contrasts:
        backbone = VARIANTS[new][0]
        assert ref == backbone or (ref in VARIANTS and VARIANTS[ref][0] == backbone)
    for b in BACKBONES:
        assert (f"transfer_{b}_consistent", f"transfer_{b}_double") in contrasts
        assert (f"transfer_{b}_hard_consistent", f"transfer_{b}_hard_double") in contrasts
