"""Audit all late B2 validation artifacts and reproduce the planned paired comparisons."""
import sys
from pathlib import Path

from android_models.training.late_b2 import WEIGHTS
from audit_hardcons18 import check
from report_hard_increment import main
from screen_hardcons import screen

if __name__ == "__main__":
    k = Path(sys.argv[1])
    out = Path("archive/results/late-b2-20")
    for model in WEIGHTS:
        check(k, model)
    control, new = "late_b2_control", "late_b2_consistent"
    main(k, out, [(control, "gcn_res64_s02"), (new, "gcn_res64_s02"),
                  (new, control), (new, "hc18_b2_consistent_w001")])
    screen(out).to_csv(out / "screen.csv")
    print("LATE20_REPORT_OK")
