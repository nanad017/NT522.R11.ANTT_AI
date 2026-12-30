"""Run $K/<campaign>/audit.py against $K wherever it was restored.

The saved audits pin the original ORICO path; this replaces only that constant.
    python scripts/run_artifact_audit.py "$K" fpr-17 fpr17-gcn_fpr_hard_double ...
"""

import re
import sys
from pathlib import Path


def main():
    root, campaign, names = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    script = root / campaign / "audit.py"
    source, count = re.subn(
        r"^COLLECTED = Path\('[^']*'\)$",
        lambda _: f"COLLECTED = Path({str(root / 'xai-v2-collected')!r})",
        script.read_text(),
        flags=re.M,
    )
    if count != 1:
        raise ValueError(f"Expected one COLLECTED constant in {script}")
    sys.argv = [str(script), *names]
    exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()
