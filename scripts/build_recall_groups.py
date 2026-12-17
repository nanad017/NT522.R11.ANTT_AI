"""Build private train-only strata for the fixed AndroZoo recall experiment."""
import json
import sys
from collections import Counter
from pathlib import Path

from android_models.catalog import load_catalog


def main(root, output):
    groups = {}
    for row in load_catalog(root / "metadata/catalog.parquet", artifact_root=root):
        if row["split"] != "train" or row["analysis_status"] != "usable" or not row.get("fcg_path"):
            continue
        path = Path(row["fcg_path"]).parents[3] / "quality-report.json"
        counts = json.loads(path.read_text())["samples"][0]["counts"]
        classes = counts.get("classes", 0)
        packed = classes < 100 or counts.get("components", 0) > classes
        groups[row["apk_sha256"]] = 2 * int(row["label"]) + int(packed)
    if Counter(groups.values()) != {0: 3931, 1: 249, 2: 1868, 3: 2320}:
        raise ValueError("Unexpected train strata")
    output.write_text(json.dumps(groups, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
