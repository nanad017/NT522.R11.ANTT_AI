#!/usr/bin/env python3
"""Build the lossless compact FCG cache (src/android_models/features/graph_cache.py) once.

Run on a Kaggle CPU kernel over the processed dataset; attach the output to every training
kernel. Fails loudly if any value cannot be encoded exactly, then decodes random graphs of every
split and compares them bit-exactly with ``load_graph`` before writing ``verified`` into meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from android_models.catalog import load_catalog  # noqa: E402
from android_models.features.graph_cache import build_cache, verify_cache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="ml-fcg-by-split root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--verify-per-split", type=int, default=50)
    args = parser.parse_args()

    rows = [
        r
        for r in load_catalog(args.data / "metadata/catalog.parquet", artifact_root=args.data)
        if r.get("fcg_path") and r.get("analysis_status", "usable") == "usable"
    ]
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    provenance = {"data": str(args.data), "catalog_rows": len(rows), "git_commit": commit or None}
    meta = build_cache(rows, args.out, workers=args.workers, provenance=provenance)
    checked = verify_cache(args.out, rows, per_split=args.verify_per_split)
    meta["verified"] = {"bit_exact_graphs_per_split": checked}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    print(json.dumps({"splits": meta["splits"], "max_count": meta["max_count"], "value_codes": meta["value_codes"], "bytes": size,
                      "build_seconds": round(meta["build_seconds"]), "verified": checked}, indent=2))


if __name__ == "__main__":
    main()
