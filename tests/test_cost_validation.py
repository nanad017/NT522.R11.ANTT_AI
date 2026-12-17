import json
import subprocess
import sys

import pandas as pd


def test_validation_cost_is_separate_from_test(tmp_path):
    rows = [dict(apk_sha256=f"{i:064x}", label=i%2, year=2022, latency_ms=1., peak_rss_mib=80.,
                 score_error=0., verdict=False, reference_verdict=False) for i in range(584)]
    for seed in (13, 42, 2026):
        report = dict(split="validation", model="gcn_res64_s02", seed=seed, apks=584, rows=rows,
                      cpu_model="fixture", threads=2, platform="test", scope="ram_precomputed_input_to_verdict",
                      latency_ms_p95=1., peak_rss_mib=80.)
        (tmp_path / f"{seed}-cost.json").write_text(json.dumps(report))
    stats = tmp_path / "stats.parquet"
    pd.DataFrame(rows).assign(split="validation", packed_stub=0).to_parquet(stats)
    cmd = [sys.executable, "scripts/summarize_detector_cost.py", "--input", tmp_path,
           "--output", tmp_path, "--gnn-only", "--gnns", "gcn_res64_s02", "--graph-stats", stats]
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    subprocess.run([*cmd, "--split", "validation"], check=True)
    assert "584 APK validation" in (tmp_path / "DETECTOR_COST.md").read_text()
