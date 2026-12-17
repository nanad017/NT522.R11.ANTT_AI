"""Stage only the three missing validation reports from Cedar Brook."""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from stage_xai_rescore import _code_overlay

HOOK = '''        from replay import validation_batch, replay_scorer, pd
        from android_models.xai.tier1_concepts import _score_matches
        if args.split != "validation" or mask_batch != 1 or use_edge_attr:
            raise ValueError("Replay requires validation GCN and one mask per forward")
        single = scorer(frozenset())
        replay_info = None
        if not _score_matches(single, expected_raw, calibrator):
            batch, position, _, saved_score = validation_batch(
                args.data, run_dir, sha, pd.read_parquet(Path(__file__).with_name("stats.parquet")),
                args.device, metadata)
            if saved_score != expected_raw or not np.isfinite(single) or (
                (single >= calibrator.raw_threshold) != (expected_raw >= calibrator.raw_threshold)
            ):
                raise ValueError(f"Decision mismatch for {sha}")
            scorer = replay_scorer(model, batch, position, all_graph_sec)
            replay_info = dict(single=single, position=position, size=batch.num_graphs)
        else:
            masked = scorer
            scorer = lambda mask: masked(mask) if mask else single
'''


def stage(root):
    old = root / "recovery2"
    new = root / "recovery3"
    new.mkdir(exist_ok=True)
    verified = pd.read_csv(root / "recovery2-audit.partial.csv")
    missing = {(s, e) for s in (13, 42, 2026) for e in range(1, 16)} | {(2026, 16)}
    missing -= set(zip(verified.seed, verified.epoch))
    if missing != {(2026, 13), (2026, 15), (2026, 16)}:
        raise ValueError(missing)
    meta = json.loads((old / "kernel-metadata.json").read_text())
    meta.update(id="buidinh0303/apkdetect-recall-river-pine", title="APKDetect Recall River Pine")
    nb = json.loads((old / "run.ipynb").read_text())
    encoded, digest = _code_overlay(old / "run.ipynb")
    with ZipFile(io.BytesIO(base64.b64decode(encoded))) as archive:
        code = archive.read("scripts/explain_v2.py").decode()
    for anchor, insert in [
        ("        tier1 = evaluate_tier1_concepts(", HOOK),
        ("        tier2 = (", '        if replay_info:\n            tier1["batch_replay"] = replay_info\n'),
    ]:
        if code.count(anchor) != 1:
            raise ValueError(anchor)
        code = code.replace(anchor, insert + anchor)
    helper = Path(__file__).with_name("probe_validation_batch.py").read_text()
    patch = {"replay.py": helper, "explain_v2.py": code}
    for name, content in patch.items():
        compile(content, name, "exec")
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in patch.items()}
    last = nb["cells"][-1]
    run = "".join(last["source"])
    run = run[:run.index("jobs=")] + 'jobs=["gcn_s035_sqrt_memory:2026:13", "gcn_s035_sqrt_memory:2026:15"],\n' + run[run.index("                  final_validation="):]
    run = run.replace('(work / "provenance.json")', f'''provenance["replay_scripts"] = {hashes!r}
for name, content in {patch!r}.items():
    (source / "scripts" / name).write_text(content)
shutil.copy(saved / "stats.parquet", source / "scripts")
(work / "provenance.json")''')
    if digest not in "".join(nb["cells"][1]["source"]):
        raise ValueError("Overlay mismatch")
    compile(run, "retry", "exec")
    last["source"] = run.splitlines(True)
    nb["cells"][0]["source"] = ["# APKDetect Recall River Pine — validation replay"]
    (new / "run.ipynb").write_text(json.dumps(nb))
    (new / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
