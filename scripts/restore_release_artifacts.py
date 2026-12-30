#!/usr/bin/env python3
"""Rebuild the ORICO artifact tree from the GitHub releases and verify every SHA-256.

Needs the GitHub CLI (`gh auth login`), or assets already downloaded into --assets.
Use --match to restore only paths that match a regular expression.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import zstandard

REPO = "nanad017/NT522.R11.ANTT_AI"
CHECKPOINTS = "checkpoints-2026-12-20"
ARTIFACTS = "artifacts-2026-12-30"
MANIFEST = "ARTIFACT_MANIFEST.csv"
DATASET = "dataset.tar.gz"
DATASET_MD5 = "69d671e3fd83176fd81d5aa5e29d623c"


def fetch(name: str, tag: str, folder: Path) -> Path:
    target = folder / name
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        command = ["gh", "release", "download", tag, "-R", REPO, "-p", name, "-D", str(folder)]
        subprocess.run(command, check=True)
    return target


def sums(assets: Path) -> dict[str, str]:
    path = fetch("ARTIFACT_SHA256SUMS.txt", ARTIFACTS, assets)
    pairs = (line.split(None, 1) for line in path.read_text().splitlines())
    return {name.strip(): digest for digest, name in pairs}


def write(source, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    sha, partial = hashlib.sha256(), target.with_name(target.name + ".part")
    with partial.open("wb") as handle:
        while chunk := source.read(8 << 20):
            sha.update(chunk)
            handle.write(chunk)
    if sha.hexdigest() != expected:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch: {target}")
    partial.replace(target)


def restore_dataset(root: Path, assets: Path, keep: bool) -> None:
    known = sums(assets)
    names = sorted(name for name in known if name.startswith(DATASET + ".part-"))
    archive, md5 = root / DATASET, hashlib.md5()
    root.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as output:
        for name in names:
            part = fetch(name, ARTIFACTS, assets)
            sha = hashlib.sha256()
            with part.open("rb") as handle:
                while chunk := handle.read(8 << 20):
                    sha.update(chunk)
                    md5.update(chunk)
                    output.write(chunk)
            if sha.hexdigest() != known[name]:
                raise ValueError(f"SHA-256 mismatch: {name}")
            if not keep:
                part.unlink()
    if md5.hexdigest() != DATASET_MD5:
        raise ValueError("dataset.tar.gz differs from the verified archive")
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(root), "--no-same-owner"], check=True)
    print("DATASET_OK", root / "ml-fcg-by-split", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="destination, equivalent to ORICO/apkdetect")
    parser.add_argument("--assets", type=Path, help="download folder, default <root>/.assets")
    parser.add_argument("--match", default="", help="regular expression on manifest paths")
    parser.add_argument("--dataset", action="store_true", help="also restore ml-fcg-by-split")
    parser.add_argument("--dataset-only", action="store_true")
    parser.add_argument("--keep-assets", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    assets = (args.assets or root / ".assets").resolve()
    if args.dataset or args.dataset_only:
        restore_dataset(root, assets, args.keep_assets)
    if args.dataset_only:
        return
    wanted = defaultdict(lambda: defaultdict(list))
    with fetch(MANIFEST, ARTIFACTS, assets).open(newline="") as handle:
        for row in csv.DictReader(handle):
            target = (root / row["path"]).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe path: {row['path']}")
            if re.search(args.match, row["path"]):
                wanted[row["asset"]][row["member"]].append((target, row["sha256"]))
    total = 0
    for asset, members in sorted(wanted.items()):
        is_zip = asset.endswith(".zip")
        path = fetch(asset, CHECKPOINTS if is_zip else ARTIFACTS, assets)
        done = set()
        if is_zip:
            with zipfile.ZipFile(path) as archive:
                for member, targets in members.items():
                    for target, digest in targets:
                        with archive.open(member) as source:
                            write(source, target, digest)
                    done.add(member)
        else:
            with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                with tarfile.open(fileobj=stream, mode="r|") as archive:
                    for item in archive:
                        if item.name not in members:
                            continue
                        [(target, digest)] = members[item.name]
                        write(archive.extractfile(item), target, digest)
                        done.add(item.name)
        if missing := members.keys() - done:
            raise ValueError(f"{asset} lacks {len(missing)} members")
        total += sum(map(len, members.values()))
        print("RESTORED", asset, sum(map(len, members.values())), flush=True)
        if not args.keep_assets:
            path.unlink()
    print("RESTORE_OK", total, flush=True)


if __name__ == "__main__":
    main()
