#!/usr/bin/env python3
"""Pack every ORICO artifact missing from the checkpoint release into verified tar.zst files.

Weights already published in the checkpoint release are referenced in the manifest
instead of being packed again. The processed dataset is published separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import zstandard

WEIGHTS = {".pt", ".safetensors", ".skops", ".ubj"}
RAW_LIMIT = 8_000_000_000
FIELDS = ["path", "size", "sha256", "asset", "member"]


def artifact_files(root: Path) -> list[Path]:
    """List files, leaving out the dataset that is published on its own."""
    found = []
    for folder, names, files in os.walk(root):
        if Path(folder) == root:
            names.remove("ml-fcg-by-split")
            files.remove("dataset.tar.gz")
        found += [Path(folder, name) for name in files]
    return sorted(found)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class HashingReader(io.RawIOBase):
    def __init__(self, handle):
        self.handle, self.sha = handle, hashlib.sha256()

    def readable(self):
        return True

    def read(self, size=-1):
        data = self.handle.read(size)
        self.sha.update(data)
        return data


def checkpoint_members(folder: Path) -> dict[str, tuple[str, str]]:
    found = {}
    for path in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith("SHA256SUMS.txt"):
                    for line in archive.read(name).decode().splitlines():
                        digest, member = line.split(None, 1)
                        found.setdefault(digest, (path.name, member.lstrip("*")))
    return found


def pack(job):
    root, out, name, paths = job
    target, rows = out / name, []
    params = zstandard.ZstdCompressionParameters.from_level(
        10, window_log=27, enable_ldm=True, threads=4
    )
    with target.open("wb") as raw:
        with zstandard.ZstdCompressor(compression_params=params).stream_writer(raw) as stream:
            with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for path in paths:
                    relative = path.relative_to(root).as_posix()
                    info = tar.gettarinfo(path, arcname=relative)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    with path.open("rb") as handle:
                        reader = HashingReader(handle)
                        tar.addfile(info, reader)
                    rows.append([relative, info.size, reader.sha.hexdigest(), name, relative])
    expected = {row[0]: row[2] for row in rows}
    with target.open("rb") as raw:
        with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for member in tar:
                    digest = hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
                    if expected.pop(member.name) != digest:
                        raise ValueError(f"Readback mismatch: {name}:{member.name}")
    if expected:
        raise ValueError(f"{name} is missing {len(expected)} members")
    print("PACKED", name, len(rows), target.stat().st_size, flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="artifact root, for example ORICO/apkdetect")
    parser.add_argument("checkpoint_zips", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    published = checkpoint_members(args.checkpoint_zips)
    rows, groups = [], defaultdict(list)
    files = artifact_files(root)
    weights = [path for path in files if path.suffix in WEIGHTS]
    with ThreadPoolExecutor(4) as pool:
        digests = dict(zip(weights, pool.map(file_sha256, weights), strict=True))
    print("FILES", len(files), "WEIGHTS", len(weights), flush=True)
    for path in files:
        relative = path.relative_to(root)
        if digest := digests.get(path):
            if digest in published:
                rows.append([relative.as_posix(), path.stat().st_size, digest, *published[digest]])
                continue
        if relative.parts[:2] == ("kaggle", "xai-v2-collected") and len(relative.parts) > 3:
            groups["collected-" + re.split(r"[-_]", relative.parts[2])[0]].append(path)
        else:
            groups["workspace"].append(path)
    small = [k for k, v in groups.items() if sum(p.stat().st_size for p in v) < 300_000_000]
    for key in small:
        if key != "workspace":
            groups["collected-other"] += groups.pop(key)
    jobs = []
    for key, paths in sorted(groups.items()):
        chunks, size = [[]], 0
        for path in paths:
            if size + path.stat().st_size > RAW_LIMIT:
                chunks.append([])
                size = 0
            chunks[-1].append(path)
            size += path.stat().st_size
        for index, chunk in enumerate(chunks, 1):
            suffix = f"-{index:02d}" if len(chunks) > 1 else ""
            jobs.append((root, args.out, f"{key}{suffix}.tar.zst", chunk))
    print("JOBS", len(jobs), "referenced weights", len(rows), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(pack, jobs):
            rows += result
    with (args.out / "ARTIFACT_MANIFEST.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(rows))
    print("MANIFEST_OK", len(rows), flush=True)


if __name__ == "__main__":
    main()
