"""Lossless compact cache of the FCG view for fast multi-epoch GNN training.

Reading the processed dataset costs ~7-9 CPU-minutes per training epoch (zlib-compressed
``graph.npz`` per APK, ~250 M train nodes), which dominated Kaggle T4 epochs. This cache is
built once (a Kaggle CPU kernel), attached read-only to every training kernel and read with
``np.memmap``; batches are decoded on the GPU.

Encoding (every value is reproduced bit-exactly, checked by ``verify_cache``):

- Node features are ``log1p(count)`` stored as float32. Counts reach 87,870 (beyond uint16), but
  only a few thousand distinct counts occur, so each value is stored as a uint16 code into a
  global table of counts and decoded with ``LUT[code] = np.float32(np.log1p(count))``.
  * 15 binary columns (node type, missing code, security concepts) -> bit field ``flags`` (uint16);
  * structure columns -> ``struct`` codes (uint16, [N, 3]);
  * 256 opcode columns, ~5 non-zeros per node -> per-node count ``op_n`` (uint16) and entries
    ``op_col`` (uint8, opcode index) + ``op_cnt`` (uint16 code).
- ``edge_index`` as int32 [2, E] local to the graph; ``edge_attr`` rows replaced by a uint16 code
  into a global codebook (a few hundred distinct rows).

Graph order inside a split matches ``CatalogGraphDataset`` (sorted by ``apk_sha256``).
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..contracts import ContractError
from .graph import DynamicGraphBatchSampler, load_graph

FORMAT = "apkdetect-fcg-cache-v1"
SPLITS = ("train", "validation", "test")
NODE_FILES = ("flags", "struct", "op_n")
ENTRY_FILES = ("op_col", "op_cnt")
EDGE_FILES = ("edge_index", "edge_code")


def _schema(feature_names: list[str]) -> dict[str, list[int]]:
    opcode = [i for i, n in enumerate(feature_names) if n.startswith("opcode.")]
    struct = [i for i, n in enumerate(feature_names) if n.startswith("structure.")]
    binary = [i for i in range(len(feature_names)) if i not in set(opcode) | set(struct)]
    if len(binary) > 16 or len(opcode) > 256:
        raise ContractError("feature layout does not fit the cache encoding")
    return {"binary": binary, "struct": struct, "opcode": opcode}


def _counts(values: np.ndarray, where: str) -> np.ndarray:
    """Invert float32(log1p(count)) exactly, or fail loudly."""
    counts = np.rint(np.expm1(values.astype(np.float64))).astype(np.int64)
    if (counts < 0).any() or not np.array_equal(np.log1p(counts).astype(np.float32), values):
        raise ContractError(f"{where}: values are not float32(log1p(int)); cache would be lossy")
    return counts


def _encode_graph(task: tuple[dict[str, Any], dict[str, list[int]]]) -> dict[str, Any]:
    row, schema = task
    graph = load_graph(row, "fcg")
    x = graph.x.numpy()
    sha = row["apk_sha256"]
    binary = x[:, schema["binary"]]
    if not np.isin(binary, (0.0, 1.0)).all():
        raise ContractError(f"{sha}: binary feature columns hold non-binary values")
    flags = (binary.astype(np.uint16) << np.arange(binary.shape[1], dtype=np.uint16)).sum(1, dtype=np.uint16)
    struct = _counts(x[:, schema["struct"]], f"{sha} structure")
    op = x[:, schema["opcode"]]
    node_ids, op_cols = np.nonzero(op)
    op_cnt = _counts(op[node_ids, op_cols], f"{sha} opcode")
    edge_attr = graph.edge_attr.numpy() if getattr(graph, "edge_attr", None) is not None else None
    if edge_attr is None:
        raise ContractError(f"{sha}: FCG without edge_attr")
    uniq, inverse = np.unique(edge_attr, axis=0, return_inverse=True)
    return {
        "apk_sha256": sha,
        "label": int(row["label"]),
        "year": int(row["year"]),
        "nodes": int(x.shape[0]),
        "edges": int(graph.edge_index.shape[1]),
        "flags": flags,
        "struct": struct,
        "op_n": np.bincount(node_ids, minlength=x.shape[0]).astype(np.uint16),
        "op_col": op_cols.astype(np.uint8),
        "op_cnt": op_cnt,
        "edge_index": graph.edge_index.numpy().astype(np.int32),
        "edge_uniq": uniq.astype(np.float32),
        "edge_inverse": inverse.reshape(-1),
        "feature_names": list(graph.feature_names),
        "edge_feature_names": list(graph.edge_feature_names),
    }


def build_cache(
    catalog_rows: list[dict[str, Any]],
    out: str | Path,
    *,
    workers: int = 4,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode every split once; returns the written ``meta.json`` content."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    first = load_graph(next(r for r in catalog_rows if r.get("fcg_path")), "fcg")
    feature_names = list(first.feature_names)
    edge_feature_names = list(first.edge_feature_names)
    schema = _schema(feature_names)
    value_codes: dict[int, int] = {}
    value_counts: list[int] = []
    codebook: dict[bytes, int] = {}
    codebook_rows: list[np.ndarray] = []
    splits_meta: dict[str, Any] = {}
    with ProcessPoolExecutor(workers) as pool:
        for split in SPLITS:
            rows = sorted(
                (r for r in catalog_rows if r["split"] == split and r.get("fcg_path")),
                key=lambda r: r["apk_sha256"],
            )
            sdir = out / split
            sdir.mkdir(exist_ok=True)
            handles = {name: open(sdir / f"{name}.bin", "wb") for name in (*NODE_FILES, *ENTRY_FILES, *EDGE_FILES)}
            table: list[dict[str, Any]] = []
            node_off = edge_off = entry_off = 0
            for enc in pool.map(_encode_graph, ((r, schema) for r in rows), chunksize=4):
                if enc["feature_names"] != feature_names or enc["edge_feature_names"] != edge_feature_names:
                    raise ContractError(f"{enc['apk_sha256']}: feature schema differs from the first graph")
                seen = np.unique(np.concatenate((enc["struct"].ravel(), enc["op_cnt"])))
                for c in seen.tolist():
                    if c not in value_codes:
                        value_codes[c] = len(value_counts)
                        value_counts.append(c)
                if len(value_counts) > np.iinfo(np.uint16).max:
                    raise ContractError("distinct feature counts exceed uint16 codes")
                lookup = np.asarray([value_codes[c] for c in seen.tolist()], dtype=np.uint16)

                def code(counts: np.ndarray) -> np.ndarray:
                    return lookup[np.searchsorted(seen, counts)] if counts.size else counts.astype(np.uint16)
                local_to_global = np.empty(len(enc["edge_uniq"]), dtype=np.uint16)
                for j, vec in enumerate(enc["edge_uniq"]):
                    key = vec.tobytes()
                    if key not in codebook:
                        codebook[key] = len(codebook_rows)
                        codebook_rows.append(vec)
                    local_to_global[j] = codebook[key]
                if len(codebook_rows) > np.iinfo(np.uint16).max:
                    raise ContractError("edge_attr codebook exceeds uint16")
                handles["flags"].write(enc["flags"].tobytes())
                handles["struct"].write(code(enc["struct"]).tobytes())
                handles["op_n"].write(enc["op_n"].tobytes())
                handles["op_col"].write(enc["op_col"].tobytes())
                handles["op_cnt"].write(code(enc["op_cnt"]).tobytes())
                handles["edge_index"].write(np.ascontiguousarray(enc["edge_index"].T).tobytes())
                handles["edge_code"].write(local_to_global[enc["edge_inverse"]].tobytes())
                table.append(
                    {
                        "apk_sha256": enc["apk_sha256"],
                        "label": enc["label"],
                        "year": enc["year"],
                        "nodes": enc["nodes"],
                        "edges": enc["edges"],
                        "entries": int(enc["op_col"].size),
                        "node_off": node_off,
                        "edge_off": edge_off,
                        "entry_off": entry_off,
                    }
                )
                node_off += enc["nodes"]
                edge_off += enc["edges"]
                entry_off += int(enc["op_col"].size)
            for handle in handles.values():
                handle.close()
            pq.write_table(pa.Table.from_pylist(table), sdir / "graphs.parquet")
            splits_meta[split] = {"graphs": len(table), "nodes": node_off, "edges": edge_off, "entries": entry_off}
            print(f"[cache] {split}: {splits_meta[split]} ({time.perf_counter() - started:.0f}s)", flush=True)
    np.save(out / "edge_codebook.npy", np.stack(codebook_rows).astype(np.float32))
    np.save(out / "value_counts.npy", np.asarray(value_counts, dtype=np.int64))
    meta = {
        "format": FORMAT,
        "view": "fcg",
        "feature_names": feature_names,
        "edge_feature_names": edge_feature_names,
        "schema": schema,
        "value_codes": len(value_counts),
        "max_count": int(max(value_counts, default=0)),
        "edge_codebook_rows": len(codebook_rows),
        "splits": splits_meta,
        "build_seconds": time.perf_counter() - started,
        "provenance": provenance or {},
        "files_sha256": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.suffix in {".parquet", ".npy"}
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


class GraphCache:
    """Memory-mapped reader for one split; ``assemble`` returns a decoded batch."""

    def __init__(self, root: str | Path, split: str) -> None:
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        if self.meta.get("format") != FORMAT:
            raise ContractError(f"unsupported graph cache format in {root}")
        self.split = split
        sdir = self.root / split
        self.table = pq.read_table(sdir / "graphs.parquet").to_pandas()
        n, e, k = (self.meta["splits"][split][key] for key in ("nodes", "edges", "entries"))

        def mm(name: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
            if int(np.prod(shape)) == 0:
                return np.zeros(shape, dtype=dtype)
            return np.memmap(sdir / f"{name}.bin", dtype=dtype, mode="r", shape=shape)

        self.flags = mm("flags", np.uint16, (n,))
        self.struct = mm("struct", np.uint16, (n, len(self.meta["schema"]["struct"])))
        self.op_n = mm("op_n", np.uint16, (n,))
        self.op_col = mm("op_col", np.uint8, (k,))
        self.op_cnt = mm("op_cnt", np.uint16, (k,))
        self.edge_index = mm("edge_index", np.int32, (e, 2))
        self.edge_code = mm("edge_code", np.uint16, (e,))
        self.codebook = np.load(self.root / "edge_codebook.npy")
        self.lut = np.log1p(np.load(self.root / "value_counts.npy")).astype(np.float32)
        schema = self.meta["schema"]
        self.binary_cols = np.asarray(schema["binary"], dtype=np.int64)
        self.struct_cols = np.asarray(schema["struct"], dtype=np.int64)
        self.opcode_cols = np.asarray(schema["opcode"], dtype=np.int64)
        self.width = len(self.meta["feature_names"])
        self.sizes = list(zip(self.table.nodes.tolist(), self.table.edges.tolist(), strict=True))

    def __len__(self) -> int:
        return len(self.table)

    def batches(self, max_nodes: int, max_edges: int, shuffle: bool, seed: int) -> Iterator[list[int]]:
        return iter(DynamicGraphBatchSampler(self.sizes, max_nodes, max_edges, shuffle=shuffle, seed=seed))

    def gather(self, indices: list[int]) -> dict[str, np.ndarray]:
        """CPU part: slice the memmaps for a batch (compact integer arrays only)."""
        t = self.table
        parts: dict[str, list[np.ndarray]] = {k: [] for k in ("flags", "struct", "op_n", "op_col", "op_cnt", "ei", "ec", "batch")}
        node_base = 0
        for b, i in enumerate(indices):
            n0, n = int(t.node_off.iat[i]), int(t.nodes.iat[i])
            e0, e = int(t.edge_off.iat[i]), int(t.edges.iat[i])
            k0, k = int(t.entry_off.iat[i]), int(t.entries.iat[i])
            parts["flags"].append(self.flags[n0 : n0 + n])
            parts["struct"].append(self.struct[n0 : n0 + n])
            parts["op_n"].append(self.op_n[n0 : n0 + n])
            parts["op_col"].append(self.op_col[k0 : k0 + k])
            parts["op_cnt"].append(self.op_cnt[k0 : k0 + k])
            parts["ei"].append(np.asarray(self.edge_index[e0 : e0 + e], dtype=np.int64) + node_base)
            parts["ec"].append(self.edge_code[e0 : e0 + e])
            parts["batch"].append(np.full(n, b, dtype=np.int64))
            node_base += n
        out = {k: np.concatenate(v) for k, v in parts.items()}
        out["y"] = t.label.to_numpy()[indices].astype(np.float32)
        out["index"] = np.asarray(indices, dtype=np.int64)
        return out

    def to_tensors(self, raw: dict[str, np.ndarray], device: Any) -> dict[str, Any]:
        """GPU part: decode the compact arrays into x [N, F], edge_index, edge_attr."""
        import torch

        dev = torch.device(device)
        lut = self._dev(dev, "lut", self.lut)
        n = raw["flags"].shape[0]
        x = torch.zeros((n, self.width), dtype=torch.float32, device=dev)
        flags = torch.from_numpy(raw["flags"].astype(np.int32)).to(dev, non_blocking=True)
        bits = (flags.unsqueeze(1) >> torch.arange(len(self.binary_cols), device=dev)) & 1
        x[:, self._dev(dev, "bcols", self.binary_cols)] = bits.to(torch.float32)
        struct = torch.from_numpy(raw["struct"].astype(np.int64)).to(dev, non_blocking=True)
        x[:, self._dev(dev, "scols", self.struct_cols)] = lut[struct]
        op_n = torch.from_numpy(raw["op_n"].astype(np.int64)).to(dev, non_blocking=True)
        rows = torch.repeat_interleave(torch.arange(n, device=dev), op_n)
        cols = self._dev(dev, "ocols", self.opcode_cols)[torch.from_numpy(raw["op_col"].astype(np.int64)).to(dev)]
        x[rows, cols] = lut[torch.from_numpy(raw["op_cnt"].astype(np.int64)).to(dev)]
        edge_index = torch.from_numpy(raw["ei"]).to(dev, non_blocking=True).t().contiguous()
        codebook = self._dev(dev, "codebook", self.codebook)
        edge_attr = codebook[torch.from_numpy(raw["ec"].astype(np.int64)).to(dev)]
        return {
            "x": x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "batch": torch.from_numpy(raw["batch"]).to(dev, non_blocking=True),
            "y": torch.from_numpy(raw["y"]).to(dev),
            "index": raw["index"],
        }

    def _dev(self, dev: Any, name: str, array: np.ndarray):
        import torch

        cache = self.__dict__.setdefault("_on_device", {})
        key = (str(dev), name)
        if key not in cache:
            cache[key] = torch.from_numpy(np.ascontiguousarray(array)).to(dev)
        return cache[key]


def verify_cache(root: str | Path, catalog_rows: list[dict[str, Any]], per_split: int = 20, seed: int = 0) -> dict[str, int]:
    """Decode random graphs and compare bit-exactly against ``load_graph``."""
    by_sha = {r["apk_sha256"]: r for r in catalog_rows}
    checked: dict[str, int] = {}
    rng = np.random.default_rng(seed)
    for split in SPLITS:
        cache = GraphCache(root, split)
        picks = rng.choice(len(cache), size=min(per_split, len(cache)), replace=False)
        for i in sorted(int(p) for p in picks):
            dec = cache.to_tensors(cache.gather([i]), "cpu")
            ref = load_graph(by_sha[cache.table.apk_sha256.iat[i]], "fcg")
            same = (
                np.array_equal(dec["x"].numpy(), ref.x.numpy())
                and np.array_equal(dec["edge_index"].numpy(), ref.edge_index.numpy())
                and np.array_equal(dec["edge_attr"].numpy(), ref.edge_attr.numpy())
                and float(dec["y"][0]) == float(ref.y[0])
            )
            if not same:
                raise ContractError(f"cache mismatch for {cache.table.apk_sha256.iat[i]} ({split})")
        checked[split] = len(picks)
    return checked
