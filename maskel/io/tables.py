"""Writing feature tables (CSV), nodes (HDF5) and graphs (GraphML, pickle)."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from maskel.config import OutputConfig
from maskel.features import LabelFeatures
from maskel.io.graphml import write_graphml, write_networkx_pickle
from maskel.io.voxels import DECIMALS, VoxelList, write_nodes


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    """Write *rows* to a CSV with the union of their keys as columns in first-seen order and floats rounded; nothing if empty."""
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _rounded(v) for k, v in row.items()})


# What a feature that was not measured (NaN) is written as
NA = "NA"


def _rounded(value: object) -> object:
    """*value* as a plain Python value, rounded to `DECIMALS` places if it is a float, `NA` if NaN."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return NA if np.isnan(value) else round(value, DECIMALS)
    return value


def write_features(
    out_dir: Path,
    name: str,
    results: Iterable[LabelFeatures],
    output: OutputConfig,
    voxels: VoxelList,
) -> list[Path]:
    """Write every label's graphs as they come, then the summary and branch tables and the nodes; return the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    summary, branches, nodes = [], [], []
    for result in results:
        if result.summary:
            summary.append({"image": name, **result.summary})
        branches.extend(result.branch_records)
        if result.nodes is not None:
            nodes.append(result.nodes)
        graph_args = (result.graph, result.branch_data)
        graph_kwargs = {
            "summary_features": result.summary or None,
            "radius": result.radius,
        }
        if output.write_graphml:
            path = out_dir / f"{name}_{result.object_id}_graph.graphml"
            write_graphml(*graph_args, path, **graph_kwargs)
            written.append(path)
        if output.write_networkx_graph:
            path = out_dir / f"{name}_{result.object_id}_graph.pkl"
            write_networkx_pickle(*graph_args, path, **graph_kwargs)
            written.append(path)

    tables = [
        (output.write_summary_csv, "summary", summary),
        (output.write_branch_csv, "branches", branches),
    ]
    for enabled, table, rows in tables:
        path = out_dir / f"{name}_{table}.csv"
        if enabled and rows:
            write_csv(path, rows)
            written.append(path)
    if output.write_node_h5 and nodes:
        path = out_dir / f"{name}_nodes.h5"
        rounded = [
            {k: v.round(DECIMALS) if v.dtype.kind == "f" else v for k, v in n.items()}
            for n in nodes
        ]
        write_nodes(path, rounded, voxels.shape, voxels.spacing)
        written.append(path)
    return written
