"""Skeleton voxel coordinates -> skan graph, without building an image."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import sparse
from skan import Skeleton
from skan.csr import PathGraph, _mst_junctions


def build_graph(
    coords: np.ndarray,
    shape: tuple[int, ...],
    spacing: tuple[float, ...] | None = None,
) -> Skeleton | None:
    """skan graph of the voxels *coords* (sorted by position, so node i is coords[i]); None without edges."""
    ndim = len(shape)
    step = np.ones(ndim) if spacing is None else np.asarray(spacing, dtype=float)
    coords = np.asarray(coords, dtype=np.intp).reshape(-1, ndim)
    if len(coords) < 2:
        return None
    linear = np.ravel_multi_index(coords.T, shape)
    order = np.argsort(linear)
    linear, coords = linear[order], coords[order]
    index = pd.Index(linear)

    # The pixel graph skan.csr.pixel_graph would build from an image:
    # every pair of 26-adjacent voxels, weighted by their physical distance.
    # One pair: (v1 = start, v2 = end, length)
    # v1 and v2 encoded via linear index
    start, end, lengths = [], [], []

    # Iterate over neighborhood of voxel
    for offset in itertools.product((-1, 0, 1), repeat=ndim):
        # Skip voxel itself at offset (0,0,0)
        if not any(offset):
            continue

        # For all skeleton voxels at the same time: look at neighbor in given direction
        neighbors = coords + offset

        # Check that neighbor still inside
        inside = np.all((neighbors >= 0) & (neighbors < shape), axis=1)

        # Get linear index for neighbor
        neighbor_linear = np.ravel_multi_index(neighbors[inside].T, shape)

        # Node index of each neighbor, -1 if it is not a skeleton voxel
        found = index.get_indexer(neighbor_linear)
        hit = found >= 0

        # For each pair skeleton_voxel, neighbor_voxel where neighbor is also skeleton, add
        #   start, end, length
        start.append(np.flatnonzero(inside)[hit])
        end.append(found[hit])
        length = np.sqrt(np.sum((np.asarray(offset) * step) ** 2))
        lengths.append(np.full(int(hit.sum()), length))

    # Parse as skan object
    n = linear.size
    adjacency = sparse.coo_matrix(
        (np.concatenate(lengths), (np.concatenate(start), np.concatenate(end))),
        shape=(n, n),
    ).tocsr()
    if adjacency.nnz == 0:
        return None
    # skan's next step after the pixel graph: clusters of adjacent junction
    # voxels are replaced by their minimum spanning tree.
    adjacency = _mst_junctions(adjacency)

    path_graph = PathGraph.from_graph(
        adj=adjacency,
        node_coordinates=coords,
        node_values=np.ones(n, dtype=np.float64),
        spacing=step,
    )
    graph = Skeleton.from_path_graph(path_graph)
    graph.skeleton_shape = tuple(shape)
    graph.skeleton_dtype = np.dtype(np.uint8)
    return graph
