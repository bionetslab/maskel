"""The longest shortest path of a label's skeleton graph (its graph diameter)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from pandas import DataFrame
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from skan import Skeleton


def longest_shortest_path(
    graph: Skeleton, branch_data: DataFrame
) -> tuple[float, np.ndarray]:
    """Length and voxel coordinates of the longest of all shortest paths between two nodes.

    The graph's nodes are the junctions and end points, its edges the
    branches, weighted by their length (``branch-distance``, physical if the
    graph has a spacing). Shortest paths are searched from every end point
    (from every node if there are none, as in a single cycle), so the result
    is exact, also for graphs with cycles. Returns ``(nan, empty)`` without
    branches.
    """
    ndim = graph.coordinates.shape[1]
    if branch_data.empty:
        return float("nan"), np.empty((0, ndim), np.intp)

    src = branch_data["node-id-src"].to_numpy(dtype=np.int64)
    dst = branch_data["node-id-dst"].to_numpy(dtype=np.int64)
    length = branch_data["branch-distance"].to_numpy(dtype=float)
    nodes, index = np.unique(np.concatenate((src, dst)), return_inverse=True)
    a, b = index[: len(src)], index[len(src) :]

    # Between two nodes, the shortest of their parallel branches counts
    best: dict[tuple[int, int], int] = {}
    for i, (u, v) in enumerate(zip(a, b, strict=True)):
        if u == v:
            continue  # a loop never lies on a shortest path
        key = (min(u, v), max(u, v))
        if key not in best or length[i] < length[best[key]]:
            best[key] = i
    if not best:
        return float("nan"), np.empty((0, ndim), np.intp)
    rows = np.array([k[0] for k in best])
    cols = np.array([k[1] for k in best])
    weights = length[list(best.values())]
    # Zero-length branches would vanish from a sparse matrix
    weights = np.maximum(weights, np.finfo(float).tiny)
    n = len(nodes)
    adjacency = sparse.coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()

    degree = np.bincount(np.concatenate((rows, cols)), minlength=n)
    starts = np.flatnonzero(degree == 1)
    if starts.size == 0:
        starts = np.arange(n)
    distances, predecessors = dijkstra(
        adjacency, directed=False, indices=starts, return_predecessors=True
    )
    distances[~np.isfinite(distances)] = -1
    row, end = np.unravel_index(int(np.argmax(distances)), distances.shape)
    total = float(distances[row, end])
    if total <= 0:
        return float("nan"), np.empty((0, ndim), np.intp)

    # Walk back from the far end, and join the branches' voxel paths
    path_nodes = [int(end)]
    while path_nodes[-1] != starts[row]:
        path_nodes.append(int(predecessors[row, path_nodes[-1]]))
    path_nodes.reverse()
    pieces = []
    for u, v in pairwise(path_nodes):
        branch = best[(min(u, v), max(u, v))]
        coords = np.asarray(graph.path_coordinates(branch)).astype(np.intp)
        if a[branch] != u:  # the branch runs from v to u
            coords = coords[::-1]
        pieces.append(coords if not pieces else coords[1:])
    return total, np.concatenate(pieces)
