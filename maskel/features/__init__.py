"""Stage 3: features of every label's skeleton graph."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from pandas import DataFrame
from skan import Skeleton, summarize

from maskel.config import FeatureConfig
from maskel.features.fractal import fractal_dimension
from maskel.features.longest_path import longest_shortest_path
from maskel.features.nodes import extract_node_features
from maskel.features.radii import (
    aggregate_segment_stats,
    per_segment_radii,
    radius_stats,
)
from maskel.features.summary import (
    _EMPTY_FEATURES,
    compute_tortuosity,
    extract_summary_features,
)
from maskel.graph import build_graph
from maskel.io.voxels import LabelVoxels, VoxelList

__all__ = [
    "_EMPTY_FEATURES",
    "LabelFeatures",
    "analyze",
    "compute_tortuosity",
    "extract_node_features",
    "extract_summary_features",
    "fractal_dimension",
]

# Columns of the branch table, in order: identity, position, geometry,
# radius, intensity. Radius and intensity columns are always written, NaN
# when not measured, so tables with and without them can be combined.
_BRANCH_ID_COLUMNS = (
    "object_id",
    "skeleton-id",
    "node-id-src",
    "node-id-dst",
)
# Branch end points: voxel indices in the full image, then physical (with spacing)
_BRANCH_COORD_PREFIXES = (
    "image-coord-src-",
    "image-coord-dst-",
    "coord-src-",
    "coord-dst-",
)
_RADIUS_COLUMNS = (
    "mean_radius",
    "std_radius",
    "min_radius",
    "max_radius",
    "volume",
    "surface_area",
)
_INTENSITY_COLUMNS = ("mean_intensity", "std_intensity")
_BRANCH_COLUMNS = (
    *_BRANCH_ID_COLUMNS,
    "branch-type",
    "branch-distance",
    "euclidean-distance",
    "tortuosity",
    "straightness",
    *_RADIUS_COLUMNS,
    *_INTENSITY_COLUMNS,
)


def _branch_columns(table: DataFrame) -> list[str]:
    """The branch table's columns: ids, end-point coordinates, then the rest."""
    ndim = sum(c.startswith("image-coord-src-") for c in table)
    coords = [f"{p}{i}" for p in _BRANCH_COORD_PREFIXES for i in range(ndim)]
    rest = [c for c in _BRANCH_COLUMNS if c not in _BRANCH_ID_COLUMNS]
    return [*_BRANCH_ID_COLUMNS, *coords, *rest]


@dataclass
class LabelFeatures:
    """Graph, branch table, feature records and node arrays of one label."""

    object_id: int
    graph: Skeleton
    branch_data: DataFrame
    radius: np.ndarray | None
    summary: dict[str, float]
    branch_records: list[dict[str, object]]
    nodes: dict[str, np.ndarray] | None
    # Voxel coordinates of the longest shortest path, if it was measured
    longest_path: np.ndarray | None = None


def analyze(
    voxels: VoxelList,
    features: FeatureConfig,
    *,
    summary: bool = True,
    branches: bool = False,
    nodes: bool = False,
    intensity: np.ndarray | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Iterator[LabelFeatures]:
    """Features of every label of *voxels* that has a graph, with the summary, branch records and nodes requested.

    *intensity*, an image of the mask's shape, adds the mean and standard
    deviation of its values along every branch and every label's skeleton.
    *progress(done, total)* is called after every label.
    """
    spacing = voxels.spacing
    if intensity is not None:
        intensity = np.asarray(intensity)
        if intensity.shape != tuple(voxels.shape):
            raise ValueError(
                f"The intensity image has shape {intensity.shape}, "
                f"but the mask has shape {tuple(voxels.shape)}."
            )
    include_fractal = features.fractal_dimension
    if include_fractal and spacing is not None and len(set(spacing)) > 1:
        print(
            "Warning: fractal_dimension is invalid for anisotropic "
            f"spacing {spacing}; forcing it to 0.0.",
            file=sys.stderr,
        )
        include_fractal = False

    total = len(voxels.labels)
    for done, part in enumerate(voxels, 1):
        graph = build_graph(part.coords, voxels.shape, spacing)
        if graph is not None:
            yield _analyze_label(
                part,
                graph,
                spacing,
                features,
                include_fractal,
                summary=summary,
                branches=branches,
                nodes=nodes,
                intensity=intensity,
            )
        if progress is not None:
            progress(done, total)


def _analyze_label(
    part: LabelVoxels,
    graph: Skeleton,
    spacing: tuple[float, ...] | None,
    features: FeatureConfig,
    include_fractal: bool,
    *,
    summary: bool,
    branches: bool,
    nodes: bool,
    intensity: np.ndarray | None = None,
) -> LabelFeatures:
    """Features of one label's graph."""
    radius = part.radius if features.radius_features else None
    branch_data = summarize(graph, separator="-")
    # skan's pixel values are those of the skeleton image: always 1 here
    branch_data = branch_data.drop(
        columns=["mean-pixel-value", "stdev-pixel-value"], errors="ignore"
    )

    stats = None
    if radius is not None:
        stats = radius_stats(radius)
        if not branch_data.empty:
            for key, values in per_segment_radii(graph, radius, spacing).items():
                branch_data[key] = values
            stats.update(aggregate_segment_stats(branch_data))

    intensity_stats = None
    if intensity is not None:
        values = intensity[tuple(np.asarray(part.coords).T)].astype(float)
        intensity_stats = {
            "mean_intensity": float(np.mean(values)) if values.size else float("nan"),
            "std_intensity": float(np.std(values)) if values.size else float("nan"),
        }
        if not branch_data.empty:
            for key, column in _branch_intensity(graph, intensity).items():
                branch_data[key] = column

    longest = None
    if features.longest_shortest_path:
        length, longest = longest_shortest_path(graph, branch_data)

    if not branch_data.empty:
        euclidean = branch_data["euclidean-distance"].to_numpy(dtype=float)
        branch_dist = branch_data["branch-distance"].to_numpy(dtype=float)
        branch_data["tortuosity"] = compute_tortuosity(branch_dist, euclidean)
        straightness = np.full_like(branch_dist, np.nan)
        valid = branch_dist > 0
        straightness[valid] = euclidean[valid] / branch_dist[valid]
        branch_data["straightness"] = straightness

    summary_row = {}
    if summary:
        summary_row = extract_summary_features(
            branch_data,
            mask_voxels=part.mask_voxels,
            crop_voxels=part.crop_voxels,
            fractal=fractal_dimension(part.coords) if include_fractal else (0.0, 0.0),
            radius_stats=stats,
            spacing=spacing,
            intensity_stats=intensity_stats,
            longest_shortest_path=length if longest is not None else float("nan"),
        )
        summary_row = {"object_id": part.label, **summary_row}

    branch_records = []
    if branches:
        table = branch_data.assign(object_id=part.label)
        columns = _branch_columns(table)
        table = table.reindex(columns=columns)  # unmeasured columns as NaN
        branch_records = table.to_dict(orient="records")

    node_arrays = extract_node_features(graph, part, spacing) if nodes else None

    return LabelFeatures(
        part.label,
        graph,
        branch_data,
        radius,
        summary_row,
        branch_records,
        node_arrays,
        longest,
    )


def _branch_intensity(graph: Skeleton, intensity: np.ndarray) -> dict[str, np.ndarray]:
    """Mean and standard deviation of *intensity* along every branch's voxels."""
    mean = np.full(graph.n_paths, np.nan)
    std = np.full(graph.n_paths, np.nan)
    for i in range(graph.n_paths):
        coords = np.asarray(graph.path_coordinates(i)).astype(np.intp)
        values = intensity[tuple(coords.T)].astype(float)
        if values.size:
            mean[i], std[i] = values.mean(), values.std()
    return {"mean_intensity": mean, "std_intensity": std}
