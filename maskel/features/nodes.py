"""Per-node features: every graph voxel with its scaled position and degree."""

from __future__ import annotations

import numpy as np
from skan import Skeleton

from maskel.io.voxels import LabelVoxels


def extract_node_features(
    graph: Skeleton,
    part: LabelVoxels,
    spacing: tuple[float, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Coordinates, spacing-scaled coordinates, radius, label and degree of every voxel of *graph*."""
    scale = np.ones(part.coords.shape[1]) if spacing is None else np.asarray(spacing)
    return {
        "coords": part.coords,
        "coords_scaled": part.coords * scale,
        "radius": part.radius,
        "label": np.full(len(part.coords), part.label, np.int64),
        "degree": np.asarray(graph.degrees, np.int64),
    }
