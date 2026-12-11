"""Morphological preprocessing of a binary mask before thinning."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from maskel.config import PreprocessingConfig
from maskel.utils.arrays import _label_compact


def preprocess_binary(
    binary: np.ndarray,
    *,
    opening_radius: int = 0,
    closing_radius: int = 0,
    fill_holes: bool = False,
    max_hole_size: int = 0,
) -> np.ndarray:
    """Fill holes (of at most *max_hole_size* voxels, 0 = any), open and close *binary*."""
    dtype = binary.dtype
    result = binary
    if fill_holes:
        filled = ndi.binary_fill_holes(result)
        if max_hole_size > 0:
            _keep_small_holes(filled, filled > result, max_hole_size)
        result = filled
    if opening_radius > 0:
        result = _ball_morphology(result, opening_radius, "opening")
    if closing_radius > 0:
        result = _ball_morphology(result, closing_radius, "closing")
    return result.astype(dtype, copy=False)


def _keep_small_holes(filled: np.ndarray, holes: np.ndarray, max_size: int) -> None:
    """Empty again every hole in *filled* of more than *max_size* voxels."""
    if not holes.any():
        return
    labels, _ = _label_compact(holes)
    big = np.bincount(labels.ravel()) > max_size
    big[0] = False
    filled[big[labels]] = False


def _ball_morphology(binary: np.ndarray, radius: int, op: str) -> np.ndarray:
    """Binary opening or closing with a Euclidean ball of *radius*."""
    footprint = _ball_footprint(binary.ndim, radius)
    padded = np.pad(binary.astype(bool, copy=False), radius, mode="edge")
    if op == "opening":
        padded = ndi.binary_erosion(padded, structure=footprint)
        padded = ndi.binary_dilation(padded, structure=footprint)
    elif op == "closing":
        padded = ndi.binary_dilation(padded, structure=footprint)
        padded = ndi.binary_erosion(padded, structure=footprint)
    else:
        raise ValueError(f"op must be 'opening' or 'closing', got {op!r}")
    return padded[(slice(radius, -radius),) * binary.ndim]


def _ball_footprint(ndim: int, radius: int) -> np.ndarray:
    """Euclidean ball of *radius* in *ndim* dimensions - the same voxels as
    ``skimage.morphology.ball`` (3D) / ``disk`` (2D), without needing
    scikit-image at runtime."""
    grid = np.ogrid[(slice(-radius, radius + 1),) * ndim]
    return sum(g**2 for g in grid) <= radius**2


def crop_pad(preprocessing: PreprocessingConfig) -> int:
    """Background voxels kept around each label's bounding box: 1 plus the ball steps' reach."""
    return 1 + 2 * preprocessing.opening_radius + 2 * preprocessing.closing_radius


def preprocessing_margin(
    preprocessing: PreprocessingConfig, ndim: int
) -> tuple[int, ...]:
    """Voxels per axis by which preprocessing near a block edge can differ from the whole image."""
    return (2 * preprocessing.opening_radius + 2 * preprocessing.closing_radius,) * ndim
