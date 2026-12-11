"""Stage 1: mask -> voxel list, label by label."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from maskel.config import PreprocessingConfig
from maskel.io.voxels import VoxelList
from maskel.preprocessing import crop_pad, preprocess_binary
from maskel.radii import skeleton_radii
from maskel.thin import lee94_thin


def skeletonize(
    image,
    preprocessing: PreprocessingConfig,
    *,
    spacing: tuple[float, ...] | None = None,
) -> VoxelList:
    """Preprocess, thin and measure every label of *image*; a single label is renamed 1."""
    mask = np.asarray(image)
    # Integer labels are needed by find_objects and the label comparison
    if not np.issubdtype(mask.dtype, np.integer):
        mask = mask.astype(np.int64)
    ndim = mask.ndim
    pad = crop_pad(preprocessing)

    labels, mask_voxels, crop_voxels = [], [], []
    coords_parts, radius_parts, label_parts = [], [], []
    for index, box in enumerate(ndi.find_objects(mask)):
        if box is None:
            continue
        label = index + 1

        # Crop the label's bounding box, padded for preprocessing
        crop = tuple(
            slice(max(s.start - pad, 0), min(s.stop + pad, n))
            for s, n in zip(box, mask.shape, strict=True)
        )
        binary = preprocess_binary(
            (mask[crop] == label).astype(np.uint8),
            opening_radius=preprocessing.opening_radius,
            closing_radius=preprocessing.closing_radius,
            fill_holes=preprocessing.fill_holes,
            max_hole_size=preprocessing.max_hole_size,
        )
        labels.append(label)
        mask_voxels.append(int(np.count_nonzero(binary)))
        crop_voxels.append(binary.size)

        # Preprocessing may remove the label entirely: nothing to thin
        if not binary.any():
            continue

        # Thin the crop, measure each skeleton voxel's radius, store in image coordinates
        coords = np.argwhere(lee94_thin(binary))
        coords_parts.append(coords + [s.start for s in crop])
        radius_parts.append(skeleton_radii(binary, coords, spacing))
        label_parts.append(np.full(len(coords), label, np.int64))

    label_ids = np.array(labels, dtype=np.int64)
    label_column = np.concatenate([np.empty(0, np.int64)] + label_parts)
    if len(label_ids) == 1:
        label_ids[:] = 1
        label_column[:] = 1
    return VoxelList(
        shape=tuple(mask.shape),
        spacing=spacing,
        coords=np.concatenate([np.empty((0, ndim), np.int64)] + coords_parts).astype(
            np.int64
        ),
        radius=np.concatenate([np.empty(0)] + radius_parts),
        label=label_column,
        labels=label_ids,
        mask_voxels=np.array(mask_voxels, dtype=np.int64),
        crop_voxels=np.array(crop_voxels, dtype=np.int64),
    )
