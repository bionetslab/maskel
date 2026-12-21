import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from maskel.config import (
    FeatureConfig,
    OutputConfig,
    PipelineConfig,
    PostprocessingConfig,
    PreprocessingConfig,
)
from maskel.features import analyze
from maskel.io.voxels import read_voxels
from maskel.pipeline import run
from maskel.postprocessing import postprocess
from maskel.skeletonize import skeletonize


def _blobs(shape, seed=0, threshold=0.55):
    rng = np.random.default_rng(seed)
    return (ndi.gaussian_filter(rng.random(shape), 2) > threshold).astype(np.uint8)


def _instances(shape, seed=0, threshold=0.55):
    labels, _ = ndi.label(_blobs(shape, seed, threshold))
    return labels.astype(np.uint16) * 3  # label values need not be consecutive


class TestSkeletonize:
    def test_binary_mask_is_one_label(self):
        voxels = skeletonize(_blobs((40, 40)) * 255, PreprocessingConfig())
        assert voxels.labels.tolist() == [1]
        assert (voxels.label == 1).all()
        assert voxels.mask_voxels[0] == np.count_nonzero(_blobs((40, 40)))

    def test_instance_labels_are_kept(self):
        mask = _instances((48, 48))
        voxels = skeletonize(mask, PreprocessingConfig())
        assert voxels.labels.tolist() == sorted(set(np.unique(mask)) - {0})

    def test_preprocessing_is_applied_per_label(self):
        mask = np.zeros((20, 40), np.uint8)
        mask[2:18, 2:18] = 1
        mask[6:14, 6:14] = 0  # 64-voxel hole in label 1
        mask[2:18, 22:38] = 2
        mask[9:11, 29:31] = 0  # 4-voxel hole in label 2
        preprocessing = PreprocessingConfig(fill_holes=True, max_hole_size=10)
        voxels = skeletonize(mask, preprocessing)
        assert voxels.mask_voxels.tolist() == [256 - 64, 256]

    def test_label_removed_by_preprocessing_has_no_voxels(self):
        mask = np.zeros((20, 20), np.uint8)
        mask[2:4, 2:18] = 1  # too thin to survive the opening
        mask[8:18, 4:14] = 2
        voxels = skeletonize(mask, PreprocessingConfig(opening_radius=2))
        assert voxels.labels.tolist() == [1, 2]
        assert voxels.mask_voxels[0] == 0
        assert set(voxels.label.tolist()) == {2}


class TestAnalyze:
    def test_coordinates_are_global(self):
        mask = _blobs((40, 40))
        shifted = np.zeros((60, 70), np.uint8)
        shifted[20:, 30:] = mask
        features = FeatureConfig(radius_features=True)

        def tables(m):
            voxels = skeletonize(m, PreprocessingConfig())
            cleaned = postprocess(voxels, PostprocessingConfig())
            (result,) = analyze(cleaned, features, branches=True, nodes=True)
            return pd.DataFrame(result.branch_records), result.nodes

        branches, nodes = tables(mask)
        branches2, nodes2 = tables(shifted)
        np.testing.assert_array_equal(nodes2["coords"], nodes["coords"] + [20, 30])
        np.testing.assert_allclose(
            branches2["branch-distance"], branches["branch-distance"]
        )
        np.testing.assert_allclose(nodes2["radius"], nodes["radius"])
        np.testing.assert_array_equal(nodes2["degree"], nodes["degree"])

    def test_branch_table_columns_in_order(self):
        voxels = skeletonize(_blobs((40, 40)), PreprocessingConfig())
        (result,) = analyze(voxels, FeatureConfig(), branches=True)
        assert list(result.branch_records[0]) == [
            "object_id",
            "skeleton-id",
            "node-id-src",
            "node-id-dst",
            *(f"image-coord-src-{i}" for i in range(2)),
            *(f"image-coord-dst-{i}" for i in range(2)),
            *(f"coord-src-{i}" for i in range(2)),
            *(f"coord-dst-{i}" for i in range(2)),
            "branch-type",
            "branch-distance",
            "euclidean-distance",
            "tortuosity",
            "straightness",
            "mean_radius",
            "std_radius",
            "min_radius",
            "max_radius",
            "volume",
            "surface_area",
            "mean_intensity",
            "std_intensity",
        ]

    def test_summary_columns_in_order(self):
        features = FeatureConfig(radius_features=True)
        voxels = skeletonize(_blobs((40, 40)), PreprocessingConfig())
        (result,) = analyze(voxels, features)
        keys = list(result.summary)
        assert keys[:3] == ["object_id", "num_nodes", "num_edges"]
        assert keys[-9:-5] == ["mean_radius", "std_radius", "min_radius", "max_radius"]
        assert keys[-3:] == ["mean_intensity", "std_intensity", "longest_shortest_path"]
        assert not any("diameter" in key for key in keys)

    def test_nodes_are_the_voxels_with_degree_and_scaled_coords(self):
        voxels = skeletonize(
            _blobs((40, 40)), PreprocessingConfig(), spacing=(2.0, 0.5)
        )
        (result,) = analyze(voxels, FeatureConfig(), nodes=True)
        np.testing.assert_array_equal(result.nodes["coords"], voxels.coords)
        np.testing.assert_allclose(
            result.nodes["coords_scaled"], voxels.coords * [2.0, 0.5]
        )
        np.testing.assert_array_equal(result.nodes["degree"], result.graph.degrees)

    def test_one_result_per_label_with_its_id(self):
        mask = _instances((48, 48))
        voxels = skeletonize(mask, PreprocessingConfig())
        results = list(analyze(voxels, FeatureConfig()))
        assert {r.summary["object_id"] for r in results} <= set(np.unique(mask))
        assert len(results) > 1


class TestRun:
    def test_writes_voxel_lists_and_tables(self, tmp_path):
        with h5py.File(tmp_path / "vessels.h5", "w") as f:
            f["mask"] = _blobs((40, 40))
        config = PipelineConfig(
            postprocessing=PostprocessingConfig(junction_cleanup=True),
            output=OutputConfig(write_branch_csv=True, write_graphml=True),
        )
        run(tmp_path / "vessels.h5", tmp_path / "out", config)

        out = tmp_path / "out"
        assert read_voxels(out / "vessels_voxels.h5").attrs["stage"] == "skeletonize"
        assert (
            read_voxels(out / "vessels_voxels_post.h5").attrs["stage"] == "postprocess"
        )
        assert (out / "vessels_summary.csv").is_file()
        assert (out / "vessels_branches.csv").is_file()
        assert (out / "vessels_1_graph.graphml").is_file()
        assert not (out / "vessels_voxels_mask.h5").exists()
        assert not (out / "vessels_voxels_radii.h5").exists()

    def test_writes_skeleton_masks(self, tmp_path):
        with h5py.File(tmp_path / "vessels.h5", "w") as f:
            f["mask"] = _blobs((40, 40))
        config = PipelineConfig(
            output=OutputConfig(write_skeleton_masks=True, write_skeleton_radii=True)
        )
        run(tmp_path / "vessels.h5", tmp_path / "out", config)

        out = tmp_path / "out"
        for stem in ("vessels_voxels", "vessels_voxels_post"):
            voxels = read_voxels(out / f"{stem}.h5")
            with h5py.File(out / f"{stem}_mask.h5", "r") as f:
                mask = f["skeleton"][()]
            assert mask.shape == voxels.shape
            np.testing.assert_array_equal(
                np.argwhere(mask), np.unique(voxels.coords, axis=0)
            )
            with h5py.File(out / f"{stem}_radii.h5", "r") as f:
                radii = f["radius"][()]
            np.testing.assert_allclose(
                radii[tuple(voxels.coords.T)], voxels.radius, rtol=1e-6
            )
            assert np.count_nonzero(radii) == np.count_nonzero(voxels.radius)

    def test_name_replaces_the_file_stem(self, tmp_path):
        np.save(tmp_path / "vessels.npy", _blobs((40, 40)))
        run(tmp_path / "vessels.npy", tmp_path / "out", PipelineConfig(), name="other")
        assert (tmp_path / "out" / "other_voxels.h5").is_file()
        assert (tmp_path / "out" / "other_summary.csv").is_file()


def _cross():
    """A plus-shaped mask away from the origin: four arms meeting at (42, 61)."""
    mask = np.zeros((60, 80), np.uint8)
    mask[40:44, 50:75] = 1
    mask[30:55, 60:63] = 1
    return mask


class TestReviewerOutputs:
    def test_unmeasured_radii_are_nan_not_zero(self):
        voxels = skeletonize(_blobs((40, 40)), PreprocessingConfig())
        (result,) = analyze(voxels, FeatureConfig(), branches=True)
        for key in ("mean_radius", "max_radius", "mean_segment_volume"):
            assert np.isnan(result.summary[key])
        assert all(np.isnan(r["mean_radius"]) for r in result.branch_records)

    def test_measured_radii_are_numbers(self):
        voxels = skeletonize(_blobs((40, 40)), PreprocessingConfig())
        features = FeatureConfig(radius_features=True)
        (result,) = analyze(voxels, features, branches=True)
        assert result.summary["mean_radius"] > 0

    def test_branch_end_points_in_full_image_and_physical_coordinates(self):
        voxels = skeletonize(_cross(), PreprocessingConfig(), spacing=(2.0, 0.5))
        (result,) = analyze(voxels, FeatureConfig(), branches=True)
        skeleton = {tuple(c) for c in voxels.coords}
        for row in result.branch_records:
            src = (row["image-coord-src-0"], row["image-coord-src-1"])
            assert src in skeleton  # full image, not the cropped object
            assert row["coord-src-0"] == pytest.approx(2.0 * src[0])
            assert row["coord-src-1"] == pytest.approx(0.5 * src[1])

    def test_skan_pixel_values_are_not_reported(self):
        voxels = skeletonize(_cross(), PreprocessingConfig())
        (result,) = analyze(voxels, FeatureConfig(), branches=True)
        assert "mean-pixel-value" not in result.branch_data

    def test_intensity_along_branches_and_objects(self):
        mask = _cross()
        voxels = skeletonize(mask, PreprocessingConfig())
        intensity = np.zeros(mask.shape)
        intensity[:, 61:] = 10.0  # the right arm and the vertical line
        (result,) = analyze(voxels, FeatureConfig(), branches=True, intensity=intensity)
        values = intensity[tuple(voxels.coords.T)]
        assert result.summary["mean_intensity"] == pytest.approx(values.mean())
        means = sorted(r["mean_intensity"] for r in result.branch_records)
        assert means[0] < means[-1]

    def test_intensity_must_match_the_mask(self):
        voxels = skeletonize(_cross(), PreprocessingConfig())
        with pytest.raises(ValueError, match="shape"):
            list(analyze(voxels, FeatureConfig(), intensity=np.zeros((3, 3))))

    def test_longest_shortest_path_runs_between_two_arm_ends(self):
        voxels = skeletonize(_cross(), PreprocessingConfig())
        features = FeatureConfig(longest_shortest_path=True)
        (result,) = analyze(voxels, features, branches=True)
        lengths = sorted(r["branch-distance"] for r in result.branch_records)
        assert result.summary["longest_shortest_path"] == pytest.approx(
            sum(lengths[-2:])
        )
        path = result.longest_path
        steps = np.abs(np.diff(path, axis=0)).max(axis=1)
        assert (steps == 1).all()  # one connected voxel path
        assert {tuple(c) for c in path} <= {tuple(c) for c in voxels.coords}

    def test_longest_shortest_path_is_na_unless_asked_for(self):
        voxels = skeletonize(_cross(), PreprocessingConfig())
        (result,) = analyze(voxels, FeatureConfig())
        assert np.isnan(result.summary["longest_shortest_path"])
        assert result.longest_path is None

    def test_progress_counts_labels(self):
        mask = _instances((48, 48))
        calls = []
        voxels = skeletonize(
            mask, PreprocessingConfig(), progress=lambda *a: calls.append(a)
        )
        total = len(voxels.labels)
        assert calls == [(i, total) for i in range(1, total + 1)]
        calls.clear()
        list(analyze(voxels, FeatureConfig(), progress=lambda *a: calls.append(a)))
        assert calls[-1] == (total, total)
