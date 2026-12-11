import math
import warnings
from pathlib import Path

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
from maskel.skeletonize import HALO_PER_RADIUS, TILE_BYTES_PER_VOXEL, skeletonize
from maskel.tiling import TileGrid

DATA = Path(__file__).parent / "data"


def _blobs(shape, seed=0, threshold=0.55):
    rng = np.random.default_rng(seed)
    return (ndi.gaussian_filter(rng.random(shape), 2) > threshold).astype(np.uint8)


def _instances(shape, seed=0, threshold=0.55):
    labels, _ = ndi.label(_blobs(shape, seed, threshold))
    return labels.astype(np.uint16) * 3  # label values need not be consecutive


# Dense 3D test volume: ~28% foreground, objects crossing tile borders and corners
_DENSE = {"shape": (24, 40, 40), "seed": 2, "threshold": 0.51}


def _same(a, b):
    for name in ("coords", "radius", "label", "labels", "mask_voxels", "crop_voxels"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


class TestTileGrid:
    def test_one_tile_without_tile_shape(self):
        grid = TileGrid.build((5, 7))
        (tile,) = grid
        assert tile.core == tile.read == (slice(0, 5), slice(0, 7))

    @pytest.mark.filterwarnings("ignore:halo")
    def test_cores_partition_the_volume_and_halo_is_per_axis(self):
        grid = TileGrid.build((10, 9), tile_shape=4, halo=(1, 2))
        covered = np.zeros((10, 9), int)
        for tile in grid:
            covered[tile.core] += 1
        assert (covered == 1).all()
        tile = list(grid)[4]  # the middle tile
        assert tile.read == (slice(3, 9), slice(2, 9))

    def test_fit_takes_the_largest_cores_proportional_to_the_halo(self):
        grid = TileGrid.fit((1000, 1000), (2, 4), max_read_size=3000)
        assert grid.max_read_size <= 3000
        assert grid.tile_shape[1] in (
            2 * grid.tile_shape[0],
            2 * grid.tile_shape[0] + 1,
        )
        bigger = TileGrid(
            (1000, 1000), (grid.tile_shape[0] + 1, grid.tile_shape[1] + 2), (2, 4)
        )
        assert bigger.max_read_size > 3000

    def test_fit_is_one_tile_when_everything_fits(self):
        assert len(TileGrid.fit((50, 60), (5, 5), max_read_size=10**6)) == 1

    def test_fit_makes_at_least_min_tiles(self):
        grid = TileGrid.fit((1000, 1000), (5, 5), max_read_size=10**6, min_tiles=12)
        assert len(grid) >= 12
        assert len(TileGrid((1000, 1000), (grid.tile_shape[0] + 10,) * 2, (5, 5))) < 12

    def test_fit_keeps_cores_above_min_core_over_min_tiles(self):
        grid = TileGrid.fit(
            (200, 200), (5, 5), max_read_size=10**6, min_tiles=100, min_core=10
        )
        assert grid.tile_shape == (50, 50)
        assert len(grid) == 16

    def test_fit_lets_memory_win_over_min_core(self):
        grid = TileGrid.fit(
            (1000, 1000), (5, 5), max_read_size=1600, min_tiles=1, min_core=10
        )
        assert grid.max_read_size <= 1600
        assert grid.tile_shape[0] < 50

    def test_fit_fails_when_not_even_a_halo_fits(self):
        with pytest.raises(MemoryError):
            TileGrid.fit((50, 60), (5, 5), max_read_size=100)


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

    @pytest.mark.parametrize(
        "preprocessing",
        [
            PreprocessingConfig(),
            PreprocessingConfig(opening_radius=1, closing_radius=1),
            PreprocessingConfig(fill_holes=True, max_hole_diameter=3.0),
            PreprocessingConfig(
                fill_holes=True,
                max_hole_diameter=3.0,
                opening_radius=1,
                closing_radius=1,
            ),
        ],
    )
    @pytest.mark.parametrize("make", [_blobs, _instances])
    def test_tiled_matches_one_tile(self, preprocessing, make):
        mask = make(**_DENSE)
        spacing = (2.0, 1.0, 1.0)
        whole = skeletonize(mask, preprocessing, spacing=spacing)
        assert len(whole.coords) > 300  # keeps the comparison from becoming trivial
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tiled = skeletonize(
                mask, preprocessing, spacing=spacing, tile_shape=(10, 16, 16), halo=12
            )
        _same(whole, tiled)

    @pytest.mark.parametrize(
        "preprocessing",
        [
            PreprocessingConfig(),
            PreprocessingConfig(
                fill_holes=True,
                max_hole_diameter=3.0,
                opening_radius=1,
                closing_radius=1,
            ),
        ],
    )
    # 512^3 crops of SurpriseGame/WT/wt.h5, named by their start (z, y, x)
    @pytest.mark.parametrize("path", sorted(DATA.glob("wt_*.h5")), ids=lambda p: p.stem)
    @pytest.mark.filterwarnings("ignore:halo")
    def test_tiled_matches_one_tile_on_real_data(self, path, preprocessing):
        with h5py.File(path, "r") as f:
            mask = f["data"][()]
        whole = skeletonize(mask, preprocessing)
        assert len(whole.coords) > 20000
        # the halo the rule asks for must be enough for an identical result
        halo = math.ceil(HALO_PER_RADIUS * whole.radius.max())
        tiled = skeletonize(mask, preprocessing, tile_shape=128, halo=halo)
        _same(whole, tiled)

    @pytest.mark.filterwarnings("ignore:halo", "ignore:Largest radius")
    def test_parallel_tiles_match_serial(self, tmp_path):
        mask = _instances(**_DENSE)
        with h5py.File(tmp_path / "mask.h5", "w") as f:
            f["mask"] = mask
        preprocessing = PreprocessingConfig(closing_radius=1)
        kwargs = {"tile_shape": (12, 20, 20), "halo": 8}
        serial = skeletonize(mask, preprocessing, **kwargs)
        with h5py.File(tmp_path / "mask.h5", "r") as f:
            parallel = skeletonize(
                f["mask"],
                preprocessing,
                jobs=2,
                source=(tmp_path / "mask.h5", "mask"),
                **kwargs,
            )
        _same(serial, parallel)

    @pytest.mark.filterwarnings("ignore:halo")
    def test_parallel_tiles_need_a_file(self):
        with pytest.raises(ValueError, match="HDF5"):
            skeletonize(_blobs((40, 40)), PreprocessingConfig(), tile_shape=20, jobs=2)

    @pytest.mark.filterwarnings("ignore:halo")
    def test_unlimited_hole_filling_needs_one_tile(self):
        with pytest.raises(ValueError, match="single tile"):
            skeletonize(
                _blobs((40, 40)), PreprocessingConfig(fill_holes=True), tile_shape=20
            )

    def test_warns_once_per_need_when_halo_is_small_for_the_radii(self):
        mask = np.zeros((40, 40), np.uint8)
        mask[10:30, 2:38] = 1  # one thick bar through all four tiles
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            skeletonize(mask, PreprocessingConfig(), tile_shape=20, halo=5)
        halo_warnings = [w for w in caught if "needs a halo" in str(w.message)]
        assert 1 <= len(halo_warnings) < 4

    @pytest.mark.filterwarnings("ignore:halo")
    def test_fails_before_the_run_without_enough_memory(self, monkeypatch):
        monkeypatch.setattr(
            "psutil.virtual_memory", lambda: type("Mem", (), {"available": 1000})()
        )
        with pytest.raises(MemoryError, match="smaller tiles or fewer jobs"):
            skeletonize(_blobs((40, 40)), PreprocessingConfig(), tile_shape=20)

    @pytest.mark.filterwarnings("ignore:halo")
    def test_auto_tiling_matches_one_tile(self, monkeypatch):
        # wider than _DENSE so that several tiles fit beside a halo of 20
        mask = _instances(**{**_DENSE, "shape": (24, 96, 96)})
        spacing = (2.0, 1.0, 1.0)
        whole = skeletonize(mask, PreprocessingConfig(), spacing=spacing)
        # room for 100,000 voxels per tile: several tiles of this mask
        monkeypatch.setattr(
            "psutil.virtual_memory",
            lambda: type("Mem", (), {"available": TILE_BYTES_PER_VOXEL * 100000})(),
        )
        tiled = skeletonize(
            mask,
            PreprocessingConfig(),
            spacing=spacing,
            tile_shape="auto",
            max_diameter=10,  # largest radius in the mask is 5
        )
        _same(whole, tiled)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"tile_shape": "auto"}, "positive max diameter"),
            ({"tile_shape": "auto", "max_diameter": 4, "halo": 8}, "computes the halo"),
            ({"tile_shape": 20, "max_diameter": 4}, "only used with auto"),
            ({"halo": 8}, "only used with a tile shape"),
        ],
    )
    def test_tiling_arguments_must_match_the_mode(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            skeletonize(_blobs((40, 40)), PreprocessingConfig(), **kwargs)

    @pytest.mark.filterwarnings("ignore:halo")
    def test_jobs_are_capped_at_the_number_of_tiles(self):
        with pytest.warns(UserWarning, match="capped to 1"):
            skeletonize(_blobs((40, 40)), PreprocessingConfig(), jobs=4)

    def test_preprocessing_is_applied_per_label(self):
        mask = np.zeros((20, 40), np.uint8)
        mask[2:18, 2:18] = 1
        mask[6:14, 6:14] = 0  # 8-voxel wide hole in label 1
        mask[2:18, 22:38] = 2
        mask[9:11, 29:31] = 0  # 2-voxel wide hole in label 2
        preprocessing = PreprocessingConfig(fill_holes=True, max_hole_diameter=6.0)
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
            "branch-type",
            "branch-distance",
            "euclidean-distance",
            "tortuosity",
            "straightness",
        ]

    def test_summary_columns_in_order(self):
        features = FeatureConfig(radius_features=True)
        voxels = skeletonize(_blobs((40, 40)), PreprocessingConfig())
        (result,) = analyze(voxels, features)
        keys = list(result.summary)
        assert keys[:3] == ["object_id", "num_nodes", "num_edges"]
        assert keys[-6:-2] == ["mean_radius", "std_radius", "min_radius", "max_radius"]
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
    def test_tiling_needs_hdf5_input(self, tmp_path):
        np.save(tmp_path / "mask.npy", _blobs((40, 40)))
        config = PipelineConfig()
        with pytest.raises(ValueError, match="Tiling needs an HDF5 input"):
            run(tmp_path / "mask.npy", tmp_path / "out", config, tile_shape=20)
        assert not (tmp_path / "out").exists()

    @pytest.mark.filterwarnings("ignore:halo")
    def test_writes_voxel_lists_and_tables(self, tmp_path):
        with h5py.File(tmp_path / "vessels.h5", "w") as f:
            f["mask"] = _blobs((40, 40))
        config = PipelineConfig(
            postprocessing=PostprocessingConfig(junction_cleanup=True),
            output=OutputConfig(write_branch_csv=True, write_graphml=True),
        )
        run(tmp_path / "vessels.h5", tmp_path / "out", config, tile_shape=20, halo=30)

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
