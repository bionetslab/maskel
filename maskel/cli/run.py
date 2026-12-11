"""`maskel run`, `skeletonize`, `postprocess` and `features`: all stages or one at a time."""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

from maskel.config import PipelineConfig, load_pipeline_config


def add_parsers(subparsers: argparse._SubParsersAction) -> None:
    """Register the run command and one command per stage."""
    run = subparsers.add_parser(
        "run", help="Run all stages on one or more images: voxel lists and features."
    )
    run.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Image files (HDF5, TIFF, PNG, NPY, MHD, ...), directories or glob patterns.",
    )
    run.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search directories for supported image files.",
    )
    _add_dataset_arg(run)
    _add_spacing_arg(run)
    _add_tiling_args(run)
    _add_common_args(run)
    run.set_defaults(handler=run_all)

    skeletonize = subparsers.add_parser(
        "skeletonize", help="Stage 1: image -> voxel list (<name>_voxels.h5)."
    )
    skeletonize.add_argument(
        "--input", required=True, help="Image file (HDF5, TIFF, PNG, NPY, MHD, ...)."
    )
    _add_dataset_arg(skeletonize)
    _add_spacing_arg(skeletonize)
    _add_tiling_args(skeletonize)
    _add_common_args(skeletonize)
    skeletonize.set_defaults(handler=run_skeletonize)

    postprocess = subparsers.add_parser(
        "postprocess",
        help="Stage 2: voxel list -> cleaned voxel list (<name>_voxels_post.h5).",
    )
    postprocess.add_argument("--input", required=True, help="Voxel list (.h5).")
    _add_common_args(postprocess)
    postprocess.set_defaults(handler=run_postprocess)

    features = subparsers.add_parser(
        "features", help="Stage 3: voxel list -> feature tables and graphs."
    )
    features.add_argument("--input", required=True, help="Voxel list (.h5).")
    _add_common_args(features)
    features.set_defaults(handler=run_features)


def _add_dataset_arg(parser: argparse.ArgumentParser) -> None:
    """The --dataset argument of commands that read images."""
    parser.add_argument(
        "--dataset", default=None, help="Dataset path inside HDF5 inputs."
    )


def _add_spacing_arg(parser: argparse.ArgumentParser) -> None:
    """The --spacing argument of commands that read images."""
    parser.add_argument(
        "--spacing",
        nargs="+",
        type=float,
        default=None,
        help="Per-axis physical voxel size (e.g. '--spacing 1.0 0.5 0.5'), "
        "overriding the config's spacing for this run.",
    )


def _add_tiling_args(parser: argparse.ArgumentParser) -> None:
    """Arguments that split an image into tiles."""
    parser.add_argument(
        "--tile-shape",
        nargs="+",
        default=None,
        metavar="N",
        help="Tile core size, one value or one per axis, or 'auto' to size tiles "
        "from free memory, --max-diameter and --jobs (about 3 tiles per job; HDF5 "
        "input only). Omit for a single "
        "tile covering the whole image.",
    )
    parser.add_argument(
        "--halo",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Voxels read beyond each tile core for the thinning, one value or "
        "one per axis (default 100). Roughly 4x the largest radius in voxels. "
        "Not with --tile-shape auto.",
    )
    parser.add_argument(
        "--max-diameter",
        type=float,
        default=None,
        metavar="D",
        help="Largest structure diameter, in spacing units (voxels without "
        "spacing); required with --tile-shape auto, which sets the halo from it.",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="Tiles processed in parallel (HDF5 input only; 0 = all cores). "
        "Memory grows with each job by about one tile.",
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Arguments every command takes."""
    parser.add_argument("--config", default=None, help="Pipeline config JSON.")
    parser.add_argument("--out", required=True, help="Output directory.")


def _config(args: argparse.Namespace) -> PipelineConfig:
    """The config from --config, or the defaults without one, with --spacing applied."""
    config = (
        load_pipeline_config(Path(args.config)) if args.config else PipelineConfig()
    )
    if getattr(args, "spacing", None) is not None:
        config.spacing = tuple(args.spacing)
    return config


def _tiling(args: argparse.Namespace) -> dict:
    """Tiling keyword arguments from --tile-shape, --halo, --max-diameter and --jobs."""

    def unpack(values):
        return values[0] if len(values) == 1 else tuple(values)

    tile_shape = args.tile_shape
    if tile_shape is not None and tile_shape != ["auto"]:
        tile_shape = unpack([int(v) for v in tile_shape])
    return {
        "dataset": args.dataset,
        "tile_shape": "auto" if tile_shape == ["auto"] else tile_shape,
        "halo": None if args.halo is None else unpack(args.halo),
        "max_diameter": args.max_diameter,
        "progress": "auto",
        "jobs": (os.cpu_count() or 1) if args.jobs == 0 else args.jobs,
    }


def _discover_input_paths(inputs: list[str], recursive: bool) -> list[Path]:
    """Supported image files among *inputs* (files, directories or glob patterns), sorted."""
    from maskel.io.images import HDF5_EXTENSIONS, IMAGE_EXTENSIONS

    extensions = IMAGE_EXTENSIONS | HDF5_EXTENSIONS
    paths: set[Path] = set()
    for raw in inputs:
        token = Path(raw)
        if token.is_dir():
            candidates = token.glob("**/*" if recursive else "*")
        elif token.exists():
            candidates = [token]
        else:
            candidates = (Path(m) for m in glob.glob(raw, recursive=recursive))
        paths.update(
            p.resolve()
            for p in candidates
            if p.is_file() and p.suffix.lower() in extensions
        )
    return sorted(paths)


def _unique_names(paths: list[Path]) -> list[str]:
    """Output name per path: its stem, numbered from the second repeat on."""
    seen: dict[str, int] = {}
    names = []
    for path in paths:
        seen[path.stem] = seen.get(path.stem, 0) + 1
        count = seen[path.stem]
        names.append(path.stem if count == 1 else f"{path.stem}_{count}")
    return names


def run_all(args: argparse.Namespace) -> int:
    """Handler of `maskel run`."""
    from maskel.pipeline import run

    config = _config(args)
    paths = _discover_input_paths(args.input, args.recursive)
    if not paths:
        raise ValueError("No input files found. Check --input and --recursive.")
    out_dir = Path(args.out)
    names = _unique_names(paths)
    for index, (path, name) in enumerate(zip(paths, names, strict=True), 1):
        print(f"[{index}/{len(paths)}] {path.name}", flush=True)
        run(path, out_dir, config, name=name, **_tiling(args))
    print(f"Processed {len(paths)} image(s). Outputs written to '{out_dir}'.")
    return 0


def run_skeletonize(args: argparse.Namespace) -> int:
    """Handler of `maskel skeletonize`."""
    from maskel import pipeline

    path = Path(args.input)
    pipeline.run_skeletonize(
        path, Path(args.out), _config(args), path.stem, **_tiling(args)
    )
    return 0


def run_postprocess(args: argparse.Namespace) -> int:
    """Handler of `maskel postprocess`."""
    from maskel import pipeline

    voxels, name = pipeline.load_voxels(Path(args.input))
    pipeline.run_postprocess(voxels, Path(args.out), _config(args), name)
    return 0


def run_features(args: argparse.Namespace) -> int:
    """Handler of `maskel features`."""
    from maskel import pipeline

    voxels, name = pipeline.load_voxels(Path(args.input))
    pipeline.run_features(voxels, Path(args.out), _config(args), name)
    return 0
