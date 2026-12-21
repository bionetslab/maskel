"""`maskel run`, `skeletonize`, `postprocess` and `features`: all stages or one at a time."""

from __future__ import annotations

import argparse
import glob
import os
import sys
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
    run.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="Images processed in parallel (0 = all CPU cores).",
    )
    _add_dataset_arg(run)
    _add_spacing_arg(run)
    _add_intensity_arg(run, several=True)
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
    _add_intensity_arg(features, several=False)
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


def _add_intensity_arg(parser: argparse.ArgumentParser, *, several: bool) -> None:
    """The --intensity argument: an image whose values are measured along the skeleton."""
    extra = (
        " With several inputs, a directory holding one intensity image per "
        "input under the same file name."
        if several
        else ""
    )
    parser.add_argument(
        "--intensity",
        default=None,
        help="Intensity image of the mask's shape: adds the mean and standard "
        "deviation of its values along every branch and object "
        "(mean_intensity, std_intensity)." + extra,
    )


def _intensity_for(input_path: Path, intensity: str | None, count: int) -> Path | None:
    """The intensity image for *input_path*: --intensity itself, or its namesake in the --intensity directory."""
    if intensity is None:
        return None
    given = Path(intensity)
    if given.is_dir():
        match = given / input_path.name
        if not match.exists():
            raise ValueError(f"No intensity image '{match}' for '{input_path}'.")
        return match
    if count > 1:
        raise ValueError(
            "With several inputs, --intensity must be a directory with one "
            "intensity image per input under the same file name."
        )
    return given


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
    jobs = (os.cpu_count() or 1) if args.jobs == 0 else args.jobs
    if jobs < 1:
        raise ValueError("--jobs must be 0 (auto) or a positive integer")
    out_dir = Path(args.out)
    intensity = getattr(args, "intensity", None)
    tasks = [
        (
            path,
            out_dir,
            config,
            {
                "name": name,
                "dataset": args.dataset,
                "intensity_path": _intensity_for(path, intensity, len(paths)),
            },
        )
        for path, name in zip(paths, _unique_names(paths), strict=True)
    ]

    if jobs == 1:
        for index, (path, *rest, kwargs) in enumerate(tasks, 1):
            print(f"[{index}/{len(tasks)}] {path.name}", flush=True)
            run(path, *rest, **kwargs)
    else:
        _run_parallel(tasks, jobs)
    print(f"Processed {len(paths)} image(s). Outputs written to '{out_dir}'.")
    return 0


def _run_parallel(tasks: list[tuple], jobs: int) -> None:
    """Run `maskel.pipeline.run` on every task in *jobs* processes; fail listing every failed image."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from maskel.pipeline import run

    total = len(tasks)
    print(f"Spawning {jobs} worker processes...", flush=True)
    pool = ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"))
    futures = {
        pool.submit(run, path, *rest, **kwargs): (index, path.name)
        for index, (path, *rest, kwargs) in enumerate(tasks, 1)
    }
    errors = []
    try:
        for future in as_completed(futures):
            index, name = futures[future]
            try:
                future.result()
                print(f"[{index}/{total}] {name}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[{index}/{total}] {name} FAILED: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                errors.append((index, name, exc))
    except BaseException:
        # Ctrl-C: stop all workers instead of waiting for them.
        workers = mp.active_children()
        pool.shutdown(wait=False, cancel_futures=True)
        for worker in workers:
            worker.kill()
        raise
    pool.shutdown()
    if errors:
        failures = "\n".join(
            f"  [{i}/{total}] {name}: {exc}" for i, name, exc in errors
        )
        raise RuntimeError(f"{len(errors)}/{total} image(s) failed:\n{failures}")


def run_skeletonize(args: argparse.Namespace) -> int:
    """Handler of `maskel skeletonize`."""
    from maskel import pipeline

    path = Path(args.input)
    pipeline.run_skeletonize(
        path, Path(args.out), _config(args), path.stem, dataset=args.dataset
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
    intensity = None if args.intensity is None else Path(args.intensity)
    pipeline.run_features(
        voxels, Path(args.out), _config(args), name, intensity_path=intensity
    )
    return 0
