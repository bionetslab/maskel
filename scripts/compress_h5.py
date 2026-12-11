"""Rewrite an HDF5 image as a gzip-compressed (level 2) copy, block by block."""

import argparse
from pathlib import Path

import h5py
from tqdm import tqdm

# Shape of one block (and of one HDF5 chunk); clipped to the dataset shape.
BLOCK = (64, 256, 256)


def main() -> None:
    """Copy the dataset block-wise into a new gzip-compressed file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to the input .h5 file.")
    parser.add_argument("dataset", help="Name of the dataset to copy.")
    args = parser.parse_args()

    dst = args.input.with_name(f"{args.input.stem}_gzip.h5")
    with h5py.File(args.input, "r") as f, h5py.File(dst, "w") as out:
        data = f[args.dataset]
        # Extra leading axes (e.g. channels or time) get block size 1.
        block = (1,) * max(0, data.ndim - len(BLOCK)) + BLOCK[
            max(0, len(BLOCK) - data.ndim) :
        ]
        chunks = tuple(min(b, s) for b, s in zip(block, data.shape))
        target = out.create_dataset(
            args.dataset,
            shape=data.shape,
            dtype=data.dtype,
            chunks=chunks,
            compression="gzip",
            compression_opts=2,
        )
        # One block per output chunk, so only one block is ever in memory.
        blocks = list(target.iter_chunks())
        for sel in tqdm(blocks, desc="Compressing", unit="block"):
            target[sel] = data[sel]
    print(f"Wrote {dst}")


if __name__ == "__main__":
    main()
