"""In-memory HDF5 chunk preparation for export worker processes."""

from dataclasses import dataclass

import h5py
import numpy as np

from .count_storage import storage_counts, sum_storage_counts


def filter_pipeline(dataset):
    properties = dataset.id.get_create_plist()
    return tuple(properties.get_filter(i) for i in range(properties.get_nfilters()))


@dataclass(frozen=True)
class DatasetSpec:
    columns: np.ndarray | None
    width: int
    chunks: tuple[int, int] | None
    shuffle: bool
    filters: tuple


@dataclass(frozen=True)
class BranchSpec:
    dtype: np.dtype
    width: int
    datasets: tuple[DatasetSpec, ...]


@dataclass(frozen=True)
class CompressedBlock:
    chunks: tuple[tuple[tuple[int, bytes], ...], ...]
    tic_image: np.ndarray
    tic_spectrum: np.ndarray


def compress_block(shard, name, matrix, spec, compression, compression_opts):
    """Return one row of HDF5 tiles and the TIC reductions for those rows."""
    block, = compress_blocks(shard, name, matrix, spec, compression, compression_opts,
                             rows_per_chunk=len(matrix))
    return block


def compress_blocks(shard, name, matrix, spec, compression, compression_opts, *, rows_per_chunk):
    """Prepare a batch of HDF5 chunks, with separate TIC reductions per chunk."""
    data = storage_counts(matrix, spec.dtype, "intensity")
    if data.ndim != 2 or not len(data) or data.shape[1] != spec.width:
        raise ValueError(f"{name} block shape does not match the output mass axis.")

    starts = range(0, len(data), rows_per_chunk)
    tiles = [[] for _ in starts]
    selections = []
    for index, target in enumerate(spec.datasets):
        stored = data if target.columns is None else data[:, target.columns]
        selections.append(stored)
        if target.chunks is None:  # Empty numbered range.
            for entry in tiles:
                entry.append(())
            continue
        rows, mass_bins = target.chunks
        if len(starts) > 1 and rows != rows_per_chunk:
            raise ValueError(f"{name} worker blocks must align with the final chunk grid.")
        # A partial final block still uses full-height HDF5 tiles with zero fill.
        dataset = shard.create_dataset(
            f"{name}_{index}", shape=(len(starts) * rows, target.width), dtype=spec.dtype,
            chunks=target.chunks, compression=compression,
            compression_opts=compression_opts, shuffle=target.shuffle,
        )
        if filter_pipeline(dataset) != target.filters:
            raise ValueError(f"{name} shard filters differ from the final dataset.")
        dataset[:len(stored)] = stored
        dataset.id.flush()
        for start, entry in zip(starts, tiles, strict=True):
            entry.append(tuple(dataset.id.read_direct_chunk((start, offset))
                               for offset in range(0, target.width, mass_bins)))

    # Range-separated output counts overlapping ranges the same way as the writer.
    selected = selections[0] if len(selections) == 1 else np.concatenate(selections, axis=1)
    blocks = []
    for start, entry in zip(starts, tiles, strict=True):
        counts = selected[start:start + rows_per_chunk]
        tic_image = storage_counts(sum_storage_counts(counts, 1, spec.dtype), spec.dtype, "TIC image")
        blocks.append(CompressedBlock(tuple(entry), tic_image, sum_storage_counts(counts, 0, spec.dtype)))
    return blocks
