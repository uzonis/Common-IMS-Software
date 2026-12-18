"""Read and prepare aligned batches of BIF6 output chunks in worker processes."""

from contextlib import contextmanager
import multiprocessing as mp

import h5py

from .block_workers import ordered_worker_results
from .data_sources.bif6_reader import BIF6DataReader
from .filters import resolve
from .hdf5_shards import compress_blocks
from .reader_settings import pixel_chunks
from .utils import resolve_workers_per_file


_READER = None
_MAPPING = None
_SPEC = None
_FILTERS = None
_ROWS_PER_CHUNK = None


def _init_worker(path, mapping, spec, compression, level, rows_per_chunk):
    global _READER, _MAPPING, _SPEC, _FILTERS, _ROWS_PER_CHUNK
    _READER = BIF6DataReader(path)
    _MAPPING = mapping
    _SPEC = spec
    _FILTERS = resolve(compression, level)
    _ROWS_PER_CHUNK = rows_per_chunk


def _process_batch(task):
    layer, start, end = task
    matrix = _READER._read_span(layer, start, end, _SPEC.width, _MAPPING)
    with h5py.File.in_memory() as shard:
        blocks = compress_blocks(shard, "centroid", matrix, _SPEC, *_FILTERS,
                                 rows_per_chunk=_ROWS_PER_CHUNK)
    return start, end, blocks


@contextmanager
def parallel_bif6_export(reader, target_mz, tolerance, spec, compression, level,
                         rows_per_chunk, workers, cancel_event):
    """Reuse the same worker pool across the selected BIF6 layers."""
    n_pixels = reader.info.n_pixels_per_layer
    n_chunks = (n_pixels + rows_per_chunk - 1) // rows_per_chunk
    workers = resolve_workers_per_file(workers, max_units=n_chunks)
    # Group small HDF5 tiles to amortize per-channel reads, IPC and file flushes.
    # Keep batches near 16 MiB of float64 rows, with work available for every worker.
    bytes_per_chunk = rows_per_chunk * spec.width * spec.dtype.itemsize
    tiles_per_batch = min(32, max(1, (16 << 20) // bytes_per_chunk), max(1, n_chunks // workers))
    rows_per_batch = tiles_per_batch * rows_per_chunk
    _, mapping = reader._channel_mapping(target_mz, tolerance)
    with mp.get_context("spawn").Pool(
        workers, initializer=_init_worker,
        initargs=(reader.path, mapping, spec, compression, level, rows_per_chunk),
    ) as pool:
        def layer_batches(layer):
            tasks = ((layer, start, end) for start, end in pixel_chunks(n_pixels, rows_per_batch))
            # Floating-point TIC accumulation follows the serial pixel-chunk order.
            return ordered_worker_results(pool, tasks, _process_batch, workers, cancel_event, "BIF6")

        yield layer_batches, workers, rows_per_batch
