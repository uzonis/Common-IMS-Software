"""Bounded V3 worker processes and a single final HDF5 writer."""
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import multiprocessing as mp
from queue import Empty, Queue
import time
import numpy as np
from . import conversion as engine
from .block_workers import ordered_worker_results
from .data_sources.v3_reader import V3DataReader
from .models import ConversionCancelled
from .utils import resolve_workers_per_file


_COMPRESSOR_SPECS = None
_COMPRESSOR_OPTIONS = None
_RESULT_TIMEOUT = 180


def collect_rows(task):
    """Process a flat pixel chunk, splitting at row boundaries as necessary."""
    start,end=task
    cfg=engine._WORKER_CONFIG
    pieces=[]
    failed_count=empty_count=0
    position=start
    while position<end:
        y,x=divmod(position,cfg.xpixels)
        stop=min(end,position+cfg.xpixels-x)
        block=engine._collect_pixel_block(x,x+stop-position,y,y+1,
            engine._WORKER_FINAL_I1-engine._WORKER_FINAL_I0)
        if block is None:raise ConversionCancelled('V3 extraction cancelled')
        spectra,tic,failed,empty=block
        pieces.append(spectra)
        failed_count+=int(np.sum(failed));empty_count+=int(np.sum(empty))
        position=stop
    spectra=pieces[0] if len(pieces)==1 else np.concatenate(pieces,axis=0)
    peaks=engine.integrate_master_peaks(spectra,engine._WORKER_MASTER_PEAKS) if engine._WORKER_DO_PEAKS else None
    return start,end,spectra if engine._WORKER_SAVE_RAW else None,peaks,failed_count,empty_count


def init_compressor(worker_args, specs, compression, level):
    from .filters import resolve

    global _COMPRESSOR_SPECS, _COMPRESSOR_OPTIONS
    _COMPRESSOR_SPECS = specs
    _COMPRESSOR_OPTIONS = resolve(compression, level)
    engine.worker_init(*worker_args)


def collect_compressed_rows(task):
    import h5py
    from .hdf5_shards import compress_block

    start, end, spectra, peaks, failed, empty = collect_rows(task)
    matrices = {"continuous": spectra, "centroid": peaks}
    with h5py.File.in_memory() as shard:
        blocks = {
            branch: compress_block(shard, branch, matrices[branch], spec, *_COMPRESSOR_OPTIONS)
            for branch, spec in _COMPRESSOR_SPECS.items()
        }
    return start, end, blocks, failed, empty


class StreamingV3Reader(V3DataReader):
    def __init__(self, path, reference, summed, operations, i0, i1, workers, target_mib,
                 cancel_event=None, peaktable=None, save_continuous=True, reader_mode="single", image_chunk_size=100, bin_start=0):
        super().__init__(path)
        self.bin_start=int(bin_start)
        self.reference = np.asarray(reference)
        self.summed = summed
        self.operations = operations
        self.i0, self.i1 = i0, i1
        self.workers, self.target_mib = workers, target_mib
        self.cancel_event = cancel_event
        from .reader_settings import normalize_reader_mode, positive_chunk_size
        self.reader_mode=normalize_reader_mode(reader_mode)
        self.image_chunk_size=positive_chunk_size(image_chunk_size)
        self.pool = None
        self.quality = []
        self.peaktable = np.asarray(peaktable if peaktable is not None else np.zeros((0,6)),dtype=np.float64)
        self.save_continuous = save_continuous
        self.centroid_block = None
        self.worker_processes = 0
        self.compressed_blocks = False

    def _load_info(self):
        info = super()._load_info()
        if self.operations:
            sumspectrum = np.ma.filled(self.summed[self.i0:self.i1], 0)
        else:
            sumspectrum = info.sumspectrum[self.bin_start + self.i0:self.bin_start + self.i1]
        return replace(info, mz_axis=self.reference[self.i0:self.i1], sumspectrum=sumspectrum)

    def read_layer_matrix(self, *args, **kwargs):
        raise RuntimeError('Streaming V3 export must use bounded blocks')

    @contextmanager
    def _layer_pool(self, layer_index, specs=None, compression=None, level=None):
        cfg = self._load_config()
        src0,src1=self.bin_start,self.bin_start+len(self.reference)
        if src0<0 or src1>len(cfg.mass_axis):raise ValueError("Profile bin window exceeds input spectrum")
        n_pixels=cfg.xpixels*cfg.ypixels
        n_tasks=(n_pixels+self.image_chunk_size-1)//self.image_chunk_size
        workers=1 if self.reader_mode=='single' else resolve_workers_per_file(self.workers,max_units=n_tasks)
        context = mp.get_context('spawn')
        args = (self.path, layer_index, src0, src1, cfg.xpixels, cfg.ypixels,
                cfg.chunk_h, cfg.chunk_w, '', None, self.peaktable, bool(len(self.peaktable)),
                self.save_continuous, bool(len(self.peaktable)), self.reference, self.reference,
                self.i0, self.i1, self.operations, None, None, True)
        if specs is None:
            pool = context.Pool(workers, initializer=engine.worker_init, initargs=args)
        else:
            pool = context.Pool(workers, initializer=init_compressor,
                                initargs=(args, specs, compression, level))
        self.pool = pool
        self.worker_processes = workers
        from .reader_settings import pixel_chunks
        try:
            yield pool, iter(pixel_chunks(n_pixels, self.image_chunk_size)), workers
        finally:
            self._stop_pool()

    def iter_layer_blocks(self, layer_index, **kwargs):
        failed_count = empty_count = 0
        with self._layer_pool(layer_index) as (pool, tasks, workers):
            results = ordered_worker_results(pool, tasks, collect_rows, workers, self.cancel_event, "V3")
            for start, end, data, peaks, failed, empty in results:
                failed_count += failed; empty_count += empty
                self.centroid_block = peaks
                yield start, end, data
                self.centroid_block = None
        self.quality.append(dict(source_layer=layer_index+1, failed_pixel_count=failed_count,
                                 empty_pixel_count=empty_count))

    def iter_compressed_blocks(self, layer_index, specs, compression, level):
        """Yield completed blocks as they arrive, with at most one task per worker in flight."""
        self.compressed_blocks = True
        completed = Queue()
        pending = {}
        failed_count = empty_count = 0
        with self._layer_pool(layer_index, specs, compression, level) as (pool, tasks, workers):
            def finish(task_start, success, result):
                completed.put((task_start, success, result))

            def submit_next():
                task = next(tasks, None)
                if task is None:
                    return
                start = task[0]
                pending[start] = time.monotonic()
                pool.apply_async(collect_compressed_rows, (task,),
                                 callback=partial(finish, start, True),
                                 error_callback=partial(finish, start, False))

            for _ in range(workers):
                submit_next()
            while pending:
                if self.cancel_event is not None and self.cancel_event.is_set():
                    raise ConversionCancelled("V3 streaming conversion cancelled")
                try:
                    task_start, success, result = completed.get(timeout=0.25)
                except Empty:
                    oldest = next(iter(pending.values()))
                    if time.monotonic() - oldest >= _RESULT_TIMEOUT:
                        raise RuntimeError("V3 decode or compression stalled for 180 seconds.")
                    continue
                del pending[task_start]
                if not success:
                    raise result
                start, end, blocks, failed, empty = result
                failed_count += failed
                empty_count += empty
                yield start, end, blocks
                del result, blocks
                submit_next()
        self.quality.append(dict(source_layer=layer_index+1, failed_pixel_count=failed_count,
                                 empty_pixel_count=empty_count))

    def _stop_pool(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def export_metadata(self):
        backend = ("worker-compressed HDF5 chunks; single direct-chunk writer"
                   if self.compressed_blocks else "bounded workers; single HDF5 writer; stall abort")
        return dict(v3_reader_mode=self.reader_mode, image_chunk_size=self.image_chunk_size, layer_quality=self.quality,
                    failed_pixel_count=sum(q['failed_pixel_count'] for q in self.quality),
                    conversion_watchdog_used=False,
                    v3_worker_processes=self.worker_processes, v3_extraction_backend=backend)

    def close(self):
        self._stop_pool()
        super().close()
