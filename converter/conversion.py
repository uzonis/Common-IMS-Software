from __future__ import annotations
"""Per-pixel V3 extraction and HDF5 staging.

The extraction engine writes one staging file per source layer.  The staging
file carries the pixel payload at the canonical public paths
(``continuous/layer/1/intensity``, ``centroid/layer/1/intensity``,
``continuous/mz``, ``centroid/mz``) so pixel data never changes layout between
extraction and canonical assembly.  Engine bookkeeping (master peak table,
peak metadata, vendor TIC, quality masks, watchdog counters) lives under the
private ``_engine`` group and is deleted together with the staging file.
"""
import atexit, os, json, math, time, uuid, sys, traceback, multiprocessing as mp
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any, Callable
from pathlib import Path
import numpy as np
import h5py
from .models import ConversionCancelled
from .settings import *
from .vendor import close_experiment, load_experiment_config
from .alignment import *
from .peak_config import clip_peak_ranges_to_axis
from . import filters
from .peak_detection import detect_peaks_with_qc
from .baseline import baseline_peak_mask, corrected_peak, peak_supports
from .canonical_hdf5 import ENGINE_GROUP, centroid_intensity_path, continuous_intensity_path
from .multiprocessing_utils import start_cancel_bridge
from .utils import array_sha256, resolve_workers_per_file, describe_multicore_mode, make_json_safe, write_json_dataset
from .packages import scientific_library_versions
from .diagnostics import diagnostic_event, diagnostic_exception, verbose_reads_enabled

_WORKER_EXP = None
_WORKER_CONFIG = None
_WORKER_H5_PATH = None
_WORKER_LOCK = None
_WORKER_MASTER_PEAKS = None
_WORKER_BASELINE_MASK = None
_WORKER_DO_PEAKS = True
_WORKER_SAVE_RAW = True
_WORKER_FUSED_OP = None

STAGING_LAYER = 1  # one staging file holds exactly one source layer, at canonical layer index 1


def fused_export_alignment_enabled() -> bool:
    """Fused export alignment is on unless IMS_CONVERTER_FUSED_EXPORT_ALIGN=0."""
    return str(os.environ.get("IMS_CONVERTER_FUSED_EXPORT_ALIGN", "")).strip().lower() not in ("0", "false", "no", "off")


_WORKER_SAVE_PEAKS = True
_WORKER_SOURCE_MASS_AXIS = None
_WORKER_REFERENCE_MASS_AXIS = None
_WORKER_SOURCE_RESAMPLER = None
_WORKER_AXES_MATCH = False
_WORKER_FINAL_I0 = None
_WORKER_FINAL_I1 = None
_WORKER_COMPILED_ALIGNMENT = None
_WORKER_CANCEL_EVENT = None

@dataclass
class WorkerConfig:
    layer_index: int
    layer_int32: Any
    i0: int
    i1: int
    xpixels: int
    ypixels: int
    chunk_h: int
    chunk_w: int
    Int32: Any
    keep_integer: bool = False

def worker_init(
    meta_path: str,
    layer_index: int,
    i0: int,
    i1: int,
    xpixels: int,
    ypixels: int,
    chunk_h: int,
    chunk_w: int,
    h5_path: str,
    lock: Lock,
    master_peaktable: np.ndarray,
    do_peak_picking: bool,
    save_raw: bool,
    save_peakpicked: bool,
    source_mass_axis: np.ndarray,
    reference_mass_axis: np.ndarray,
    final_i0: int,
    final_i1: int,
    alignment_ops: List[Dict[str, Any]],
    cancel_event: Any,
    baseline_mask=None,
    keep_integer=False,
):
    """Initialize a pixel worker and compile invariant interpolation maps once."""
    global _WORKER_EXP, _WORKER_CONFIG, _WORKER_H5_PATH, _WORKER_LOCK
    global _WORKER_MASTER_PEAKS, _WORKER_DO_PEAKS, _WORKER_SAVE_RAW
    global _WORKER_SAVE_PEAKS, _WORKER_BASELINE_MASK
    _WORKER_BASELINE_MASK = baseline_mask
    global _WORKER_SOURCE_MASS_AXIS, _WORKER_REFERENCE_MASS_AXIS, _WORKER_SOURCE_RESAMPLER
    global _WORKER_AXES_MATCH, _WORKER_FINAL_I0, _WORKER_FINAL_I1
    global _WORKER_COMPILED_ALIGNMENT, _WORKER_CANCEL_EVENT, _WORKER_FUSED_OP

    diagnostic_event("pixel_worker_init_start", "Starting V3 pixel worker", meta_path=meta_path, layer_index=int(layer_index))
    from .native_reader import native_reader_enabled, NativeExperiment
    if native_reader_enabled():
        # The native ims_native reader is the only V3 path in 0.7.0.
        open_start = time.monotonic()
        diagnostic_event("pixel_worker_native_open_start", "Opening native V3 reader", meta_path=meta_path, layer=int(layer_index)+1)
        _WORKER_EXP = NativeExperiment(meta_path)
        diagnostic_event("pixel_worker_native_open_done", "Native V3 reader opened", meta_path=meta_path,
                         layer=int(layer_index)+1, elapsed_s=time.monotonic()-open_start)
        atexit.register(close_experiment, _WORKER_EXP)
        _WORKER_H5_PATH = h5_path
        _WORKER_LOCK = lock
        _WORKER_MASTER_PEAKS = (
            np.asarray(master_peaktable, dtype=np.float64)
            if master_peaktable is not None else np.zeros((0, 6), dtype=np.float64)
        )
        _WORKER_DO_PEAKS = bool(do_peak_picking)
        _WORKER_SAVE_RAW = bool(save_raw)
        _WORKER_SAVE_PEAKS = bool(save_peakpicked)
        _WORKER_SOURCE_MASS_AXIS = np.asarray(source_mass_axis, dtype=np.float64)
        _WORKER_REFERENCE_MASS_AXIS = np.asarray(reference_mass_axis, dtype=np.float64)
        _WORKER_AXES_MATCH = arrays_close(_WORKER_SOURCE_MASS_AXIS, _WORKER_REFERENCE_MASS_AXIS)
        _WORKER_SOURCE_RESAMPLER = (
            None if _WORKER_AXES_MATCH
            else prepare_linear_resampler(_WORKER_SOURCE_MASS_AXIS, _WORKER_REFERENCE_MASS_AXIS)
        )
        _WORKER_FINAL_I0 = int(final_i0)
        _WORKER_FINAL_I1 = int(final_i1)
        _WORKER_COMPILED_ALIGNMENT = compile_alignment_operations(_WORKER_REFERENCE_MASS_AXIS, alignment_ops)
        _WORKER_FUSED_OP = None
        if not keep_integer and fused_export_alignment_enabled():
            try:
                _WORKER_FUSED_OP = compose_alignment_operator(
                    _WORKER_SOURCE_MASS_AXIS, _WORKER_REFERENCE_MASS_AXIS,
                    _WORKER_COMPILED_ALIGNMENT, int(final_i0), int(final_i1))
            except Exception as exc:
                diagnostic_event("fused_export_align_disabled", "Fused export operator unavailable; using per-pixel path",
                                 error=str(exc))
                _WORKER_FUSED_OP = None
        _WORKER_CANCEL_EVENT = cancel_event
        _WORKER_CONFIG = WorkerConfig(
            layer_index=int(layer_index),
            layer_int32=int(layer_index),
            i0=int(i0),
            i1=int(i1),
            xpixels=int(xpixels),
            ypixels=int(ypixels),
            chunk_h=int(chunk_h),
            chunk_w=int(chunk_w),
            Int32=int,
            keep_integer=bool(keep_integer),
        )
        diagnostic_event("pixel_worker_init_done", "Native V3 pixel worker initialized",
                         meta_path=meta_path, layer=int(layer_index)+1,
                         final_bins=int(final_i1-final_i0), native_reader=True)
        return
    # 0.7.0: native ims_native reader only — the Ionoptika pythonnet/coreclr
    # assembly path was removed; native_reader_enabled() is always True.
    raise RuntimeError(
        "V3 reading requires the native ims_native reader; the Ionoptika .NET "
        "assembly path no longer exists in 0.7.0."
    )


def extract_pixel_source(x: int, y: int) -> Tuple[Optional[np.ndarray], float, int]:
    """Return (source-window spectrum, vendor TIC, status) without alignment.

    status: 1 = spectrum read, 2 = legitimate empty pixel, 0 = failed read.
    Used by the fused export path, which aligns whole blocks at once.
    """
    cfg = _WORKER_CONFIG
    try:
        chunk_y = cfg.Int32(y // cfg.chunk_h)
        pixel_y = y % cfg.chunk_h
        chunk_x = cfg.Int32(x // cfg.chunk_w)
        pixel_x = x % cfg.chunk_w
        vendor_tic = float(_WORKER_EXP.GetIntensity(cfg.layer_int32, chunk_y, chunk_x, pixel_y, pixel_x))
        try:
            spec_full = np.asarray(
                _WORKER_EXP.ReadSpectra(cfg.Int32(x), cfg.Int32(y), cfg.layer_int32),
                dtype=np.uint64 if cfg.keep_integer else np.float64,
            )
        except Exception:
            if abs(vendor_tic) < 1e-10:
                return None, 0.0, 2
            return None, vendor_tic, 0
        if spec_full.size < cfg.i1:
            return None, vendor_tic, 0
        return spec_full[cfg.i0:cfg.i1], vendor_tic, 1
    except Exception:
        return None, 0.0, 0


def _align_source_window(source: np.ndarray) -> np.ndarray:
    """Resample + compiled alignment + final slice for one source window."""
    final = slice(_WORKER_FINAL_I0, _WORKER_FINAL_I1)
    if _WORKER_AXES_MATCH and not _WORKER_COMPILED_ALIGNMENT:
        return source[final]
    reference = source if _WORKER_AXES_MATCH else apply_prepared_resampler(source, _WORKER_SOURCE_RESAMPLER)
    aligned = apply_compiled_alignment(reference, _WORKER_COMPILED_ALIGNMENT)[final]
    return np.ma.filled(aligned, 0) if _WORKER_CONFIG.keep_integer else aligned


def extract_pixel_aligned(x: int, y: int) -> Tuple[np.ndarray, float, int]:
    """Return aligned spectrum, vendor TIC, and status.

    status: 1 = spectrum read, 2 = legitimate empty pixel, 0 = failed read/alignment.
    """
    global _WORKER_EXP, _WORKER_CONFIG, _WORKER_SOURCE_RESAMPLER, _WORKER_AXES_MATCH
    global _WORKER_FINAL_I0, _WORKER_FINAL_I1, _WORKER_COMPILED_ALIGNMENT
    cfg = _WORKER_CONFIG
    final_n_bins = int(_WORKER_FINAL_I1 - _WORKER_FINAL_I0)
    dtype = np.uint64 if cfg.keep_integer else np.float64
    zeros = np.zeros(final_n_bins, dtype=dtype)
    try:
        chunk_y = cfg.Int32(y // cfg.chunk_h)
        pixel_y = y % cfg.chunk_h
        chunk_x = cfg.Int32(x // cfg.chunk_w)
        pixel_x = x % cfg.chunk_w
        vendor_tic = float(_WORKER_EXP.GetIntensity(cfg.layer_int32, chunk_y, chunk_x, pixel_y, pixel_x))
        try:
            spec_full = np.asarray(
                _WORKER_EXP.ReadSpectra(cfg.Int32(x), cfg.Int32(y), cfg.layer_int32),
                dtype=dtype,
            )
        except Exception:
            if abs(vendor_tic) < 1e-10:
                return zeros, 0.0, 2
            return zeros, vendor_tic, 0
        if spec_full.size < cfg.i1:
            return zeros, vendor_tic, 0
        return _align_source_window(spec_full[cfg.i0:cfg.i1]), vendor_tic, 1
    except Exception:
        return zeros, 0.0, 0

def integrate_master_peaks(spectra,master_peaktable,baseline_mask=None):
    """Henderson: raw sums over each supplied inclusive window, unchanged.

    Do not repartition overlapping windows, clip negative values, subtract a
    baseline, or round the input before summing. Output retains float64 precision until final count quantization.
    """
    matrix=np.asarray(spectra)
    table=np.asarray(master_peaktable,dtype=np.float64)
    if matrix.ndim!=2 or not np.all(np.isfinite(matrix)):
        raise ValueError("Peak integration requires a finite pixel-by-bin matrix.")
    if table.ndim!=2 or table.shape[1]<2:
        raise ValueError("Peak table must have begin/end columns.")
    if baseline_mask is not None and np.any(baseline_mask):
        raise ValueError("Baseline subtraction is not part of Henderson integration.")
    bounds=table[:,:2]
    if (not np.all(np.isfinite(bounds)) or np.any(bounds!=np.floor(bounds)) or
        np.any(bounds[:,0]<0) or np.any(bounds[:,1]>=matrix.shape[1]) or
        np.any(bounds[:,1]<bounds[:,0])):
        raise ValueError("Peak bounds must be valid zero-based inclusive integer indices.")
    from .count_storage import sum_uint64
    exact = matrix.dtype == np.dtype("uint64")
    output = np.empty((len(matrix), len(table)), dtype=np.uint64 if exact else np.float64)
    for i, (begin, end) in enumerate(bounds.astype(np.int64)):
        window = matrix[:, begin:end + 1]
        output[:, i] = sum_uint64(window, axis=1) if exact else window.sum(axis=1, dtype=np.float64)
    return output


def _classify_batch_spectrum(spec, x: int, y: int) -> Tuple[Optional[np.ndarray], float, int]:
    """Map one batch-read spectrum to (source window, vendor TIC, status).

    Same semantics as extract_pixel_source: status 1 = spectrum read,
    2 = legitimate empty pixel, 0 = failed read.
    """
    cfg = _WORKER_CONFIG
    try:
        chunk_y = cfg.Int32(y // cfg.chunk_h)
        pixel_y = y % cfg.chunk_h
        chunk_x = cfg.Int32(x // cfg.chunk_w)
        pixel_x = x % cfg.chunk_w
        vendor_tic = float(_WORKER_EXP.GetIntensity(cfg.layer_int32, chunk_y, chunk_x, pixel_y, pixel_x))
        if spec is None:
            if abs(vendor_tic) < 1e-10:
                return None, 0.0, 2
            return None, vendor_tic, 0
        spec_full = np.asarray(spec, dtype=np.uint64 if cfg.keep_integer else np.float64)
        if spec_full.size < cfg.i1:
            return None, vendor_tic, 0
        return spec_full[cfg.i0:cfg.i1], vendor_tic, 1
    except Exception:
        return None, 0.0, 0


def _collect_pixel_block(x0: int, x1: int, y0: int, y1: int,
                         final_n_bins: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Read pixels in [y0:y1) x [x0:x1) and return (spectra, vendor_tic, failed, empty).

    With a fused export operator the pixels are read unaligned and the whole
    block is aligned in one vectorized tap pass (identical values and NaN
    semantics to the per-pixel pipeline, ~5x faster numeric stage).  Without
    one, this is the legacy per-pixel alignment path.  Returns None when the
    cancel event fires mid-block (checked once per row, as before).
    """
    n_local = (y1 - y0) * (x1 - x0)
    spectra = np.zeros((n_local, final_n_bins),
                       dtype=np.uint64 if _WORKER_CONFIG.keep_integer else np.float64)
    vendor_tic = np.zeros(n_local, dtype=np.float64)
    failed = np.zeros(n_local, dtype=np.uint8)
    empty = np.zeros(n_local, dtype=np.uint8)
    fused = _WORKER_FUSED_OP
    cfg = _WORKER_CONFIG

    def cancelled() -> bool:
        if _WORKER_CANCEL_EVENT is None:
            return False
        try:
            return bool(_WORKER_CANCEL_EVENT.is_set())
        except Exception:
            return False

    # Native reader: read whole blocks in file-ordered batches (runs of
    # byte-adjacent chunk-row pixels merge into sequential preads inside
    # read_pixels) instead of one syscall per pixel. The vendor DLL path has
    # no batch API and keeps the per-pixel loops.
    batch_read = getattr(_WORKER_EXP, "read_spectra_batch", None)

    if batch_read is not None:
        # Cropping reduces output size, but each decode still materializes the
        # FULL source spectrum. Bound that live set and visit physical indices
        # in order; scatter into the caller's raster-order output afterwards.
        coordinates = [(x, y, (y-y0)*(x1-x0)+(x-x0))
                       for y in range(y0, y1) for x in range(x0, x1)]
        if hasattr(_WORKER_EXP, "pixel_index"):
            coordinates.sort(key=lambda c: _WORKER_EXP.pixel_index(c[0], c[1], cfg.layer_int32))
        source_bins = int(getattr(_WORKER_EXP, "bins", cfg.i1))
        per_batch = max(1, (64 << 20) // max(8, source_bins * 8))
        raw = np.zeros((n_local, int(cfg.i1)-int(cfg.i0)), dtype=np.float64) if fused is not None else None
        for offset in range(0, len(coordinates), per_batch):
            if cancelled():
                return None
            group = coordinates[offset:offset+per_batch]
            try:
                values = list(batch_read([c[0] for c in group], [c[1] for c in group], cfg.layer_int32))
                if len(values) != len(group):
                    raise ValueError("Native batch returned the wrong pixel count.")
            except Exception:
                values = None
            for i, (x, y, position) in enumerate(group):
                source, tic_value, status = (extract_pixel_source(x, y) if values is None else
                    _classify_batch_spectrum(values[i], x, y))
                vendor_tic[position] = tic_value
                if status == 1 and source is not None:
                    if raw is not None:
                        raw[position] = source
                    else:
                        try:
                            spectra[position] = _align_source_window(source)
                        except Exception:
                            status = 0
                failed[position] = status == 0
                empty[position] = status == 2
            # Do not retain the preceding full batch while decoding the next.
            del values
        if raw is not None:
            spectra[:] = apply_tap_operator(raw, fused)
            spectra[np.nonzero(failed | empty)[0]] = 0.0
        return spectra, vendor_tic, failed, empty

    if fused is None:
        # Same file-ordered batch read as the fused path; spectra are then
        # aligned per pixel exactly like the legacy per-pixel loop.
        legacy_batch = None
        if batch_read is not None:
            xs = [x for _yy in range(y0, y1) for x in range(x0, x1)]
            ys = [y for y in range(y0, y1) for _xx in range(x0, x1)]
            try:
                legacy_batch = list(batch_read(xs, ys, cfg.layer_int32))
            except Exception:
                legacy_batch = None
        position = 0
        for y in range(y0, y1):
            if cancelled():
                return None
            for x in range(x0, x1):
                if legacy_batch is not None:
                    source, tic_value, status = _classify_batch_spectrum(legacy_batch[position], x, y)
                    if status == 1:
                        try:
                            spectra[position] = _align_source_window(source)
                        except Exception:
                            tic_value, status = 0.0, 0
                else:
                    spectrum, tic_value, status = extract_pixel_aligned(x, y)
                    spectra[position] = spectrum
                vendor_tic[position] = tic_value
                if status == 0:
                    failed[position] = 1
                elif status == 2:
                    empty[position] = 1
                position += 1
        return spectra, vendor_tic, failed, empty

    raw = np.zeros((n_local, int(cfg.i1) - int(cfg.i0)), dtype=np.float64)
    position = 0
    spectra_batch = None
    if batch_read is not None and not cancelled():
        xs = [x for _yy in range(y0, y1) for x in range(x0, x1)]
        ys = [y for y in range(y0, y1) for _xx in range(x0, x1)]
        try:
            spectra_batch = list(batch_read(xs, ys, cfg.layer_int32))
        except Exception:
            spectra_batch = None
    for y in range(y0, y1):
        if cancelled():
            return None
        for x in range(x0, x1):
            if spectra_batch is not None:
                source, tic_value, status = _classify_batch_spectrum(spectra_batch[position], x, y)
            else:
                source, tic_value, status = extract_pixel_source(x, y)
            vendor_tic[position] = tic_value
            if source is not None:
                raw[position] = source
            if status == 0:
                failed[position] = 1
            elif status == 2:
                empty[position] = 1
            position += 1
    spectra[:] = apply_tap_operator(raw, fused)
    # Failed/empty pixels must stay all-zero like the legacy path (the tap
    # operator would otherwise leave NaN in invalid bins for those rows).
    bad = np.nonzero(failed | empty)[0]
    if bad.size:
        spectra[bad] = 0.0
    return spectra, vendor_tic, failed, empty


def worker_process_row_block(task: Tuple[int, int]) -> Tuple[int, int, int, int, int, bool]:
    """Read/process a contiguous block of image rows and write it in one HDF5 open."""
    global _WORKER_CONFIG, _WORKER_H5_PATH, _WORKER_LOCK, _WORKER_MASTER_PEAKS
    global _WORKER_DO_PEAKS, _WORKER_SAVE_RAW, _WORKER_SAVE_PEAKS
    global _WORKER_CANCEL_EVENT, _WORKER_FINAL_I0, _WORKER_FINAL_I1

    y0, y1 = int(task[0]), int(task[1])
    cfg = _WORKER_CONFIG
    if _WORKER_CANCEL_EVENT is not None:
        try:
            if _WORKER_CANCEL_EVENT.is_set():
                return y0, y1, 0, 0, 0, True
        except Exception:
            pass

    rows = max(0, y1 - y0)
    n_local_pixels = rows * cfg.xpixels
    final_n_bins = int(_WORKER_FINAL_I1 - _WORKER_FINAL_I0)

    collected = _collect_pixel_block(0, cfg.xpixels, y0, y1, final_n_bins)
    if collected is None:
        return y0, y1, 0, 0, 0, True
    spectra, vendor_tic, failed, empty = collected

    peaks_intensity = None
    if _WORKER_DO_PEAKS and _WORKER_SAVE_PEAKS and _WORKER_MASTER_PEAKS.shape[0] > 0:
        peaks_intensity = integrate_master_peaks(spectra, _WORKER_MASTER_PEAKS, _WORKER_BASELINE_MASK)

    if _WORKER_CANCEL_EVENT is not None:
        try:
            if _WORKER_CANCEL_EVENT.is_set():
                return y0, y1, 0, 0, 0, True
        except Exception:
            pass

    from .count_storage import uint32_counts
    if _WORKER_SAVE_RAW:
        spectra = uint32_counts(spectra, "Staging continuous intensity")
    if peaks_intensity is not None:
        peaks_intensity = uint32_counts(peaks_intensity, "Staging centroid intensity")
    vendor_tic = uint32_counts(vendor_tic, "Staging vendor TIC")
    start_index = y0 * cfg.xpixels
    end_index = y1 * cfg.xpixels
    try:
        with _WORKER_LOCK:
            with h5py.File(_WORKER_H5_PATH, "a") as h5:
                if _WORKER_SAVE_RAW and continuous_intensity_path(STAGING_LAYER) in h5:
                    h5[continuous_intensity_path(STAGING_LAYER)][start_index:end_index] = spectra
                h5[f"{ENGINE_GROUP}/vendor_tic_image"][start_index:end_index] = vendor_tic
                if peaks_intensity is not None and centroid_intensity_path(STAGING_LAYER) in h5:
                    h5[centroid_intensity_path(STAGING_LAYER)][start_index:end_index] = peaks_intensity
                h5[f"{ENGINE_GROUP}/quality/failed_pixel_mask"][start_index:end_index] = failed
                h5[f"{ENGINE_GROUP}/quality/empty_pixel_mask"][start_index:end_index] = empty
    except Exception as exc:
        print(f"ERROR writing row block {y0}:{y1}: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"Failed writing row block {y0}:{y1}: {exc}") from exc

    return (
        y0,
        y1,
        int(n_local_pixels),
        int(np.sum(failed)),
        int(np.sum(empty)),
        False,
    )

def worker_process_rect_block(task: Tuple[int, int, int, int]) -> Tuple[int, int, int, int, int, bool]:
    """Process a rectangular pixel span, used only for watchdog recovery.

    Normal conversion uses complete row blocks for efficiency.  If a row block
    stalls in native vendor code, recovery can narrow the work to one row and
    then smaller X spans without rerunning already completed pixels.
    """
    global _WORKER_CONFIG, _WORKER_H5_PATH, _WORKER_LOCK, _WORKER_MASTER_PEAKS
    global _WORKER_DO_PEAKS, _WORKER_SAVE_RAW, _WORKER_SAVE_PEAKS
    global _WORKER_CANCEL_EVENT, _WORKER_FINAL_I0, _WORKER_FINAL_I1

    y0, y1, x0, x1 = map(int, task)
    cfg = _WORKER_CONFIG
    y0 = max(0, min(y0, cfg.ypixels))
    y1 = max(y0, min(y1, cfg.ypixels))
    x0 = max(0, min(x0, cfg.xpixels))
    x1 = max(x0, min(x1, cfg.xpixels))
    if _WORKER_CANCEL_EVENT is not None:
        try:
            if _WORKER_CANCEL_EVENT.is_set():
                return y0, y1, 0, 0, 0, True
        except Exception:
            pass

    rows = y1 - y0
    cols = x1 - x0
    n_local_pixels = rows * cols
    final_n_bins = int(_WORKER_FINAL_I1 - _WORKER_FINAL_I0)

    collected = _collect_pixel_block(x0, x1, y0, y1, final_n_bins)
    if collected is None:
        return y0, y1, 0, 0, 0, True
    spectra, vendor_tic, failed, empty = collected

    peaks_intensity = None
    if _WORKER_DO_PEAKS and _WORKER_SAVE_PEAKS and _WORKER_MASTER_PEAKS.shape[0] > 0:
        peaks_intensity = integrate_master_peaks(spectra, _WORKER_MASTER_PEAKS, _WORKER_BASELINE_MASK)

    from .count_storage import uint32_counts
    if _WORKER_SAVE_RAW:
        spectra = uint32_counts(spectra, "Staging continuous intensity")
    if peaks_intensity is not None:
        peaks_intensity = uint32_counts(peaks_intensity, "Staging centroid intensity")
    vendor_tic = uint32_counts(vendor_tic, "Staging vendor TIC")
    # The rectangle may cover partial rows, so write one contiguous X span per row.
    try:
        with _WORKER_LOCK:
            with h5py.File(_WORKER_H5_PATH, "a") as h5:
                local0 = 0
                for y in range(y0, y1):
                    local1 = local0 + cols
                    start_index = y * cfg.xpixels + x0
                    end_index = y * cfg.xpixels + x1
                    if _WORKER_SAVE_RAW and continuous_intensity_path(STAGING_LAYER) in h5:
                        h5[continuous_intensity_path(STAGING_LAYER)][start_index:end_index] = spectra[local0:local1]
                    h5[f"{ENGINE_GROUP}/vendor_tic_image"][start_index:end_index] = vendor_tic[local0:local1]
                    if peaks_intensity is not None and centroid_intensity_path(STAGING_LAYER) in h5:
                        h5[centroid_intensity_path(STAGING_LAYER)][start_index:end_index] = peaks_intensity[local0:local1]
                    h5[f"{ENGINE_GROUP}/quality/failed_pixel_mask"][start_index:end_index] = failed[local0:local1]
                    h5[f"{ENGINE_GROUP}/quality/empty_pixel_mask"][start_index:end_index] = empty[local0:local1]
                    local0 = local1
    except Exception as exc:
        print(f"ERROR writing recovery block y={y0}:{y1}, x={x0}:{x1}: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        raise RuntimeError(f"Failed writing recovery block y={y0}:{y1}, x={x0}:{x1}: {exc}") from exc

    return y0, y1, int(n_local_pixels), int(np.sum(failed)), int(np.sum(empty)), False

def calculate_rows_per_task(
    xpixels: int,
    n_bins: int,
    n_master: int,
    *,
    save_raw: bool,
    do_peak_picking: bool,
    target_mib: int = ROW_BLOCK_TARGET_MIB,
) -> int:
    bytes_per_pixel = 16  # TICs, masks, and small overhead.
    if save_raw or do_peak_picking:
        bytes_per_pixel += int(n_bins) * 4
    if do_peak_picking and n_master > 0:
        bytes_per_pixel += int(n_master) * 4
    bytes_per_row = max(1, int(xpixels) * bytes_per_pixel)
    target_bytes = max(1, int(target_mib)) * 1024 * 1024
    return max(1, min(MAX_ROWS_PER_TASK, target_bytes // bytes_per_row))

def make_row_blocks(ypixels: int, rows_per_task: int) -> List[Tuple[int, int]]:
    rows_per_task = max(1, int(rows_per_task))
    return [
        (start, min(int(ypixels), start + rows_per_task))
        for start in range(0, int(ypixels), rows_per_task)
    ]

def _write_partial_failure_metadata(partial_path: str, message: str, cancelled: bool) -> None:
    if not os.path.exists(partial_path):
        return
    try:
        with h5py.File(partial_path, "a") as h5:
            h5.attrs["export_complete"] = 0
            h5.attrs["export_cancelled"] = int(bool(cancelled))
            h5.attrs["failure_message"] = str(message)[:4096]
            h5.attrs["stopped_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    except Exception:
        pass

def _quarantine_failure_diagnostic(partial_path: str) -> str:
    """Move an incomplete export out of the deliverable folder.

    A failed/cancelled conversion keeps its partial HDF5 (it carries
    ``failure_message``/``export_complete=0`` and is useful to inspect), but leaving
    it where it was created makes ``*.h5`` globs - validation runs, batch re-runs,
    folder cleanup - pick up a file that was never completed. The diagnostic is
    therefore parked in a ``_failed_exports`` subfolder next to the output.
    Returns the new path, or ``""`` when there was nothing to move."""
    if not os.path.exists(partial_path):
        return ""
    target_dir = os.path.join(os.path.dirname(partial_path), "_failed_exports")
    try:
        os.makedirs(target_dir, exist_ok=True)
        target = os.path.join(target_dir, os.path.basename(partial_path))
        os.replace(partial_path, target)
        return target
    except Exception:
        return partial_path

def convert_one_aligned_v3_to_h5(
    meta_path: str,
    out_h5_path: str,
    reference_mass_axis: np.ndarray,
    aligned_sum_spectrum: np.ndarray,
    alignment_ops: List[Dict[str, Any]],
    final_n_bins: Optional[int] = None,
    final_i0: int = 0,
    final_i1: Optional[int] = None,
    layer_index: int = 0,
    compression: str = "gzip",
    compression_level: int = 4,
    workers: Optional[int] = None,
    do_peak_picking: bool = True,
    save_raw: bool = True,
    peak_ranges: Optional[List[Tuple[float, float, int]]] = None,
    numpeaks_per_range: int = 500,
    peak_processing: Optional[Dict[str, Any]] = None,
    master_peaktable_override: Optional[np.ndarray] = None,
    master_mzs_override: Optional[np.ndarray] = None,
    master_peak_source: str = "per-file SUMSPECTRA",
    master_source_metadata: Optional[Dict[str, Any]] = None,
    row_block_target_mib: int = ROW_BLOCK_TARGET_MIB,
    cancel_event: Optional[threading.Event] = None,
    progress_callback=None,
    log_callback=None,
):
    """Convert one V3 file into a canonical-path staging file via multicore extraction."""
    def log(message: str) -> None:
        if log_callback:
            log_callback(message)
        else:
            print(message)

    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Meta file not found: {meta_path}")
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelled("Conversion cancelled before the file was opened.")

    save_peakpicked = bool(do_peak_picking)
    if not (bool(save_raw) or save_peakpicked):
        raise ValueError("Nothing selected to save. Enable raw spectra and/or peak picking.")

    config = load_experiment_config(meta_path)
    if not (0 <= int(layer_index) < config.layers):
        raise ValueError(f"layer_index must be between 0 and {config.layers - 1}. Got {layer_index}")

    reference_mass = validate_mass_axis(reference_mass_axis, name="reference mass axis", min_points=2)
    if final_i1 is None:
        final_i1 = int(final_n_bins) if final_n_bins is not None else int(reference_mass.size)
    final_i0 = max(0, min(int(final_i0), int(reference_mass.size)))
    final_i1 = max(final_i0, min(int(final_i1), int(reference_mass.size)))
    n_bins = final_i1 - final_i0
    if n_bins <= 1:
        raise ValueError("The final common mass interval contains fewer than two bins.")

    final_mass_axis = reference_mass[final_i0:final_i1]

    src_i0, src_i1 = source_window_for_reference(config.mass_axis, reference_mass)
    source_mass_axis = config.mass_axis[src_i0:src_i1]
    xp, yp = int(config.xpixels), int(config.ypixels)
    n_pixels = xp * yp
    if n_pixels <= 0:
        raise ValueError("The V3 image contains no pixels.")
    comp, comp_opts = filters.resolve(compression, compression_level)

    aligned_sum_full = np.asarray(aligned_sum_spectrum, dtype=np.float64)
    if aligned_sum_full.ndim != 1 or aligned_sum_full.size < final_i1:
        raise ValueError("Aligned SUMSPECTRA does not cover the final common mass interval.")
    aligned_sum = aligned_sum_full[final_i0:final_i1]
    aligned_sum_clean = np.nan_to_num(aligned_sum, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    clipped_peak_ranges: List[Tuple[float, float, int]] = []
    if do_peak_picking:
        clipped_peak_ranges = clip_peak_ranges_to_axis(peak_ranges, final_mass_axis)
        if master_peaktable_override is not None or master_mzs_override is not None:
            if master_peaktable_override is None or master_mzs_override is None:
                raise ValueError("Both master_peaktable_override and master_mzs_override are required together.")
            master_peaktable = np.asarray(master_peaktable_override, dtype=np.float64)
            master_mzs = np.asarray(master_mzs_override, dtype=np.float64)
            if master_peaktable.ndim != 2 or master_peaktable.shape[1] != 6:
                raise ValueError("Master peak table override must have shape (n_peaks, 6).")
            if master_peaktable.shape[0] != master_mzs.size:
                raise ValueError("Master peak table and master m/z array have different lengths.")
            if master_peaktable.size:
                index_columns = master_peaktable[:, [0, 1, 2, 3]]
                if np.any(index_columns < 0) or np.any(index_columns >= n_bins):
                    raise ValueError("Master peak table contains indices outside the final mass axis.")
            log(f"Using shared master peak table from {master_peak_source}: {len(master_mzs)} peaks")
        else:
            master_peaktable, master_mzs, clipped_peak_ranges, per_file_peak_stats, _processed_source, per_file_processing_meta = detect_peaks_with_qc(
                aligned_sum_clean,
                final_mass_axis,
                clipped_peak_ranges,
                numpeaks_per_range,
                **dict(peak_processing or {}),
            )
            if master_source_metadata is None:
                master_source_metadata = {}
            master_source_metadata = {
                **dict(master_source_metadata or {}),
                "peak_processing": per_file_processing_meta,
                "peak_stats": per_file_peak_stats,
            }
            log(f"Detected per-file master peaks: {len(master_mzs)}")
    else:
        master_peaktable = np.zeros((0, 6), dtype=np.float64)
        master_mzs = np.zeros((0,), dtype=np.float64)

    if do_peak_picking and len(master_mzs) == 0:
        message = (
            "Peak picking is enabled, but the selected master-peak source produced no peaks "
            "inside the final mass interval."
        )
        if not save_raw:
            raise ValueError(message + " Enable raw spectra or adjust the peak-picking settings.")
        log("Warning: " + message + " Raw spectra will still be exported.")

    out_abs = os.path.abspath(out_h5_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    partial_path = f"{out_abs}.{uuid.uuid4().hex[:8]}.partial.h5"
    log(f"Creating aligned HDF5 through temporary file: {partial_path}")
    log(
        f"Final common mass range: {final_mass_axis[0]:.6f} - "
        f"{final_mass_axis[-1]:.6f} m/z | bins: {n_bins}"
    )

    row_chunk = max(1, min(64, n_pixels))
    linear_chunk = max(1, min(n_pixels, max(1024, row_chunk)))
    col_chunk = max(1, min(n_bins, 4096))
    peak_chunk = max(1, min(max(1, len(master_mzs)), 512))

    try:
        with h5py.File(partial_path, "w", libver="earliest") as h5:
            h5.attrs["hdf5_schema_version"] = HDF5_SCHEMA_VERSION
            h5.attrs["converter_script_version"] = SCRIPT_VERSION
            h5.attrs["scientific_libraries_json"] = json.dumps(scientific_library_versions(), sort_keys=True)
            h5.attrs["export_complete"] = 0
            h5.attrs["export_cancelled"] = 0
            h5.attrs["created_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
            h5.attrs["source_meta"] = str(meta_path)
            h5.attrs["layer_index"] = int(layer_index)
            h5.attrs["xpixels"] = xp
            h5.attrs["ypixels"] = yp
            h5.attrs["n_bins"] = n_bins
            h5.attrs["n_pixels"] = n_pixels
            h5.attrs["pixel_layout"] = "flat"
            h5.attrs["aligned_to_reference_mass_axis"] = 1
            h5.attrs["reference_mass_axis_sha256_float64_le"] = array_sha256(reference_mass)
            h5.attrs["final_mass_i0"] = int(final_i0)
            h5.attrs["final_mass_i1"] = int(final_i1)
            h5.attrs["alignment_operations_count"] = len(alignment_ops or [])
            h5.attrs["peak_picking_enabled"] = int(bool(do_peak_picking))
            h5.attrs["save_raw_spectra"] = int(bool(save_raw))
            h5.attrs["save_peakpicked"] = int(bool(save_peakpicked))
            h5.attrs["master_peak_source"] = str(master_peak_source if do_peak_picking else "none")
            h5.attrs["Converted_Mass_Min"] = float(final_mass_axis[0])
            h5.attrs["Converted_Mass_Max"] = float(final_mass_axis[-1])
            h5.attrs["source_mass_i0"] = int(src_i0)
            h5.attrs["source_mass_i1"] = int(src_i1)
            h5.attrs["Shots"] = config.shots
            h5.attrs["FoV"] = config.FoV
            h5.attrs["Gun"] = config.gun
            h5.attrs["Pulselength"] = config.dutycycle
            h5.attrs["BiasVoltage"] = config.biasvoltage
            h5.attrs["Polarity"] = config.polarity
            h5.attrs["Org_MassRangeStart"] = float(config.mass_axis[0])
            h5.attrs["Org_MassRangeEnd"] = float(config.mass_axis[-1])
            h5.attrs["Version"] = config.version

            # Canonical payload: flattened profile spectra for this source layer.
            if save_raw:
                continuous = h5.require_group("continuous")
                continuous.create_dataset("mz", data=final_mass_axis.astype(np.float32), compression=comp, compression_opts=comp_opts)
                continuous_layer = continuous.require_group("layer").require_group(str(STAGING_LAYER))
                continuous_layer.attrs["source_layer"] = int(layer_index) + 1
                continuous_layer.create_dataset(
                    "intensity",
                    shape=(n_pixels, n_bins),
                    dtype=np.uint32,
                    chunks=(row_chunk, col_chunk),
                    compression=comp, compression_opts=comp_opts,
                    shuffle=True,
                )

            # Canonical payload: peak-picked intensities (combined feature axis).
            if do_peak_picking and len(master_mzs) > 0:
                centroid = h5.require_group("centroid")
                centroid.attrs["storage"] = "combined"
                centroid_mz_ds = centroid.create_dataset(
                    "mz",
                    data=master_mzs.astype(np.float64),
                    compression=comp, compression_opts=comp_opts,
                )
                centroid_mz_ds.attrs["units"] = "m/z"
                centroid_layer = centroid.require_group("layer").require_group(str(STAGING_LAYER))
                centroid_layer.attrs["source_layer"] = int(layer_index) + 1
                centroid_intensity_ds = centroid_layer.create_dataset(
                    "intensity",
                    shape=(n_pixels, len(master_mzs)),
                    dtype=np.uint32,
                    chunks=(row_chunk, peak_chunk),
                    compression=comp, compression_opts=comp_opts,
                    shuffle=True,
                )
                centroid_intensity_ds.attrs["meaning"] = "Integrated intensity from begin_index through end_index, inclusive"
                centroid_intensity_ds.attrs["columns_match"] = "/centroid/mz"

            # Private engine bookkeeping: never part of a public format and
            # deleted together with the staging file after canonical assembly.
            engine = h5.require_group(ENGINE_GROUP)
            engine.create_dataset("mass_axis", data=final_mass_axis.astype(np.float64))
            peaktable_ds = engine.create_dataset(
                "peaktable",
                data=master_peaktable.astype(np.float64),
                compression=comp, compression_opts=comp_opts,
            )
            peaktable_ds.attrs["columns"] = np.asarray(
                [
                    "begin_index",
                    "end_index",
                    "midpoint_index",
                    "centroid_index",
                    "source_area",
                    "accurate_centroid_index",
                ],
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            peaktable_ds.attrs["index_base"] = 0
            peaktable_ds.attrs["index_axis"] = f"{ENGINE_GROUP}/mass_axis"

            if do_peak_picking:
                write_json_dataset(h5, f"{ENGINE_GROUP}/metadata_json", {
                    "source": master_peak_source,
                    "num_peaks": int(len(master_mzs)),
                    "numpeaks_per_range": int(numpeaks_per_range),
                    "peak_ranges": clipped_peak_ranges,
                    "peak_range_settings": make_json_safe((peak_processing or {}).get("peak_range_settings", [])),
                    "mass_axis_min": float(final_mass_axis[0]),
                    "mass_axis_max": float(final_mass_axis[-1]),
                    "script_version": SCRIPT_VERSION,
                    "scientific_libraries": scientific_library_versions(),
                    "source_metadata": make_json_safe(master_source_metadata or {}),
                })
                h5.attrs["numpeaks_per_range"] = int(numpeaks_per_range)

            canonical_ops = [canonicalize_alignment_operation(op) for op in (alignment_ops or [])]

            engine.create_dataset(
                "vendor_tic_image",
                shape=(n_pixels,),
                dtype=np.uint32,
                chunks=(linear_chunk,),
                compression=comp, compression_opts=comp_opts,
                shuffle=True,
            ).attrs["meaning"] = "Vendor GetIntensity TIC rounded to uint32 before mass-window/alignment processing"
            engine.create_dataset(
                "quality/failed_pixel_mask",
                shape=(n_pixels,),
                dtype=np.uint8,
                chunks=(linear_chunk,),
                compression=comp, compression_opts=comp_opts,
                shuffle=True,
            )
            engine.create_dataset(
                "quality/empty_pixel_mask",
                shape=(n_pixels,),
                dtype=np.uint8,
                chunks=(linear_chunk,),
                compression=comp, compression_opts=comp_opts,
                shuffle=True,
            )

        rows_per_task = calculate_rows_per_task(
            xp,
            n_bins,
            len(master_mzs),
            save_raw=save_raw,
            do_peak_picking=do_peak_picking,
            target_mib=row_block_target_mib,
        )
        row_blocks = make_row_blocks(yp, rows_per_task)
        resolved_workers = resolve_workers_per_file(workers, max_units=len(row_blocks))
        log(describe_multicore_mode(workers, max_units=len(row_blocks)))
        log(f"Row-block size: {rows_per_task} row(s); tasks: {len(row_blocks)}")

        ctx = mp.get_context("spawn")
        failed_pixels_total = 0
        empty_pixels_total = 0
        processed = 0
        conversion_watchdog_used = False
        conversion_watchdog_stall_count = 0
        conversion_watchdog_unrecoverable_pixels = 0

        with ctx.Manager() as manager:
            process_cancel = manager.Event()
            bridge_stop, bridge_thread = start_cancel_bridge(cancel_event, process_cancel)

            def make_worker_initargs(active_lock):
                return (
                    meta_path,
                    int(layer_index),
                    int(src_i0),
                    int(src_i1),
                    xp,
                    yp,
                    int(config.chunk_h),
                    int(config.chunk_w),
                    partial_path,
                    active_lock,
                    master_peaktable.astype(np.float64),
                    bool(do_peak_picking),
                    bool(save_raw),
                    bool(save_peakpicked),
                    source_mass_axis.astype(np.float64),
                    reference_mass.astype(np.float64),
                    int(final_i0),
                    int(final_i1),
                    canonical_ops,
                    process_cancel,
                    baseline_peak_mask(master_peaktable,final_mass_axis,(peak_processing or {}).get("peak_range_settings",[])),
                )

            def consume_result(result):
                nonlocal processed, failed_pixels_total, empty_pixels_total
                _, _, pixel_count, failed_count, empty_count, cancelled = result
                if cancelled or (cancel_event is not None and cancel_event.is_set()):
                    process_cancel.set()
                    raise ConversionCancelled(f"Conversion cancelled while exporting {Path(meta_path).name}.")
                processed += int(pixel_count)
                failed_pixels_total += int(failed_count)
                empty_pixels_total += int(empty_count)
                if progress_callback:
                    progress_callback(processed, n_pixels)

            def isolated_call(func, task, timeout_s, label):
                """Run one recovery task in a fresh process with a hard timeout."""
                retry_lock = manager.Lock()
                retry_pool = ctx.Pool(
                    processes=1,
                    initializer=worker_init,
                    initargs=make_worker_initargs(retry_lock),
                    maxtasksperchild=1,
                )
                async_result = retry_pool.apply_async(func, (task,))
                started = time.monotonic()
                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            process_cancel.set()
                            retry_pool.terminate()
                            retry_pool.join()
                            raise ConversionCancelled(f"Conversion cancelled during watchdog recovery of {label}.")
                        try:
                            result = async_result.get(timeout=float(CONVERSION_WATCHDOG_POLL_SECONDS))
                            retry_pool.close()
                            retry_pool.join()
                            return result
                        except mp.TimeoutError:
                            elapsed = time.monotonic() - started
                            if elapsed >= float(timeout_s):
                                retry_pool.terminate()
                                retry_pool.join()
                                return None
                except Exception:
                    try:
                        retry_pool.terminate()
                    except Exception:
                        pass
                    try:
                        retry_pool.join()
                    except Exception:
                        pass
                    raise

            def mark_failed_span(y, x0, x1, reason):
                """Leave zero-valued data in place and mark unrecoverable pixels explicitly."""
                nonlocal processed, failed_pixels_total, conversion_watchdog_unrecoverable_pixels
                x0, x1, y = int(x0), int(x1), int(y)
                count = max(0, x1 - x0)
                if count <= 0:
                    return
                start_index = y * xp + x0
                end_index = y * xp + x1
                with h5py.File(partial_path, "a") as h5:
                    h5[f"{ENGINE_GROUP}/quality/failed_pixel_mask"][start_index:end_index] = np.ones(count, dtype=np.uint8)
                    h5[f"{ENGINE_GROUP}/quality/empty_pixel_mask"][start_index:end_index] = np.zeros(count, dtype=np.uint8)
                processed += count
                failed_pixels_total += count
                conversion_watchdog_unrecoverable_pixels += count
                log(
                    f"Conversion watchdog: marked {count} unrecoverable pixel(s) as failed "
                    f"at y={y}, x={x0}:{x1}. Reason: {reason}"
                )
                if progress_callback:
                    progress_callback(processed, n_pixels)

            def recover_x_span(y, x0, x1):
                width = int(x1 - x0)
                if width <= 0:
                    return
                timeout_s = (
                    CONVERSION_SINGLE_PIXEL_TIMEOUT_SECONDS
                    if width == 1 else CONVERSION_SPAN_RETRY_TIMEOUT_SECONDS
                )
                label = f"y={y}, x={x0}:{x1}"
                result = isolated_call(
                    worker_process_rect_block,
                    (int(y), int(y + 1), int(x0), int(x1)),
                    timeout_s,
                    label,
                )
                if result is not None:
                    consume_result(result)
                    return
                if width == 1:
                    mark_failed_span(y, x0, x1, f"native reader did not return within {timeout_s:.0f}s")
                    return
                mid = int(x0 + width // 2)
                log(f"Conversion watchdog: {label} still stalled; splitting into smaller X spans.")
                recover_x_span(y, x0, mid)
                recover_x_span(y, mid, x1)

            def recover_row_block(block):
                y0, y1 = map(int, block)
                label = f"rows {y0}:{y1}"
                log(f"Conversion watchdog: isolated retry for {label}.")
                result = isolated_call(
                    worker_process_row_block,
                    (y0, y1),
                    CONVERSION_ISOLATED_RETRY_TIMEOUT_SECONDS,
                    label,
                )
                if result is not None:
                    consume_result(result)
                    return
                log(
                    f"Conversion watchdog: {label} remained unresponsive in a fresh worker; "
                    "retrying one row at a time."
                )
                for y in range(y0, y1):
                    row_label = f"row {y}"
                    row_result = isolated_call(
                        worker_process_row_block,
                        (y, y + 1),
                        CONVERSION_ROW_RETRY_TIMEOUT_SECONDS,
                        row_label,
                    )
                    if row_result is not None:
                        consume_result(row_result)
                    else:
                        log(
                            f"Conversion watchdog: {row_label} remained unresponsive; "
                            "splitting the row by X coordinate."
                        )
                        recover_x_span(y, 0, xp)

            normal_lock = manager.Lock()
            pool = ctx.Pool(
                processes=resolved_workers,
                initializer=worker_init,
                initargs=make_worker_initargs(normal_lock),
                maxtasksperchild=CONVERSION_WORKER_MAX_TASKS_PER_CHILD,
            )
            pending = {
                index: (block, pool.apply_async(worker_process_row_block, (block,)))
                for index, block in enumerate(row_blocks)
            }
            last_completion = time.monotonic()
            last_wait_log = last_completion
            stalled = False
            try:
                while pending:
                    if cancel_event is not None and cancel_event.is_set():
                        process_cancel.set()
                        raise ConversionCancelled(f"Conversion cancelled while exporting {Path(meta_path).name}.")

                    completed_any = False
                    for index, (block, async_result) in list(pending.items()):
                        if not async_result.ready():
                            continue
                        result = async_result.get()
                        consume_result(result)
                        pending.pop(index, None)
                        completed_any = True
                        last_completion = time.monotonic()

                    if not pending:
                        break
                    if completed_any:
                        continue

                    now = time.monotonic()
                    waiting = now - last_completion
                    if now - last_wait_log >= 15.0:
                        remaining_pixels = sum((b[1] - b[0]) * xp for b, _ in pending.values())
                        log(
                            f"Conversion watchdog: waiting {waiting:.0f}s; "
                            f"{len(pending)} row block(s), {remaining_pixels:,} pixel(s) outstanding."
                        )
                        last_wait_log = now
                    if waiting >= float(CONVERSION_STALL_TIMEOUT_SECONDS):
                        stalled = True
                        conversion_watchdog_used = True
                        conversion_watchdog_stall_count += 1
                        log(
                            f"Conversion watchdog: no row block completed for {waiting:.0f}s. "
                            f"Terminating the stalled pool and recovering {len(pending)} unfinished block(s)."
                        )
                        break
                    time.sleep(float(CONVERSION_WATCHDOG_POLL_SECONDS))
            except Exception:
                process_cancel.set()
                pool.terminate()
                pool.join()
                raise
            else:
                if stalled:
                    pool.terminate()
                else:
                    pool.close()
                pool.join()

            if stalled and pending:
                # Ensure the partial HDF5 container is still healthy before retrying.
                try:
                    with h5py.File(partial_path, "a") as h5:
                        h5.flush()
                except Exception as exc:
                    raise RuntimeError(
                        "The conversion worker pool stalled while HDF5 was being accessed and the "
                        f"partial file can no longer be reopened safely: {exc}"
                    ) from exc
                for index in sorted(pending):
                    recover_row_block(pending[index][0])

            bridge_stop.set()
            if bridge_thread is not None:
                bridge_thread.join(timeout=1.0)

        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled(f"Conversion cancelled before finalizing {Path(meta_path).name}.")

        with h5py.File(partial_path, "a") as h5:
            h5.attrs["failed_pixel_count"] = int(failed_pixels_total)
            h5.attrs["failed_pixel_fraction"] = float(failed_pixels_total) / float(n_pixels)
            h5.attrs["empty_pixel_count"] = int(empty_pixels_total)
            h5.attrs["empty_pixel_fraction"] = float(empty_pixels_total) / float(n_pixels)
            h5.attrs["conversion_watchdog_used"] = int(bool(conversion_watchdog_used))
            h5.attrs["conversion_watchdog_stall_count"] = int(conversion_watchdog_stall_count)
            h5.attrs["conversion_watchdog_unrecoverable_pixel_count"] = int(conversion_watchdog_unrecoverable_pixels)
            h5.attrs["export_complete"] = 1
            h5.attrs["export_cancelled"] = 0
            h5.attrs["completed_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"

        os.replace(partial_path, out_abs)
        if failed_pixels_total:
            log(
                f"Warning: {failed_pixels_total:,}/{n_pixels:,} pixels failed and were written as zeros. "
                f"See {ENGINE_GROUP}/quality/failed_pixel_mask."
            )
        file_size = os.path.getsize(out_abs) / (1024 ** 2)
        log(f"Saved atomically: {out_abs} ({file_size:.2f} MB)")
        return out_abs

    except ConversionCancelled as exc:
        _write_partial_failure_metadata(partial_path, str(exc), cancelled=True)
        kept = _quarantine_failure_diagnostic(partial_path)
        log(f"Cancellation parked an incomplete diagnostic file at: {kept}" if kept
            else "Cancellation stopped before any HDF5 file was created.")
        raise
    except Exception as exc:
        _write_partial_failure_metadata(partial_path, str(exc), cancelled=False)
        kept = _quarantine_failure_diagnostic(partial_path)
        log(f"Conversion failed; incomplete diagnostic file parked at: {kept}" if kept
            else "Conversion failed before any HDF5 file was created.")
        raise
