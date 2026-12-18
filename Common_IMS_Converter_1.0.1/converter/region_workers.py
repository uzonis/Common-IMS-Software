from __future__ import annotations
"""Parallel regional spectrum extraction and local peak picking."""
import atexit, os, time, threading, multiprocessing as mp
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Callable
import numpy as np
from .models import ConversionCancelled
from .settings import REGION_MAX_WORKERS, REGION_WORKER_MAX_TASKS_PER_CHILD
from .diagnostics import diagnostic_event, diagnostic_exception, verbose_reads_enabled
from .layer_selection import parse_layer_selection
from .vendor import close_experiment, load_experiment_config
from .count_storage import add_uint64_counts
from .alignment import alignment_counts, arrays_close, compile_alignment_operations, prepare_linear_resampler, apply_compiled_alignment, apply_prepared_resampler, validate_mass_axis, select_mass_window, source_window_for_reference
from .peak_config import clip_peak_ranges_to_axis
from .peak_detection import detect_peaks_with_qc
from .peak_preprocessing import fractional_index_to_mz
from .roi import generate_grid_regions, read_roi_file, _iter_region_coordinates, _region_coordinate_count
from .multiprocessing_utils import start_cancel_bridge, iter_pool_results_with_watchdog
from .utils import resolve_workers_per_file, make_json_safe
from .cpu_affinity import allowed_cpu_count

_REGION_WORKER_EXP = None
_REGION_WORKER_CFG = None
_REGION_WORKER_LAYER_INT32 = None
_REGION_WORKER_SRC_I0 = None
_REGION_WORKER_SRC_I1 = None
_REGION_WORKER_SOURCE_MASS = None
_REGION_WORKER_REFERENCE_MASS = None
_REGION_WORKER_SOURCE_RESAMPLER = None
_REGION_WORKER_AXES_MATCH = False
_REGION_WORKER_FINAL_I0 = None
_REGION_WORKER_FINAL_I1 = None
_REGION_WORKER_COMPILED_ALIGNMENT = None
_REGION_WORKER_USE_ALIGNMENT = True
_REGION_WORKER_INT32 = None
_REGION_WORKER_CANCEL_EVENT = None
_REGION_WORKER_PEAK_RANGES = None
_REGION_WORKER_NUMPEAKS = 500
_REGION_WORKER_PEAK_PROCESSING = {}
_REGION_WORKER_ACTIVITY_QUEUE = None


def _region_heartbeat(stage: str, **fields: Any) -> None:
    """Best-effort worker activity heartbeat for the parent watchdog.

    Heartbeats are intentionally tiny and sparse. They let the watchdog distinguish
    a long-running 64x64 region from a genuinely wedged native reader.
    """
    global _REGION_WORKER_ACTIVITY_QUEUE
    q = _REGION_WORKER_ACTIVITY_QUEUE
    if q is None:
        return
    payload = {
        "stage": str(stage),
        "pid": int(os.getpid()),
        "monotonic": float(time.monotonic()),
    }
    payload.update(fields)
    try:
        q.put_nowait(payload)
    except Exception:
        pass


def region_worker_init(
    meta_path: str,
    layer_index: int,
    src_i0: int,
    src_i1: int,
    xpixels: int,
    ypixels: int,
    source_mass_axis: np.ndarray,
    reference_mass_axis: np.ndarray,
    final_i0: int,
    final_i1: int,
    alignment_ops: List[Dict[str, Any]],
    use_alignment: bool,
    cancel_event: Any,
    activity_queue: Any = None,
):
    """Initialize one sampled-region worker and compile invariant mappings once."""
    global _REGION_WORKER_EXP, _REGION_WORKER_CFG, _REGION_WORKER_LAYER_INT32
    global _REGION_WORKER_SRC_I0, _REGION_WORKER_SRC_I1, _REGION_WORKER_SOURCE_MASS
    global _REGION_WORKER_REFERENCE_MASS, _REGION_WORKER_SOURCE_RESAMPLER, _REGION_WORKER_AXES_MATCH
    global _REGION_WORKER_FINAL_I0, _REGION_WORKER_FINAL_I1, _REGION_WORKER_COMPILED_ALIGNMENT
    global _REGION_WORKER_USE_ALIGNMENT, _REGION_WORKER_INT32, _REGION_WORKER_CANCEL_EVENT
    global _REGION_WORKER_ACTIVITY_QUEUE

    _REGION_WORKER_ACTIVITY_QUEUE = activity_queue
    _region_heartbeat("init_start", meta_path=str(meta_path), layer_index=int(layer_index))
    diagnostic_event("region_worker_init_start", "Starting V3 regional worker", meta_path=meta_path, layer_index=layer_index)
    from .native_reader import native_reader_enabled, NativeExperiment
    if native_reader_enabled():
        # The native ims_native reader is the only V3 path in 0.7.0.
        open_start = time.monotonic()
        diagnostic_event("region_worker_native_open_start", "Opening native V3 reader", meta_path=meta_path)
        _REGION_WORKER_EXP = NativeExperiment(meta_path)
        diagnostic_event("region_worker_native_open_done", "Native V3 reader opened",
                         meta_path=meta_path, elapsed_s=time.monotonic() - open_start)
        _region_heartbeat("native_experiment_open_done", meta_path=str(meta_path))
        atexit.register(close_experiment, _REGION_WORKER_EXP)
        _REGION_WORKER_CFG = {"xpixels": int(xpixels), "ypixels": int(ypixels)}
        _REGION_WORKER_LAYER_INT32 = int(layer_index)
        _REGION_WORKER_SRC_I0 = int(src_i0)
        _REGION_WORKER_SRC_I1 = int(src_i1)
        _REGION_WORKER_SOURCE_MASS = np.asarray(source_mass_axis, dtype=np.float64)
        _REGION_WORKER_REFERENCE_MASS = np.asarray(reference_mass_axis, dtype=np.float64)
        _REGION_WORKER_AXES_MATCH = arrays_close(_REGION_WORKER_SOURCE_MASS, _REGION_WORKER_REFERENCE_MASS)
        _REGION_WORKER_SOURCE_RESAMPLER = (
            None if _REGION_WORKER_AXES_MATCH
            else prepare_linear_resampler(_REGION_WORKER_SOURCE_MASS, _REGION_WORKER_REFERENCE_MASS)
        )
        _REGION_WORKER_FINAL_I0 = int(final_i0)
        _REGION_WORKER_FINAL_I1 = int(final_i1)
        _REGION_WORKER_COMPILED_ALIGNMENT = (
            compile_alignment_operations(_REGION_WORKER_REFERENCE_MASS, alignment_ops)
            if use_alignment else []
        )
        _REGION_WORKER_USE_ALIGNMENT = bool(use_alignment)
        _REGION_WORKER_INT32 = int
        _REGION_WORKER_CANCEL_EVENT = cancel_event
        diagnostic_event(
            "region_worker_init_done",
            "Native V3 regional worker initialized",
            meta_path=meta_path, layer_index=layer_index, native_reader=True,
        )
        _region_heartbeat("init_done", meta_path=str(meta_path), native_reader=True)
        return
    # 0.7.0: native ims_native reader only — the Ionoptika pythonnet/coreclr
    # assembly path was removed; native_reader_enabled() is always True.
    raise RuntimeError(
        "V3 reading requires the native ims_native reader; the Ionoptika .NET "
        "assembly path no longer exists in 0.7.0."
    )

def _native_batch_reads(region_layer_key="layer_index"):
    """Return a callable(coords, default_layer) -> list[np.ndarray|None] when
    the native reader owns the worker Experiment (0.3.1 batched decode),
    else None so callers keep the per-pixel vendor loop."""
    exp = _REGION_WORKER_EXP
    if exp is None or not hasattr(exp, "read_spectra_batch"):
        return None
    return exp


def _collect_native_pixels(exp, coords, layer_value, native_threads,
                           cancel_event=None, heartbeat=None):
    """Decode all region pixels with the native batched reader.

    Returns (spectra_list, cancelled). Spectra entries are None on failure.
    Cancelling between batches keeps the watchdog/cancel latency bounded.
    """
    from concurrent.futures import ThreadPoolExecutor  # noqa: F401 (used by read_pixels)
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs_present = any(c[2] is not None for c in coords)
    if zs_present:
        # mixed/ROI Z coordinates: batch per layer to keep semantics simple
        spectra: List[Optional[np.ndarray]] = [None] * len(coords)
        by_layer: Dict[Any, List[int]] = {}
        for i, c in enumerate(coords):
            by_layer.setdefault(c[2] if c[2] is not None else layer_value, []).append(i)
        for layer, members in by_layer.items():
            part = exp.read_spectra_batch([xs[i] for i in members], [ys[i] for i in members],
                                          layer, threads=native_threads)
            for i, vals in zip(members, part):
                spectra[i] = vals
            if cancel_event is not None:
                try:
                    if cancel_event.is_set():
                        return spectra, True
                except Exception:
                    pass
            if heartbeat is not None:
                heartbeat()
        return spectra, False
    return exp.read_spectra_batch(xs, ys, layer_value, threads=native_threads), False


def region_worker_process_region(region: Dict[str, Any]) -> Dict[str, Any]:
    """Extract one region, align it, and return one TIC-normalized spectrum."""
    global _REGION_WORKER_EXP, _REGION_WORKER_CFG, _REGION_WORKER_LAYER_INT32
    global _REGION_WORKER_SRC_I0, _REGION_WORKER_SRC_I1, _REGION_WORKER_SOURCE_RESAMPLER
    global _REGION_WORKER_AXES_MATCH, _REGION_WORKER_FINAL_I0, _REGION_WORKER_FINAL_I1
    global _REGION_WORKER_COMPILED_ALIGNMENT, _REGION_WORKER_USE_ALIGNMENT
    global _REGION_WORKER_INT32, _REGION_WORKER_CANCEL_EVENT

    final_n_bins = int(_REGION_WORKER_FINAL_I1 - _REGION_WORKER_FINAL_I0)
    region_name = str(region.get("name", "region"))
    diagnostic_event(
        "region_task_start",
        "Starting regional spectrum extraction",
        region=region_name,
        task_index=int(region.get("_task_index", -1)),
        coordinate_count=int(_region_coordinate_count(region)),
    )
    _region_heartbeat(
        "task_start",
        region=region_name,
        task_index=int(region.get("_task_index", -1)),
        completed=0,
        total=int(_region_coordinate_count(region)),
    )
    count_mode = bool(_REGION_WORKER_USE_ALIGNMENT and _REGION_WORKER_COMPILED_ALIGNMENT)
    dtype = np.uint64 if count_mode else np.float64
    region_sum = np.zeros(final_n_bins, dtype=dtype)
    used_pixels = 0
    failed_pixels = 0
    input_count = _region_coordinate_count(region)
    xpixels = int(_REGION_WORKER_CFG["xpixels"])
    ypixels = int(_REGION_WORKER_CFG["ypixels"])
    Int32 = _REGION_WORKER_INT32

    # 0.3.1 fast path: with the native reader, decode all region pixels in
    # one batched, thread-parallel call (ctypes releases the GIL, so inflate+
    # Fibonacci decode overlap inside this worker). The per-pixel loop below
    # then consumes pre-decoded spectra unchanged; failures stay None and are
    # counted exactly as read failures were before.
    native_exp = _native_batch_reads()
    native_spectra = None
    if native_exp is not None:
        coords = list(_iter_region_coordinates(region))
        default_layer = region.get("layer_index")
        default_layer = (_REGION_WORKER_LAYER_INT32 if default_layer is None
                         else int(default_layer))
        from .native_reader import decode_threads_default
        native_spectra, cancelled = _collect_native_pixels(
            native_exp, coords, default_layer, decode_threads_default(),
            cancel_event=_REGION_WORKER_CANCEL_EVENT,
            heartbeat=lambda: _region_heartbeat(
                "task_progress", region=region_name,
                task_index=int(region.get("_task_index", -1)),
                completed=-1, total=len(coords), phase="native_batch"),
        )
        if cancelled:
            return {
                "name": region.get("name", "region"),
                "task_index": int(region.get("_task_index", -1)),
                "input_coordinate_count": int(input_count),
                "pixels_used": 0,
                "pixels_failed": int(len(coords)),
                "valid": False,
                "cancelled": True,
                "normalized_spectrum": np.zeros(final_n_bins, dtype=np.float32),
            }

    for coordinate_index, (x, y, z) in enumerate(_iter_region_coordinates(region)):
        if coordinate_index % 64 == 0 and _REGION_WORKER_CANCEL_EVENT is not None:
            try:
                if _REGION_WORKER_CANCEL_EVENT.is_set():
                    return {
                        "name": region.get("name", "region"),
                        "task_index": int(region.get("_task_index", -1)),
                        "input_coordinate_count": int(input_count),
                        "pixels_used": int(used_pixels),
                        "pixels_failed": int(failed_pixels),
                        "valid": False,
                        "cancelled": True,
                        "normalized_spectrum": np.zeros(final_n_bins, dtype=np.float32),
                    }
            except Exception:
                pass
        if x < 0 or y < 0 or x >= xpixels or y >= ypixels:
            failed_pixels += 1
            continue
        try:
            if z is None:
                region_layer = region.get("layer_index")
                layer_value = (
                    _REGION_WORKER_LAYER_INT32
                    if region_layer is None
                    else Int32(int(region_layer))
                )
            else:
                layer_value = Int32(int(z))
            if native_spectra is not None:
                spec_full = native_spectra[coordinate_index]
                if spec_full is None:
                    failed_pixels += 1
                    continue
                spec_full = np.asarray(spec_full, dtype=dtype)
            else:
                spec_full = np.asarray(
                    _REGION_WORKER_EXP.ReadSpectra(Int32(x), Int32(y), layer_value),
                    dtype=dtype,
                )
            if spec_full.size < _REGION_WORKER_SRC_I1:
                failed_pixels += 1
                continue
            source = spec_full[_REGION_WORKER_SRC_I0:_REGION_WORKER_SRC_I1]
            reference = (
                source
                if _REGION_WORKER_AXES_MATCH
                else apply_prepared_resampler(source, _REGION_WORKER_SOURCE_RESAMPLER)
            )
            if _REGION_WORKER_USE_ALIGNMENT:
                reference = apply_compiled_alignment(reference, _REGION_WORKER_COMPILED_ALIGNMENT)
            final = reference[_REGION_WORKER_FINAL_I0:_REGION_WORKER_FINAL_I1]
            if count_mode:
                add_uint64_counts(region_sum, np.ma.filled(final, 0))
            else:
                region_sum += np.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0)
            used_pixels += 1
        except OverflowError:
            raise
        except Exception as exc:
            failed_pixels += 1
            if verbose_reads_enabled():
                diagnostic_exception(
                    "region_read_exception",
                    exc,
                    region=region_name,
                    x=x,
                    y=y,
                    z=(None if z is None else int(z)),
                    coordinate_index=coordinate_index,
                )
        if coordinate_index and coordinate_index % 128 == 0:
            _region_heartbeat(
                "task_progress",
                region=region_name,
                task_index=int(region.get("_task_index", -1)),
                completed=int(coordinate_index),
                total=int(input_count),
                used_pixels=int(used_pixels),
                failed_pixels=int(failed_pixels),
            )
        if verbose_reads_enabled() and coordinate_index and coordinate_index % 256 == 0:
            diagnostic_event(
                "region_read_progress",
                "Regional ReadSpectra progress",
                region=region_name,
                completed=coordinate_index,
                total=input_count,
                used_pixels=used_pixels,
                failed_pixels=failed_pixels,
            )

    tic = float(np.sum(region_sum, dtype=np.float64))
    valid = bool(used_pixels > 0 and tic > 0 and np.isfinite(tic))
    normalized_dtype = np.float64 if count_mode else np.float32
    normalized = (
        (region_sum / tic).astype(normalized_dtype, copy=False) if valid
        else np.zeros(final_n_bins, dtype=normalized_dtype)
    )
    diagnostic_event(
        "region_task_done",
        "Regional spectrum extraction finished",
        region=region_name,
        used_pixels=used_pixels,
        failed_pixels=failed_pixels,
        valid=valid,
        tic=tic if np.isfinite(tic) else None,
    )
    _region_heartbeat(
        "task_done",
        region=region_name,
        task_index=int(region.get("_task_index", -1)),
        completed=int(input_count),
        total=int(input_count),
        used_pixels=int(used_pixels),
        failed_pixels=int(failed_pixels),
    )
    return {
        "name": region.get("name", "region"),
        "task_index": int(region.get("_task_index", -1)),
        "input_coordinate_count": int(input_count),
        "pixels_used": int(used_pixels),
        "pixels_failed": int(failed_pixels),
        "tic_before_normalization": tic if np.isfinite(tic) else None,
        "valid": valid,
        "cancelled": False,
        "normalized_spectrum": normalized,
    }

def region_peak_worker_init(
    meta_path: str,
    layer_index: int,
    src_i0: int,
    src_i1: int,
    xpixels: int,
    ypixels: int,
    source_mass_axis: np.ndarray,
    reference_mass_axis: np.ndarray,
    final_i0: int,
    final_i1: int,
    alignment_ops: List[Dict[str, Any]],
    use_alignment: bool,
    cancel_event: Any,
    peak_ranges: Optional[List[Tuple[float, float, int]]],
    numpeaks_per_range: int,
    peak_processing: Optional[Dict[str, Any]],
    activity_queue: Any = None,
):
    """Initialize a sampled-region worker that returns local peak candidates."""
    global _REGION_WORKER_PEAK_RANGES, _REGION_WORKER_NUMPEAKS, _REGION_WORKER_PEAK_PROCESSING
    region_worker_init(
        meta_path, layer_index, src_i0, src_i1, xpixels, ypixels,
        source_mass_axis, reference_mass_axis, final_i0, final_i1,
        alignment_ops, use_alignment, cancel_event, activity_queue,
    )
    final_axis = np.asarray(reference_mass_axis, dtype=np.float64)[int(final_i0):int(final_i1)]
    _REGION_WORKER_PEAK_RANGES = clip_peak_ranges_to_axis(peak_ranges, final_axis)
    _REGION_WORKER_NUMPEAKS = max(0, int(numpeaks_per_range))
    _REGION_WORKER_PEAK_PROCESSING = dict(peak_processing or {})

def region_worker_process_region_peaks(region: Dict[str, Any]) -> Dict[str, Any]:
    """Extract one TIC-normalized regional spectrum and peak-pick it independently."""
    global _REGION_WORKER_REFERENCE_MASS, _REGION_WORKER_FINAL_I0, _REGION_WORKER_FINAL_I1
    global _REGION_WORKER_PEAK_RANGES, _REGION_WORKER_NUMPEAKS, _REGION_WORKER_PEAK_PROCESSING

    result = region_worker_process_region(region)
    normalized = np.asarray(result.pop("normalized_spectrum"), dtype=np.float64)
    result["peak_candidates"] = []
    if result.get("cancelled") or not result.get("valid"):
        return result

    result["normalized_spectrum"] = normalized
    final_axis = np.asarray(_REGION_WORKER_REFERENCE_MASS, dtype=np.float64)[
        int(_REGION_WORKER_FINAL_I0):int(_REGION_WORKER_FINAL_I1)
    ]
    table, _, _, peak_stats, _processed, _preprocess_meta = detect_peaks_with_qc(
        normalized,
        final_axis,
        _REGION_WORKER_PEAK_RANGES,
        _REGION_WORKER_NUMPEAKS,
        **_REGION_WORKER_PEAK_PROCESSING,
    )
    candidates = []
    for row_index, row in enumerate(table):
        stat = peak_stats[row_index] if row_index < len(peak_stats) else {}
        b = max(0, min(int(round(row[0])), final_axis.size - 1))
        e = max(0, min(int(round(row[1])), final_axis.size - 1))
        c = max(0, min(int(round(row[3])), final_axis.size - 1))
        accurate_idx = max(0.0, min(float(row[5]), float(final_axis.size - 1)))
        candidates.append({
            "region_name": str(region.get("name", "region")),
            "begin_index": int(b),
            "end_index": int(e),
            "centroid_index": int(c),
            "accurate_centroid_index": float(accurate_idx),
            "centroid_mz": float(final_axis[c]),
            "accurate_centroid_mz": fractional_index_to_mz(final_axis, accurate_idx),
            "begin_mz": float(final_axis[b]),
            "end_mz": float(final_axis[e]),
            "area": float(row[4]),
            "width_bins": int(e - b + 1),
            "peak_height": stat.get("peak_height"),
            "noise_sigma": stat.get("noise_sigma"),
            "snr": stat.get("snr"),
            "range_index": int(stat.get("range_index", 0)),
            "range_min_mz": stat.get("range_min_mz"),
            "range_max_mz": stat.get("range_max_mz"),
            "decimal_fraction": stat.get("decimal_fraction"),
        })
    result["peak_candidates"] = candidates
    result["local_peak_count"] = int(len(candidates))
    return result


def extract_first_spatial_region_spectrum_for_plan(plan, grid_region_index: Optional[int] = None) -> Dict[str, Any]:
    """Extract only the first grid/ROI spectrum for interactive preparation preview.

    The returned spectrum is the same TIC-normalized, optionally aligned regional
    spectrum that spatial-consensus peak detection receives before its built-in
    Gaussian smoothing, D2 processing, SNR filtering and peak picking.
    """
    global _REGION_WORKER_EXP
    mode = str(plan.peak.master_table_mode)
    if mode not in ("spatial_consensus_grid", "spatial_consensus_roi"):
        raise ValueError("First spatial-region extraction requires a spatial-consensus mode.")
    if not plan.meta_paths:
        raise ValueError("No V3 input files are selected.")

    meta_path = plan.meta_paths[0]
    cfg = load_experiment_config(meta_path)
    reference_mass = validate_mass_axis(plan.reference_mass, name="reference mass axis", min_points=2)
    src_i0, src_i1 = source_window_for_reference(cfg.mass_axis, reference_mass)
    source_mass = np.asarray(cfg.mass_axis[src_i0:src_i1], dtype=np.float64)
    ops = plan.operations_by_spec[0] if (plan.peak.sampled_use_alignment and plan.operations_by_spec) else []

    if mode == "spatial_consensus_grid":
        regions = generate_grid_regions(cfg.xpixels, cfg.ypixels, plan.peak.sampled_grid_size_pixels)
        if not regions:
            raise ValueError("The selected image produced no grid regions.")
        region_index = 0 if grid_region_index is None else int(grid_region_index)
        if not (0 <= region_index < len(regions)):
            raise ValueError(f"Grid region {region_index + 1} is outside 1-{len(regions)}.")
        region = dict(regions[region_index])
        selected_layers = parse_layer_selection(plan.export.layer_selection_expression, int(cfg.layers))
        preview_layer = int(selected_layers[0])
        if not (0 <= preview_layer < int(cfg.layers)):
            raise ValueError(
                f"Selected layer {preview_layer} is outside 0-{cfg.layers - 1} for {Path(meta_path).name}."
            )
        region["layer_index"] = int(preview_layer)
        if len(selected_layers) > 1:
            region["name"] = f"{region.get('name', 'region')}_z{preview_layer + 1}"
    else:
        roi_files = plan.peak.roi_files_by_meta or {}
        roi_value = roi_files.get(meta_path) or roi_files.get(str(Path(meta_path)))
        if not roi_value:
            raise ValueError(f"No ROI file is assigned for {Path(meta_path).name}.")
        roi_paths = [str(roi_value)] if isinstance(roi_value, str) else [str(v) for v in roi_value]
        roi_path = roi_paths[0]
        regions = read_roi_file(roi_path, coordinate_base=plan.peak.roi_coordinate_base, shape=(cfg.xpixels, cfg.ypixels, cfg.layers))
        if not regions:
            raise ValueError(f"ROI file contained no valid coordinates: {roi_path}")
        region = regions[0]

    try:
        region_worker_init(
            meta_path,
            int(region.get("layer_index", plan.export.layer_index)),
            int(src_i0),
            int(src_i1),
            int(cfg.xpixels),
            int(cfg.ypixels),
            source_mass,
            reference_mass,
            int(plan.final_i0),
            int(plan.final_i1),
            ops,
            bool(plan.peak.sampled_use_alignment),
            None,
        )
        result = region_worker_process_region(region)
        if result.get("cancelled") or not result.get("valid"):
            raise ValueError(
                f"The first sampled region ({region.get('name', 'region')}) did not produce a valid spectrum."
            )
        raw = np.asarray(result.get("normalized_spectrum"), dtype=np.float64)
        final_axis = reference_mass[int(plan.final_i0):int(plan.final_i1)]
        if raw.size != final_axis.size:
            n = min(raw.size, final_axis.size)
            raw = raw[:n]
            final_axis = final_axis[:n]
        return {
            "mass_axis": np.asarray(final_axis, dtype=np.float64),
            "raw_spectrum": raw,
            "source_label": f"{Path(meta_path).name} / {region.get('name', 'region')}",
            "metadata": {
                "mode": mode,
                "meta_path": str(meta_path),
                "region_name": str(region.get("name", "region")),
                "pixels_used": int(result.get("pixels_used", 0)),
                "pixels_failed": int(result.get("pixels_failed", 0)),
                "tic_before_normalization": result.get("tic_before_normalization"),
            },
        }
    finally:
        close_experiment(_REGION_WORKER_EXP)
        _REGION_WORKER_EXP = None


def extract_v3_tic_image(meta_path: str, layer_index: int) -> np.ndarray:
    """Read one V3 layer's TIC image sequentially for detector-tile selection.

    This intentionally uses one experiment in the caller process; it is a
    small metadata/TIC preview path and avoids the concurrent-reader behavior
    being diagnosed in spatial peak extraction. 0.7.0: the experiment is the
    native ``NativeExperiment`` (ims_native shared library); the vendor .NET
    fallback was removed.
    """
    from .native_reader import NativeExperiment
    cfg = load_experiment_config(meta_path)
    layer_index = int(layer_index)
    if not (0 <= layer_index < int(cfg.layers)):
        raise ValueError(f"Layer {layer_index + 1} is outside 1-{cfg.layers}.")
    exp = NativeExperiment(meta_path)
    try:
        out = np.zeros((int(cfg.ypixels), int(cfg.xpixels)), dtype=np.float32)
        for y in range(int(cfg.ypixels)):
            chunk_y = y // int(cfg.chunk_h)
            pixel_y = y % int(cfg.chunk_h)
            for x in range(int(cfg.xpixels)):
                chunk_x = x // int(cfg.chunk_w)
                pixel_x = x % int(cfg.chunk_w)
                try:
                    out[y, x] = np.float32(exp.GetIntensity(layer_index, chunk_y, chunk_x, pixel_y, pixel_x))
                except Exception as exc:
                    if verbose_reads_enabled():
                        diagnostic_exception("tic_preview_getintensity_exception", exc, x=x, y=y, layer=layer_index+1)
            if verbose_reads_enabled() and y and y % 32 == 0:
                diagnostic_event("tic_preview_progress", "TIC preview progress", row=y, total_rows=int(cfg.ypixels))
        return out
    finally:
        close_experiment(exp)
        diagnostic_event("tic_preview_closed", "Closed V3 TIC preview Experiment", meta_path=meta_path)


# ---------------------------------------------------------------------------
# Chunked spatial-consensus extractor (merged in from region_workers_chunked.py)
# ---------------------------------------------------------------------------
"""Drop-in spatial-consensus extractor with intra-region pixel chunking.

Why this module exists
----------------------
``region_workers.extract_spatial_peak_candidates`` assigns one whole ROI/grid
tile to one worker process, so an image with fewer regions than CPU cores
leaves cores idle and one huge ROI dominates the wall time.

Spectrum summation over pixels is associative, so any region can be split into
disjoint pixel chunks whose float64 partial sums merge to the same regional
spectrum (up to accumulation order).  This module:

1. splits regions into pixel-budgeted chunks when there are fewer regions
   than workers (or when ``IMS_CONVERTER_SAFE_MODE_CHUNKS=1`` in safe mode),
2. dispatches chunks through the same watchdog pool (workers reuse the
   existing vendor reader/alignment code and return partial sums only),
3. merges the partial sums per ORIGINAL region, then TIC-normalizes and
   peak-picks exactly once per original region.

The returned candidates and metadata keep the original schema.  Import the
other public entry points from here as well and swapping the import in
``orchestration.py`` is the only integration change required.

Environment knobs
-----------------
IMS_CONVERTER_CHUNK_MIN_PIXELS   minimum pixels per chunk (default 64)
IMS_CONVERTER_CHUNK_TARGET_MULT  target chunk count = workers * mult
                                 (default 2.0)
IMS_CONVERTER_SAFE_MODE_CHUNKS   1 = allow chunked parallel readers in
                                 experimental-safe hybrid mode (default 0;
                                 chunking still parallelizes the numeric
                                 work but safe mode keeps one worker unless
                                 this is set)
"""
import os
import time
import multiprocessing as mp
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .models import ConversionCancelled
from .settings import (REGION_MAX_WORKERS, REGION_WORKER_MAX_TASKS_PER_CHILD,
                       V3_MAX_CONCURRENT_READERS)
from .alignment import (validate_mass_axis, select_mass_window, arrays_close,
                        prepare_linear_resampler, apply_prepared_resampler,
                        compile_alignment_operations, apply_compiled_alignment)
from .peak_config import clip_peak_ranges_to_axis
from .peak_detection import detect_peaks_with_qc
from .roi import generate_grid_regions, read_roi_file, _iter_region_coordinates, _region_coordinate_count
from .layer_selection import parse_layer_selection
from .vendor import load_experiment_config
from .multiprocessing_utils import start_cancel_bridge, iter_pool_results_with_watchdog
from .utils import resolve_workers_per_file, make_json_safe

_process_region_pixels = region_worker_process_region  # compat alias


def chunk_min_pixels() -> int:
    try:
        return max(1, int(os.environ.get("IMS_CONVERTER_CHUNK_MIN_PIXELS", "64")))
    except ValueError:
        return 64


def chunk_target_multiplier() -> float:
    try:
        return max(1.0, float(os.environ.get("IMS_CONVERTER_CHUNK_TARGET_MULT", "2.0")))
    except ValueError:
        return 2.0


def safe_mode_chunking_enabled() -> bool:
    return str(os.environ.get("IMS_CONVERTER_SAFE_MODE_CHUNKS", "")).strip().lower() in ("1", "true", "yes", "on")


def max_concurrent_readers() -> int:
    """Processes allowed to hold an Ionoptika Experiment open at once (0 = unlimited).

    The vendor Fibonacci decoder is not safe under heavy concurrent readers:
    with ~30 simultaneous Experiment.Open/ReadSpectra processes (worst on wide
    m/z axes) it intermittently dies with a native AccessViolationException
    inside Fibonacci.Decode.  The AV kills the worker before it can return its
    chunk, mp.Pool then hangs on the lost task, and the run stalls until the
    watchdog fires and isolated retries re-crash.  Eight was the validated
    ceiling in 0.2.0 experimental mode.  Chunked consensus caps its pool at
    this value; with deferred alignment the numeric stage is negligible, so
    readers beyond the DLL's safe limit add crashes, not throughput.
    Override with IMS_CONVERTER_MAX_V3_READERS (0 = unlimited).
    """
    try:
        return max(0, int(os.environ.get("IMS_CONVERTER_MAX_V3_READERS",
                                         str(V3_MAX_CONCURRENT_READERS))))
    except ValueError:
        return max(0, int(V3_MAX_CONCURRENT_READERS))


def _split_bounds(region: Dict[str, Any], n_parts: int) -> List[Dict[str, Any]]:
    """Split a grid tile into horizontal row bands of near-equal height."""
    x0, y0, x1, y1 = [int(v) for v in region["bounds"][:4]]
    height = y1 - y0
    n_parts = max(1, min(int(n_parts), height))
    base, extra = divmod(height, n_parts)
    parts: List[Dict[str, Any]] = []
    cursor = y0
    for part in range(n_parts):
        band = base + (1 if part < extra else 0)
        if band <= 0:
            continue
        parts.append({"bounds": [x0, cursor, x1, cursor + band]})
        cursor += band
    return parts


def _split_coords(region: Dict[str, Any], n_parts: int) -> List[Dict[str, Any]]:
    coords = list(region.get("coords") or [])
    n_parts = max(1, min(int(n_parts), len(coords)))
    base, extra = divmod(len(coords), n_parts)
    parts: List[Dict[str, Any]] = []
    cursor = 0
    for part in range(n_parts):
        length = base + (1 if part < extra else 0)
        if length <= 0:
            continue
        parts.append({"coords": coords[cursor:cursor + length]})
        cursor += length
    return parts


def split_regions_for_chunking(regions: List[Dict[str, Any]], workers: int,
                               *, min_chunk_pixels: Optional[int] = None,
                               target_multiplier: Optional[float] = None) -> Tuple[List[Dict[str, Any]], bool]:
    """Split regions into pixel chunks so ``workers`` cores can stay busy.

    Returns ``(tasks, chunking_enabled)``.  When chunking is not beneficial the
    original region list is returned unchanged with ``False`` and the caller
    must keep using the legacy whole-region worker.

    Chunk tasks carry ``_parent_index``/``_part_index`` plus the same
    ``bounds``/``coords``/``layer_index`` keys the existing pixel reader
    understands, so workers reuse it unchanged.
    """
    workers = max(1, int(workers))
    if workers < 2 or len(regions) >= workers:
        return list(regions), False
    min_chunk_pixels = chunk_min_pixels() if min_chunk_pixels is None else max(1, int(min_chunk_pixels))
    target_multiplier = chunk_target_multiplier() if target_multiplier is None else max(1.0, float(target_multiplier))
    total_pixels = sum(_region_coordinate_count(region) for region in regions)
    if total_pixels < 2 * min_chunk_pixels:
        return list(regions), False
    target_chunks = max(len(regions) + 1, int(round(workers * target_multiplier)))
    target_chunks = min(target_chunks, max(2, total_pixels // min_chunk_pixels))
    if target_chunks <= len(regions):
        return list(regions), False

    tasks: List[Dict[str, Any]] = []
    for parent_index, region in enumerate(regions):
        count = _region_coordinate_count(region)
        # Distribute chunks proportionally to region size so total chunks stay
        # near target_chunks (each chunk result carries one float64 spectrum,
        # so chunk count must stay modest for wide mass axes).
        n_parts = 1
        if count >= 2 * min_chunk_pixels and total_pixels > 0:
            proportional = int(round(target_chunks * count / total_pixels))
            n_parts = max(1, min(proportional, count // min_chunk_pixels))
        if n_parts < 2:
            pieces = None
        elif region.get("coords") is not None:
            pieces = _split_coords(region, n_parts)
        elif region.get("bounds") is not None:
            pieces = _split_bounds(region, n_parts)
        else:
            pieces = None
        base_name = str(region.get("name", "region"))
        if not pieces or len(pieces) < 2:
            chunk = dict(region)
            chunk["_parent_index"] = int(parent_index)
            chunk["_part_index"] = 0
            chunk["_part_count"] = 1
            chunk["_task_index"] = len(tasks)
            tasks.append(chunk)
            continue
        for part_index, piece in enumerate(pieces):
            chunk = dict(region)
            chunk.update(piece)
            chunk["name"] = f"{base_name}_part{part_index + 1}"
            if "bounds" in piece:
                x0, y0, x1, y1 = piece["bounds"]
                chunk["coordinate_count"] = int(max(0, x1 - x0) * max(0, y1 - y0))
            else:
                chunk["coordinate_count"] = int(len(piece["coords"]))
            chunk["_parent_index"] = int(parent_index)
            chunk["_part_index"] = int(part_index)
            chunk["_part_count"] = int(len(pieces))
            chunk["_task_index"] = len(tasks)
            tasks.append(chunk)
    if len(tasks) <= len(regions):
        return list(regions), False
    return tasks, True


def region_chunk_worker_init(*args: Any, **kwargs: Any) -> None:
    """Same worker initialization as the whole-region peak worker."""
    region_peak_worker_init(*args, **kwargs)


def _native_chunk_batch(chunk, default_layer):
    """Batched native decode for a chunk task; (None, False) on the DLL path."""
    exp = _REGION_WORKER_EXP
    if exp is None or not hasattr(exp, "read_spectra_batch"):
        return None, False
    coords = list(_iter_region_coordinates(chunk))
    from .native_reader import decode_threads_default
    return _collect_native_pixels(
        exp, coords,
        chunk.get("layer_index", default_layer), decode_threads_default(),
        cancel_event=_REGION_WORKER_CANCEL_EVENT,
        heartbeat=lambda: _region_heartbeat(
            "chunk_progress", region=str(chunk.get("name", "chunk")),
            task_index=int(chunk.get("_task_index", -1)),
            completed=-1, total=len(coords), phase="native_batch"),
    )


def region_chunk_worker_process_chunk_raw(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Read pixels and sum them in SOURCE space; alignment deferred to the merge.

    Identical read/cancel/heartbeat behaviour as
    ``region_chunk_worker_process_chunk`` but skips the per-pixel resampler and
    alignment ops. The parent applies the chain once to the merged regional
    sum. Fractional results round at each operation on that sum. Partial sums
    are ``src_i1 - src_i0`` bins wide.
    """
    
    if _REGION_WORKER_EXP is None:
        raise RuntimeError("Chunk worker was not initialized with an Experiment.")
    src_i0, src_i1 = int(_REGION_WORKER_SRC_I0), int(_REGION_WORKER_SRC_I1)
    region_name = str(chunk.get("name", "chunk"))
    input_count = _region_coordinate_count(chunk)
    _region_heartbeat("chunk_start", region=region_name,
                         task_index=int(chunk.get("_task_index", -1)),
                         completed=0, total=input_count)
    count_mode = bool(_REGION_WORKER_USE_ALIGNMENT and _REGION_WORKER_COMPILED_ALIGNMENT)
    dtype = np.uint64 if count_mode else np.float64
    region_sum = np.zeros(src_i1 - src_i0, dtype=dtype)
    used_pixels = 0
    failed_pixels = 0
    xpixels = int(_REGION_WORKER_CFG["xpixels"])
    ypixels = int(_REGION_WORKER_CFG["ypixels"])
    Int32 = _REGION_WORKER_INT32

    # 0.3.1: batched thread-parallel native decode (see region_workers).
    native_spectra = None
    native_spectra, cancelled = _native_chunk_batch(chunk, _REGION_WORKER_LAYER_INT32)
    if cancelled:
        return {
            "name": region_name,
            "task_index": int(chunk.get("_task_index", -1)),
            "_parent_index": int(chunk.get("_parent_index", -1)),
            "_part_index": int(chunk.get("_part_index", 0)),
            "input_coordinate_count": int(input_count),
            "pixels_used": 0,
            "pixels_failed": int(input_count),
            "valid": False,
            "cancelled": True,
            "partial_sum": np.zeros(src_i1 - src_i0, dtype=np.float64),
            "peak_candidates": [],
        }

    for coordinate_index, (x, y, z) in enumerate(_iter_region_coordinates(chunk)):
        if coordinate_index % 64 == 0 and _REGION_WORKER_CANCEL_EVENT is not None:
            try:
                if _REGION_WORKER_CANCEL_EVENT.is_set():
                    return {
                        "name": region_name,
                        "task_index": int(chunk.get("_task_index", -1)),
                        "_parent_index": int(chunk.get("_parent_index", -1)),
                        "_part_index": int(chunk.get("_part_index", 0)),
                        "input_coordinate_count": int(input_count),
                        "pixels_used": int(used_pixels),
                        "pixels_failed": int(failed_pixels),
                        "valid": False,
                        "cancelled": True,
                        "partial_sum": np.zeros(src_i1 - src_i0, dtype=np.float64),
                        "peak_candidates": [],
                    }
            except Exception:
                pass
        if x < 0 or y < 0 or x >= xpixels or y >= ypixels:
            failed_pixels += 1
            continue
        try:
            if z is None:
                region_layer = chunk.get("layer_index")
                layer_value = (
                    _REGION_WORKER_LAYER_INT32
                    if region_layer is None
                    else Int32(int(region_layer))
                )
            else:
                layer_value = Int32(int(z))
            if native_spectra is not None:
                spec_full = native_spectra[coordinate_index]
                if spec_full is None:
                    failed_pixels += 1
                    continue
                spec_full = np.asarray(spec_full, dtype=dtype)
            else:
                spec_full = np.asarray(
                    _REGION_WORKER_EXP.ReadSpectra(Int32(x), Int32(y), layer_value),
                    dtype=dtype,
                )
            if spec_full.size < src_i1:
                failed_pixels += 1
                continue
            # Zero non-finite bins per pixel BEFORE summing so a bad pixel
            # cannot contaminate the merged sum (matches the per-pixel path).
            if count_mode:
                add_uint64_counts(region_sum, np.ma.filled(spec_full[src_i0:src_i1], 0))
            else:
                region_sum += np.nan_to_num(spec_full[src_i0:src_i1], nan=0.0, posinf=0.0, neginf=0.0)
            used_pixels += 1
        except OverflowError:
            raise
        except Exception:
            failed_pixels += 1
        if coordinate_index and coordinate_index % 128 == 0:
            _region_heartbeat("chunk_progress", region=region_name,
                                 task_index=int(chunk.get("_task_index", -1)),
                                 completed=int(coordinate_index), total=int(input_count),
                                 used_pixels=int(used_pixels), failed_pixels=int(failed_pixels))
    tic = float(np.sum(region_sum, dtype=np.float64))
    _region_heartbeat("chunk_done", region=region_name,
                         task_index=int(chunk.get("_task_index", -1)),
                         completed=int(input_count), total=int(input_count),
                         used_pixels=int(used_pixels), failed_pixels=int(failed_pixels))
    return {
        "name": region_name,
        "task_index": int(chunk.get("_task_index", -1)),
        "_parent_index": int(chunk.get("_parent_index", -1)),
        "_part_index": int(chunk.get("_part_index", 0)),
        "input_coordinate_count": int(input_count),
        "pixels_used": int(used_pixels),
        "pixels_failed": int(failed_pixels),
        "tic_before_normalization": tic if np.isfinite(tic) else None,
        "valid": bool(used_pixels > 0 and tic > 0 and np.isfinite(tic)),
        "cancelled": False,
        "partial_sum": region_sum,
        "peak_candidates": [],
        "local_peak_count": 0,
    }


def region_chunk_worker_process_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Read/align/sum one pixel chunk; NO normalization and NO peak picking.

    Mirrors the pixel loop of ``region_worker_process_region`` (same vendor
    read, resample, compiled alignment, cancellation checks and heartbeats via
    the shared worker globals) but keeps the accumulation in float64 and
    returns it raw, so the parent's merge is bit-comparable to a single-core
    whole-region sum up to addition order.
    """
    
    if _REGION_WORKER_EXP is None:
        raise RuntimeError("Chunk worker was not initialized with an Experiment.")
    final_n_bins = int(_REGION_WORKER_FINAL_I1 - _REGION_WORKER_FINAL_I0)
    region_name = str(chunk.get("name", "chunk"))
    input_count = _region_coordinate_count(chunk)
    _region_heartbeat("chunk_start", region=region_name,
                         task_index=int(chunk.get("_task_index", -1)),
                         completed=0, total=input_count)
    count_mode = bool(_REGION_WORKER_USE_ALIGNMENT and _REGION_WORKER_COMPILED_ALIGNMENT)
    dtype = np.uint64 if count_mode else np.float64
    region_sum = np.zeros(final_n_bins, dtype=dtype)
    used_pixels = 0
    failed_pixels = 0
    xpixels = int(_REGION_WORKER_CFG["xpixels"])
    ypixels = int(_REGION_WORKER_CFG["ypixels"])
    Int32 = _REGION_WORKER_INT32

    # 0.3.1: batched thread-parallel native decode (see region_workers).
    native_spectra, cancelled = _native_chunk_batch(chunk, _REGION_WORKER_LAYER_INT32)
    if cancelled:
        return {
            "name": region_name,
            "task_index": int(chunk.get("_task_index", -1)),
            "_parent_index": int(chunk.get("_parent_index", -1)),
            "_part_index": int(chunk.get("_part_index", 0)),
            "input_coordinate_count": int(input_count),
            "pixels_used": 0,
            "pixels_failed": int(input_count),
            "valid": False,
            "cancelled": True,
            "partial_sum": np.zeros(final_n_bins, dtype=np.float64),
            "peak_candidates": [],
        }

    for coordinate_index, (x, y, z) in enumerate(_iter_region_coordinates(chunk)):
        if coordinate_index % 64 == 0 and _REGION_WORKER_CANCEL_EVENT is not None:
            try:
                if _REGION_WORKER_CANCEL_EVENT.is_set():
                    return {
                        "name": region_name,
                        "task_index": int(chunk.get("_task_index", -1)),
                        "_parent_index": int(chunk.get("_parent_index", -1)),
                        "_part_index": int(chunk.get("_part_index", 0)),
                        "input_coordinate_count": int(input_count),
                        "pixels_used": int(used_pixels),
                        "pixels_failed": int(failed_pixels),
                        "valid": False,
                        "cancelled": True,
                        "partial_sum": np.zeros(final_n_bins, dtype=np.float64),
                        "peak_candidates": [],
                    }
            except Exception:
                pass
        if x < 0 or y < 0 or x >= xpixels or y >= ypixels:
            failed_pixels += 1
            continue
        try:
            if z is None:
                region_layer = chunk.get("layer_index")
                layer_value = (
                    _REGION_WORKER_LAYER_INT32
                    if region_layer is None
                    else Int32(int(region_layer))
                )
            else:
                layer_value = Int32(int(z))
            if native_spectra is not None:
                spec_full = native_spectra[coordinate_index]
                if spec_full is None:
                    failed_pixels += 1
                    continue
                spec_full = np.asarray(spec_full, dtype=dtype)
            else:
                spec_full = np.asarray(
                    _REGION_WORKER_EXP.ReadSpectra(Int32(x), Int32(y), layer_value),
                    dtype=dtype,
                )
            if spec_full.size < _REGION_WORKER_SRC_I1:
                failed_pixels += 1
                continue
            source = spec_full[_REGION_WORKER_SRC_I0:_REGION_WORKER_SRC_I1]
            reference = (
                source
                if _REGION_WORKER_AXES_MATCH
                else apply_prepared_resampler(source, _REGION_WORKER_SOURCE_RESAMPLER)
            )
            if _REGION_WORKER_USE_ALIGNMENT:
                reference = apply_compiled_alignment(reference, _REGION_WORKER_COMPILED_ALIGNMENT)
            final = reference[_REGION_WORKER_FINAL_I0:_REGION_WORKER_FINAL_I1]
            if count_mode:
                add_uint64_counts(region_sum, np.ma.filled(final, 0))
            else:
                region_sum += np.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0)
            used_pixels += 1
        except OverflowError:
            raise
        except Exception:
            failed_pixels += 1
        if coordinate_index and coordinate_index % 128 == 0:
            _region_heartbeat("chunk_progress", region=region_name,
                                 task_index=int(chunk.get("_task_index", -1)),
                                 completed=int(coordinate_index), total=int(input_count),
                                 used_pixels=int(used_pixels), failed_pixels=int(failed_pixels))
    tic = float(np.sum(region_sum, dtype=np.float64))
    _region_heartbeat("chunk_done", region=region_name,
                         task_index=int(chunk.get("_task_index", -1)),
                         completed=int(input_count), total=int(input_count),
                         used_pixels=int(used_pixels), failed_pixels=int(failed_pixels))
    return {
        "name": region_name,
        "task_index": int(chunk.get("_task_index", -1)),
        "_parent_index": int(chunk.get("_parent_index", -1)),
        "_part_index": int(chunk.get("_part_index", 0)),
        "input_coordinate_count": int(input_count),
        "pixels_used": int(used_pixels),
        "pixels_failed": int(failed_pixels),
        "tic_before_normalization": tic if np.isfinite(tic) else None,
        "valid": bool(used_pixels > 0 and tic > 0 and np.isfinite(tic)),
        "cancelled": False,
        "partial_sum": region_sum,
        "peak_candidates": [],
        "local_peak_count": 0,
    }


# ---------------------------------------------------------------------------
# Deferred (per-region) alignment
# ---------------------------------------------------------------------------
# Every alignment step the per-pixel path applies — source->reference resample,
# lock_mass, delete_bins — is a LINEAR operator, and the recipe is global per
# image (one operations_by_spec entry per input file, not per pixel).  Because
# pixel summation is also linear:
#
#     sum_p A(s_p)  ==  A(sum_p s_p)
#
# so the whole chain can be applied ONCE to the merged regional sum instead of
# once per pixel.  Measured on 2000 px x 40000 bins with resample+lock_mass+
# delete_bins: 1699 us/pixel -> 51 us/pixel (33x) for the numeric stage.
#
# Set IMS_CONVERTER_ALIGN_PER_PIXEL=1 to restore the legacy per-pixel path.
_ALIGN_STATE: Dict[str, Any] = {}


def defer_alignment_enabled() -> bool:
    return str(os.environ.get("IMS_CONVERTER_ALIGN_PER_PIXEL", "")).strip().lower() not in ("1", "true", "yes", "on")


def configure_parent_alignment(source_mass: np.ndarray, reference_mass: np.ndarray,
                               final_i0: int, final_i1: int,
                               operations: Optional[List[Dict[str, Any]]],
                               use_alignment: bool) -> None:
    """Compile the image-level alignment operator once, in the parent."""
    from .alignment import arrays_close
    source = np.asarray(source_mass, dtype=np.float64)
    reference = np.asarray(reference_mass, dtype=np.float64)
    match = arrays_close(source, reference)
    _ALIGN_STATE.clear()
    _ALIGN_STATE.update(
        enabled=defer_alignment_enabled(),
        source_bins=int(source.size),
        same_axis=bool(match),
        resampler=None if match else prepare_linear_resampler(source, reference),
        i0=int(final_i0), i1=int(final_i1),
        aligned=bool(use_alignment),
        operations=compile_alignment_operations(reference, operations) if use_alignment else [],
    )


def apply_deferred_alignment(summed_source_space: np.ndarray) -> np.ndarray:
    """Apply resample + alignment + final slice to one merged sum.

    Interpolation rounds at each stage on the merged regional sum.
    """
    st = _ALIGN_STATE
    if st.get("operations"):
        values = alignment_counts(summed_source_space)
    else:
        values = np.asarray(summed_source_space, dtype=np.float64)
    mapped = values if st.get("same_axis", True) else apply_prepared_resampler(values, st["resampler"])
    if st.get("aligned"):
        mapped = apply_compiled_alignment(mapped, st.get("operations"))
    window = mapped[st["i0"]:st["i1"]]
    return np.nan_to_num(np.ma.filled(window, 0), nan=0.0, posinf=0.0, neginf=0.0)


# Parent-process state for the single peak-pick pass per merged region.
_MERGE_STATE: Dict[str, Any] = {}


def configure_parent_peak_picking(reference_mass_axis: np.ndarray, final_i0: int, final_i1: int,
                                  peak_ranges: Optional[List[Tuple[float, float, int]]],
                                  numpeaks_per_range: int,
                                  peak_processing: Optional[Dict[str, Any]]) -> None:
    final_axis = validate_mass_axis(reference_mass_axis, name="reference mass axis", min_points=2)[
        int(final_i0):int(final_i1)
    ]
    _MERGE_STATE.clear()
    _MERGE_STATE.update(
        final_axis=final_axis,
        peak_ranges=clip_peak_ranges_to_axis(peak_ranges, final_axis),
        numpeaks=int(numpeaks_per_range),
        processing=dict(peak_processing or {}),
    )


def _candidate_rows(table, stats, final_axis: np.ndarray, region_name: str) -> List[Dict[str, Any]]:
    from .peak_preprocessing import fractional_index_to_mz
    rows: List[Dict[str, Any]] = []
    for row_index, row in enumerate(table):
        stat = stats[row_index] if row_index < len(stats) else {}
        b = max(0, min(int(round(row[0])), final_axis.size - 1))
        e = max(0, min(int(round(row[1])), final_axis.size - 1))
        c = max(0, min(int(round(row[3])), final_axis.size - 1))
        accurate_idx = max(0.0, min(float(row[5]), float(final_axis.size - 1)))
        rows.append({
            "region_name": str(region_name),
            "begin_index": int(b),
            "end_index": int(e),
            "centroid_index": int(c),
            "accurate_centroid_index": float(accurate_idx),
            "centroid_mz": float(final_axis[c]),
            "accurate_centroid_mz": fractional_index_to_mz(final_axis, accurate_idx),
            "begin_mz": float(final_axis[b]),
            "end_mz": float(final_axis[e]),
            "area": float(row[4]),
            "width_bins": int(e - b + 1),
            "peak_height": stat.get("peak_height"),
            "noise_sigma": stat.get("noise_sigma"),
            "snr": stat.get("snr"),
            "range_index": int(stat.get("range_index", 0)),
            "range_min_mz": stat.get("range_min_mz"),
            "range_max_mz": stat.get("range_max_mz"),
            "decimal_fraction": stat.get("decimal_fraction"),
        })
    return rows


def merge_region_partials(region: Dict[str, Any], parts: List[Dict[str, Any]],
                          n_bins: int, partial_bins: Optional[int] = None) -> Dict[str, Any]:
    """Merge chunk partials into one region result and peak-pick it once.

    ``parts`` must contain every chunk of the region in any order.  When
    deferred alignment is active the partials are source-space sums of
    ``partial_bins`` width and the full alignment chain is applied to the
    merged sum here. The aligned counts are TIC-normalized for peak picking.
    """
    partial_bins = int(n_bins if partial_bins is None else partial_bins)
    count_mode = any(np.asanyarray(part.get("partial_sum")).dtype == np.uint64 for part in parts)
    summed = np.zeros(partial_bins, dtype=np.uint64 if count_mode else np.float64)
    used = failed = 0
    input_count = 0
    timed_out = False
    cancelled = False
    for part in parts:
        partial = part.get("partial_sum")
        if partial is not None:
            if count_mode:
                add_uint64_counts(summed, alignment_counts(partial).filled(0))
            else:
                summed += np.asarray(partial, dtype=np.float64)
        used += int(part.get("pixels_used", 0))
        failed += int(part.get("pixels_failed", 0))
        input_count += int(part.get("input_coordinate_count", 0))
        timed_out = timed_out or bool(part.get("timed_out"))
        cancelled = cancelled or bool(part.get("cancelled"))
    if _ALIGN_STATE.get("active"):
        summed = apply_deferred_alignment(summed)
    tic = float(np.sum(summed, dtype=np.float64))
    # A region whose chunk was lost to the watchdog is incomplete: keep it
    # counted but invalid so it can never enter the consensus spectrum.
    valid = bool(not cancelled and not timed_out and used > 0 and tic > 0 and np.isfinite(tic))
    final_axis = _MERGE_STATE.get("final_axis")
    candidates: List[Dict[str, Any]] = []
    normalized = summed / tic if valid else None
    if normalized is not None and final_axis is not None and final_axis.size == summed.size:
        table, _mz, _rng, stats, _proc, _meta = detect_peaks_with_qc(
            np.asarray(normalized, dtype=np.float64),
            final_axis,
            _MERGE_STATE.get("peak_ranges"),
            int(_MERGE_STATE.get("numpeaks", 0)),
            **_MERGE_STATE.get("processing", {}),
        )
        candidates = _candidate_rows(table, stats, final_axis, str(region.get("name", "region")))
    result = {
        "name": str(region.get("name", "region")),
        "task_index": -1,
        "input_coordinate_count": int(input_count),
        "pixels_used": int(used),
        "pixels_failed": int(failed),
        "tic_before_normalization": tic if np.isfinite(tic) else None,
        "valid": valid,
        "cancelled": cancelled,
        "timed_out": timed_out,
        "peak_candidates": candidates,
        "local_peak_count": int(len(candidates)),
        "normalized_spectrum": normalized,
        "merged_chunks": int(len(parts)),
    }
    return result


def extract_spatial_peak_candidates(
    meta_paths: List[str],
    reference_mass_axis: np.ndarray,
    final_i0: int,
    final_i1: int,
    operations_by_spec: List[List[Dict[str, Any]]],
    layer_index: int,
    export_all_layers: bool,
    mode: str,
    peak_ranges: Optional[List[Tuple[float, float, int]]],
    numpeaks_per_range: int,
    grid_size_pixels: int = 32,
    roi_files_by_meta: Optional[Dict[str, Any]] = None,
    use_alignment: bool = True,
    workers: Optional[int] = None,
    roi_coordinate_base: int = 0,
    peak_processing: Optional[Dict[str, Any]] = None,
    cancel_event: Optional[Any] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[..., None]] = None,
    layer_selection_expression: str = "",
    v3_region_reader_mode: str = "safe",
    *,
    alignment_reference_axis: Optional[np.ndarray] = None,
    review_spectrum_sum: Optional[np.ndarray] = None,
    _config_loader: Callable[[str], Any] = load_experiment_config,
    _worker_init: Callable[..., None] = region_chunk_worker_init,
    _worker_func: Callable[[Dict[str, Any]], Dict[str, Any]] = region_chunk_worker_process_chunk,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Peak-pick every sampled region with intra-region pixel chunking.

    Signature-compatible drop-in for
    ``region_workers.extract_spatial_peak_candidates``.  The underscore
    keyword-only parameters exist for tests and are not part of the public
    contract.
    """
    def log(message: str) -> None:
        if log_callback:
            log_callback(message)
        else:
            print(message)

    reference_mass = validate_mass_axis(reference_mass_axis, name="reference mass axis", min_points=2)
    final_i0 = max(0, min(int(final_i0), reference_mass.size))
    final_i1 = max(final_i0, min(int(final_i1), reference_mass.size))
    if final_i1 - final_i0 <= 1:
        raise ValueError("Spatial-consensus extraction has no usable final mass interval.")
    n_bins = final_i1 - final_i0

    source_mode = "spatial_consensus_grid" if mode == "spatial_consensus_grid" else "spatial_consensus_roi"
    roi_files_by_meta = roi_files_by_meta or {}
    all_candidates: List[Dict[str, Any]] = []
    metadata: Dict[str, Any] = {
        "source_mode": source_mode,
        "use_alignment": bool(use_alignment),
        "selected_layer_index": int(layer_index),
        "export_all_layers": bool(export_all_layers),
        "layer_selection_expression": str(layer_selection_expression or ("all" if export_all_layers else str(int(layer_index) + 1))),
        "v3_region_reader_mode": str(v3_region_reader_mode),
        "grid_size_pixels": int(grid_size_pixels),
        "roi_coordinate_base": int(roi_coordinate_base),
        "roi_coordinate_format": "XYZ columns or one X,Y,Z column",
        "peak_processing": make_json_safe(peak_processing or {}),
        "files": [],
        "regions_processed": 0,
        "valid_regions": 0,
        "pixels_read": 0,
        "pixels_failed": 0,
        "local_candidate_count": 0,
        "timed_out_regions": 0,
        "multicore_strategy": "chunked pixel partial sums with per-region merge",
    }

    configure_parent_peak_picking(reference_mass, final_i0, final_i1,
                                  peak_ranges, numpeaks_per_range, peak_processing)

    ctx = mp.get_context("spawn")
    process_cancel = ctx.Event()
    activity_queue = ctx.Queue()
    bridge_stop, bridge_thread = start_cancel_bridge(cancel_event, process_cancel)
    try:
        last_progress_emit = 0.0
        for spec_idx, meta_path in enumerate(meta_paths):
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled("Spatial-consensus peak extraction cancelled.")
            cfg = _config_loader(meta_path)
            src_i0, src_i1 = source_window_for_reference(cfg.mass_axis, reference_mass)
            source_mass = cfg.mass_axis[src_i0:src_i1]
            if alignment_reference_axis is not None:
                from .bin_alignment import require_equal_bins,bin_window
                require_equal_bins(len(cfg.mass_axis),len(alignment_reference_axis))
                src_i0,src_i1=bin_window(alignment_reference_axis,reference_mass)
                source_mass=reference_mass
            ops = operations_by_spec[spec_idx] if (use_alignment and spec_idx < len(operations_by_spec)) else []

            layer_expression = str(layer_selection_expression or ("all" if export_all_layers else str(int(layer_index) + 1)))
            selected_layers = parse_layer_selection(layer_expression, int(cfg.layers))
            selected_layer_set = set(selected_layers)
            roi_paths: List[str] = []
            if mode == "spatial_consensus_grid":
                base_regions = generate_grid_regions(cfg.xpixels, cfg.ypixels, grid_size_pixels)
                regions = []
                for source_layer in selected_layers:
                    for base_region in base_regions:
                        region = dict(base_region)
                        region["layer_index"] = int(source_layer)
                        if len(selected_layers) > 1:
                            region["name"] = f"{base_region['name']}_z{source_layer + 1}"
                        regions.append(region)
            elif mode == "spatial_consensus_roi":
                raw_paths = roi_files_by_meta.get(meta_path) or roi_files_by_meta.get(str(Path(meta_path)))
                if not raw_paths:
                    raise ValueError(f"No ROI file assigned for {Path(meta_path).name}")
                roi_paths = [str(raw_paths)] if isinstance(raw_paths, str) else [str(v) for v in raw_paths]
                regions = []
                for roi_number, roi_path in enumerate(roi_paths, start=1):
                    loaded = read_roi_file(roi_path, coordinate_base=roi_coordinate_base, shape=(cfg.xpixels, cfg.ypixels, cfg.layers))
                    for region in loaded:
                        filtered_coords = [xyz for xyz in region.get("coords", []) if int(xyz[2]) in selected_layer_set]
                        if not filtered_coords:
                            log(f"ROI {Path(roi_path).name} has no coordinates in selected layer expression {layer_expression}; skipped.")
                            continue
                        item = dict(region)
                        item["coords"] = filtered_coords
                        item["coordinate_count"] = len(filtered_coords)
                        item["name"] = f"roi{roi_number}_{Path(roi_path).stem}"
                        item["roi_file"] = roi_path
                        regions.append(item)
                if not regions:
                    raise ValueError(
                        f"No ROI coordinates remain after applying selected layers {layer_expression} for {Path(meta_path).name}."
                    )
            else:
                raise ValueError(f"Unsupported spatial-consensus mode: {mode}")

            reader_mode = str(v3_region_reader_mode).strip().lower()
            safe_mode = reader_mode in {"safe", "single"}
            native_mode = True  # 0.7.0: native ims_native reader is always in use
            requested_region_workers = min(REGION_MAX_WORKERS, resolve_workers_per_file(workers, max_units=len(regions)))
            allow_chunk_parallel = reader_mode != "single" and ((not safe_mode) or safe_mode_chunking_enabled())
            if safe_mode and not allow_chunk_parallel:
                region_workers = 1
                max_tasks_per_child = 0
                multicore_strategy = "v3_safe_single_persistent_reader_with_watchdog"
            elif native_mode:
                # 0.7.0: the ims_native reader is thread-safe and has no
                # vendor concurrency ceiling — scale to workers.
                region_workers = min(REGION_MAX_WORKERS, resolve_workers_per_file(workers))
                max_tasks_per_child = REGION_WORKER_MAX_TASKS_PER_CHILD
                multicore_strategy = "v3_native_readers_with_watchdog"
            else:
                # 0.7.0: no Ionoptika DLL remains, so the experimental_parallel
                # mode maps onto native readers scaled to the worker count.
                region_workers = min(REGION_MAX_WORKERS, resolve_workers_per_file(workers))
                max_tasks_per_child = REGION_WORKER_MAX_TASKS_PER_CHILD
                multicore_strategy = "v3_native_readers_with_watchdog"

            tasks, chunking_enabled = split_regions_for_chunking(regions, region_workers)
            if chunking_enabled:
                multicore_strategy = "chunked_" + multicore_strategy
                region_workers = min(allowed_cpu_count(), max(region_workers, 2))
                max_tasks_per_child = max_tasks_per_child or REGION_WORKER_MAX_TASKS_PER_CHILD
                log(
                    f"Spatial consensus: splitting {len(regions)} region(s) into {len(tasks)} pixel "
                    f"chunk(s) across {region_workers} worker(s)."
                )
            if native_mode:
                # Size the in-worker decode threads so processes x threads
                # ~= cores; 8 workers x 8 threads oversubscribed badly
                # (measured slower than 1 worker x 8). Spawn workers inherit
                # the parent environment.
                cores = allowed_cpu_count()
                per_worker = max(1, min(8, cores // max(1, region_workers)))
                os.environ["IMS_CONVERTER_DECODE_THREADS"] = str(0 if region_workers >= cores else per_worker)
            # Deferred alignment: workers sum raw pixels in source space and the
            # parent applies resample+alignment once per merged region.  Only
            # valid on the chunked path with a built-in chunk worker (custom
            # injected workers align internally and must not be re-aligned).
            built_in_worker = _worker_func in (region_chunk_worker_process_chunk,
                                               region_chunk_worker_process_chunk_raw)
            configure_parent_alignment(source_mass, reference_mass, final_i0, final_i1,
                                       ops, use_alignment)
            compiled_ops = _ALIGN_STATE["operations"]
            # Rounding an interpolated regional sum can differ from summing
            # individually aligned pixels. Keep the same counts for each
            # worker count, and defer only bin moves and floating legacy work.
            rounds_per_pixel = bool(compiled_ops) and (
                _ALIGN_STATE["resampler"] is not None
                or any(operation["type"] == "lock_mass" for operation in compiled_ops)
            )
            deferred_alignment = bool(
                chunking_enabled and built_in_worker and defer_alignment_enabled() and not rounds_per_pixel
            )
            _ALIGN_STATE["active"] = deferred_alignment
            partial_bins = (int(src_i1) - int(src_i0)) if deferred_alignment else n_bins
            if deferred_alignment:
                multicore_strategy = "deferred_align_" + multicore_strategy
                log("Spatial consensus: alignment applied to merged regional sums.")
                worker_func = region_chunk_worker_process_chunk_raw
            elif _worker_func is region_chunk_worker_process_chunk_raw:
                worker_func = region_chunk_worker_process_chunk  # raw needs the deferred merge
            else:
                worker_func = _worker_func
            file_meta = {
                "image_index": int(spec_idx),
                "meta_path": str(meta_path),
                "roi_files": roi_paths,
                "region_count": int(len(regions)),
                "valid_regions": 0,
                "pixels_read": 0,
                "pixels_failed": 0,
                "local_candidate_count": 0,
                "timed_out_regions": 0,
                "region_workers": int(region_workers),
                "requested_region_workers": int(requested_region_workers),
                "reader_cap": int(max_concurrent_readers()),
                "v3_region_reader_mode": str(v3_region_reader_mode),
                "multicore_strategy": multicore_strategy,
                "chunking_enabled": bool(chunking_enabled),
                "deferred_alignment": bool(deferred_alignment),
                "chunk_task_count": int(len(tasks)) if chunking_enabled else int(len(regions)),
                "selected_source_layers_one_based": [int(v) + 1 for v in selected_layers],
                "layer_strategy": (
                    "one independent grid spectrum per tile and selected source layer"
                    if mode == "spatial_consensus_grid"
                    else "explicit ROI Z coordinates restricted to selected layers"
                ),
            }
            log(
                f"Spatial consensus: independently peak-picking {len(regions)} region(s) from "
                f"{Path(meta_path).name} using {region_workers} worker(s)"
                + (f" via {len(tasks)} pixel chunks" if chunking_enabled else "") + "..."
            )
            if progress_callback:
                progress_callback(
                    spec_idx + 1, len(meta_paths), 0, len(regions),
                    Path(meta_path).name, "Preparing regions", 0,
                    int(metadata["local_candidate_count"]),
                )

            init_args = (
                meta_path, int(layer_index), int(src_i0), int(src_i1),
                int(cfg.xpixels), int(cfg.ypixels), source_mass.astype(np.float64),
                reference_mass.astype(np.float64), int(final_i0), int(final_i1),
                ops, bool(use_alignment), process_cancel,
                peak_ranges, int(numpeaks_per_range), dict(peak_processing or {}),
                activity_queue,
            )

            def timeout_result_factory(task, elapsed):
                return {
                    "name": str(task.get("name", "chunk")),
                    "task_index": int(task.get("_task_index", -1)),
                    "input_coordinate_count": int(_region_coordinate_count(task)),
                    "pixels_used": 0,
                    "pixels_failed": int(_region_coordinate_count(task)),
                    "valid": False,
                    "cancelled": False,
                    "timed_out": True,
                    "timeout_seconds": float(elapsed),
                    "partial_sum": np.zeros(partial_bins, dtype=np.float64),
                    "peak_candidates": [],
                    "local_peak_count": 0,
                    "_parent_index": int(task.get("_parent_index", task.get("_task_index", -1))),
                }

            if not chunking_enabled:
                # Legacy path: workers still peak-pick whole regions themselves.
                legacy_func = region_worker_process_region_peaks if built_in_worker else _worker_func
                iterator = iter_pool_results_with_watchdog(
                    ctx, regions, legacy_func,
                    _worker_init, init_args,
                    region_workers, cancel_event=cancel_event, process_cancel=process_cancel,
                    log_callback=log, max_tasks_per_child=max_tasks_per_child,
                    timeout_result_factory=timeout_result_factory, activity_queue=activity_queue,
                )
                for result in iterator:
                    if result.get("cancelled") or (cancel_event is not None and cancel_event.is_set()):
                        process_cancel.set()
                        raise ConversionCancelled("Spatial-consensus peak extraction cancelled.")
                    task_index = int(result.get("task_index", 0))
                    region = regions[task_index] if 0 <= task_index < len(regions) else {"name": result.get("name", "region")}
                    _consume_region_result(result, region, all_candidates, metadata, file_meta,
                                           spec_idx, len(meta_paths), meta_path, progress_callback, log,
                                           review_spectrum_sum)
                metadata["files"].append(file_meta)
                continue

            expected_parts = [0] * len(regions)
            for task in tasks:
                expected_parts[int(task["_parent_index"])] += 1
            accumulators: Dict[int, List[Dict[str, Any]]] = {}
            iterator = iter_pool_results_with_watchdog(
                ctx, tasks, worker_func, _worker_init, init_args,
                region_workers, cancel_event=cancel_event, process_cancel=process_cancel,
                log_callback=log, max_tasks_per_child=max_tasks_per_child,
                timeout_result_factory=timeout_result_factory, activity_queue=activity_queue,
            )
            for part in iterator:
                if part.get("cancelled") or (cancel_event is not None and cancel_event.is_set()):
                    process_cancel.set()
                    raise ConversionCancelled("Spatial-consensus peak extraction cancelled.")
                parent = int(part.get("_parent_index", part.get("task_index", -1)))
                accumulators.setdefault(parent, []).append(part)
                if len(accumulators[parent]) < expected_parts[parent]:
                    continue
                parts = accumulators.pop(parent)
                region_result = merge_region_partials(regions[parent], parts, n_bins, partial_bins)
                _consume_region_result(region_result, regions[parent], all_candidates, metadata,
                                       file_meta, spec_idx, len(meta_paths), meta_path,
                                       progress_callback, log, review_spectrum_sum)
            if accumulators:
                missing = sorted(accumulators)
                raise RuntimeError(
                    f"Chunked spatial consensus lost pixel chunks for region index/indices {missing} "
                    f"of {Path(meta_path).name}; no partial peak table was accepted."
                )
            metadata["files"].append(file_meta)
    finally:
        bridge_stop.set()
        if bridge_thread is not None:
            bridge_thread.join(timeout=1.0)
        try:
            activity_queue.close()
            activity_queue.join_thread()
        except Exception:
            pass
        _MERGE_STATE.clear()

    if metadata["valid_regions"] == 0:
        raise ValueError("No valid regional spectra could be extracted for spatial consensus.")
    if not all_candidates:
        raise ValueError("No local peaks were detected in the sampled regions for spatial consensus.")
    return all_candidates, metadata


def _consume_region_result(result, region, all_candidates, metadata, file_meta,
                           spec_idx, image_count, meta_path, progress_callback, log,
                           review_spectrum_sum) -> None:
    metadata["regions_processed"] += 1
    file_meta["pixels_read"] = int(file_meta.get("pixels_read", 0)) + int(result.get("pixels_used", 0))
    file_meta["pixels_failed"] = int(file_meta.get("pixels_failed", 0)) + int(result.get("pixels_failed", 0))
    metadata["pixels_read"] += int(result.get("pixels_used", 0))
    metadata["pixels_failed"] += int(result.get("pixels_failed", 0))
    if result.get("timed_out"):
        metadata["timed_out_regions"] += 1
        file_meta["timed_out_regions"] = int(file_meta.get("timed_out_regions", 0)) + 1
        log(f"Warning: skipped unresponsive region {result.get('name', 'region')} after watchdog timeout.")
    if result.get("valid"):
        spectrum = result.get("normalized_spectrum")
        if review_spectrum_sum is not None and spectrum is not None:
            review_spectrum_sum += spectrum
        metadata["valid_regions"] += 1
        file_meta["valid_regions"] = int(file_meta.get("valid_regions", 0)) + 1
    local_candidates = result.get("peak_candidates", []) or []
    region_name = str(result.get("name", region.get("name", "region")))
    for candidate in local_candidates:
        row = dict(candidate)
        row["image_index"] = int(spec_idx)
        row["image_name"] = str(Path(meta_path).stem)
        row["meta_path"] = str(meta_path)
        row["region_name"] = region_name
        row["region_uid"] = f"{spec_idx}:{region_name}"
        all_candidates.append(row)
    file_meta["local_candidate_count"] = int(file_meta.get("local_candidate_count", 0)) + int(len(local_candidates))
    metadata["local_candidate_count"] += int(len(local_candidates))
    file_regions_done = int(file_meta.get("regions_processed", 0)) + 1
    file_meta["regions_processed"] = file_regions_done
    if progress_callback:
        now = time.monotonic()
        region_total = int(file_meta.get("region_count", 0))
        if file_regions_done >= region_total or now - _last_progress[0] >= 0.075:
            progress_callback(
                spec_idx + 1, int(image_count),
                file_regions_done, region_total,
                Path(meta_path).name, region_name,
                int(len(local_candidates)), int(metadata["local_candidate_count"]),
            )
            _last_progress[0] = now


_last_progress = [0.0]
