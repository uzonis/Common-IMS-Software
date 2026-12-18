from __future__ import annotations

"""Canonical conversion for imzML and canonical HDF5 readers."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import shutil
import uuid
import time
from contextlib import ExitStack

from .alignment import (
    alignment_counts, alignment_mass_axis, apply_compiled_alignment, compile_alignment_operations,
)
from .canonical_hdf5 import CanonicalHDF5Layout, CanonicalHDF5Writer, _write_root_attribute, build_peak_records
from .conversion import integrate_master_peaks
from .baseline import baseline_peak_mask, BASELINE_DESCRIPTION
from .data_sources.base import ImagingMSReader
from .models import ConversionCancelled
from .peak_detection import detect_peaks_with_qc
from .acquisition_metadata import merge_metadata
from .utils import compact_master_source_metadata
from .peak_provenance import peak_source_details


def _range_for_mz(mz: float, ranges: Sequence[Dict[str, Any]]) -> int:
    """Return the zero-based owning range, or -1 when m/z is outside all ranges."""
    for index, config in enumerate(ranges):
        lower = float(config.get("mass_min", -np.inf))
        upper = float(config.get("mass_max", np.inf))
        match = lower <= mz <= upper if index == len(ranges) - 1 else lower <= mz < upper
        if match:
            return index
    return -1


def _source_centroid_peaktable(
    reader: ImagingMSReader,
    ranges: Sequence[Dict[str, Any]],
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Represent an already-centroided source in internal six-column form."""
    source_mz = np.asarray(reader.info.mz_axis, dtype=np.float64)
    selected_indices = np.where(np.asarray(keep, dtype=bool))[0]
    range_indices = np.asarray([_range_for_mz(float(source_mz[index]), ranges) for index in selected_indices], dtype=np.int32)
    in_ranges = range_indices >= 0
    selected_indices = selected_indices[in_ranges]
    range_indices = range_indices[in_ranges]
    mz = source_mz[selected_indices]
    n = mz.size
    table = np.zeros((n, 6), dtype=np.float64)
    local_indices = np.arange(n, dtype=np.float64)
    table[:, 0:4] = local_indices[:, None]
    source_sum = np.asarray(reader.info.sumspectrum, dtype=np.float64)
    table[:, 4] = source_sum[selected_indices]
    table[:, 5] = local_indices

    stats: List[Dict[str, Any]] = []
    for local_index, (source_index, value, range_index) in enumerate(zip(selected_indices, mz, range_indices)):
        item = {
            "range_index": int(range_index),
            "range_number": int(range_index) + 1,
            "area": float(table[local_index, 4]),
            "snr": np.nan,
            "region_support": 0,
            "image_support": 1,
            "candidate_count": 1,
        }
        stats.append(item)
    return table, mz, stats


def _default_range(axis: np.ndarray) -> Dict[str, Any]:
    return {
        "mass_min": float(axis[0]),
        "mass_max": float(axis[-1]),
        "d2window": 21,
        "gwindow": 31,
        "gsigma": 5.0,
        "num_peaks_limit": 500,
        "snr_filter_enabled": False,
        "minimum_snr": 0.0,
        "decimal_filter_enabled": False,
        "decimal_lower_bound": 0.0,
        "decimal_upper_bound": 1.0,
        "consensus_tolerance_mz": 0.02,
        "consensus_min_region_support": 1,
        "consensus_min_image_support": 1,
    }


def _align_profile_block(block, compiled, final_i0, final_i1, *, count_storage):
    block = np.asanyarray(block)
    if count_storage and block.dtype != np.uint64:
        block = alignment_counts(block)
    if not compiled:
        return np.ma.filled(block[:, final_i0:final_i1], 0)
    dtype = np.uint64 if count_storage else np.float64
    out = np.empty((block.shape[0], final_i1 - final_i0), dtype=dtype)
    for row in range(block.shape[0]):
        aligned = apply_compiled_alignment(block[row], compiled)[final_i0:final_i1]
        out[row] = np.ma.filled(aligned, 0)
    return out


def convert_reader_to_canonical_hdf5(
    reader: ImagingMSReader,
    output_path: str,
    *,
    reference_mass_axis: Optional[np.ndarray] = None,
    alignment_reference_axis: Optional[np.ndarray] = None,
    aligned_sumspectrum: Optional[np.ndarray] = None,
    alignment_operations: Optional[Sequence[Dict[str, Any]]] = None,
    final_i0: int = 0,
    final_i1: Optional[int] = None,
    mass_min: Optional[float] = None,
    mass_max: Optional[float] = None,
    save_continuous: bool = True,
    do_peak_picking: bool = True,
    peaktable: Optional[np.ndarray] = None,
    peak_mzs: Optional[np.ndarray] = None,
    peak_stats: Optional[List[Dict[str, Any]]] = None,
    source_image_index: Optional[List[Dict[str, Any]]] = None,
    master_source_metadata: Optional[Dict[str, Any]] = None,
    master_source_label: Optional[str] = None,
    peak_table_mode: Optional[str] = None,
    peak_range_settings: Optional[List[Dict[str, Any]]] = None,
    centroid_storage: str = "combined",
    continuous_storage: str = "combined",
    compression: Optional[str] = "gzip",
    compression_level: int = 4,
    precision: Optional[str] = None,  # m/z precision for unaligned output
    aligned_count_storage: bool = False,
    rows_per_block: int = 8,
    image_chunk_size: int = 100,
    workers: int = 1,
    centroid_tolerance_mz: float = 0.001,
    layer_indices: Optional[Sequence[int]] = None,
    metadata_overrides: Optional[Dict[str, Any]] = None,
    cancel_event=None,
    progress_callback=None,
    log_callback=None,
) -> List[str]:
    """Stream reader blocks directly into the compressed final output datasets.

    Centroid and continuous representations are written to separate canonical
    files.  The continuous file uses the ``_continuous.h5`` suffix.
    """
    from .reader_settings import positive_chunk_size
    image_chunk_size = positive_chunk_size(image_chunk_size)
    info = reader.info
    source_axis = np.asarray(info.mz_axis, dtype=np.float64)
    if info.spectrum_representation=='profile':
        from .bin_alignment import bind_profile_reader
        bind_profile_reader(reader,alignment_reference_axis if alignment_reference_axis is not None else
                            (reference_mass_axis if reference_mass_axis is not None else source_axis))
    if source_axis.ndim != 1 or source_axis.size == 0:
        raise ValueError("Input source has no usable m/z axis.")
    if not np.all(np.isfinite(source_axis)) or not np.all(np.diff(source_axis) > 0):
        raise ValueError("Input m/z axis must be finite and strictly increasing.")

    operations = [dict(item) for item in (alignment_operations or [])]
    count_storage = info.spectrum_representation == "profile" and bool(aligned_count_storage or operations)
    if count_storage:
        precision = "float32"
    for name, value in (("mass_min", mass_min), ("mass_max", mass_max)):
        if value is not None and not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if mass_min is not None and mass_max is not None and float(mass_max) < float(mass_min):
        raise ValueError("mass_max must be greater than or equal to mass_min.")
    if info.spectrum_representation == "profile" and reference_mass_axis is not None:
        reference_axis = (
            alignment_mass_axis(reference_mass_axis) if count_storage
            else np.asarray(reference_mass_axis, dtype=np.float64)
        )
        if final_i1 is None:
            final_i1 = reference_axis.size
        final_i0 = max(0, int(final_i0))
        final_i1 = min(reference_axis.size, int(final_i1))
        if final_i1 <= final_i0:
            raise ValueError("The common aligned mass interval is empty.")
        profile_axis = reference_axis[final_i0:final_i1]
        full_target_axis = reference_axis
        if aligned_sumspectrum is None:
            from .bin_alignment import reader_bin_slice
            source_sum = np.asanyarray(info.sumspectrum[reader_bin_slice(reader, reference_axis)])
            compiled = compile_alignment_operations(reference_axis, operations)
            sumspectrum = _align_profile_block(
                source_sum[None, :], compiled, final_i0, final_i1, count_storage=count_storage,
            )[0]
        else:
            aligned = np.ma.filled(aligned_sumspectrum[final_i0:final_i1], 0)
            sumspectrum = np.nan_to_num(aligned, nan=0.0)
        cropped_axis = profile_axis
    else:
        i0 = 0 if mass_min is None else int(np.searchsorted(source_axis, float(mass_min), side="left"))
        i1 = source_axis.size if mass_max is None else int(np.searchsorted(source_axis, float(mass_max), side="right"))
        i0 = max(0, min(i0, source_axis.size))
        i1 = max(i0, min(i1, source_axis.size))
        if i1 <= i0:
            raise ValueError("The selected mass range is empty.")
        cropped_axis = source_axis[i0:i1].astype(np.float64)
        if count_storage:
            cropped_axis = alignment_mass_axis(cropped_axis, min_points=1)
        profile_axis = cropped_axis if info.spectrum_representation == "profile" else None
        full_target_axis = cropped_axis
        sumspectrum = np.asarray(info.sumspectrum)[i0:i1]
        final_i0, final_i1 = 0, cropped_axis.size

    from .canonical_hdf5 import validate_precision_array
    validate_precision_array(cropped_axis, precision or "float32", "m/z")
    compiled = (
        compile_alignment_operations(full_target_axis, operations)
        if info.spectrum_representation == "profile" and operations else []
    )
    if compiled and reference_mass_axis is None:
        sumspectrum = _align_profile_block(
            sumspectrum[None, :], compiled, final_i0, final_i1, count_storage=count_storage,
        )[0]
    ranges = [dict(item) for item in (peak_range_settings or [])]
    if not ranges:
        ranges = [_default_range(cropped_axis)]

    if info.spectrum_representation == "centroid" and any(c.get("boundary_mode")=="d2_hybrid_local_baseline" for c in ranges):
        raise ValueError("Local baseline subtraction requires profile input, not already-centroided data.")
    source_layers = list(range(info.layers)) if layer_indices is None else [int(v) for v in layer_indices]
    if not source_layers:
        raise ValueError("No layers were selected for export.")
    for layer in source_layers:
        if layer < 0 or layer >= info.layers:
            raise ValueError(f"Layer {layer} is outside 0..{info.layers - 1}.")

    deleted_peaks = (
        (master_source_metadata or {}).get("deleted_peaks", [])
        if info.spectrum_representation == "profile" and do_peak_picking else []
    )
    if info.spectrum_representation == "centroid":
        keep = (source_axis >= float(cropped_axis[0])) & (source_axis <= float(cropped_axis[-1]))
        final_table, final_mzs, final_stats = _source_centroid_peaktable(reader, ranges, keep)
        centroid_axis = final_mzs.astype(np.float64)
        # SUMSPECTRA remains the total cropped source spectrum over all layers,
        # independent of which centroid features are retained by the numbered
        # peak ranges.
        sumspectrum_mz = source_axis[keep].astype(np.float64)
        sumspectrum = np.asarray(info.sumspectrum)[keep]
        continuous_output = False
        centroid_output = centroid_axis.size > 0
    else:
        sumspectrum_mz = profile_axis
        continuous_output = bool(save_continuous)
        if do_peak_picking:
            if peaktable is None or peak_mzs is None:
                tuples = [
                    (float(cfg["mass_min"]), float(cfg["mass_max"]), int(cfg.get("d2window", 21)))
                    for cfg in ranges
                ]
                final_table, final_mzs, _clipped, final_stats, _smoothed, _meta = detect_peaks_with_qc(
                    sumspectrum,
                    profile_axis,
                    tuples,
                    0,
                    peak_range_settings=ranges,
                )
            else:
                final_table = np.asarray(peaktable, dtype=np.float64)
                final_mzs = np.asarray(peak_mzs, dtype=np.float64)
                final_stats = [dict(item) for item in (peak_stats or [])]
            centroid_axis = np.asarray(final_mzs, dtype=np.float64)
            centroid_output = bool(centroid_axis.size or deleted_peaks)
        else:
            final_table = np.zeros((0, 6), dtype=np.float64)
            final_mzs = np.zeros(0, dtype=np.float64)
            final_stats = []
            centroid_axis = np.zeros(0, dtype=np.float64)
            centroid_output = False

    records = (
        build_peak_records(
            final_table,
            final_mzs,
            np.asarray(centroid_axis if info.spectrum_representation == "centroid" else profile_axis, dtype=np.float64),
            final_stats,
            ranges,
        )
        if centroid_output
        else None
    )

    table_mode = peak_table_mode or (master_source_metadata or {}).get("source_mode") or "per_file"
    metadata = {
        **dict(info.metadata or {}),
        "source_format": info.format_name,
        "source_spectrum_representation": info.spectrum_representation,
        "centroid_baseline_processing": BASELINE_DESCRIPTION if any(c.get("boundary_mode")=="d2_hybrid_local_baseline" for c in ranges) else "none",
        "source_storage_mode": info.storage_mode,
        "polarity": info.polarity,
        "fov_x": info.fov_x_um,
        "fov_y": info.fov_y_um,
        "z_spacing_um": info.z_spacing_um,
        "cropped_mass_range_start": float(cropped_axis[0]),
        "cropped_mass_range_end": float(cropped_axis[-1]),
        "peak_table_method": (
            "source_centroid" if info.spectrum_representation == "centroid"
            else table_mode if centroid_output else "none"
        ),
        "peak_detection_method": (
            "henderson_second_derivative"
            if centroid_output and info.spectrum_representation == "profile" and table_mode != "imported_table"
            else "none"
        ),
        "peak_area_method": (
            ("source_centroid_intensity" if info.spectrum_representation == "centroid" else "inclusive_raw_bin_sum")
            if centroid_output else "none"
        ),
        "source_total_layers": int(info.layers),
        "alignment_operations": operations,
        "master_source_metadata": compact_master_source_metadata(master_source_metadata),
    }
    metadata = merge_metadata(metadata, metadata_overrides)
    if info.spectrum_representation=='profile':
        metadata['profile_alignment_sampling']='bin_index_no_automatic_resampling'
    total_pixels = len(source_layers) * info.n_pixels_per_layer
    processed = 0
    if log_callback:
        log_callback(
            f"Converting {Path(info.path).name}: {info.format_name}, {info.spectrum_representation}, "
            f"{len(source_layers)} exported layer(s), {info.xpixels} x {info.ypixels} pixels."
        )

    output = Path(output_path).resolve()
    continuous_path = output.with_name(f"{output.stem}_continuous{output.suffix}")
    outputs: List[str] = []
    metadata.update(continuous_buffering="direct compressed streaming", centroid_buffering="direct compressed streaming",image_chunk_size=image_chunk_size)
    intensity_dtype = "uint64" if count_storage else getattr(reader, "intensity_dtype", "uint32")
    if info.format_name == "ionoptika_v3":
        from .count_storage import COUNT_MAX
        # The total bounds every unaligned pixel, per-bin sum and TIC.
        raw_total = getattr(reader, 'source_count_total', 0)
        if raw_total > COUNT_MAX or np.sum(sumspectrum, dtype=np.float64) > COUNT_MAX:
            intensity_dtype = "uint64"
    with ExitStack() as stack:
        common_writer = dict(
            intensity_dtype=intensity_dtype,
            source_image_index=source_image_index,
            xpixels=info.xpixels,
            ypixels=info.ypixels,
            layers=len(source_layers),
            source_layer_numbers=[layer + 1 for layer in source_layers],
            sumspectrum_mz=sumspectrum_mz,
            sumspectrum_intensity=sumspectrum,
            peak_ranges=ranges,
            compression=compression,
            compression_level=compression_level,
            precision=precision,
            row_chunk=image_chunk_size,
            log_callback=log_callback,
        )

        if centroid_output:
            centroid_metadata = {**metadata, "output_content": "centroid", "continuous_companion": str(continuous_path) if continuous_output else ""}
            centroid_writer = stack.enter_context(CanonicalHDF5Writer(
                str(output),
                continuous_mz=None,
                centroid_mz=centroid_axis,
                peak_records=records,
                master_peaktable=final_table,
                deleted_peaks=deleted_peaks,
                peak_source_details=[peak_source_details(stat) for stat in final_stats] if len(final_stats)==len(centroid_axis) else None,
                layout=CanonicalHDF5Layout(
                    continuous=False,
                    centroid=True,
                ),
                metadata=centroid_metadata,
                **common_writer,
            ))
            outputs.append(str(output))
        if continuous_output:
            continuous_metadata = {**metadata, "output_content": "continuous", "centroid_companion": str(output) if centroid_output else ""}
            continuous_writer = stack.enter_context(CanonicalHDF5Writer(
                str(continuous_path),
                continuous_mz=profile_axis,
                centroid_mz=None,
                peak_records=None,
                layout=CanonicalHDF5Layout(continuous=True, centroid=False, centroid_storage="combined",continuous_storage=continuous_storage),
                metadata=continuous_metadata,
                **common_writer,
            ))
            outputs.append(str(continuous_path))
        writers = {}
        if centroid_output:
            writers["centroid"] = centroid_writer
        if continuous_output:
            writers["continuous"] = continuous_writer
        active_writers = list(writers.values())
        compressed_blocks = getattr(reader, "iter_compressed_blocks", None)
        # V3's native exporter has already applied its alignment and crop to
        # each pixel. Other readers still transform arrays in this writer.
        empty_centroid = centroid_output and not centroid_axis.size
        use_compressed_blocks = (
            not empty_centroid
            and compressed_blocks is not None
            and bool(active_writers)
            and all(writer.comp is not None for writer in active_writers)
            and reference_mass_axis is None and not compiled
            and mass_min is None and mass_max is None
            and reader.image_chunk_size == image_chunk_size
            and (not centroid_output or np.array_equal(reader.peaktable, final_table))
        )
        if use_compressed_blocks:
            shard_specs = {branch: writer.compressed_block_spec(branch) for branch, writer in writers.items()}
            for branch, writer in writers.items():
                _write_root_attribute(writer.h5, f"{branch}_buffering", "worker-compressed HDF5 chunks")
            if log_callback:
                log_callback("V3 workers compress pixel chunks in RAM and calculate per-layer TIC contributions.")
        bif6_batches = None
        if info.format_name == "iontof_bif6" and centroid_output and not empty_centroid:
            worker_count = 1
            if workers > 1 and image_chunk_size < info.n_pixels_per_layer:
                from .bif6_streaming import parallel_bif6_export

                bif6_batches, worker_count, worker_rows = stack.enter_context(parallel_bif6_export(
                    reader, centroid_axis, centroid_tolerance_mz, centroid_writer.compressed_block_spec("centroid"),
                    compression, compression_level, image_chunk_size, workers, cancel_event,
                ))
                _write_root_attribute(centroid_writer.h5, "bif6_pixels_per_worker_block", worker_rows)
                _write_root_attribute(centroid_writer.h5, "centroid_buffering", "worker-prepared HDF5 chunks")
                if log_callback:
                    log_callback(f"BIF6 parallel export: {worker_count} worker processes, "
                                 f"up to {worker_rows} pixels per worker block, {image_chunk_size} pixels per HDF5 chunk.")
            _write_root_attribute(centroid_writer.h5, "bif6_worker_processes", worker_count)
        if log_callback:
            for active in active_writers:log_callback(f"Streaming output (renamed on completion): {active.partial_path}")
        next_write_log=0.0
        for output_layer, source_layer in enumerate(source_layers, start=1):
            target_axis = centroid_axis if info.spectrum_representation == "centroid" else full_target_axis
            if empty_centroid and not continuous_output:
                blocks = (
                    (start, min(start + image_chunk_size, info.n_pixels_per_layer), None)
                    for start in range(0, info.n_pixels_per_layer, image_chunk_size)
                )
            elif bif6_batches is not None:
                blocks = bif6_batches(source_layer)
            elif use_compressed_blocks:
                blocks = compressed_blocks(source_layer, shard_specs, compression, compression_level)
            else:
                blocks = reader.iter_layer_blocks(
                    source_layer, rows_per_block=rows_per_block, pixels_per_block=image_chunk_size,
                    target_mz=target_axis, centroid_tolerance_mz=centroid_tolerance_mz,
                )
            for start, end, block in blocks:
                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCancelled("Conversion cancelled by user.")
                if bif6_batches is not None:
                    for chunk_start, packed in zip(range(start, end, image_chunk_size), block, strict=True):
                        chunk_end = min(chunk_start + image_chunk_size, end)
                        centroid_writer.write_compressed_block("centroid", output_layer, chunk_start, chunk_end, packed)
                elif use_compressed_blocks:
                    for branch, writer in writers.items():
                        writer.write_compressed_block(branch, output_layer, start, end, block[branch])
                elif info.spectrum_representation == "profile":
                    preintegrated = getattr(reader, 'centroid_block', None)
                    block = np.asarray(block) if block is not None else None
                    aligned_block = None if block is None else _align_profile_block(
                        block, compiled, final_i0, final_i1, count_storage=count_storage,
                    )
                    if continuous_output:
                        continuous_writer.write_continuous_block(output_layer, start, end, aligned_block)
                    if empty_centroid:
                        centroid_writer.write_centroid_block(
                            output_layer, start, end, np.empty((end - start, 0), dtype=intensity_dtype),
                        )
                    elif centroid_output:
                        integrated = preintegrated if preintegrated is not None else integrate_master_peaks(aligned_block, final_table, baseline_peak_mask(final_table,cropped_axis,ranges))
                        centroid_writer.write_centroid_block(output_layer, start, end, np.asarray(integrated))
                else:
                    if centroid_output:
                        centroid_writer.write_centroid_block(output_layer, start, end, np.asarray(block))
                for active in active_writers:
                    active.h5.flush()
                processed += end - start
                now=time.monotonic()
                if log_callback and (now>=next_write_log or processed==total_pixels):
                    sizes=', '.join(f'{Path(w.output_path).name}: {w.h5.id.get_filesize():,} bytes' for w in active_writers)
                    log_callback(f'Written and flushed {processed:,}/{total_pixels:,} pixels; {sizes}')
                    next_write_log=now+5
                if progress_callback:
                    progress_callback(processed, total_pixels)

        if hasattr(reader, 'export_metadata'):
            for active in active_writers:
                for key, value in reader.export_metadata().items():
                    _write_root_attribute(active.h5, key, value)
        if not outputs:
            raise ValueError("The selected settings produced no output datasets.")
    return outputs
