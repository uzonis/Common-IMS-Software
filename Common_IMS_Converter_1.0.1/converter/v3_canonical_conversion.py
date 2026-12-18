from __future__ import annotations
"""V3 direct streaming into the canonical compressed output datasets."""
from typing import Any, Dict, List, Optional
import numpy as np
from .layer_selection import parse_layer_selection
from .peak_config import peak_processing_kwargs
from .peak_provenance import image_details
# Retained import for historical low-level staging regression adapters only.
from .conversion import convert_one_aligned_v3_to_h5

def _peak_stats_from_metadata(metadata: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    source = dict(metadata or {})
    if isinstance(source.get("peak_stats"), list):
        return [dict(item) for item in source["peak_stats"]]
    consensus = source.get("consensus")
    if isinstance(consensus, dict) and isinstance(consensus.get("clusters"), list):
        return [dict(item) for item in consensus["clusters"]]
    return []





def convert_v3_plan_item_to_canonical_hdf5(plan, file_index, output_path, *, master_result,
                                         cancel_event=None, progress_callback=None, log_callback=None):
    """Stream native V3 worker blocks into the final compressed datasets."""
    from .v3_streaming import StreamingV3Reader
    from .generic_conversion import convert_reader_to_canonical_hdf5
    from .peak_detection import detect_peaks_with_qc
    source = plan.input_paths[file_index]
    from .bin_alignment import plan_reference_axis, bin_window, require_equal_bins
    from .vendor import load_experiment_config
    reference_full=plan_reference_axis(plan)
    require_equal_bins(len(load_experiment_config(source).mass_axis),len(reference_full))
    source_bin_start,_=bin_window(reference_full,plan.reference_mass)
    axis = np.asarray(plan.reference_mass[plan.final_i0:plan.final_i1],dtype=np.float64)
    summed = np.asanyarray(plan.aligned_sum_data[:, file_index])
    stats = []
    metadata = {}
    table = mzs = None
    label = "per-file aligned SUMSPECTRA"
    if master_result is not None:
        table = np.asarray(master_result['peaktable'],dtype=np.float64)
        mzs = np.asarray(master_result['mzs'],dtype=np.float64)
        metadata = dict(master_result.get('source_metadata') or {})
        stats = _peak_stats_from_metadata(metadata)
        label = str(master_result.get('source_label') or 'reviewed global master table')
    elif plan.peak.enabled:
        table,mzs,_,stats,_,processing = detect_peaks_with_qc(
            np.nan_to_num(np.ma.filled(summed[plan.final_i0:plan.final_i1], 0)), axis,
            plan.peak.peak_ranges, plan.peak.numpeaks_per_range,
            **peak_processing_kwargs(plan.peak))
        metadata = dict(peak_stats=stats, peak_processing=processing)
    reader = StreamingV3Reader(source, plan.reference_mass, summed,
                               plan.operations_by_spec[file_index],plan.final_i0,plan.final_i1,
                               plan.export.workers,plan.export.row_block_target_mib,cancel_event,
                               peaktable=table if plan.peak.enabled else None,
                               save_continuous=plan.export.save_continuous, reader_mode=plan.export.v3_reader_mode,
                               image_chunk_size=plan.export.image_chunk_size,bin_start=source_bin_start)
    try:
        if log_callback:
            from .reader_settings import reader_mode_label
            log_callback(f'V3 reader mode: {reader_mode_label(reader.reader_mode)}; image chunks: {reader.image_chunk_size} pixels')
        layers = parse_layer_selection(plan.export.layer_selection_expression,reader.info.layers)
        overrides = dict((plan.export.acquisition_metadata_overrides or {}).get(source) or {})
        overrides.update(alignment_operations=plan.operations_by_spec[file_index],
                         layer_selection_expression=plan.export.layer_selection_expression)
        return convert_reader_to_canonical_hdf5(
            reader, output_path, save_continuous=plan.export.save_continuous,
            do_peak_picking=plan.peak.enabled, peaktable=table, peak_mzs=mzs,peak_stats=stats,
            source_image_index=image_details(range(len(plan.input_paths)),plan.input_paths,plan.spectrum_names),
            master_source_metadata=metadata,master_source_label=label,
            peak_range_settings=plan.peak.peak_range_settings,
            peak_table_mode=plan.peak.master_table_mode,continuous_storage=plan.export.continuous_storage,
            compression=plan.export.compression,compression_level=plan.export.compression_level,
            image_chunk_size=plan.export.image_chunk_size,
            precision=plan.export.export_precision, aligned_count_storage=any(plan.operations_by_spec),
            layer_indices=layers, metadata_overrides=overrides,
            cancel_event=cancel_event,progress_callback=progress_callback,log_callback=log_callback)
    finally:
        reader.close()
