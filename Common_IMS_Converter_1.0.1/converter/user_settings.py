from __future__ import annotations

"""Persistent, per-installation defaults for the graphical interface."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from .settings import SCRIPT_DIR

SETTINGS_PATH = SCRIPT_DIR / "user_settings.json"

FACTORY_DEFAULTS: Dict[str, Any] = {
    "layer_selection_expression": "all",
    "compress_output": True,
    "compression": "gzip",
    "compression_level": 4,
    "workers": 0,  # maximum concurrent workers; 0 = CPU auto (subject to RAM)
    "mass_min": "",
    "mass_max": "",
    "enable_peak_picking": True,
    "save_raw": False,
    "master_peak_source_mode": "all_sumspectra",
    "imported_peak_half_width_bins": 1,
    "sampled_grid_size_pixels": 32,
    "sampled_use_alignment": True,
    "roi_coordinate_base": 0,
    "v3_reader_mode": "single",
    "image_chunk_size": 100,
    "diagnostic_verbose_reads": False,
    "consensus_tolerance_mz": 0.02,
    "consensus_min_region_support": 2,
    "consensus_min_image_support": 1,
    "decimal_filter_enabled": False,
    "decimal_lower_bound": 0.0,
    "decimal_upper_bound": 1.0,
    "export_final_peak_table": True,
    "export_final_peak_table_format": "csv",
    "continuous_storage": "combined",
    "export_precision": "float32",
    "imzml_centroid_tolerance_mz": 0.001,
    "lock_mass_tolerance_mz": 0.3,
    "tuning_auto_y_scale": True,
    "range_mass_min": "",
    "range_mass_max": "",
    "range_peak_limit": 0,
    "range_d2window": 21,
    "range_gwindow": 30,
    "range_gsigma": 5.0,
    "range_boundary_mode": "d2_zone",
    "range_detection_mode": "d2_zones",
    "range_snr_filter_enabled": False,
    "range_minimum_snr": 0.0,
    "range_decimal_filter_enabled": False,
    "range_decimal_lower_bound": 0.0,
    "range_decimal_upper_bound": 1.0,
    "range_consensus_tolerance_mz": 0.02,
    "range_consensus_min_region_support": 2,
    "range_consensus_min_image_support": 1,
    "peak_ranges": [],
}


def load_user_settings() -> Dict[str, Any]:
    values = deepcopy(FACTORY_DEFAULTS)
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in FACTORY_DEFAULTS:
                if key in data:
                    values[key] = data[key]
    except FileNotFoundError:
        pass
    except Exception:
        # A damaged settings file must never prevent the converter from opening.
        pass
    from .reader_settings import normalize_reader_mode, positive_chunk_size
    # Import old settings only when the new key is absent.
    if isinstance(locals().get('data'), dict) and 'v3_reader_mode' not in data and 'v3_region_reader_mode' in data:
        values['v3_reader_mode'] = data['v3_region_reader_mode']
    try: values['v3_reader_mode'] = normalize_reader_mode(values['v3_reader_mode'])
    except ValueError: values['v3_reader_mode'] = 'single'
    try: values['image_chunk_size'] = positive_chunk_size(values['image_chunk_size'])
    except ValueError: values['image_chunk_size'] = 100
    # Sanitize: "none" used to be an algorithm choice; it is now the separate
    # compress_output toggle, with gzip/lzf as the only real algorithms.
    algorithm = str(values.get("compression", "gzip")).strip().lower()
    if algorithm == "none":
        # Legacy choice: "none" meant the compress_output toggle.
        values["compression"] = "gzip"
        values["compress_output"] = False
    else:
        from . import filters as _filters
        values["compression"] = _filters.normalize_algorithm(algorithm)
    try:
        values["compression_level"] = min(9, max(1, int(values.get("compression_level", 4))))
    except (TypeError, ValueError):
        values["compression_level"] = 4
    values["compress_output"] = bool(values.get("compress_output", True))
    # 0.7.0: exported precision setting (now m/z only) (float64/float32/
    # float16); unknown or legacy values fall back to the schema default.
    label = str(values.get("export_precision", "float32")).strip().lower()
    values["export_precision"] = label if label in {"float64", "float32", "float16"} else "float32"
    # Boundary mode may have been written by any 0.4.0+ build under either its
    # code or its combobox label; anything unknown falls back to the default.
    from .peak_boundary_shared import BOUNDARY_MODE_DEFAULT, normalize_boundary_mode_shared
    try:
        values["range_boundary_mode"] = normalize_boundary_mode_shared(values.get("range_boundary_mode"))
    except ValueError:
        values["range_boundary_mode"] = BOUNDARY_MODE_DEFAULT
    from .peak_boundary_shared import DETECTION_MODE_DEFAULT, normalize_detection_mode_shared
    try:
        values["range_detection_mode"] = normalize_detection_mode_shared(values.get("range_detection_mode"))
    except ValueError:
        values["range_detection_mode"] = DETECTION_MODE_DEFAULT
    return values


def save_user_settings(values: Dict[str, Any]) -> Path:
    payload = deepcopy(FACTORY_DEFAULTS)
    for key in FACTORY_DEFAULTS:
        if key in values:
            payload[key] = values[key]
    temp_path = SETTINGS_PATH.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temp_path.replace(SETTINGS_PATH)
    return SETTINGS_PATH


def reset_user_settings() -> Dict[str, Any]:
    try:
        SETTINGS_PATH.unlink()
    except FileNotFoundError:
        pass
    return deepcopy(FACTORY_DEFAULTS)
