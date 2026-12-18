from __future__ import annotations

"""Normalized acquisition metadata and per-dataset manual overrides."""

from typing import Any, Dict, Optional
import json
import math


METADATA_ALIASES = {
    "ion_dose_density_ions_cm2": "ion_dose_density",
    "ion_beam": "analysis_beam",
    "ion_beam_specie": "ion_beam_species",
    "beam_species": "ion_beam_species",
    "pixel_size_x_um": "pixel_size_x",
    "pixel_size_y_um": "pixel_size_y",
    "beam_cluster_size": "ion_beam_cluster_size",
    "peak_pick_method": "peak_detection_method",
}
REMOVED_FIELDS = {
    "fov", "anode_voltage_unit", "image_dimension_unit", "ion_dose_density_unit",
    "ionbeam", "ion_beam_type", "ion_beam_type_vendor_property",
    "beam_gas_molecule", "beam_metal", "beam_charge_state", "ion_beam_charge_state",
    "source_path", "source_paths_json", "mass_range", "schema_name", "schema_version",
}
TEXT_FIELDS = {"operator", "sample", "sample_condition"}


def normalize_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize legacy acquisition attributes for display and export."""
    out = dict(metadata or {})
    for old in ("ion_beam_anode_voltage", "anode_voltage_v"):
        volts = out.pop(old, None)
        source = out.pop(old + "_source", None)
        if "ion_beam_anode_keV" not in out and volts not in (None, ""):
            out["ion_beam_anode_keV"] = float(volts) / 1000.0
            if source is not None:
                out["ion_beam_anode_keV_source"] = source
    if "pixel_size_x_um" in out or "pixel_size_y_um" in out:
        out.setdefault("pixel_size_unit", "µm")
    for old, new in METADATA_ALIASES.items():
        for suffix in ("", "_source"):
            if old + suffix in out:
                out.setdefault(new + suffix, out.pop(old + suffix))
    for axis in ("fov_x", "fov_y"):
        if out.get(axis) is None and out.get("fov") is not None:
            out[axis] = out["fov"]
            if "fov_source" in out:
                out.setdefault(axis + "_source", out["fov_source"])
    for key in REMOVED_FIELDS:
        out.pop(key, None)
        out.pop(key + "_source", None)
    optional = out.get("v3_optional_vendor_metadata")
    if isinstance(optional, str):
        try:
            optional = json.loads(optional)
        except json.JSONDecodeError:
            optional = None
    beam_type_keys = {"ion_beam_type", "ion_beam_type_source", "ion_beam_type_vendor_property"}
    if isinstance(optional, dict) and beam_type_keys.intersection(optional):
        out["v3_optional_vendor_metadata"] = {
            key: value for key, value in optional.items() if key not in beam_type_keys
        }
    return out


METADATA_FIELDS = [
    ("operator", "Operator", ""),
    ("sample", "Sample", ""),
    ("sample_condition", "Sample condition", ""),
    ("biasvoltage", "Bias voltage", "V"),
    ("fov_x", "Field of view X", "µm"),
    ("fov_y", "Field of view Y", "µm"),
    ("xtiles", "X tiles", ""),
    ("ytiles", "Y tiles", ""),
    ("image_width", "Image width", "µm"),
    ("image_height", "Image height", "µm"),
    ("x_position", "Stage X position", "source units"),
    ("y_position", "Stage Y position", "source units"),
    ("z_position", "Stage Z position", "source units"),
    ("polarity", "Polarity", ""),
    ("pulselength", "Pulse length / duty-cycle value", "source units"),
    ("shotsperpixel", "Shots per pixel", ""),
    ("ionoptikav3_version", "Ionoptika V3 version", ""),
    ("ion_dose_density", "Ion dose density", "ions/cm²"),
    ("ion_beam_current_pA", "Ion beam current", "pA"),
    ("analysis_beam", "Analysis beam", ""),
    ("ion_beam_anode_keV", "Anode energy", "keV"),
    ("ion_beam_species", "Ion species / polyatomic species", ""),
    ("ion_beam_cluster_size", "Cluster size", ""),
    ("instrument_manufacturer", "Instrument manufacturer", ""),
    ("instrument_model", "Instrument model", ""),
]


def normalize_manual_value(text: Any, key: str = "") -> Any:
    """Convert a user-entered value to numeric when unambiguous."""
    if text is None:
        return None
    if isinstance(text, (int, float, bool)):
        return None if isinstance(text, float) and not math.isfinite(text) else text
    value = str(text).strip()
    if not value:
        return None
    if key in TEXT_FIELDS:
        return value
    lower = value.lower()
    if lower in {"true", "yes"}:
        return True
    if lower in {"false", "no"}:
        return False
    try:
        number = float(value)
        if math.isfinite(number):
            return int(number) if number.is_integer() else number
    except Exception:
        pass
    return value


def merge_metadata(source: Optional[Dict[str, Any]], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return source metadata with non-empty manual values taking precedence."""
    out = normalize_metadata(source)
    for key, value in normalize_metadata(override).items():
        normalized = normalize_manual_value(value, key)
        if normalized is not None and normalized != normalize_manual_value(out.get(key), key):
            out[str(key)] = normalized
            out[f"{key}_source"] = "manual_override"
    return out
