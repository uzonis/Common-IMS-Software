from __future__ import annotations
"""V3 experiment configuration boundary.

Historically this module isolated the Ionoptika .NET
``MassDataLibrary.Experiment`` read path. As of 0.7.0 that vendor .NET DLL
was deleted and is NOT used anywhere: every V3 read goes through
``native_reader.py``, which decodes .meta/.cal/.spectra/.spectraIdx through
the ``ims_native`` shared library (zlib 1.3.1 inflate + the Fibonacci/Zeckendorf
decoder) over ctypes. The module keeps its name so existing imports stay
stable; it now holds the configuration cache in front of the native reader
plus the optional-acquisition-metadata probe (which works on any experiment
object exposing vendor-style property names).
"""
import os
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Tuple
import numpy as np
from .settings import SCRIPT_DIR
from .models import ExperimentConfig
from .diagnostics import diagnostic_event, diagnostic_exception

_EXPERIMENT_CONFIG_CACHE_MAX = 8
_experiment_config_cache_lock = threading.Lock()
# (absolute .meta path) -> (meta signature, data signature, config)
_experiment_config_cache: "OrderedDict[Tuple[str], Tuple[Tuple, Tuple, ExperimentConfig]]" = OrderedDict()


def experiment_config_cache_enabled() -> bool:
    """RAM configuration cache is on unless IMS_CONVERTER_CONFIG_CACHE=0."""
    return str(os.environ.get("IMS_CONVERTER_CONFIG_CACHE", "")).strip().lower() not in ("0", "false", "no", "off")


def close_experiment(exp: Any) -> None:
    """Best-effort cleanup for a V3 experiment object (Dispose/Close)."""
    if exp is None:
        return
    for method_name in ("Dispose", "Close"):
        method = getattr(exp, method_name, None)
        if callable(method):
            try:
                method()
                return
            except Exception:
                pass


def _safe_vendor_property(exp: Any, names):
    """Return (value, property_name) for the first readable vendor property."""
    for name in names:
        try:
            if hasattr(exp, name):
                value = getattr(exp, name)
                if callable(value):
                    continue
                if value is not None:
                    text = str(value).strip()
                    if text and text.lower() not in {"nan", "none"}:
                        return value, name
        except Exception:
            continue
    return None, None


def _optional_float(exp: Any, names):
    value, prop = _safe_vendor_property(exp, names)
    if value is None:
        return None, prop
    try:
        number = float(value)
        return (number if np.isfinite(number) else None), prop
    except Exception:
        return None, prop


def _optional_int(exp: Any, names):
    value, prop = _safe_vendor_property(exp, names)
    if value is None:
        return None, prop
    try:
        return int(round(float(value))), prop
    except Exception:
        return None, prop


def _optional_text(exp: Any, names):
    value, prop = _safe_vendor_property(exp, names)
    return ("" if value is None else str(value).strip()), prop


def _probe_optional_v3_metadata(exp: Any) -> dict:
    """Probe optional V3 fields without pretending undocumented names are guaranteed.

    The exact property name used is retained beside every value for publication
    auditing. Manual GUI overrides take precedence later in the export pipeline.
    """
    values = {}
    probes = {
        "ion_dose_density_ions_cm2": ("float", [
            "Method_IonDoseDensity", "Method_DoseDensity", "Method_PrimaryIonDoseDensity",
            "Data_IonDoseDensity", "IonDoseDensity",
        ]),
        "ion_beam_current_pA": ("float", [
            "Method_IonBeamCurrent", "Method_BeamCurrent", "Method_PrimaryIonCurrent",
            "Method_GunCurrent", "IonBeamCurrent",
        ]),
        "anode_voltage_v": ("float", [
            "Method_AnodeVoltage", "Method_GunAnodeVoltage", "Method_PrimaryIonAnodeVoltage",
            "AnodeVoltage",
        ]),
        "instrument_manufacturer": ("text", [
            "Instrument_Manufacturer", "InstrumentManufacturer", "System_Manufacturer",
        ]),
        "instrument_model": ("text", [
            "Instrument_Model", "InstrumentModel", "System_Model", "Instrument_Name",
        ]),
        "beam_gas_molecule": ("text", [
            "Method_GasSpecies", "Method_ClusterGas", "Method_GCIBGas",
        ]),
        "beam_metal": ("text", [
            "Method_LMIGMetal", "Method_PrimaryIonMetal",
        ]),
        "beam_species": ("text", [
            "Method_IonSpecies", "Method_PrimaryIonSpecies", "Method_BeamSpecies",
        ]),
        "beam_cluster_size": ("int", [
            "Method_ClusterSize", "Method_PrimaryIonClusterSize", "Method_GCIBClusterSize",
        ]),
        "x_position": ("float", [
            "X", "Stage_X", "StageX", "Data_X", "Method_X", "Position_X",
        ]),
        "y_position": ("float", [
            "Y", "Stage_Y", "StageY", "Data_Y", "Method_Y", "Position_Y",
        ]),
        "z_position": ("float", [
            "Z", "Stage_Z", "StageZ", "Data_Z", "Method_Z", "Position_Z",
        ]),
    }
    for key, (kind, names) in probes.items():
        if kind == "float":
            value, prop = _optional_float(exp, names)
        elif kind == "int":
            value, prop = _optional_int(exp, names)
        else:
            value, prop = _optional_text(exp, names)
            if not value:
                value = None
        if value is not None:
            values[key] = value
            values[f"{key}_vendor_property"] = prop
            diagnostic_event("v3_metadata_property", f"Detected {key}", normalized_key=key, vendor_property=prop, value=value)
    return values


def load_experiment_config(meta_path: str, reader_mode: Optional[str] = None) -> ExperimentConfig:
    """Load experiment configuration with a per-process RAM cache.

    The .meta (and its calibration/sidecar data) is read fully once per file
    and served from RAM afterwards, so input selection, metadata editing,
    SUMSPECTRA alignment and peak picking share one read instead of reopening
    the experiment at every stage. A cached entry is reused only while the
    .meta and the sibling .cal/.spectra/.spectraIdx files are unchanged
    (size + mtime), so re-acquiring a dataset is picked up automatically.
    Set ``IMS_CONVERTER_CONFIG_CACHE=0`` to disable caching.

    ``reader_mode`` exists only to fail loudly on read-path modes that 0.7.0
    deleted; every accepted value runs on the native ims_native reader.
    """
    _reject_removed_v3_reader_mode(reader_mode)
    if not experiment_config_cache_enabled():
        return _load_experiment_config_uncached(meta_path)
    absolute = os.path.abspath(str(meta_path))
    key = (absolute,)
    try:
        meta_stat = os.stat(absolute)
        key_signature = (int(meta_stat.st_size), int(meta_stat.st_mtime_ns))
    except OSError:
        return _load_experiment_config_uncached(meta_path)
    with _experiment_config_cache_lock:
        entry = _experiment_config_cache.get(key)
        if entry is not None:
            stored_signature, stored_data_signature, config = entry
            if (
                stored_signature == key_signature
                and _config_data_signature(absolute) == stored_data_signature
            ):
                _experiment_config_cache.move_to_end(key)
                diagnostic_event("v3_config_cache", "Experiment configuration served from RAM cache",
                                 path=absolute, mode="native")
                return _copy_experiment_config(config)
            _experiment_config_cache.pop(key, None)
    config = _load_experiment_config_uncached(meta_path)
    with _experiment_config_cache_lock:
        _experiment_config_cache[key] = (key_signature, _config_data_signature(absolute), config)
        while len(_experiment_config_cache) > _EXPERIMENT_CONFIG_CACHE_MAX:
            _experiment_config_cache.popitem(last=False)
    return _copy_experiment_config(config)


def clear_experiment_config_cache() -> None:
    """Drop all cached experiment configurations (used by tests and re-scans)."""
    with _experiment_config_cache_lock:
        _experiment_config_cache.clear()


_NATIVE_BACKED_READER_MODES = frozenset(
    {"", "native", "safe", "experimental_parallel", "native_python"})


def _reject_removed_v3_reader_mode(reader_mode: Optional[str]) -> None:
    """Guard against callers asking for the Ionoptika .NET read path.

    0.7.0 deleted that path and its loader, so there is nothing to fall back
    to: every accepted mode name is a native-reader alias executed through
    the ims_native ctypes library, and any other value raises rather than
    silently selecting an assembly that no longer exists in this package.
    """
    if reader_mode is None:
        return
    mode = str(reader_mode).strip().lower()
    if mode in _NATIVE_BACKED_READER_MODES:
        return
    raise ValueError('The Ionoptika .NET reader was removed in 0.7.0; V3 files are read only through the native ims_native library.')


def _config_data_signature(meta_path: str) -> Tuple:
    """Cheap stat signature of the files that feed the configuration.

    The Ionoptika data files share the .meta basename (``<name>.cal``,
    ``<name>.spectra``, ``<name>.spectraIdx``). The mass axis depends on the
    .cal fit, so a changed calibration must invalidate the cached entry even
    if the .meta itself was not rewritten.
    """
    base = Path(meta_path)
    signature = []
    for suffix in (".cal", ".spectra", ".spectraIdx"):
        sibling = base.with_suffix(suffix)
        try:
            stat = sibling.stat()
            signature.append((suffix, int(stat.st_size), int(stat.st_mtime_ns)))
        except OSError:
            signature.append((suffix, None, None))
    return tuple(signature)


def _copy_experiment_config(config: ExperimentConfig) -> ExperimentConfig:
    """Return a private copy so callers can never mutate the cached entry."""
    replacements: dict = {}
    for field_name in ("time_axis", "mass_axis", "sumspectra"):
        value = getattr(config, field_name, None)
        if isinstance(value, np.ndarray):
            replacements[field_name] = value.copy()
    if isinstance(config.optional_vendor_metadata, dict):
        replacements["optional_vendor_metadata"] = dict(config.optional_vendor_metadata)
    return replace(config, **replacements) if replacements else config


def _load_experiment_config_uncached(meta_path: str) -> ExperimentConfig:
    """Load experiment configuration through the native ims_native reader.

    0.7.0: the legacy Ionoptika .NET assembly is no longer used anywhere. The native reader (``native_reader.py``) decodes
    .meta gzip JSON, the .cal XML calibration fit (Fit.Line(time, sqrt(AMU)))
    and the gzip+Fibonacci ``.spectra`` blocks through the ``ims_native``
    shared library over ctypes, which removes the whole native-.NET
    AccessViolation failure class and needs no .NET runtime at all.
    """
    from .native_reader import load_native_experiment_config
    return load_native_experiment_config(meta_path)
