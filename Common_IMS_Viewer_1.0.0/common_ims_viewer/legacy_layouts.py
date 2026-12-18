"""Detection and metadata helpers for HDF5 layouts that predate Common HDF5.

The main legacy layout supported here is the Ionoptika V3 worker/staging HDF5
written by the older conversion pipeline.  Those files store one image layer at
root level instead of under /continuous/layer/N or /centroid/layer/N.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import h5py
import numpy as np

from .utils import _decode

LEGACY_V3_LAYOUT = "legacy_v3_worker"
LEGACY_METADATA_ALIASES = {
    "FoV": "fov",
    "Shots": "shotsperpixel",
    "Gun": "ionbeam",
    "Pulselength": "pulselength",
    "BiasVoltage": "biasvoltage",
    "Polarity": "polarity",
    "Version": "ionoptikav3_version",
    "Converted_Mass_Min": "cropped_massrange_start",
    "Converted_Mass_Max": "cropped_massrange_end",
    "Org_MassRangeStart": "original_massrange_start",
    "Org_MassRangeEnd": "original_massrange_end",
}
LEGACY_JSON_METADATA = {
    "master_metadata_json": "master/metadata_json",
    "alignment_summary_json": "alignment/summary_json",
}


def detect_legacy_v3_representations(h5: h5py.File) -> List[str]:
    """Return representations available in an older V3 worker HDF5 file.

    Continuous/profile data is stored as /mass + /spectra.  Peak-integrated
    centroid data is stored as /master/mzs + /peaks/intensities.
    """
    reps: List[str] = []
    has_geometry = "xpixels" in h5.attrs and "ypixels" in h5.attrs
    if not has_geometry:
        return reps

    master_mzs = h5.get("master/mzs")
    peak_intensities = h5.get("peaks/intensities")
    if master_mzs is not None and peak_intensities is not None:
        if getattr(master_mzs, "ndim", 0) == 1 and getattr(peak_intensities, "ndim", 0) == 2:
            reps.append("centroid")

    mass = h5.get("mass")
    spectra = h5.get("spectra")
    if mass is not None and spectra is not None:
        if getattr(mass, "ndim", 0) == 1 and getattr(spectra, "ndim", 0) == 2:
            reps.append("continuous")
    return reps


def is_legacy_v3_file(h5: h5py.File) -> bool:
    return bool(detect_legacy_v3_representations(h5))


def _read_json_dataset(h5: h5py.File, path: str):
    if path not in h5:
        return None
    try:
        value = h5[path][()]
        if isinstance(value, np.ndarray) and value.shape == ():
            value = value.item()
        value = _decode(value)
        if isinstance(value, str):
            return json.loads(value)
    except Exception:
        return None
    return None


def legacy_v3_metadata(h5: h5py.File) -> Dict[str, object]:
    """Return old V3 root metadata with canonical aliases added.

    Original names are retained so the Experiment tab still shows exactly what
    the source file contained.  Canonical aliases are added only when absent.
    """
    metadata: Dict[str, object] = {str(k): _decode(v) for k, v in h5.attrs.items()}
    for old_name, canonical_name in LEGACY_METADATA_ALIASES.items():
        if canonical_name not in metadata and old_name in metadata:
            metadata[canonical_name] = metadata[old_name]

    layer_index = metadata.get("layer_index")
    try:
        metadata.setdefault("source_layer_number", int(layer_index) + 1)
    except (TypeError, ValueError):
        pass

    for name, path in LEGACY_JSON_METADATA.items():
        value = _read_json_dataset(h5, path)
        if value is not None:
            metadata[name] = value

    metadata["viewer_detected_hdf5_layout"] = "Legacy Ionoptika V3 worker HDF5"
    return metadata


def legacy_exported_tic_path(h5: h5py.File) -> Optional[str]:
    """Return the TIC dataset that corresponds to the exported mass interval."""
    ds = h5.get("exported_tic_image")
    if ds is not None and getattr(ds, "ndim", 0) == 1:
        return "exported_tic_image"
    ds = h5.get("tic_image")
    if ds is not None and getattr(ds, "ndim", 0) == 1:
        return "tic_image"
    return None
