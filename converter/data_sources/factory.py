from __future__ import annotations

"""Input-format detection and reader construction."""

from pathlib import Path
from typing import List
import h5py

from .base import ImagingMSReader

SUPPORTED_SUFFIXES = {".meta", ".imzml", ".h5", ".hdf5", ".bif6"}

def supported_input_patterns() -> List[str]:
    return ["*.meta", "*.imzML", "*.h5", "*.hdf5", "*.BIF6", "*.bif6"]

def detect_source_format(path: str) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".meta":
        return "ionoptika_v3"
    if suffix == ".bif6":
        return "iontof_bif6"
    if suffix == ".imzml":
        return "imzml"
    if suffix in {".h5", ".hdf5"}:
        try:
            with h5py.File(path, "r") as h5:
                if "continuous" in h5 or "centroid" in h5 or "peaktable" in h5:
                    return "canonical_hdf5"
        except Exception as exc:
            raise ValueError(f"Cannot inspect HDF5 input: {path}: {exc}") from exc
        raise ValueError("The HDF5 input does not use the converter's canonical layout.")
    raise ValueError(f"Unsupported input format: {path}")

def open_data_source(path: str, *, centroid_tolerance_mz: float = 0.001) -> ImagingMSReader:
    format_name = detect_source_format(path)
    if format_name == "ionoptika_v3":
        from .v3_reader import V3DataReader
        return V3DataReader(path)
    if format_name == "iontof_bif6":
        from .bif6_reader import BIF6DataReader
        return BIF6DataReader(path)
    if format_name == "imzml":
        from .imzml_reader import ImzMLDataReader
        return ImzMLDataReader(path, centroid_tolerance_mz=centroid_tolerance_mz)
    if format_name == "canonical_hdf5":
        from .hdf5_reader import CanonicalHDF5Reader
        return CanonicalHDF5Reader(path)
    raise AssertionError(format_name)

def deduplicate_input_collections(paths: List[str]) -> List[str]:
    output, seen = [], set()
    for value in paths:
        path = str(Path(value).resolve())
        key = path.casefold()
        if key not in seen:
            seen.add(key)
            output.append(path)
    return output

def find_supported_inputs_recursive(folder: str) -> List[str]:
    root = Path(folder)
    return [str(p.resolve()) for p in sorted(root.rglob("*"), key=lambda p: str(p).lower()) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]
