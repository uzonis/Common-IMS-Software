from __future__ import annotations
"""Shared scientific-library backends and provenance helpers.

The converter intentionally delegates generic numerical/scientific operations to
well-maintained public libraries wherever there is a direct, well-defined
implementation. Domain-specific IMS logic (spatial consensus, V3 vendor access,
HDF5 schema and converter workflow) remains in this
package.
"""
from importlib import metadata
from typing import Dict

from scipy.constants import physical_constants


SCIENTIFIC_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "h5py",
    "matplotlib",
    "openpyxl",
    "pyimzml",
)


def scientific_library_versions() -> Dict[str, str]:
    """Return installed versions for reproducibility metadata."""
    versions: Dict[str, str] = {}
    for package in SCIENTIFIC_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions



