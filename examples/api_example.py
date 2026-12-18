"""Minimal examples of the converter's non-GUI API."""
from pathlib import Path

import numpy as np

from converter.api import (
    detect_peaks_with_qc,
    open_data_source,
    validate_canonical_hdf5,
)

# Peak detection with settings owned by this particular mass range.
mass_axis = np.linspace(100.0, 200.0, 5000)
spectrum = 100.0 * np.exp(-0.5 * ((mass_axis - 150.25) / 0.05) ** 2)
range_settings = [{
    "mass_min": 100.0,
    "mass_max": 200.0,
    "gwindow": 31,
    "gsigma": 5.0,
    "d2window": 7,
    "num_peaks_limit": 100,
    "snr_filter_enabled": True,
    "minimum_snr": 3.0,
    "decimal_filter_enabled": False,
    "decimal_lower_bound": 0.0,
    "decimal_upper_bound": 1.0,
    "consensus_tolerance_mz": 0.02,
    "consensus_min_region_support": 1,
    "consensus_min_image_support": 1,
}]

peaktable, mzs, _ranges, stats, detector_smoothed, metadata = detect_peaks_with_qc(
    spectrum,
    mass_axis,
    [(100.0, 200.0, 7)],
    numpeaks_per_range=0,
    peak_range_settings=range_settings,
)
print("Detected m/z values:", mzs)

# Reader-neutral access to a supported source.
# with open_data_source("example.imzML") as reader:
#     print(reader.info)
#     first_layer = reader.read_layer_matrix(0)

# Validate a completed canonical converter file.
# print(validate_canonical_hdf5("example_Data.h5"))
