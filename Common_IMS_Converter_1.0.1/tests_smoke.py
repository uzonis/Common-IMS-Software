"""Quick vendor-independent smoke tests for the modular converter."""
from __future__ import annotations

import numpy as np

from converter.api import (
    detect_peaks_with_qc,
    generate_grid_regions,
    scientific_library_versions,
)


def main():
    mass = np.linspace(100.0, 300.0, 5000)
    spectrum = (
        100.0 * np.exp(-0.5 * ((mass - 123.234) / 0.05) ** 2)
        + 60.0 * np.exp(-0.5 * ((mass - 245.678) / 0.08) ** 2)
    )
    settings = [
        {
            "mass_min": 100.0,
            "mass_max": 200.0,
            "num_peaks_limit": 100,
            "gwindow": 15,
            "gsigma": 2.0,
            "d2window": 5,
            "snr_filter_enabled": True,
            "minimum_snr": 1.0,
        },
        {
            "mass_min": 200.0,
            "mass_max": 300.0,
            "num_peaks_limit": 100,
            "gwindow": 15,
            "gsigma": 2.0,
            "d2window": 5,
            "snr_filter_enabled": True,
            "minimum_snr": 1.0,
        },
    ]
    table, mzs, *_ = detect_peaks_with_qc(
        spectrum,
        mass,
        [(100, 200, 5), (200, 300, 5)],
        0,
        peak_range_settings=settings,
    )
    assert table.shape[0] == mzs.size >= 2
    assert len(generate_grid_regions(256, 384, 32)) == 96
    assert scientific_library_versions().get("scipy") not in (None, "not-installed")
    print("All quick smoke tests passed.")


if __name__ == "__main__":
    main()
