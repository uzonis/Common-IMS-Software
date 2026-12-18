# Henderson restoration reference sources — 2026-11-06

The runtime numerical port in converter/peak_detection.py follows the pinned
peakdetect.m/ChiToolbox helpers listed in tests/matlab_reference/SOURCE.json.
Unmodified reference sources and their notices/licenses are retained there for
independent MATLAB tests. The ChiToolbox GPLv3 license is in
`tests/matlab_reference/ChiToolbox_LICENSE.txt`. The Gaussian spacing,
convolution alignment, QR derivative, half-area centroid and inclusive raw
integration are restored.
# Third-party notices

The runtime uses NumPy, SciPy, h5py, Matplotlib, pandas, openpyxl, pyimzML, and hdf5plugin, each under its own license.

## SIMS peak-detection algorithm — Alex Henderson

Parts of the low-level profile-spectrum peak-picking implementation in
`converter/peak_detection.py` (notably the Gaussian smoothing, second-derivative
peak-zone detection, centroid calculation, and `peakdetect_python()` workflow)
are a Python adaptation of the algorithm published in:

- Alex Henderson, `sims-peak-detection-matlab`
- https://github.com/AlexHenderson/sims-peak-detection-matlab
- Upstream file: `peakdetect.m`

The upstream repository currently declares the **BSD 3-Clause License** and a
copyright notice of **Copyright (c) 2026, Alex Henderson**. The complete BSD
3-Clause notice is reproduced in:

`THIRD_PARTY_LICENSES/AlexHenderson_sims-peak-detection-matlab_BSD-3-Clause.txt`

The upstream `peakdetect.m` file also retains an older inline notice stating
`Copyright (c) 2018-2023, Alex Henderson` and that the file was licensed under
the GNU General Public License version 3 as part of its ChiToolbox provenance.
This distribution preserves that provenance note here rather than implying a
legal interpretation of the discrepancy between the file-level historical
notice and the repository's current top-level BSD-3-Clause license.

The Python implementation in this project has been modified from the MATLAB
implementation, including adaptation to NumPy/SciPy, mass-axis-aware numerical
derivatives, validation, vectorized peak-zone integration/centroiding, and
integration with this converter's per-range peak-detection workflow.

---

## Decoder and development tooling in 0.7.2

The native C decoder is a hardened adaptation of the previously supplied
ims_native.c/fibdecode.c, with per-call state and bounded arithmetic/inflation.
The bundled zlib 1.3.1 files are unmodified; their LICENSE/README are retained.
The v0.8.0 C library handles V3 file access, record framing and uint64 decoding.
pytest is an optional MIT-licensed development dependency. Zig and uv were
workspace build/lock tools and are not runtime dependencies or release contents.
