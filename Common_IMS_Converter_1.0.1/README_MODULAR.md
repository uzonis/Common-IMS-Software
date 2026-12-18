# Local Python environment update — 2026-11-11

The launchers now offer a complete folder-local Python 3.14.10 runtime and
isolated `.venv`, displaying every pinned dependency before consent. pytest
and pip are included. Windows user/system package installation is retired.
See LOCAL_ENVIRONMENT.md and ENVIRONMENT_PLAN.txt for current setup instructions.
Scientific processing, converter version and requested HDF5 format are unchanged.

# Accurate centroid m/z extension — 2026-11-06

This copy now uses intensity-weighted physical m/z for newly detected profile
features. Henderson's original first five table fields and integration windows
are retained; internal column six supplies the fractional-bin coordinate for
the refined feature m/z. Intermediate axis rounding to float32 is removed.
Read ACCURATE_CENTROID.md and VERIFICATION.txt; earlier descriptions below refer
to predecessor versions, including their integer-bin feature-mass behavior.

# Henderson-only restoration — 2026-11-06

Current behavior supersedes older method descriptions below. Only Henderson's
MATLAB detector and raw inclusive-window integration are active. Version and
latest requested HDF5 layout stay unchanged. See HENDERSON_RESTORATION.md and
VERIFICATION.txt for exact behavior and MATLAB parity results.

# Imaging MS Converter 0.7.2 beta — module map

See README.md for setup and CLI.md for complete headless use. Python 3.14.x is
the shared Windows/Linux runtime. Package, script and module entry points route
through `converter.entrypoint`; GUI imports are lazy.

- `cli.py`: command parsing, headless planning, ROI/recipe/settings and manifests.
- `gui/`: desktop controls, tuning, aligner and a single-panel peak review.
- `native_reader.py`: metadata/calibration, tile/chunk geometry, file-ordered I/O.
- `spectrum_decode.py`: bindings for the native V3 file reader and uint64 decoder.
- `native/`: checked C decoder and vendored unmodified zlib 1.3.1 sources.
- `conversion.py`, `v3_canonical_conversion.py`: V3 workers/staging/assembly.
- `generic_conversion.py`, `data_sources/`: imzML/BIF6/HDF5 conversion and readers.
- `peak_detection.py`, `peak_boundary_shared.py`, `peak_config.py`: detectors/settings.
- `orchestration.py`, `consensus_readers.py`, `region_workers.py`: table generation.
- `canonical_hdf5.py`: unchanged 1.3.1 paths, precision checks and atomic publishing.
- `output_paths.py`: shared collision-free companion-name reservations.
- `filters.py`: compression registry; `vendor.py`: cached native configuration.
- `tests/`: pytest units plus subprocess wrappers around the original script suites.

The vendor .NET reader is absent. C acceleration is our ims_native library,
not the Ionoptika DLL. See `python -m converter version` for the actual backend.
# Format-revision module

`converter/hdf5_layout_tables.py` publishes and validates the requested flat
column-table/layer-TIC structure. `canonical_hdf5.py` retains legacy validators
and streams payload before moving links into the new public paths. Read
HDF5_SCHEMA.md for the current contract; older notes below describe history.

