# Common IMS Converter v1.0.1

The original converter code is licensed under the [MIT License](LICENSE.txt).
See [third-party notices](THIRD_PARTY_NOTICES.md) for bundled components and
the Henderson and ChiToolbox peak detection sources.

The CPU workers setting in the GUI and `--workers` in the CLI set the
converter's logical CPU limit. Source scans, export workers, compression and
the writer share that limit. See [CPU workers and reader settings](READER_SETTINGS.md).

V3 export workers decode, compress and calculate TIC sums for their pixel
chunks. A single writer installs the compressed chunks in the final HDF5
as they arrive. Multi reader mode enables parallel compression.
See [Direct compressed streaming](STREAMING.md).

BIF6 export uses the supplied compact reader. It maps the entire file once
per reader and calculates the source sum spectrum with uint64 arithmetic.
Use `--workers` in the CLI or CPU workers in the GUI for parallel export.

- Ionoptika V3 uses the bundled Windows x64 DLL or Linux x86-64 shared library
  (glibc 2.28 or later) for file access, gzip decompression, index handling and uint64 count decoding.
  The reader supports the V3 3.1 chunk order and repeated spectrum suffix in
  the supplied acquisition.
- Select a compact IONTOF `.BIF6` file to export its preintegrated mass images as
  centroid HDF5. See [Input formats](INPUT_FORMATS.md).
- The Mass Spectrum Aligner uses uint64 intensities and float32 m/z. Its native
  min/max reduction preserves narrow features in dense overlays.
  **Auto Y (individual spectra)** scales individual plots to the visible m/z
  range. Clear it to use Ctrl+wheel and vertical dragging for manual control.
- Henderson peak detection and its numerical helpers live in
  `converter/peak_detection.py`.

All HDF5 exports use Common IMS HDF5 schema 1.3.2. Aligned profiles use uint64
intensities and TIC values and float32 m/z axes. Each fractional interpolation
rounds to the nearest integer with ties to even, using the full uint64 inputs.
Large unaligned V3 counts and compact BIF6 counts can also use uint64 storage.

## Peak review

Global SUMSPECTRA review shows the arithmetic mean of the aligned total
spectra from the selected images. Spatial review shows the arithmetic mean
of the TIC-normalized spectra used for peak detection. Each valid grid tile
or ROI contributes once, including regions with no accepted peaks. Per-file
review uses the corresponding image or its regions.

When adjacent grid or ROI consensus peaks have overlapping integration
windows, the converter splits at the midpoint of the shared bins and adjusts
the cut to keep each centroid bin in its own window. Each bin contributes
to at most one consensus peak.

ROI CSV and XLSX files accept named X, Y and Z columns or a single column of
XYZ triples. Quote triples in CSV. Coordinates must be whole pixel indices
with the selected zero-based or one-based convention.

## Fractional lock-mass alignment

The aligner fits a parabola to three bins around each matched peak in both
the reference and moving spectra. It uses the difference between the
refined apex positions to estimate fractional-bin shifts. Existing recipes
replay their saved corrections. Refit the locks to use the restored method.
See [Mass alignment](MASS_ALIGNMENT.md).

# v0.7.8 — unsigned count export correction

Alignment SUMSPECTRA CSV now writes checked, nearest-rounded integer counts.
CSV has no binary dtype; HDF5 count datasets physically use uint32. The audit
also corrected continuous/centroid/vendor-TIC storage in the historical staging
writer. Floating-point calculations, m/z and mixed peak-information tables are
retained. See [UINT32_EXPORT_AUDIT.md](UINT32_EXPORT_AUDIT.md).

# Converter overview

Convert V3, IONTOF BIF6, canonical HDF5 and imzML imaging data to compressed HDF5.
Continuous and centroid exports use separate files. Each centroid layer has
one intensity matrix. The `/centroid/peakpicking/peakinfo` table includes
a `Deleted peak` flag for manual deletions from master peak review. See
[HDF5 schema](HDF5_SCHEMA.md) for metadata fields and dataset paths.

## Counts and mass coordinates

Spectral intensity arrays, SUMSPECTRA intensities, per-pixel TIC images and
per-layer TIC spectra use **uint32** by default. Fractions are rounded to the nearest
integer when written; exact half-integers round to the nearest even integer.
Negative, non-finite and overflowing values cause an error rather than clipping
or wrapping. The maximum is 4,294,967,295 per stored count/TIC element.

Mass axes remain floating-point. Settings → Export m/z precision (or CLI
--precision) controls mass axes only. Mixed peak-information tables remain
float64 because they contain m/z, widths, SNR and other fractional quantities.
See [COUNT_STORAGE.md](COUNT_STORAGE.md) and [HDF5_SCHEMA.md](HDF5_SCHEMA.md).

## Alignment

The alignment window offers **Polynomial (quadratic)**, selected by default,
and **Linear**. Polynomial fitting needs at least three accepted reference
locks. The fixed reference is unchanged. Existing reference-shape matching,
quality checks and recipe replay are retained. See [MASS_ALIGNMENT.md](MASS_ALIGNMENT.md).

## Start and test

Extract the release into its own folder. On Windows run Run_V3_Converter.bat;
on Linux run Run_Converter.sh. First launch offers a complete folder-local
Python 3.14.10 environment and lists Python/dependency downloads before consent.
The launchers, dependency pins and pytest support are retained.

    .venv\Scripts\python.exe -m pytest -q
    ./.venv/bin/python -m pytest -q

See [CLI.md](CLI.md) for headless use, [READER_SETTINGS.md](READER_SETTINGS.md)
for reader/chunk controls, and VERIFICATION.txt for checked platforms and limits.
Only the new release folder is updated; earlier releases and source data remain
separate.
