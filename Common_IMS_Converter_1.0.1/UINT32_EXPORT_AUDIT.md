# Unsigned count export correction — v0.7.8

The alignment SUMSPECTRA CSV exporter now uses count_storage.uint32_counts,
the same rounding and range-check policy as HDF5. It writes decimal integer
text: no fractional count digits and no scientific notation. Nearest-integer
rounding uses ties to even. Invalid negative or overflowing exported counts
fail before the destination is opened, protecting an existing export.

CSV is a text format and does not record binary datatypes. Reading the complete
CSV into a NumPy matrix can still produce float64 because the m/z column is
floating-point. Parse the intensity columns as uint32 when that dtype is needed
in memory. HDF5 physically records the uint32 datatype on its count datasets.

## Audit result

| Path | Stored representation |
| --- | --- |
| Alignment SUMSPECTRA CSV intensity columns | Checked uint32-range integer text |
| HDF5 /sumspectra/intensity | uint32 |
| Continuous/centroid intensity, combined or split ranges | uint32 |
| Per-pixel TIC images and per-layer TIC spectra | uint32 |
| Historical private staging intensities/vendor TIC | uint32, checked before writing |
| m/z coordinates | Floating-point |
| Mixed peak-information tables and reusable master tables | Floating-point numeric fields retained |
| Alignment/interpolation/integration calculations | float64 until final count rounding |
| Quality flags and image renderings | Their existing flag/image types; not count datasets |

The historical staging writer also had float32 continuous/centroid/TIC
datasets. These are now uint32, and both normal-row and recovery-rectangle
workers validate/round before writing. The main production HDF5 writer already
used the correct uint32 policy and is unchanged by this correction.

Exporting the alignment CSV does not modify the floating-point alignment data,
reference spectrum or m/z coordinates used for subsequent fitting/conversion.
The existing common-valid-range crop is retained. SNR, normalized comparison
spectra, mass positions and mixed metadata must not be forced into unsigned
integer arrays; their fractional values are intentional.

Schema 1.4.0, version 0.7.8, supported alignment choices, native kernel, reader
controls, chunking and scientific calculations are retained. See VERIFICATION.txt
for tests of actual exported files, datatype checks and platform limits.
