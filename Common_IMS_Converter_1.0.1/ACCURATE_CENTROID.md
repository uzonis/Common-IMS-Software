# Accurate centroid m/z — intensity-weighted physical mass

This copy extends the Henderson-only converter as requested. Version remains
0.7.6 beta; the latest requested HDF5 layout, separate centroid/profile files,
Python 3.14 support and the C alignment kernel are retained.

## Calculation

For every newly detected profile peak, use its original Henderson begin:end
interval, inclusively, on the raw (unsmoothed) source spectrum. Compute:

```text
centroid_mz = sum(intensity[i] * mz[i]) / sum(intensity[i])
```

These are physical m/z values, including the source calibration's nonuniform
bin spacing. Computing a weighted mean bin number and then converting it to
m/z is generally different on a nonlinear mass axis; this implementation
computes the mean mass first. Counts are normally nonnegative. If an external
spectrum contains negative values, they contribute zero positional weight;
the original intensities are still used for detection and area integration.
Nonpositive-area zones retain the original raw-core fallback and are excluded
by the existing application export QC.

Weights are scaled and masses centered before accumulating in float64, avoiding
overflow from large count products and loss of small mass differences. The
result is encoded as a fractional coordinate on the actual mass axis in internal
table column six (`accurate_centroid_index`). Consumers interpolate that position
back onto the same axis, obtaining the refined physical m/z.

This is a sub-bin centroid calculation, not an additional mass calibration.
Its location depends on signal shape, included boundaries and background.
There is no baseline subtraction in this build. A shoulder/background can still
influence the weighted mean. SNR calculation is unchanged.

## What remains Henderson's original behavior

The smoothing, derivative zones, begin/end bins, midpoint, integer half-area
centroid, area and top-N selection remain from the unmodified MATLAB algorithm.
Per-pixel integration still sums the same supplied inclusive windows. The
integer centroid remains useful as a separate reference position.

Feature m/z now uses the intensity-weighted refinement instead of snapping to
that integer centroid bin. This refinement is an explicit extension; it is not
claimed to reproduce the original MATLAB function's integer-bin feature axis.
The MATLAB reference tests continue to compare all five original table columns
and pixel integrations against the unchanged original MATLAB outputs.

## Application paths and file contents

- GUI peak review, tuning markers, SNR/decimal metadata, per-file/global tables,
  region candidates and exported feature axes use the refined m/z.
- Review-marker heights are interpolated at that same refined m/z.
- Spatial consensus retains equal votes from supporting regions. It averages
  their refined physical masses and maps the result back to the reference axis;
  aggregation itself remains a converter extension to Henderson.
- Imported tables and already-centroided sources retain their explicit feature
  positions. Regenerate materialized tables/exports to use new detections.
- Cache fingerprints include the refinement revision so old reviewed detections
  cannot be reused as if they had the new centroid policy.

The refined feature masses are stored in `centroid/mass_range/mz` and the
undeleted rows of the `mz` column in `centroid/peakpicking/peakinfo`. The public five-column peaktable continues to store
Henderson's integer centroid in column four. It does not silently change that
column's units/meaning. The internal sixth column and reusable CSV/XLSX exports
carry `accurate_centroid_index`. The public table's `feature_mz_source` attribute
points readers to the refined masses.

## Precision

Intermediate centroid axes stay float64 in both native V3 staging and generic
HDF5/imzML conversion. The final writer applies the chosen file precision once.
Choose **float64** export to retain full calculated mass precision; float32 or
float16 output rounds masses to the selected storage type. Existing intensity
and alignment buffers retain their previous precision; selecting float64 storage
does not retroactively make every upstream calculation double precision.

Run normally using Run_V3_Converter.bat or:

```text
python -m converter convert acquisition.meta -o output --peak-picking --precision float64
```

Read VERIFICATION.txt for actual test counts, MATLAB comparisons, native/generic
combined/split export checks and installed-wheel verification. Original releases
and existing user data were preserved. This feature does not claim to repair the
separate native completion-crash report.
