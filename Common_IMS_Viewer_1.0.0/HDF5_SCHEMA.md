# Common HDF5 schema

This document describes the layer spectra and column-table layout of Common HDF5 schema **1.3.1**. Files using this layout have the root attribute
`layout_id = imaging-ms-layer-tic-column-tables` so readers/validators can distinguish
this revision from earlier 1.3.1 files. Earlier files without that marker remain
readable and retain their original validation rules. Unknown markers are rejected.

Continuous and centroid output remain **separate files**, as selected by the user:
`<name>_Data.h5` and `<name>_Data_continuous.h5`. The union of their possible branches
is shown below; an individual file contains the selected representation's branch.
The low-level writer can also represent both branches in one file.

```text
Data.h5/
├── sumspectra/
│   ├── mz
│   └── intensity
├── continuous/
│   ├── mass_range/
│   │   ├── mz                       # combined axis
│   │   └── range/<range>             # split axis DATASET
│   └── layer/<layer>/
│       ├── tic_spectra
│       ├── tic_image
│       ├── intensity                # combined matrix
│       └── range/<range>            # split matrix DATASET
└── centroid/
    ├── mass_range/
    │   ├── mz                       # combined axis
    │   └── range<range>             # split axis DATASET
    ├── layer/<layer>/
    │   ├── tic_spectra
    │   ├── tic_image
    │   ├── intensity                # combined matrix
    │   └── range/<range>            # split matrix DATASET
    └── peakpicking/
        ├── peaktable                # numeric matrix, 5 columns
        ├── pickinfo                 # numeric matrix, 11 columns
        └── source_image/
            ├── image_index          # typed file-name/ID table
            └── peaks                # numeric peak/source association matrix
```

Combined and split storage are alternatives: the writer does not duplicate a
representation's matrix in both layouts. Ranges and layers are numbered from 1.
Continuous split axes deliberately use `mass_range/range/<n>` while centroid split
axes use `mass_range/range<n>`, matching the requested tree. All split entries are
datasets themselves, without `mz` or `intensity` children. Empty configured ranges
are retained as zero-length axes and `[n_pixels, 0]` matrices.

## Selecting combined or split storage

In GUI Settings, choose **Continuous storage** and **Centroid storage** independently:
`combined` or `individual_ranges`. CLI equivalents are `--continuous-storage` and
`--centroid-storage`. Split profile export uses the configured mass ranges even when
peak picking is disabled; without explicit ranges it uses the whole selected interval.

```text
python -m v3_converter convert acquisition.meta -o output --continuous --no-peak-picking --continuous-storage individual_ranges --peak-range 100 500 --peak-range 600 1000
```

## Spectral payload and TIC arrays

| Dataset | Shape | Type / meaning |
| --- | --- | --- |
| sumspectra/mz, intensity | `[n_sum_bins]` | Selected float16/32/64; original aligned source total spectrum |
| combined mass_range/mz | `[n_bins]` | Selected floating precision |
| split mass-range axis | `[n_range_bins]` | Selected floating precision |
| combined layer intensity | `[n_pixels,n_bins]` | Selected floating precision |
| split layer range matrix | `[n_pixels,n_range_bins]` | Selected floating precision |
| layer tic_image | `[n_pixels]` | Float32; sum across exported spectral columns for each pixel |
| layer tic_spectra | `[n_exported_bins]` | Float64; sum across exported pixel rows for each spectral column |

For split storage, tic_spectra follows the concatenated split axes in numerical
range order. TIC image/spectrum folds include only exported columns, including any
shared columns explicitly present in multiple configured ranges. The root source
sum spectrum may include source layers/bins not selected for an individual output;
it is not a substitute for the new layer-specific spectrum. Baseline-corrected
centroid pixel values are summed as stored; source profile data remains raw.

The writer accumulates spectra while writing blocks. Ordinary disjoint writes do
not trigger an extra full payload read. Overwritten rows are subtracted before
their replacements are added. Float64 spectral accumulators avoid float16/32
overflow and excessive rounding when summing many pixels. Per-pixel TIC stays
float32 for continuity with existing files.

Pixel rows remain row-major: `pixel_index = y*xpixels+x`. Images reshape as
`(ypixels,xpixels)` in Python. Root metadata records dimensions and selected source
layer numbers; output layer numbers remain consecutive from 1.

## Numeric peak tables and text headers

`peaktable` and `pickinfo` are float64 two-dimensional column stacks. Text headers
are UTF-8 dataset attributes: `columns` (string array) and `header` (comma-separated
text). A string row is not inserted into the numeric data matrix.

`/centroid/peakpicking/peaktable` columns, in order:

```text
begins, ends, midpoint, centroid, areas
```

The first four columns contain zero-based bin indices, and end indices are inclusive.
`index_axis` identifies the source profile axis `/sumspectra/mz`; for already-centroided
sources it identifies the centroid mass axis (concatenated by range when needed).
Midpoint is the integration-window midpoint; centroid is the original integer
half-area centroid. The precise exported feature m/z remains in `mass_range` and
`pickinfo`, and can differ from the m/z of the integer centroid bin. Areas retain
the working detector/master-table area semantics, including optional baseline
correction, rather than being replaced by a sum of all exported image intensities.

`/centroid/peakpicking/pickinfo` columns, in order:

```text
range, mz, peakwidth_bins, peakwidth_mz, mz_start, mz_end,
region_support, image_support, candidate_count, snr, intensity
```

The spelling is `peakwidth_mz` (correcting `peakwdith_mz` in the request).
Range is a one-based range ID. Width in bins is `ends-begins+1`; width in m/z is
`mz_end-mz_start`, computed in float64 from the stored boundaries. Support/count
fields are integer-valued numeric columns. Unavailable SNR may be NaN; positive
infinite SNR is retained when the estimated noise is zero. Intensity retains the
existing source detection statistic (for consensus it can be a local/median area).
Use layer tic_spectra for actual per-feature sums across exported pixels.

Both tables have one row per master peak, with matching row order. For split
centroid storage, each range axis matches pickinfo rows filtered by that range ID.
Range definitions and detector/QC settings are retained in the pickinfo attribute
`range_settings_json`; the previous per-range compound-record groups are absent.

## Source-image mapping

`source_image/image_index` is a compound table with fields `image_index` (int64)
and `source_file` (UTF-8 text), with the same names recorded as text headers.
It lists selected inputs even when they do not support a peak, and includes source
files retained in imported detection provenance. Source paths are recorded in the
group's `source_paths_json` attribute. Evidence IDs are retained; a conflicting
current-input registry ID receives a free ID without changing peak evidence IDs.

`source_image/peaks` is a float64 column stack with headers:

```text
peak_index, mz, image_index
```

Peak indices and image IDs are zero-based. Each row links a peaktable/pickinfo row
to one recorded supporting source image. Multiple supporting images produce
multiple rows; duplicate associations are removed. Unknown provenance produces no
fabricated peak links. An empty association table is valid. Assigned image IDs
need not be consecutive; they must resolve through image_index.

## Compatibility and migration

The reader accepts older combined axes, previous grouped or flat `range<n>`
datasets, and the new nested range datasets. Validation selects the new rules by
layout_id, preserving the old schema-version dispatch for unmarked files. The
viewer compatibility copy supplied with this revision reads both layouts and uses
tic_spectra to avoid rescanning whole profile matrices for an unnormalised spectrum.

Existing acquisition/output files are not rewritten. Regenerate exports from the
source and saved recipe for the new structure. Simple renaming of old public peak
tables cannot recover every original integer centroid/area field that was omitted
from those public tables. Existing C alignment and peak algorithms are unchanged.
