# MATLAB access to the revised HDF5 layout

Use gzip for broadly portable HDF5 compression. Other filters can require matching
plugins configured through HDF5_PLUGIN_PATH before launching the reader.

```matlab
f = 'Sample_Data.h5';
mz = double(h5read(f, '/centroid/mass_range/mz'));
I = double(h5read(f, '/centroid/layer/1/intensity'));
ticImage = double(h5read(f, '/centroid/layer/1/tic_image'));
layerSpectrum = double(h5read(f, '/centroid/layer/1/tic_spectra'));
peakTable = double(h5read(f, '/centroid/peakpicking/peaktable'));
peakHeaders = h5readatt(f, '/centroid/peakpicking/peaktable', 'columns');
peakInfo = double(h5read(f, '/centroid/peakpicking/peakinfo'));
peakInfoHeaders = h5readatt(f, '/centroid/peakpicking/peakinfo', 'columns');
```

The stored matrix shape is `[pixels,masses]` in Python/HDF5 convention. MATLAB's
high-level HDF5 functions present dimensions in the reverse order; inspect `size(I)`.
For a MATLAB matrix of `[masses,pixels]`, form an ion image with
`reshape(I(peakIndex,:), [xpixels,ypixels])'`. Peak-table headers describe columns
in the stored convention; transpose the read table if needed for one peak per row.
In peakinfo, the column named Deleted peak contains 1 for deleted review rows.
Use rows with a 0 flag to match the centroid m/z axis and intensity matrix.
Bin-index columns and source-image/peak IDs are zero-based; add 1 when indexing
MATLAB arrays. Range/layer numbers in dataset paths start at 1.

Legacy split centroid paths: `/centroid/mass_range/range1` and
`/centroid/layer/1/range/1`. Split profile examples:
`/continuous/mass_range/range/1` and `/continuous/layer/1/range/1`.
These are datasets, not groups containing an extra mz/intensity child.
Combined profile axes use `/continuous/mass_range/mz`. Large profile matrices
should be read with hyperslabs rather than loading the entire image into memory.

Source names/IDs: `/centroid/peakpicking/source_image/image_index` (compound table).
Peak associations: `/centroid/peakpicking/source_image/peaks`, with `columns` headers.
The root attributes `HDF5_name`, `Common_HDF5_version` and `layout_id` identify the format.
See HDF5_SCHEMA.md for all field meanings. Examples were not executed in MATLAB.
