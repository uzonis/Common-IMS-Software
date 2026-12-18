# Common IMS HDF5 schema

## Schema 1.3.2

New files use `layout_id=imaging-ms-layer-tic-column-tables`. Continuous and
centroid exports are separate files. The root attributes `intensity_dtype` and
`tic_dtype` declare the type shared by all intensity and TIC datasets. Supported
types are `uint32`, `uint64` and `float64`. Aligned profile exports use uint64
counts and float32 m/z axes. Mass precision is configurable for unaligned exports.

| Dataset | Datatype |
| --- | --- |
| /sumspectra/mz | Selected m/z float precision |
| /sumspectra/intensity | Declared intensity dtype |
| /continuous/mass_range/mz | Selected m/z float precision |
| /continuous/mass_range/range/<n> | Selected m/z float precision |
| /centroid/mass_range/mz | Selected m/z float precision |
| /<branch>/layer/<n>/intensity | Declared intensity dtype, pixels × bins/features |
| /continuous/layer/<n>/range/<n> | Declared intensity dtype, pixels × bins |
| /<branch>/layer/<n>/tic_image | Declared TIC dtype, one value per pixel |
| /<branch>/layer/<n>/tic_spectra | Declared TIC dtype, sum over pixels per exported bin |

Profile exports support combined and split-range storage. Centroid exports use one matrix per layer. Legacy split centroid files remain readable.
Rows use y*xpixels+x order. Layers/ranges are one-based path numbers.
Split TIC spectra concatenate exported mass axes in numerical range order.

Centroid peak-information datasets

- /centroid/peakpicking/peaktable: float64 columns begins, ends, midpoint,
  centroid, areas. Bin positions use zero-based indices and inclusive ends.
- /centroid/peakpicking/peakinfo: float64 columns range, mz, peakwidth_bins,
  peakwidth_mz, mz_start, mz_end, region_support, image_support, candidate_count,
  snr, intensity, Deleted peak. Rows flagged 0 match the centroid m/z axis
  and peaktable. Rows flagged 1 are appended for peaks deleted during review
  and have no corresponding centroid intensity column. Older files use
  /centroid/peakpicking/pickinfo without a deletion flag.
- /centroid/peakpicking/source_image/image_index: structured integer image ID
  and UTF-8 source filename.
- /centroid/peakpicking/source_image/peaks: float64 links containing peak_index,
  mz and image_index. Text headers are retained on column tables.

Root attributes include `HDF5_name=Common_IMS_HDF5`, `Common_HDF5_version=1.3.2`,
`converter_script_version`, `count_overflow=error` and `count_processing_dtype=float64`.
`count_rounding` is `nearest_ties_to_even` for integer storage and `none` for
floating-point storage. `numeric_precision` and `mz_dtype` identify mass-axis
precision.

Ionoptika V3 populates `analysis_beam` from `Gun` and
`source_mass_range_start` and `source_mass_range_end` from `StartMass` and
`EndMass`. `ion_beam_anode_keV` stores the anode value in kiloelectronvolts
after converting from volts. Other fields include `ion_beam_species`,
`ion_beam_cluster_size`, `ion_dose_density` in ions/cm², and `fov_x` and
`fov_y` in µm. The converter calculates `pixel_size_x` as `fov_x / xpixels`
and `pixel_size_y` as `fov_y / ypixels` after applying acquisition metadata
overrides. An axis without a positive field of view has a missing pixel
size (NaN). `pixel_size_unit` is µm when either pixel size is known.

`sputter_beam_species`, `sputter_beam_anode_keV`,
`ion_beam_species_charge`, `spot_size` and `spot_size_unit` default to
empty values. The acquisition editor supports `operator`, `sample` and
`sample_condition`. Actual user overrides are marked `manual_override` in
the corresponding `*_source` attribute. The source image registry records
source filenames.

Peak table mode, detection algorithm, and intensity integration are recorded
in peak_table_method, peak_detection_method, and peak_area_method, respectively.

The writer checks both payload dtype and finite/increasing m/z axes. Count
arrays and TIC folds follow COUNT_STORAGE.md. Existing 1.3.1, 1.4.0 and 1.5.0
files retain their original validation rules. Re-export
applies the current count policy. Data already rounded in a source are not
restored by conversion. Compression settings and per-chunk flushing are retained.
