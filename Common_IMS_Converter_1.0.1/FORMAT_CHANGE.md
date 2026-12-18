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

# Requested HDF5 format revision — 0.7.6 beta

This working copy implements the supplied tree. The original 0.7.6 source and all
existing acquisitions/outputs were preserved. Both version labels remain unchanged;
the layout_id attribute disambiguates revised files. Separate Data.h5 and
Data_continuous.h5 outputs remain, as requested.

Definitions used: tic_spectra is each layer's spectrum summed over pixel rows;
tic_image is the per-pixel sum over exported mass columns. Tables remain numeric
with UTF-8 text headers in columns/header attributes, rather than inserting a text
row into numeric data. The width field is spelled peakwidth_mz.

GUI Settings now exposes Continuous storage as well as Centroid storage. CLI uses
--continuous-storage / --centroid-storage (combined or individual_ranges). They are
independent; profile ranges can be split even with peak detection disabled.

Read HDF5_SCHEMA.md for exact paths, dimensions, headers, indexing and source-image
relationships. Peak positions/areas and source detection statistics retain their
working meanings. Alignment C kernel, optional baseline logic and all scientific
defaults are unchanged. Existing files are still readable, but new files need the
updated converter/viewer reader because their version label alone is unchanged.

The matching viewer source copy also stays at 4.7.2. It reads old and new ranges,
uses pickinfo m/z values for navigation, and loads the new per-layer spectrum without
scanning all image intensities. Its three previously documented historical GUI
smoke-test failures remain outside this format update. External SAE assets are not
redistributed or modified. Linux execution remains unverified.

See VERIFICATION.txt for actual checks and FORMAT_EXAMPLES/ for small synthetic
files illustrating combined and split layouts. Existing data is never migrated
automatically. Regenerate exports when the new tables/paths are required.
