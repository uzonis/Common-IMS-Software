# Profile alignment by spectral-bin index

This build implements the requested assumption: profile acquisitions being
aligned have the same number of spectral bins. Differing source mass
calibrations do not trigger automatic intensity interpolation.

Before any explicit alignment, the alignment window receives the original
SUMSPECTRA values in bin order. The reference calibration supplies the shared
m/z labels. Consequently identical source count arrays overlay identically
even when their original calibration files differ. The window does not plot
each source on its own independently calibrated mass axis.

Unequal full bin counts fail with an explanatory error. They are not silently
regridded. Selecting a mass range chooses a contiguous window on the reference
axis and takes those same bin indices from all sources. It does not choose
separate m/z crops from the non-reference source calibrations.

The same convention is used by GUI/CLI loading, native V3 final extraction,
profile HDF5/imzML final conversion, and production regional peak extraction.
Readers retain their ordinary standalone import interfaces; the alignment
pipeline explicitly binds profile readers to the reference bin calibration.
Legacy numerical resampling helpers and low-level staging APIs remain for
callers that explicitly request them, but the production profile alignment
pipeline no longer invokes source-to-reference calibration resampling.

Already-centroided inputs retain feature-axis matching. Arbitrary centroid
peak lists do not become corresponding acquisition bins simply because their
list lengths happen to match. Processed imzML import may still construct a
canonical within-file axis; this change removes automatic cross-file profile
calibration resampling in the alignment pipeline.

SUMSPECTRA are retained as float64 when preparing the viewer and export plan,
avoiding loss of integer counts above 2^24 caused by premature float32 casts.
The alignment window exports intensities with 17 significant digits. Selected
HDF5 output precision still applies at export: use float64 if all represented
source counts must be retained. Existing per-pixel readers/alignment kernels
may use float32 intermediate arrays, as documented in previous builds.

Manual lock-mass alignment and other explicit operations still modify spectra
as requested; interpolation required by those operations is retained. An empty
operation list copies the supplied values without a float32 conversion.
Henderson detection/integration, accurate feature masses, C alignment kernel,
single/multi readers, 100-pixel chunks and per-chunk flushes remain available.

New alignment recipes record profile_alignment_sampling as
bin_index_no_automatic_resampling. GUI and CLI warn when loading older recipes
without that marker. Recreate or carefully verify old alignments if source
calibrations differed: their operations were chosen after a different initial
sampling step. The reference axis hash alone does not describe that difference.

The output HDF5 metadata records the profile alignment sampling convention.
Version remains 0.7.6 beta, with the same schema and dataset layout. Source
calibration/acquisition files are not rewritten. Native counts are retained
by bin index; labels use the chosen reference calibration rather than each
input's independent original mass calibration.
