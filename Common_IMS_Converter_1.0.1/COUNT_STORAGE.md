# Count storage

Aligned profiles use uint64 for intensities and float32 for mass coordinates.
Each interpolation rounds the weighted count to the nearest integer with
ties to even. Manual insert and delete operations preserve exact counts.
Missing bins use a separate mask. CSV writes decimal integer intensity text
and enough m/z digits to recover the original float32 values.

Aligned HDF5 uses schema 1.3.2. It stores SUMSPECTRA, pixel intensities, and
TIC datasets as uint64 and m/z axes as float32. TIC accumulation raises an
error on uint64 overflow. A rounded aligned sum can differ from the sum of
individually rounded aligned pixels.

## Historical uint32 storage in v0.7.8

The application writes uint32 spectral intensity, SUMSPECTRA intensity,
tic_image and tic_spectra datasets. The policy applies to continuous/centroid,
combined/split ranges, all exported layers and V3/HDF5/imzML inputs.

Counts are processed as float64 during alignment and integration and rounded
only for final storage. Rounding uses nearest integer with ties to even:
0.5 → 0, 1.5 → 2 and 2.5 → 2. Negative inputs are rejected before rounding.
Non-finite values and rounded results above 4,294,967,295 are also rejected.
No signed-to-unsigned wrap, silent saturation or replacement of NaNs occurs.
The final filename is published only after successful validation; failed
exports retain diagnostic partial files according to the existing failure policy.

Per-pixel TIC and per-layer spectral sums are calculated from the quantized
pixel data actually stored. Their accumulators use uint64 internally, with
range checks before uint32 storage. Rewriting a block removes its old contribution
before adding the replacement. TIC overflow is an error even when every individual
intensity fits uint32. This applies to each TIC element, not to the total size of
the image or the sum of every element in the entire file.

SUMSPECTRA is the prepared total spectrum rounded once. Rounding a total is not
generally equivalent to summing individually rounded pixel values. Consequently,
aligned SUMSPECTRA can differ slightly from accumulated quantized pixel spectra.
Centroid integration also sums floating-point aligned bins before rounding the
integral; it does not integrate an already rounded continuous export.

The m/z precision control affects only floating-point mass axes. Peakpicking
column tables and source-image link tables retain their existing mixed numeric
representations, including float64 columns; they are not uint32 payload arrays.
The C decoder's raw format interpretation and Henderson detection/integration
boundaries are unchanged. The C alignment kernel now returns float64 so large
integer counts are not prematurely reduced to float32 precision. Normalized
regional comparison spectra and display previews remain floating-point.

Compressed streaming and per-chunk flush remain active. Image chunk size still
defaults to 100 pixels; count-processing buffers now use eight-byte floats,
while stored count values use four-byte unsigned integers. Previously lost
precision in an input file cannot be recovered by changing its output datatype.

Alignment CSV export uses the same checked rounding policy. Its intensity
columns contain integer text; CSV does not store a binary uint32 dtype. Read
intensity columns separately as uint32 if the receiving program needs that
dtype. Export does not round the live alignment arrays in place. See
UINT32_EXPORT_AUDIT.md for the full export audit.
