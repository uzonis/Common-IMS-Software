# Input formats

- Ionoptika V3 `.meta` with matching `.cal`, `.spectra` and `.spectraIdx`.
- Compact IONTOF `.BIF6` mass images.
- Profile and centroid imzML.
- Canonical HDF5 with combined or split axes, including historical range layouts.

Profile and already-centroided inputs use separate batches.

## Ionoptika V3

Select the `.meta` file. Keep the companions together. The C library handles
file access, index offsets, gzip decompression and Fibonacci decoding. Spectrum
counts are uint64. File order is by acquisition chunk, and converter output
uses raster pixel order. The reader supports metadata chunk coordinates in
single-layer V3 3.1 acquisitions and the existing layer/tile/chunk geometry.

The `.mass` and `.massIdx` files are optional for conversion. They support
single-layer ion image reads through `NativeExperiment.read_mass_image`.

## IONTOF BIF6

Select a compact file that stores one or more uint32 mass channels for a
single image. This build uses the supplied `BIF6Reader` layout and sums the
channels using uint64 arithmetic. The converter sorts channels by center
mass and exports preintegrated mass images as centroid HDF5 in raster order.
The output uses the existing BIF6 float64 intensity and TIC datasets.

Use the previous 0.8.0b parallel BIF6 release for extended BIF-3D series.
