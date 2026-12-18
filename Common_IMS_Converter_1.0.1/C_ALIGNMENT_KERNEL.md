# Native alignment kernel — ABI 2

ims_alignment 0.7.8 ABI2 retains ims_align_block (float32 output) and adds
ims_align_block_f64 (float64 output). The application uses the latter so
uint32-range counts retain integer bits before final count rounding. Source
values and weights can be float32 or float64; double source/weights are used
by current count export paths. Accumulation is float64. Invalid masks and NaN
propagation remain explicit; index/shape/size guards run before dereferencing.
No fast-math or floating-point contraction is enabled.

The C source is native/ims_alignment.c and is built into ims_native.dll/.so
alongside the unchanged V3 decoder source and bundled zlib 1.3.1. Rebuild using
scripts/build_native_decoder.ps1 or scripts/build_native_decoder.sh. NumPy is
the reference fallback. The wrapper recognizes older libraries but does not use
an old float-only entry point for double-output processing.

Compact interpolation weights are compiled once per mass axis/operation list.
Pixel processing remains bounded by image chunk size. Count arrays on disk use
uint32; interpolation/integration buffers use float64 and are rounded at writing.
See VERIFICATION.txt for the tests actually executed. Historical speed results
are not new measurements of this precision revision.
