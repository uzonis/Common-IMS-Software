# Alignment performance fix — 0.7.5 beta

The reported comparison was raw V3 conversion with/without lock-mass alignment
in 0.7.3: over seven minutes versus under one minute. The supplied recipe contains
38 datasets: 37 have four saved lock-mass corrections each and one is the reference.
The reference axis contains 362,494 bins, cropped to 362,414 output bins.

## Cause addressed

The old combined operator expanded all interpolation combinations independently.
Initial source-to-reference interpolation followed by four lock-mass passes produced
32 contributions per output bin, even though many read the same source bin.
This increased arithmetic, temporary memory traffic and per-worker operator size.

The new builder combines duplicate source-bin contributions after each lock-mass
step. It retains all four corrections, their order, the source/reference axes and
the crop. It does not replace four resampling stages with a single fitted mass
correction, which would change interpolation broadening.

Zero-weight source support is retained so invalid/NaN behavior is preserved. Weights
are accumulated in float64, with float32 output as before. This is numerically
equivalent within the tested tolerances, not a bit-for-bit identical calculation:
reordering arithmetic can change the last float32 bits.

Source gathering now produces contiguous row blocks. If a pathological recipe
still expands beyond 16 unique input contributions before another lock-mass stage,
the builder returns control to the existing compiled per-pixel fallback instead of
allocating another exponentially growing operator. No-operation slices retain their
existing fast path. Native block decoding and scientific peak detection are unchanged.

## Measured result

Benchmark: 16 physical pixels spread across the first acquisition, using its actual
source calibration, the saved reference axis and all four corrections from the recipe.
Three timed repetitions per version; medians below. The recipe/data were read only.

| Measurement | 0.7.3 | 0.7.5 |
| --- | ---: | ---: |
| Contributions per output bin | 32 | 7 |
| Alignment application time | 1.376 s | 0.337 s |
| Operator array storage per worker | 139,529,390 bytes | 40,952,782 bytes |
| One-time operator construction | 0.222 s | 0.612 s |

The sampled alignment calculation was **4.09 times faster**, with about **71% less
operator memory**. Construction is slower because duplicate contributions are
compacted once per worker; the saving occurs over repeated pixel application.

Maximum absolute difference against 0.7.3 in the sample was 0.000244140625 counts.
All sampled output values passed rtol=2e-6, atol=1e-5, including identical NaN masks.
Tests also compare against sequential resampling and cover mixed insertion,
deletion, lock-mass, cropping, zero-weight NaN support and no-op behavior.

This is **not a timed full conversion**. Overall speed still depends on decoding,
disk/HDF5 compression, image size, worker count and other processing. The measured
kernel speedup must not be interpreted as a guarantee that seven minutes becomes
seven divided by four. Kernel benchmarks were run on this Windows machine under
its current load; Linux execution remains unverified.

The optimization is automatic for the V3 combined alignment path. Reuse the same
recipe and conversion settings. 0.7.5 includes the optional baseline feature from
0.7.4, off by default. Native decoder 0.7.2 and schema 1.3.1 remain unchanged.
Other previously reported reader/resampling issues are outside this performance fix.
See VERIFICATION.txt for actual regression results and benchmark details.
