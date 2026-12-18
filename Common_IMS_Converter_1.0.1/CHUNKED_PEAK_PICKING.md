# Chunked spatial-consensus peak picking (drop-in)

Two new files, zero changes to existing files:

| File | Purpose |
| --- | --- |
| `converter/region_workers_chunked.py` | Drop-in replacement for `region_workers.extract_spatial_peak_candidates` with intra-region pixel chunking |
| `tests_chunked_spatial.py` | Tests (run without the Ionoptika DLL): `python3 tests_chunked_spatial.py` |

## What it changes

The legacy extractor assigns **one whole ROI/grid tile per worker process**, so an
image with fewer regions than CPU cores leaves cores idle, and one huge ROI
dominates the wall time even when there are many regions.

Because pixel summation is associative, this module instead:

1. splits each region into pixel-budgeted chunks when
   `len(regions) < workers` (grid tiles split into row bands, coordinate ROIs
   into contiguous coordinate runs),
2. dispatches all chunks of the image through the same watchdog pool
   (`iter_pool_results_with_watchdog`), so workers self-balance across
   uneven ROI sizes,
3. workers return raw **float64 partial sums** (no per-chunk normalization,
   no per-chunk peak picking),
4. the parent merges the partials per **original** region, then TIC-normalizes
   and peak-picks **exactly once per original region** — identical consensus
   semantics to single-core execution.

Chunk tasks carry `_parent_index`/`_part_index`; if any chunk of a region is
lost (watchdog timeout or worker crash), the merged region is marked invalid
and the extractor raises rather than emitting a partial peak table.

## How to enable it (one line)

In `converter/orchestration.py` (formerly `master.py`):

```python
# before
from .region_workers import extract_spatial_peak_candidates
# after
from .region_workers_chunked import extract_spatial_peak_candidates
```

`region_workers_chunked` re-exports
`extract_first_spatial_region_spectrum_for_plan` and `extract_v3_tic_image`,
so if you prefer, you can instead redirect the three imports in `orchestration.py`
(lines 13, 482, 532) to the new module. Nothing else in the package needs to
change; the returned candidate dicts and metadata keep the original schema
(new informational keys only: `chunking_enabled`, `chunk_task_count`,
`merged_chunks`, and `multicore_strategy` prefixed with `chunked_`).

## Reader modes

- **`experimental_parallel`**: chunking is automatic when regions < workers.
  Each worker still opens its own `Experiment` — same vendor DLL exposure as
  today's experimental mode, just finer-grained tasks.
- **`safe` (default)**: unchanged single persistent reader unless you set
  `IMS_CONVERTER_SAFE_MODE_CHUNKS=1`, which switches safe mode to chunked
  parallel readers (i.e. it then behaves like experimental mode with
  chunking). Without that variable, safe mode behaves exactly as before.

## Environment knobs

| Variable | Default | Meaning |
| --- | --- | --- |
| `IMS_CONVERTER_CHUNK_MIN_PIXELS` | `64` | minimum pixels per chunk |
| `IMS_CONVERTER_CHUNK_TARGET_MULT` | `2.0` | target chunk count = workers × mult |
| `IMS_CONVERTER_SAFE_MODE_CHUNKS` | off | allow chunked parallel readers in safe mode |
| `IMS_CONVERTER_ALIGN_PER_PIXEL` | off | `1` = restore legacy per-pixel alignment |
| `IMS_CONVERTER_MAX_V3_READERS` | 8 | max concurrent vendor readers (0 = unlimited) |

## Vendor reader concurrency cap (0.2.4)

Every experimental-mode pool worker opens its own Ionoptika `Experiment`, so
the pool size equals the number of concurrent Fibonacci decoders. The vendor
DLL is **not safe** at high concurrency: with ~30 simultaneous readers on wide
m/z axes it dies with a native `AccessViolationException` inside
`Fibonacci.Decode`, which kills the worker mid-chunk and stalls the pool until
the watchdog fires (symptom: "no worker activity" timeouts, no CPU load,
isolated retries that crash again). The chunked pool is therefore capped at
`V3_MAX_CONCURRENT_READERS = 8` — the validated 0.2.0 ceiling — regardless of
`REGION_MAX_WORKERS`. With deferred alignment the numeric stage is negligible,
so readers beyond the cap add crashes, not throughput. Raise the cap at your
own risk via `IMS_CONVERTER_MAX_V3_READERS` if your DLL build proves stable.

## Deferred alignment (the big speedup)

Every alignment step (source→reference resample, lock_mass, delete_bins) is a
**linear operator**, and the recipe is global per image. Since pixel summation
is also linear, `sum_p A(s_p) == A(sum_p s_p)`: the chunk workers now sum raw
pixels in source space and the parent applies the whole alignment chain
**once per merged region** instead of once per pixel.

Measured on 2,000 px × 40,000 bins with resample + lock_mass + delete_bins:
**1,699 µs/pixel → 51 µs/pixel (33×)** for the numeric stage. Results are
identical to per-pixel alignment within float rounding (verified by
`tests_chunked_spatial.py::test_deferred_alignment_matches_per_pixel_alignment`
and by a 40k-bin numerical check: 0/39,800 bins differ beyond 1e-3 relative).

Deferred alignment activates automatically whenever chunking is active.
Set `IMS_CONVERTER_ALIGN_PER_PIXEL=1` to fall back to the legacy per-pixel
order (e.g. for A/B comparison on real data). The per-image metadata records
`"deferred_alignment": true` and the strategy string is prefixed
`deferred_align_`.

## Verification status

- `tests_chunked_spatial.py` passes on Linux with a fake vendor reader:
  chunked 4-worker output equals single-worker output (same candidates,
  areas within float tolerance), pixel sets are preserved by splitting, and
  a lost chunk raises instead of emitting a partial region.
- Not yet run against real Ionoptika data — do one dataset on Windows and
  compare the peak table against the legacy path before batch use.

## Known limitations

- Chunks are read by parallel reader processes; in safe mode that is why
  chunking stays off unless explicitly enabled.
- `consensus_readers.py` (imzML/HDF5, formerly `generic_spatial.py`) is still sequential; it can get the same
  chunking treatment later.
- Each chunk result carries one float64 spectrum back to the parent; with
  very wide mass axes keep `IMS_CONVERTER_CHUNK_TARGET_MULT` modest (the
  default 2.0 means ~2×workers spectra in flight).
