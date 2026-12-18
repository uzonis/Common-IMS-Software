# RAM-aware worker scheduling and spatial subregions

## Setting the CPU worker limit

In **Settings** or **Conversion**, change **Maximum CPU workers (0 = automatic)**.
Both controls edit the same setting; click **Save current values as defaults** on
Settings to retain it for future launches. The value is persisted under
`workers` in `user_settings.json`, so existing preferences remain compatible.

- **0 (automatic):** use the detected logical CPU count, normally leaving one
  logical core free when more than one exists.
- **Positive integer (e.g. 16 or 24):** request *up to* that many CPU workers.
  The application will never exceed the detected logical CPU count.
- **Max job RAM (MiB):** `0` permits estimated worker reservations up to 75% of
  currently available physical memory. A positive value sets a lower limit
  when appropriate. Worker reservations are estimates, **not** an OS-enforced
  memory cap; unusually large data or third-party libraries can use more RAM.

The former hard-coded **8-worker ceiling** for Ionoptika V3 *experimental*
spatial-consensus processing has been removed in the scheduler **and** the
regional worker pool. Your selected number can therefore exceed eight if
hardware, available RAM and the active backend allow it. If insufficient RAM is
available for one worker, the application reports an error instead of forcing
an unsafe allocation.

## One image at a time

Images are always processed **sequentially**, including during per-file and
master peak-table generation. When an image completes, its regional worker
pool closes before the next image starts. The scheduler checks RAM again for
each image; it allocates workers only within the current image.

## How dynamic subregions work

Ionoptika V3's **experimental parallel-reader** mode permits multiple vendor
reader processes on one image. If an image has fewer original grid/ROI regions
than usable CPU workers, the converter divides original regions into smaller,
non-overlapping coordinate tasks. Pixel chunks are evenly balanced (their
sizes differ by at most one pixel within an original region), so a 100-pixel
grid with 24 allocated workers can form **24 subregion tasks** rather than just
20. There can never be more useful single-pixel tasks than pixels.

The original region's partial sums are combined before normalization and peak
picking. **Every original grid or ROI still contributes a maximum of one local
peak list** to spatial consensus, regardless of the number of pixel subtasks.
The original m/z resolution is preserved. Minor float rounding differences
can occur because the summation order changes.

## Safe V3 block processing and Stop control

For Ionoptika V3, the **safe** spatial peak-table path now uses **one isolated
vendor reader process** and a configurable number of **NumPy numerical worker
processes**. The reader sends consecutive pixel batches of about **8 MiB** each
(maximum 32 pixels, fewer for long spectra). At most one block-computation job per allocated CPU worker is outstanding,
and the raw-block transport queue holds no more than four blocks.
Aligned block sums are merged in the original pixel order within each grid;
peak picking and normalization still occur **once per original grid/ROI**.
No full-grid array of raw spectra is created. The RAM scheduler reserves
worker runtime/temporary memory before starting an image.

**Review → Stop peak-table generation** requests cancellation of either global
or per-file preview generation. The isolated V3 reader and numerical pool are
terminated when necessary, and incomplete peak tables are discarded. This does
not delete any previously reviewed, successfully generated tables. A separate
Cancel button remains available for actual HDF5 conversion.

The single reader may still limit total throughput: extra CPU workers cannot
make its native `ReadSpectra` calls concurrent. The vendor .NET DLL can only be
tested on a Windows installation with the licensed Ionoptika reader present.

## Backend limits

| Backend | Parallel extraction within one image |
| --- | --- |
| Ionoptika V3 / experimental parallel readers | Parallel grids and balanced subgrid tasks; configurable maximum, RAM-aware |
| Ionoptika V3 / safe reader (recommended) | One isolated reader; parallel bounded-block m/z alignment and accumulation |
| imzML | Reader-neutral spatial extraction remains serial |
| Canonical HDF5 | Reader-neutral spatial extraction remains serial |

Increasing the worker limit cannot override backend safety restrictions or
make the serial native reading phase run in parallel. It can also increase reader startup,
memory and I/O overhead, so the optimal number may be below the machine's CPU
count. Test experimental V3 parallel mode on representative datasets first.
