from __future__ import annotations

"""Application constants and user-facing help text."""

from pathlib import Path

APP_NAME = "Common IMS Converter"
SCRIPT_VERSION = "1.0.1"
HDF5_SCHEMA_VERSION = "1.3.2"
ROW_BLOCK_TARGET_MIB = 64
MAX_ROWS_PER_TASK = 16
REGION_MAX_WORKERS = 30
# Maximum number of processes that may hold an Ionoptika Experiment open and
# decode spectra at the same time.  The vendor Fibonacci decoder is not safe
# under heavy concurrent readers: with ~30 simultaneous ReadSpectra processes
# (worst on wide m/z axes) it intermittently dies with a native
# AccessViolationException inside Fibonacci.Decode, which kills the worker
# before it can return its chunk and stalls the pool until the watchdog fires.
# Chunked spatial consensus caps its pool at this value and additionally gates
# the pixel loop with an OS-level reader slot semaphore.  Eight was the
# validated ceiling in 0.2.0; override with IMS_CONVERTER_MAX_V3_READERS
# (0 = unlimited).
V3_MAX_CONCURRENT_READERS = 8
REGION_WORKER_MAX_TASKS_PER_CHILD = 16
REGION_STALL_TIMEOUT_SECONDS = 240.0
REGION_ISOLATED_RETRY_TIMEOUT_SECONDS = 360.0
REGION_WATCHDOG_POLL_SECONDS = 10
CONVERSION_STALL_TIMEOUT_SECONDS = 120.0
CONVERSION_ISOLATED_RETRY_TIMEOUT_SECONDS = 90.0
CONVERSION_ROW_RETRY_TIMEOUT_SECONDS = 45.0
CONVERSION_SPAN_RETRY_TIMEOUT_SECONDS = 20.0
CONVERSION_SINGLE_PIXEL_TIMEOUT_SECONDS = 15.0
CONVERSION_WATCHDOG_POLL_SECONDS = 10
CONVERSION_WORKER_MAX_TASKS_PER_CHILD = 32
LOCK_MASS_WARN_SLOPE_DEVIATION = 0.01
LOCK_MASS_WARN_RESIDUAL_MZ = 0.01
SCRIPT_DIR = Path(__file__).resolve().parent.parent

BEGINNER_HELP_TEXT = """
Recommended workflow
====================
1. Files & experiment: select Ionoptika V3 .meta, imzML, or canonical HDF5 input.
2. Alignment: choose the profile file that supplies the reference m/z values, then align if needed.
3. Conversion: choose layers, an optional output m/z filter, compression, and data products.
4. ROI / sampling: use a shared total spectrum for speed, or grid/ROI consensus for localized peaks.
5. Peak picking: configure non-overlapping mass ranges and tune the detector on one cached spectrum.
6. Peak review: generate the shared table, adjust filters, and apply the reviewed result.
7. Start conversion and monitor the progress/log page.

Settings
========
The Settings page saves current GUI values (including maximum CPU workers) and configured peak ranges in user_settings.json.
Factory reset removes that file and restores built-in defaults.

Output
======
Peak-picked output is written to <source>_Data.h5. Profile data, when selected, are written to
<source>_Data_continuous.h5. Peak-picked matrices live only below /centroid; the master peak
table and per-range descriptive peak tables live below /centroid/peakpicking. Conversion and
acquisition metadata are root attributes.
""".strip()
