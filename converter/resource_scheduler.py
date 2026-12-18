from __future__ import annotations
"""Compatibility orchestration using the pre-RAM-aware worker policy.

Images are processed in input order. Regional parallelism is controlled by the
original converter.region_workers implementation (max 8, safe=1 reader).
No physical memory inspection, admission or dynamic region subdivision occurs.
"""
from dataclasses import dataclass
import os
from typing import Sequence

#: Bytes in one mebibyte (used by block-size planning in safe_v3_pipeline).
MIB = 1024 * 1024

@dataclass(frozen=True)
class ImageJob:
    index: int
    name: str
    units: int
    base_mib: int = 0
    worker_mib: int = 0
    requested_workers: int = 1

def jobs_for_plan(plan, *, spatial=False, **kwargs):
    from .utils import resolve_workers_per_file
    paths = list(plan.input_paths)
    requested = resolve_workers_per_file(plan.export.workers)
    return [ImageJob(index=i, name=os.path.basename(str(path)), units=1,
                     requested_workers=requested) for i,path in enumerate(paths)]

def run_image_waves(jobs, *, cpu_slots, task,
                    cancel_event=None, logger=None, on_completed=None):
    """Dispatch one image at a time without worker/RAM admission rules."""
    from .models import ConversionCancelled
    from .utils import resolve_workers_per_file
    workers = resolve_workers_per_file(cpu_slots)
    results = []
    for job in jobs:
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Processing cancelled between images.")
        if logger:
            logger(f"Processing {job.name} with configured CPU allocation (no RAM scheduling).")
        item = task(job.index, workers)
        results.append(item)
        if on_completed is not None:
            on_completed(job.index, item)
    return results
