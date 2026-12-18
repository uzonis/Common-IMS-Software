"""Bounded delivery of ordered multiprocessing results."""

from collections import deque
from multiprocessing import TimeoutError
import time

from .models import ConversionCancelled


def ordered_worker_results(pool, tasks, process, workers, cancel_event, source):
    pending = deque()
    tasks = iter(tasks)

    def submit_next():
        task = next(tasks, None)
        if task is not None:
            pending.append(pool.apply_async(process, (task,)))

    for _ in range(workers):
        submit_next()
    while pending:
        result = pending.popleft()
        deadline = time.monotonic() + 180
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCancelled(f"{source} streaming conversion cancelled")
            try:
                block = result.get(timeout=0.25)
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{source} conversion stalled for 180 seconds; incomplete outputs retained for diagnostics")
        yield block
        del result, block
        submit_next()
