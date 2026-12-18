from __future__ import annotations
"""Multiprocessing/watchdog helpers used by regional and pixel extraction."""
import multiprocessing as mp
import time, threading
import queue as std_queue
from typing import Optional, Callable, Any, Tuple, List, Dict
from .models import ConversionCancelled
from .diagnostics import diagnostic_event, diagnostic_exception
from .settings import REGION_STALL_TIMEOUT_SECONDS, REGION_ISOLATED_RETRY_TIMEOUT_SECONDS, REGION_WATCHDOG_POLL_SECONDS, REGION_WORKER_MAX_TASKS_PER_CHILD

def start_cancel_bridge(
    thread_event: Optional[threading.Event],
    process_event: Any,
) -> Tuple[threading.Event, Optional[threading.Thread]]:
    """Mirror a threading.Event into a multiprocessing-compatible event."""
    stop_event = threading.Event()
    if thread_event is None:
        return stop_event, None

    def watch() -> None:
        while not stop_event.is_set():
            if thread_event.is_set():
                try:
                    process_event.set()
                except Exception:
                    pass
                return
            stop_event.wait(0.1)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    return stop_event, thread

def iter_pool_results_with_watchdog(
    ctx: Any,
    tasks: List[Dict[str, Any]],
    worker_func: Callable[[Dict[str, Any]], Dict[str, Any]],
    initializer: Callable[..., None],
    initargs: Tuple[Any, ...],
    workers: int,
    *,
    cancel_event: Optional[threading.Event] = None,
    process_cancel: Any = None,
    log_callback: Optional[Callable[[str], None]] = None,
    stall_timeout_s: float = REGION_STALL_TIMEOUT_SECONDS,
    isolated_timeout_s: float = REGION_ISOLATED_RETRY_TIMEOUT_SECONDS,
    max_tasks_per_child: int = REGION_WORKER_MAX_TASKS_PER_CHILD,
    timeout_result_factory: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None,
    activity_queue: Any = None,
):
    """Yield multiprocessing results without allowing a dead worker to hang forever.

    Normal execution uses a small ``maxtasksperchild`` so vendor .NET readers are
    periodically reopened. If no task completes for ``stall_timeout_s``, the pool
    is terminated and only unfinished tasks are retried one-by-one in fresh worker
    processes. A single native ``ReadSpectra`` call can therefore be killed by
    terminating its isolated process instead of blocking the whole batch forever.
    """
    if not tasks:
        return

    def log(message: str) -> None:
        if log_callback:
            log_callback(message)
        else:
            print(message)

    indexed_tasks: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        item = dict(task)
        item["_task_index"] = int(item.get("_task_index", idx))
        indexed_tasks.append(item)

    pending = {int(task["_task_index"]): task for task in indexed_tasks}
    workers = max(1, min(int(workers), len(indexed_tasks)))
    pool_kwargs = {
        "processes": workers,
        "initializer": initializer,
        "initargs": initargs,
    }
    if max_tasks_per_child is not None and int(max_tasks_per_child) > 0:
        pool_kwargs["maxtasksperchild"] = int(max_tasks_per_child)
    diagnostic_event(
        "region_pool_create_start", "Creating regional worker pool",
        workers=workers, tasks=len(indexed_tasks), max_tasks_per_child=max_tasks_per_child,
        start_method=getattr(ctx, "get_start_method", lambda: "unknown")(),
    )
    try:
        pool = ctx.Pool(**pool_kwargs)
    except Exception as exc:
        diagnostic_exception("region_pool_create_failed", exc, workers=workers, tasks=len(indexed_tasks))
        raise
    diagnostic_event("region_pool_create_done", "Regional worker pool created", workers=workers, tasks=len(indexed_tasks))
    iterator = pool.imap_unordered(worker_func, indexed_tasks, chunksize=1)
    last_result_time = time.monotonic()
    last_activity_time = last_result_time
    last_wait_log = last_result_time
    worker_activity: Dict[int, Dict[str, Any]] = {}

    def drain_activity() -> int:
        nonlocal last_activity_time
        if activity_queue is None:
            return 0
        count = 0
        while True:
            try:
                item = activity_queue.get_nowait()
            except std_queue.Empty:
                break
            except Exception:
                break
            if not isinstance(item, dict):
                continue
            count += 1
            pid = int(item.get("pid", -1))
            worker_activity[pid] = dict(item)
            last_activity_time = time.monotonic()
        return count

    def active_summary() -> str:
        rows = []
        for pid, item in sorted(worker_activity.items()):
            stage = str(item.get("stage", "?"))
            region = str(item.get("region", ""))
            completed = item.get("completed")
            total = item.get("total")
            if region and completed is not None and total is not None:
                rows.append(f"pid {pid}: {region} {completed}/{total}")
            elif region:
                rows.append(f"pid {pid}: {region} ({stage})")
            else:
                rows.append(f"pid {pid}: {stage}")
        if not rows:
            return "no worker heartbeat received"
        if len(rows) > 8:
            rows = rows[:8] + [f"+{len(rows)-8} more"]
        return "; ".join(rows)
    stalled = False
    normal_error = None

    try:
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                if process_cancel is not None:
                    try:
                        process_cancel.set()
                    except Exception:
                        pass
                raise ConversionCancelled("Region processing cancelled.")
            try:
                result = iterator.next(timeout=float(REGION_WATCHDOG_POLL_SECONDS))
            except mp.TimeoutError:
                now = time.monotonic()
                drain_activity()
                waiting_result = now - last_result_time
                waiting_activity = now - last_activity_time
                # Healthy workers can spend minutes on one grid. Do not flood
                # the user-facing log with repeated heartbeat summaries; progress
                # is displayed per input file and stall diagnostics stay intact.
                if waiting_activity >= float(stall_timeout_s):
                    stalled = True
                    diagnostic_event(
                        "region_pool_watchdog_stall", "No regional worker heartbeat or result before watchdog timeout",
                        no_result_seconds=waiting_result, no_activity_seconds=waiting_activity,
                        pending_tasks=len(pending), workers=workers, active_summary=active_summary(),
                    )
                    log(
                        f"Region watchdog: no worker activity for {waiting_activity:.0f}s. "
                        f"Restarting the {len(pending)} unfinished region(s) in isolated workers."
                    )
                    break
                continue

            drain_activity()
            task_index = int(result.get("task_index", result.get("_task_index", -1)))
            if task_index in pending:
                pending.pop(task_index, None)
            else:
                # Older/custom worker results may not preserve the task index.
                result_name = str(result.get("name", ""))
                for candidate_idx, candidate in list(pending.items()):
                    if str(candidate.get("name", "")) == result_name:
                        pending.pop(candidate_idx, None)
                        task_index = candidate_idx
                        break
            last_result_time = time.monotonic()
            last_activity_time = last_result_time
            yield result
    except Exception as exc:
        normal_error = exc
        pool.terminate()
    else:
        if stalled:
            pool.terminate()
        else:
            pool.close()
    finally:
        pool.join()

    if normal_error is not None:
        raise normal_error
    if not stalled or not pending:
        return

    # After a native-reader stall, retry each unfinished region in a completely
    # fresh process. This identifies the problematic region and ensures that one
    # blocked native call cannot consume all worker slots indefinitely.
    for task_index, task in sorted(pending.items()):
        if cancel_event is not None and cancel_event.is_set():
            if process_cancel is not None:
                try:
                    process_cancel.set()
                except Exception:
                    pass
            raise ConversionCancelled("Region processing cancelled during watchdog recovery.")

        region_name = str(task.get("name", f"region_{task_index}"))
        diagnostic_event("region_isolated_retry_start", "Starting isolated regional retry", region=region_name, task_index=task_index)
        log(f"Region watchdog: isolated retry for {region_name}.")
        retry_pool = ctx.Pool(
            processes=1,
            initializer=initializer,
            initargs=initargs,
            maxtasksperchild=1,
        )
        async_result = retry_pool.apply_async(worker_func, (task,))
        retry_start = time.monotonic()
        retry_result = None
        retry_error = None
        timed_out = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    if process_cancel is not None:
                        try:
                            process_cancel.set()
                        except Exception:
                            pass
                    raise ConversionCancelled("Region processing cancelled during isolated retry.")
                try:
                    retry_result = async_result.get(timeout=float(REGION_WATCHDOG_POLL_SECONDS))
                    break
                except mp.TimeoutError:
                    elapsed = time.monotonic() - retry_start
                    if elapsed >= float(isolated_timeout_s):
                        timed_out = True
                        log(
                            f"Region watchdog: {region_name} remained unresponsive for "
                            f"{elapsed:.0f}s in a fresh worker and will be skipped."
                        )
                        break
                except Exception as exc:
                    retry_error = exc
                    break
        except Exception:
            retry_pool.terminate()
            retry_pool.join()
            raise

        if timed_out or retry_error is not None:
            retry_pool.terminate()
        else:
            retry_pool.close()
        retry_pool.join()

        if retry_error is not None:
            raise retry_error
        if timed_out:
            if timeout_result_factory is None:
                raise RuntimeError(f"Region timed out during isolated retry: {region_name}")
            yield timeout_result_factory(task, time.monotonic() - retry_start)
        else:
            yield retry_result
