from __future__ import annotations
import multiprocessing as mp
import os
import time
from converter.multiprocessing_utils import iter_pool_results_with_watchdog

_ACTIVITY = None

def _init(q):
    global _ACTIVITY
    _ACTIVITY = q
    q.put_nowait({"pid": os.getpid(), "stage": "init_done"})

def _worker(task):
    total = int(task.get("steps", 12))
    for i in range(total):
        time.sleep(0.12)
        _ACTIVITY.put_nowait({
            "pid": os.getpid(), "stage": "task_progress",
            "region": task["name"], "completed": i + 1, "total": total,
        })
    return {"task_index": task["_task_index"], "name": task["name"], "valid": True}

def main():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    logs = []
    tasks = [{"name": f"r{i}", "steps": 24} for i in range(4)]
    t0 = time.monotonic()
    out = list(iter_pool_results_with_watchdog(
        ctx, tasks, _worker, _init, (q,), 2,
        log_callback=logs.append,
        stall_timeout_s=1.5,
        isolated_timeout_s=4.0,
        max_tasks_per_child=0,
        activity_queue=q,
    ))
    elapsed = time.monotonic() - t0
    assert len(out) == 4, out
    assert not any("Restarting" in line for line in logs), logs
    assert elapsed >= 5.0, elapsed
    print("parallel heartbeat watchdog test passed", f"elapsed={elapsed:.2f}s")
    for line in logs[:4]:
        print(line)
    q.close(); q.join_thread()

if __name__ == "__main__":
    main()
