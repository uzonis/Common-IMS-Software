"""Use one OS CPU affinity mask for converter threads and spawned workers."""

from functools import lru_cache
import os
import sys
from threading import get_native_id


@lru_cache(maxsize=1)
def _windows_api():
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    mask = ctypes.c_size_t
    api.GetCurrentProcess.argtypes = ()
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.POINTER(mask), ctypes.POINTER(mask))
    api.GetProcessAffinityMask.restype = wintypes.BOOL
    api.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, mask)
    api.SetProcessAffinityMask.restype = wintypes.BOOL
    return ctypes, api, mask


def current_cpu_ids():
    """Return the logical CPUs available to the calling converter task."""
    if os.name == "nt":
        ctypes, api, mask = _windows_api()
        process, system = mask(), mask()
        if not api.GetProcessAffinityMask(api.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not process.value:
            raise OSError("Windows did not report a usable process affinity mask.")
        return frozenset(i for i in range(process.value.bit_length()) if process.value & (1 << i))
    if hasattr(os, "sched_getaffinity"):
        return frozenset(os.sched_getaffinity(0))
    raise OSError("CPU limits require Windows or Linux process affinity.")


def allowed_cpu_count():
    """Use the OS restriction when sizing converter worker and reader pools."""
    return len(current_cpu_ids())


def _set_affinity(cpus):
    if os.name == "nt":
        ctypes, api, _ = _windows_api()
        mask = sum(1 << cpu for cpu in cpus)
        if not api.SetProcessAffinityMask(api.GetCurrentProcess(), mask):
            raise ctypes.WinError(ctypes.get_last_error())
        return

    # Linux affinity is per-thread. Narrow the calling thread first, then
    # cover existing native threads and any created while traversing /proc.
    os.sched_setaffinity(0, cpus)
    updated = {get_native_id()}
    while True:
        pending = {int(tid) for tid in os.listdir("/proc/self/task")} - updated
        if not pending:
            break
        for tid in pending:
            try:
                os.sched_setaffinity(tid, cpus)
            except ProcessLookupError:
                pass  # The thread already exited.
        updated.update(pending)

    # On Linux the spawn resource tracker can outlive a worker pool.
    module = sys.modules.get("multiprocessing.resource_tracker")
    if module is not None:
        tracker = module._resource_tracker
        with tracker._lock:
            pid = tracker._pid
            if pid is not None:
                try:
                    if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                        os.sched_setaffinity(pid, cpus)
                except (ChildProcessError, ProcessLookupError):
                    pass


class CpuBudget:
    """Change this converter's CPU limit within the affinity it started with."""

    def __init__(self):
        self._initial = current_cpu_ids()
        self.cpus = self._initial

    @property
    def capacity(self):
        return len(self._initial)

    def apply(self, workers):
        if workers < 0:
            raise ValueError("CPU workers must be 0 (automatic) or a positive integer.")
        count = min(workers, self.capacity) if workers else max(1, self.capacity - 1)
        selected = frozenset(sorted(self._initial)[:count])
        _set_affinity(selected)
        self.cpus = current_cpu_ids()
        if self.cpus != selected:
            raise OSError("The operating system did not apply the converter CPU limit.")
        return len(self.cpus)

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        _set_affinity(self._initial)
        self.cpus = self._initial
