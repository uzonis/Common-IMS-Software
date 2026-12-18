import multiprocessing
import os
from threading import Event, Thread
from types import SimpleNamespace

from converter.cpu_affinity import CpuBudget, current_cpu_ids


def _report_affinity(queue):
    queue.put((os.getpid(), current_cpu_ids()))


def test_cpu_limit_covers_existing_threads_and_spawned_workers():
    original = current_cpu_ids()
    observe = Event()
    observed = []
    listener = Thread(target=lambda: (observe.wait(), observed.append(current_cpu_ids())))
    listener.start()
    try:
        with CpuBudget() as budget:
            assert budget.apply(1) == 1
            expected = frozenset({min(original)})
            assert current_cpu_ids() == expected
            observe.set()
            listener.join()
            assert observed == [expected]
            context = multiprocessing.get_context("spawn")
            queue = context.Queue()
            try:
                with context.Pool(2, initializer=_report_affinity, initargs=(queue,)):
                    first, second = (queue.get(timeout=30) for _ in range(2))
                    assert first[0] != second[0]
                    assert first[1] == second[1] == expected
            finally:
                queue.close()
                queue.join_thread()
            assert budget.apply(2) == min(2, len(original))
            assert current_cpu_ids() <= original
            assert budget.apply(0) == max(1, len(original) - 1)
    finally:
        observe.set()
        listener.join()
    assert current_cpu_ids() == original


def test_cli_applies_cpu_limit_before_planning(monkeypatch):
    from converter import cli

    original = current_cpu_ids()
    observed = []

    def build(args, defaults):
        observed.append((args.workers, current_cpu_ids()))
        return SimpleNamespace(input_paths=["test.meta"])

    def convert(plan, args):
        observed.append((args.workers, current_cpu_ids()))
        return []

    monkeypatch.setattr(cli, "_build_plan", build)
    monkeypatch.setattr(cli, "_run_conversion", convert)
    assert cli.main(["convert", "test.meta", "-o", "test_output", "--workers", "1"]) == 0
    expected = frozenset({min(original)})
    assert observed == [(1, expected), (1, expected)]
    assert current_cpu_ids() == original


def test_gui_worker_setting_updates_affinity_and_stays_fixed_during_work():
    import tkinter as tk

    from converter.gui.main_window import MassSpecConverterGUI

    root = tk.Tk()
    root.withdraw()
    try:
        with CpuBudget() as budget:
            app = MassSpecConverterGUI(root, cpu_budget=budget)
            app.workers.set(1)
            assert len(current_cpu_ids()) == 1
            app.is_converting = True
            app.workers.set(2)
            assert app.workers.get() == 1
            assert len(current_cpu_ids()) == 1
            app.is_converting = False
            app.workers.set(2)
            assert len(current_cpu_ids()) == min(2, budget.capacity)
    finally:
        root.destroy()
