#!/usr/bin/env python3
"""Checks for the .meta RAM configuration cache and the aligner close guard.

Part 1 needs no display: a synthetic V3 dataset (built with the e2e module's
encoder) is loaded through vendor.load_experiment_config multiple times; the
underlying reader may be opened exactly once while the .meta and its sidecar
files are unchanged, must reload after the .cal changes, and callers must not
be able to corrupt the cached entry by mutating returned arrays.

Part 2 opens the real aligner window and verifies that closing via the window
manager warns exactly when unapplied changes (lock-mass operations or selected
lock peaks) exist, stays open on "No", and closes silently when clean.
Skipped when no DISPLAY is available.
"""
import os
import sys
import tempfile
import time

PROJECT = str(__import__("pathlib").Path(__file__).resolve().parent)
sys.path.insert(0, PROJECT)
os.environ["IMS_CONVERTER_NATIVE_READER"] = "1"
os.environ.setdefault("IMS_CONVERTER_DIAGNOSTICS", "0")
os.environ.pop("IMS_CONVERTER_CONFIG_CACHE", None)

import numpy as np  # noqa: E402


def part1_config_cache() -> None:
    import tests_staging_canonical_e2e as e2e
    from converter import vendor
    import converter.native_reader as nr

    folder = tempfile.mkdtemp(prefix="ims_cfgcache_")
    meta = e2e.build_dataset(folder)
    cal = os.path.join(folder, os.path.splitext(os.path.basename(meta))[0] + ".cal")
    assert os.path.exists(cal), cal

    vendor.clear_experiment_config_cache()
    opens = []
    original = nr.load_native_experiment_config

    def counting(path):
        opens.append(str(path))
        return original(path)

    nr.load_native_experiment_config = counting
    try:
        first = vendor.load_experiment_config(meta)
        second = vendor.load_experiment_config(meta)
        assert len(opens) == 1, f"expected one real read, got {len(opens)}"
        assert np.array_equal(first.mass_axis, second.mass_axis)
        assert np.array_equal(first.sumspectra, second.sumspectra)

        # Mutating a returned copy must not poison the cache.
        second.mass_axis[0] = -12345.0
        second.sumspectra[0] = int(first.sumspectra[0]) + 1
        third = vendor.load_experiment_config(meta)
        assert len(opens) == 1, "mutated copy must not trigger a reload"
        assert third.mass_axis[0] != -12345.0, "cache poisoned through returned array"
        assert third.sumspectra[0] == first.sumspectra[0], "cache poisoned through sumspectra"

        # A changed .cal invalidates the entry (mass axis depends on the fit).
        stat = os.stat(cal)
        os.utime(cal, ns=(stat.st_atime_ns + 10**9, stat.st_mtime_ns + 10**9))
        changed = bytes(open(cal, "rb").read())
        open(cal, "wb").write(changed)
        os.utime(cal, ns=(stat.st_atime_ns + 2 * 10**9, stat.st_mtime_ns + 2 * 10**9))
        vendor.load_experiment_config(meta)
        assert len(opens) == 2, "sidecar change must invalidate the cached configuration"

        # Kill switch restores the uncached behaviour.
        os.environ["IMS_CONVERTER_CONFIG_CACHE"] = "0"
        vendor.load_experiment_config(meta)
        assert len(opens) == 3, "IMS_CONVERTER_CONFIG_CACHE=0 must bypass the cache"
        os.environ.pop("IMS_CONVERTER_CONFIG_CACHE", None)
    finally:
        nr.load_native_experiment_config = original
    print("config cache: OK (single read, copy isolation, invalidation, kill switch)")


def part2_close_guard() -> None:
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("close guard: SKIPPED (no DISPLAY)")
        return
    import tkinter as tk
    from converter.gui import alignment_window as aw

    class FakeBox:
        def __init__(self, answer):
            self.answer = answer
            self.calls = []

        def askyesno(self, title, message, **_kw):
            self.calls.append((title, message))
            return self.answer

    original_box = aw.messagebox
    axis = np.linspace(100.0, 200.0, 1001)
    data = np.tile(np.linspace(1.0, 2.0, 1001), (2, 1)).T

    root = tk.Tk()
    root.withdraw()
    try:
        # Clean window: closes without prompting.
        box = FakeBox(False)
        aw.messagebox = box
        top = tk.Toplevel(root)
        win = aw.SumSpectraAlignerWindow(top, axis, data, ["a", "b"], [[], []])
        win.request_close()
        root.update()
        assert not box.calls, "clean window must not warn"
        assert not top.winfo_exists(), "clean window must close"

        # Lock-mass operations added but never applied: warn, stay on No.
        box = FakeBox(False)
        aw.messagebox = box
        top = tk.Toplevel(root)
        win = aw.SumSpectraAlignerWindow(top, axis, data, ["a", "b"], [[], []])
        win.operations_by_spec[1].append({"type": "lock_mass", "coeffs": [1.0, 0.001]})
        win.request_close()
        root.update()
        assert len(box.calls) == 1, "unapplied mass lock must warn"
        assert "mass locking" in box.calls[0][1]
        assert top.winfo_exists(), 'answer "No" must keep the window open'

        # Same dirty window, answer Yes: closes.
        box.answer = True
        win.request_close()
        root.update()
        assert not top.winfo_exists(), 'answer "Yes" must close the window'

        # Pending lock-peak selections alone also count as unsaved work.
        box = FakeBox(True)
        aw.messagebox = box
        top = tk.Toplevel(root)
        win = aw.SumSpectraAlignerWindow(top, axis, data, ["a", "b"], [[], []])
        win.lock_reference_peaks = [(1, 100.5)]
        win.request_close()
        assert len(box.calls) == 1 and "lock peak" in box.calls[0][1]
        assert not top.winfo_exists()

        # finish_and_close commits: no prompt afterwards.
        applied = []
        top = tk.Toplevel(root)
        box = FakeBox(False)
        aw.messagebox = box
        win = aw.SumSpectraAlignerWindow(
            top, axis, data, ["a", "b"], [[], []],
            on_apply_callback=lambda *payload: applied.append(payload),
        )
        win.operations_by_spec[0].append({"type": "lock_mass", "coeffs": [1.0, 0.0]})
        win.finish_and_close()
        root.update()
        assert len(applied) == 1, "finish_and_close must commit"
        assert not box.calls and not top.winfo_exists()
    finally:
        aw.messagebox = original_box
        root.destroy()
    print("close guard: OK (silent when clean, warns on unapplied work, honors No)")


def main() -> None:
    part1_config_cache()
    part2_close_guard()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
