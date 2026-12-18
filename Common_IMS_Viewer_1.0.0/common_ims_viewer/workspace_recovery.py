"""Workspace crash-recovery controller mixin."""
from __future__ import annotations

import os
import time
from tkinter import messagebox

from .constants import APP_TITLE
from .recovery import clear_recovery, read_recovery, recovery_path, restore_experiment, write_recovery


class WorkspaceRecoveryMixin:
    RECOVERY_INTERVAL_MS = 60000

    def _init_recovery(self):
        self._recovery_after = None
        self.protocol("WM_DELETE_WINDOW", self._clean_shutdown)
        if os.environ.get("IMAGING_MS_VIEWER_DISABLE_RECOVERY", "").strip().lower() not in {"1","true","yes"}:
            self.after(400, self._offer_recovery)
            self._schedule_recovery()

    def _schedule_recovery(self):
        try:
            self._recovery_after = self.after(self.RECOVERY_INTERVAL_MS, self._autosave_recovery)
        except Exception:
            self._recovery_after = None

    def _autosave_recovery(self):
        try:
            write_recovery(self)
        except Exception:
            pass
        finally:
            self._schedule_recovery()

    def _offer_recovery(self):
        obj = read_recovery()
        if not obj:
            return
        saved_at = float(obj.get("saved_at", 0) or 0)
        # Ignore clearly stale files left by development installs; the user can
        # still load ordinary session files manually.
        if saved_at and time.time() - saved_at > 14*24*3600:
            clear_recovery(); return
        count = len(obj.get("experiments", []))
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(saved_at)) if saved_at else "unknown time"
        restore = messagebox.askyesno(
            APP_TITLE,
            f"A crash-recovery workspace was found from {when} containing {count} experiment(s).\n\nRestore it now?",
            parent=self,
        )
        if not restore:
            clear_recovery(); return
        restored = 0
        for state in obj.get("experiments", []):
            path = state.get("hdf5_path", "")
            if not path or not os.path.exists(path):
                continue
            view = self.add_experiment()
            if view is not None and restore_experiment(view, state):
                restored += 1
            elif view is not None:
                try: self.experiment_notebook.forget(view)
                except Exception: pass
                try: self._experiments.remove(view)
                except Exception: pass
                view.destroy()
        if restored:
            self.refresh_compare_experiments() if hasattr(self, "refresh_compare_experiments") else None
            messagebox.showinfo(APP_TITLE, f"Recovered {restored} experiment(s).", parent=self)
        clear_recovery()

    def _clean_shutdown(self):
        for view in list(getattr(self, "_experiments", [])):
            try:
                view._stop_external_processing_for_shutdown()
            except Exception:
                pass
        try:
            if self._recovery_after is not None:
                self.after_cancel(self._recovery_after)
        except Exception:
            pass
        clear_recovery()
        self.destroy()
