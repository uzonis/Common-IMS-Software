"""Undo/redo support for mutable experiment analysis state.

The HDF5 intensity data are never copied.  Only lightweight viewer state such as
ROIs, annotations, overlay entries, optical registration and selected peaks are
snapshotted.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np

from .models import IonEntry, ROI, SelectedPeak


class UndoRedoMixin:
    UNDO_LIMIT = 60

    def _init_undo_redo(self):
        self._undo_stack: List[tuple[str, Dict[str, Any]]] = []
        self._redo_stack: List[tuple[str, Dict[str, Any]]] = []
        self._undo_restoring = False
        self._undo_last_label = ""

    def _capture_edit_state(self) -> Dict[str, Any]:
        rois = [
            {
                "name": r.name,
                "color": r.color,
                "visible": bool(r.visible),
                "opacity": float(r.opacity),
                "mask": np.asarray(r.mask, dtype=bool).copy(),
            }
            for r in getattr(self, "rois", [])
        ]
        ions = [asdict(x) for x in getattr(self, "ion_history", [])]
        peaks = [asdict(x) for x in getattr(self, "selected_peaks", [])]
        optical = {
            "path": getattr(self, "optical_path", ""),
            "visible": bool(self.optical_visible_var.get()) if hasattr(self, "optical_visible_var") else True,
            "opacity": float(self.optical_opacity_var.get()) if hasattr(self, "optical_opacity_var") else 0.45,
            "x": float(self.optical_x_var.get()) if hasattr(self, "optical_x_var") else -0.5,
            "y": float(self.optical_y_var.get()) if hasattr(self, "optical_y_var") else -0.5,
            "width": float(self.optical_w_var.get()) if hasattr(self, "optical_w_var") else 1.0,
            "height": float(self.optical_h_var.get()) if hasattr(self, "optical_h_var") else 1.0,
            "rotation": float(self.optical_rotation_var.get()) if hasattr(self, "optical_rotation_var") else 0.0,
            "crop_left": float(self.optical_crop_left_var.get()) if hasattr(self, "optical_crop_left_var") else 0.0,
            "crop_right": float(self.optical_crop_right_var.get()) if hasattr(self, "optical_crop_right_var") else 0.0,
            "crop_top": float(self.optical_crop_top_var.get()) if hasattr(self, "optical_crop_top_var") else 0.0,
            "crop_bottom": float(self.optical_crop_bottom_var.get()) if hasattr(self, "optical_crop_bottom_var") else 0.0,
        }
        return {
            "rois": rois,
            "active_roi": int(getattr(self, "active_roi", -1)),
            "ions": ions,
            "peak_annotations": dict(getattr(self, "peak_annotations", {})),
            "peak_metadata": {k: dict(v) for k, v in getattr(self, "peak_metadata", {}).items()},
            "selected_peaks": peaks,
            "optical": optical,
            "operator": self.operator_var.get() if hasattr(self, "operator_var") else "",
            "sample": self.sample_var.get() if hasattr(self, "sample_var") else "",
            "sample_condition": self.sample_condition_var.get() if hasattr(self, "sample_condition_var") else "",
            "measurements": [dict(x) for x in getattr(self, "measurements", [])],
            "landmarks_ims": [tuple(x) for x in getattr(self, "landmarks_ims", [])],
            "landmarks_optical": [tuple(x) for x in getattr(self, "landmarks_optical", [])],
        }

    def checkpoint(self, label: str = "Edit"):
        """Record the current pre-edit state.

        Call once at the start of a user gesture/action.  Consecutive identical
        snapshots are collapsed to keep the stack compact.
        """
        if getattr(self, "_undo_restoring", False):
            return
        state = self._capture_edit_state()
        if self._undo_stack:
            prev = self._undo_stack[-1][1]
            # Fast equality check for non-array fields plus ROI mask equality.
            try:
                same = self._states_equal(prev, state)
            except Exception:
                same = False
            if same:
                return
        self._undo_stack.append((str(label), state))
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack = self._undo_stack[-self.UNDO_LIMIT:]
        self._redo_stack.clear()
        self._undo_last_label = str(label)
        self._update_undo_redo_controls()

    @staticmethod
    def _states_equal(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        keys = set(a) | set(b)
        for key in keys:
            if key == "rois":
                ra, rb = a.get(key, []), b.get(key, [])
                if len(ra) != len(rb):
                    return False
                for xa, xb in zip(ra, rb):
                    for sk in ("name", "color", "visible", "opacity"):
                        if xa.get(sk) != xb.get(sk):
                            return False
                    if not np.array_equal(xa.get("mask"), xb.get("mask")):
                        return False
            elif a.get(key) != b.get(key):
                return False
        return True

    def _restore_edit_state(self, state: Dict[str, Any]):
        self._undo_restoring = True
        try:
            self.rois = [
                ROI(
                    str(x.get("name", "ROI")), str(x.get("color", "#d62728")),
                    np.asarray(x.get("mask"), dtype=bool).copy(),
                    bool(x.get("visible", True)), float(x.get("opacity", 0.42)),
                )
                for x in state.get("rois", [])
            ]
            if self.data is not None and not self.rois:
                self.rois = [ROI("ROI 1", "#d62728", np.zeros((self.data.ypixels, self.data.xpixels), dtype=bool))]
            self.active_roi = max(-1, min(int(state.get("active_roi", 0)), len(self.rois)-1))
            self.ion_history = [IonEntry(**x) for x in state.get("ions", [])]
            self.peak_annotations = {str(k): str(v) for k, v in state.get("peak_annotations", {}).items()}
            self.peak_metadata = {str(k): dict(v) for k, v in state.get("peak_metadata", {}).items()}
            self.selected_peaks = [SelectedPeak(**x) for x in state.get("selected_peaks", [])]
            self.measurements = [dict(x) for x in state.get("measurements", [])]
            self.landmarks_ims = [tuple(x) for x in state.get("landmarks_ims", [])]
            self.landmarks_optical = [tuple(x) for x in state.get("landmarks_optical", [])]

            if hasattr(self, "operator_var"):
                self.operator_var.set(state.get("operator", ""))
                self.sample_var.set(state.get("sample", ""))
                self.sample_condition_var.set(state.get("sample_condition", ""))

            opt = state.get("optical", {})
            if opt:
                for var_name, key in (
                    ("optical_visible_var", "visible"), ("optical_opacity_var", "opacity"),
                    ("optical_x_var", "x"), ("optical_y_var", "y"),
                    ("optical_w_var", "width"), ("optical_h_var", "height"),
                    ("optical_rotation_var", "rotation"),
                    ("optical_crop_left_var", "crop_left"), ("optical_crop_right_var", "crop_right"),
                    ("optical_crop_top_var", "crop_top"), ("optical_crop_bottom_var", "crop_bottom"),
                ):
                    var = getattr(self, var_name, None)
                    if var is not None and key in opt:
                        var.set(opt[key])
                # Restore the path/source only when it still points at the same loaded image.
                if opt.get("path") == getattr(self, "optical_path", ""):
                    pass

            if self.rois and 0 <= self.active_roi < len(self.rois):
                self.roi_opacity_var.set(float(self.rois[self.active_roi].opacity))
            if hasattr(self, "_refresh_roi_tree"):
                self._refresh_roi_tree(); self._refresh_layer_analysis_roi_choices(); self._update_roi_overlays(); self._update_roi_spectra()
            if hasattr(self, "_refresh_ion_list"):
                self._refresh_ion_list()
            if hasattr(self, "refresh_peak_list") and self.data is not None:
                self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._update_peak_labels(); self._update_roi_peak_labels()
            if hasattr(self, "update_optical_overlay"):
                self.update_optical_overlay()
            if hasattr(self, "_refresh_measurements"):
                self._refresh_measurements()
            if hasattr(self, "_refresh_landmark_tree"):
                self._refresh_landmark_tree()
            if hasattr(self, "img_canvas"):
                self.img_canvas.draw_idle()
            if hasattr(self, "spec_canvas"):
                self.spec_canvas.draw_idle()
        finally:
            self._undo_restoring = False
            self._update_undo_redo_controls()

    def undo(self, _event=None):
        if not self._undo_stack:
            return "break"
        label, previous = self._undo_stack.pop()
        current = self._capture_edit_state()
        self._redo_stack.append((label, current))
        self._restore_edit_state(previous)
        if hasattr(self, "status_var"):
            self.status_var.set(f"Undo: {label}")
        return "break"

    def redo(self, _event=None):
        if not self._redo_stack:
            return "break"
        label, next_state = self._redo_stack.pop()
        current = self._capture_edit_state()
        self._undo_stack.append((label, current))
        self._restore_edit_state(next_state)
        if hasattr(self, "status_var"):
            self.status_var.set(f"Redo: {label}")
        return "break"

    def clear_undo_history(self):
        self._undo_stack.clear(); self._redo_stack.clear(); self._update_undo_redo_controls()

    def _update_undo_redo_controls(self):
        for name, enabled in (("undo_button", bool(getattr(self, "_undo_stack", []))), ("redo_button", bool(getattr(self, "_redo_stack", [])))):
            btn = getattr(self, name, None)
            if btn is not None:
                try:
                    btn.state(["!disabled"] if enabled else ["disabled"])
                except Exception:
                    pass
