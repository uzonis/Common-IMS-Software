"""Workspace crash-recovery helpers.

Recovery is intentionally separate from user session files.  A small JSON file is
updated periodically while the application is running and removed during a clean
shutdown.  It contains viewer state and references to the original HDF5/optical
files, never copies of the spectral matrices.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image, ImageOps

from .constants import WORKSPACE_RECOVERY_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .settings import settings_config_path


def recovery_path() -> Path:
    return settings_config_path().parent / "recovery.json"


def _pack_mask(mask: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(mask, dtype=bool)
    raw = np.packbits(arr.ravel(order="C")).tobytes()
    return {"shape": list(arr.shape), "mask_b64": base64.b64encode(raw).decode("ascii")}


def _unpack_mask(item: Dict[str, Any]) -> np.ndarray:
    shape = tuple(int(v) for v in item["shape"])
    raw = base64.b64decode(item["mask_b64"])
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: int(np.prod(shape))]
    return bits.reshape(shape).astype(bool)


def serialize_experiment(view) -> Dict[str, Any]:
    if getattr(view, "data", None) is None or not getattr(view, "current_file", ""):
        return {}
    rois = []
    for roi in getattr(view, "rois", []):
        packed = _pack_mask(roi.mask)
        rois.append({
            "name": roi.name, "color": roi.color, "visible": bool(roi.visible),
            "opacity": float(roi.opacity), **packed,
        })
    optical = {
        "path": getattr(view, "optical_path", ""),
        "visible": bool(view.optical_visible_var.get()),
        "opacity": float(view.optical_opacity_var.get()),
        "x": float(view.optical_x_var.get()), "y": float(view.optical_y_var.get()),
        "width": float(view.optical_w_var.get()), "height": float(view.optical_h_var.get()),
        "rotation": float(view.optical_rotation_var.get()),
        "crop_left": float(view.optical_crop_left_var.get()),
        "crop_right": float(view.optical_crop_right_var.get()),
        "crop_top": float(view.optical_crop_top_var.get()),
        "crop_bottom": float(view.optical_crop_bottom_var.get()),
    }
    return {
        "hdf5_path": view.current_file,
        "representation": getattr(view.data, "kind", None),
        "layer": view.layer_var.get(),
        "mz": view.mz_var.get(), "window": view.window_var.get(), "unit": view.unit_var.get(),
        "normalization": view.normalization_var.get(),
        "reference_mz": view.ref_mz_var.get(), "reference_window": view.ref_window_var.get(),
        "image_scale": view.img_scale_var.get(), "cmap": view.cmap_var.get(),
        "low_pct": float(view.low_pct_var.get()), "high_pct": float(view.high_pct_var.get()),
        "manual_limits": bool(view.manual_limits_var.get()), "vmin": view.vmin_var.get(), "vmax": view.vmax_var.get(),
        "auto_y": bool(view.auto_y_var.get()), "roi_auto_y": bool(view.roi_auto_y_var.get()),
        "aggregate": view.aggregate_var.get(),
        "peak_annotations": dict(getattr(view, "peak_annotations", {})),
        "peak_metadata": {str(k): dict(v) for k, v in getattr(view, "peak_metadata", {}).items()},
        "selected_peaks": [asdict(x) for x in getattr(view, "selected_peaks", [])],
        "ions": [asdict(x) for x in getattr(view, "ion_history", [])],
        "rois": rois,
        "active_roi": int(getattr(view, "active_roi", -1)),
        "optical": optical,
        "operator": view.operator_var.get(), "sample": view.sample_var.get(),
        "sample_condition": view.sample_condition_var.get(),
        "measurements": [dict(x) for x in getattr(view, "measurements", [])],
        "landmarks_ims": [list(x) for x in getattr(view, "landmarks_ims", [])],
        "landmarks_optical": [list(x) for x in getattr(view, "landmarks_optical", [])],
        "show_scale_bar": bool(view.show_scale_bar_var.get()) if hasattr(view, "show_scale_bar_var") else False,
        "scale_bar_um": view.scale_bar_um_var.get() if hasattr(view, "scale_bar_um_var") else "",
    }


def restore_experiment(view, state: Dict[str, Any]) -> bool:
    path = str(state.get("hdf5_path", ""))
    if not path or not os.path.exists(path):
        return False
    rep = state.get("representation")
    if rep == "profile":
        rep = "continuous"
    if not view.load_file(path, representation_override=rep):
        return False
    if state.get("layer") in view.data.layers:
        view.layer_var.set(state["layer"]); view._layer_changed()
    for var, key in (
        (view.mz_var, "mz"), (view.window_var, "window"), (view.unit_var, "unit"),
        (view.normalization_var, "normalization"), (view.ref_mz_var, "reference_mz"),
        (view.ref_window_var, "reference_window"), (view.img_scale_var, "image_scale"),
        (view.cmap_var, "cmap"), (view.vmin_var, "vmin"), (view.vmax_var, "vmax"),
        (view.aggregate_var, "aggregate"),
    ):
        if key in state:
            var.set("m/z" if key == "unit" and state[key] == "Da" else state[key])
    if view.normalization_var.get() == "Median":
        view.normalization_var.set("Raw")
    for var, key, default in (
        (view.low_pct_var, "low_pct", 1.0), (view.high_pct_var, "high_pct", 99.0),
        (view.manual_limits_var, "manual_limits", False), (view.auto_y_var, "auto_y", True),
        (view.roi_auto_y_var, "roi_auto_y", True),
    ):
        var.set(state.get(key, default))
    view.peak_annotations = {str(k): str(v) for k, v in state.get("peak_annotations", {}).items()}
    view.peak_metadata = {str(k): dict(v) for k, v in state.get("peak_metadata", {}).items()}
    view.selected_peaks = [SelectedPeak(**x) for x in state.get("selected_peaks", []) if isinstance(x, dict) and "mz" in x]
    view.ion_history = [IonEntry(**x) for x in state.get("ions", []) if isinstance(x, dict) and "mz" in x]
    rois = []
    for i, item in enumerate(state.get("rois", [])):
        try:
            mask = _unpack_mask(item)
            if mask.shape != (view.data.ypixels, view.data.xpixels):
                continue
            rois.append(ROI(str(item.get("name", f"ROI {i+1}")), str(item.get("color", ROI_COLORS[i % len(ROI_COLORS)])), mask, bool(item.get("visible", True)), float(item.get("opacity", 0.42))))
        except Exception:
            continue
    if rois:
        view.rois = rois
        view.active_roi = max(0, min(int(state.get("active_roi", 0)), len(rois)-1))
    view.operator_var.set(state.get("operator", "")); view.sample_var.set(state.get("sample", "")); view.sample_condition_var.set(state.get("sample_condition", ""))
    view.measurements = [dict(x) for x in state.get("measurements", [])]
    view.landmarks_ims = [tuple(x) for x in state.get("landmarks_ims", [])]
    view.landmarks_optical = [tuple(x) for x in state.get("landmarks_optical", [])]
    if hasattr(view, "show_scale_bar_var"):
        view.show_scale_bar_var.set(bool(state.get("show_scale_bar", False)))
        view.scale_bar_um_var.set(state.get("scale_bar_um", ""))

    opt = state.get("optical", {}) or {}
    opath = str(opt.get("path", ""))
    if opath and os.path.exists(opath):
        try:
            with Image.open(opath) as im:
                view.optical_source = np.asarray(ImageOps.exif_transpose(im).convert("RGBA")).copy()
            view.optical_path = opath
            for var, key, default in (
                (view.optical_visible_var, "visible", True), (view.optical_opacity_var, "opacity", 0.45),
                (view.optical_x_var, "x", -0.5), (view.optical_y_var, "y", -0.5),
                (view.optical_w_var, "width", view.data.xpixels), (view.optical_h_var, "height", view.data.ypixels),
                (view.optical_rotation_var, "rotation", 0.0),
                (view.optical_crop_left_var, "crop_left", 0.0), (view.optical_crop_right_var, "crop_right", 0.0),
                (view.optical_crop_top_var, "crop_top", 0.0), (view.optical_crop_bottom_var, "crop_bottom", 0.0),
            ):
                var.set(opt.get(key, default))
            view.update_optical_overlay()
        except Exception:
            pass
    view._refresh_roi_tree(); view._refresh_layer_analysis_roi_choices(); view._update_roi_overlays(); view._update_roi_spectra()
    view._refresh_ion_list(); view.refresh_peak_list(); view._refresh_selected_peak_tree(); view._update_peak_labels(); view._update_roi_peak_labels()
    if hasattr(view, "_refresh_measurements"):
        view._refresh_measurements()
    if hasattr(view, "_refresh_landmark_tree"):
        view._refresh_landmark_tree()
    if hasattr(view, "_update_scale_bar"):
        view._update_scale_bar()
    view.update_ion_image()
    if hasattr(view, "clear_undo_history"):
        view.clear_undo_history()
    return True


def write_recovery(app) -> Path | None:
    experiments = [serialize_experiment(v) for v in getattr(app, "_experiments", [])]
    experiments = [x for x in experiments if x]
    if not experiments:
        return None
    payload = {
        "recovery_version": WORKSPACE_RECOVERY_VERSION,
        "saved_at": time.time(),
        "experiments": experiments,
    }
    path = recovery_path(); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)
    return path


def read_recovery() -> Dict[str, Any] | None:
    path = recovery_path()
    try:
        with path.open("r", encoding="utf-8") as fh:
            obj = json.load(fh)
        if not isinstance(obj, dict) or not obj.get("experiments"):
            return None
        return obj
    except Exception:
        return None


def clear_recovery() -> None:
    try:
        recovery_path().unlink(missing_ok=True)
    except Exception:
        pass
