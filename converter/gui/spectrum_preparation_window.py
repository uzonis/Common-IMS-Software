from __future__ import annotations

"""Interactive preview of the peak detector's built-in Gaussian smoothing."""

from typing import Any, Callable, Dict, Optional

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

from ..peak_detection import detect_peaks_with_qc
from ..peak_boundary_shared import (
    BOUNDARY_MODE_LABELS,
    DETECTION_MODE_LABELS,
    boundary_mode_label,
    detection_mode_label,
    normalize_boundary_mode_shared,
    normalize_detection_mode_shared,
)
from .spectrum_graph import SpectrumGraphPanel


class SpectrumPreparationWindow:
    """Tune one peak-detection range on a cached representative spectrum.

    The window intentionally does not apply baseline correction or an independent
    pre-smoothing operation.  It visualizes exactly the Gaussian convolution and
    second-derivative detector used later for every regional spectrum.
    """

    def __init__(
        self,
        parent,
        mass_axis: np.ndarray,
        raw_spectrum: np.ndarray,
        initial_range_settings: Dict[str, Any],
        *,
        range_number: int,
        source_label: str = "first extracted spectrum",
        source_metadata: Optional[Dict[str, Any]] = None,
        auto_y_scale: bool = True,
        on_apply: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.window = tk.Toplevel(parent)
        self.window.title(f"Peak detector tuning — range {range_number}")
        self.window.geometry("1320x820")
        self.mass_axis = np.asarray(mass_axis, dtype=np.float64)
        self.raw_spectrum = np.nan_to_num(
            np.asarray(raw_spectrum, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        if self.mass_axis.ndim != 1 or self.raw_spectrum.ndim != 1:
            raise ValueError("Detector preview requires one-dimensional arrays.")
        if self.mass_axis.size != self.raw_spectrum.size:
            raise ValueError("Detector-preview m/z and intensity lengths differ.")
        self.range_number = int(range_number)
        self.source_label = str(source_label)
        self.source_metadata = dict(source_metadata or {})
        self.on_apply = on_apply
        self._updating = False
        self.auto_y_scale = tk.BooleanVar(value=bool(auto_y_scale))

        cfg = dict(initial_range_settings)
        self.mass_min = tk.StringVar(value=f"{float(cfg.get('mass_min', self.mass_axis[0])):.12g}")
        self.mass_max = tk.StringVar(value=f"{float(cfg.get('mass_max', self.mass_axis[-1])):.12g}")
        self.gwindow = tk.StringVar(value=str(int(cfg.get("gwindow", 31))))
        self.gsigma = tk.StringVar(value=f"{float(cfg.get('gsigma', 5.0)):g}")
        self.d2window = tk.StringVar(value=str(int(cfg.get("d2window", 21))))
        self.peak_limit = tk.StringVar(value=str(int(cfg.get("num_peaks_limit", 500))))
        self.snr_enabled = tk.BooleanVar(value=bool(cfg.get("snr_filter_enabled", False)))
        self.minimum_snr = tk.StringVar(value=f"{float(cfg.get('minimum_snr', 3.0)):g}")
        self.decimal_enabled = tk.BooleanVar(value=bool(cfg.get("decimal_filter_enabled", False)))
        self.decimal_lower = tk.StringVar(value=f"{float(cfg.get('decimal_lower_bound', 0.0)):g}")
        self.decimal_upper = tk.StringVar(value=f"{float(cfg.get('decimal_upper_bound', 1.0)):g}")
        self.consensus_tolerance = tk.StringVar(value=f"{float(cfg.get('consensus_tolerance_mz', 0.02)):g}")
        self.minimum_regions = tk.StringVar(value=str(int(cfg.get("consensus_min_region_support", 2))))
        self.minimum_images = tk.StringVar(value=str(int(cfg.get("consensus_min_image_support", 1))))
        self.detection_mode = tk.StringVar(value=detection_mode_label(cfg.get("detection_mode")))
        self.boundary_mode = tk.StringVar(value=boundary_mode_label(cfg.get("boundary_mode")))
        self.status = tk.StringVar(value="")

        self._build_ui()
        for var in (
            self.mass_min, self.mass_max, self.gwindow, self.gsigma, self.d2window,
            self.peak_limit, self.minimum_snr, self.decimal_lower, self.decimal_upper,
        ):
            var.trace_add("write", self._schedule_update)
        self.snr_enabled.trace_add("write", self._schedule_update)
        self.decimal_enabled.trace_add("write", self._schedule_update)
        self.window.after(100, self.update_preview)

    def _on_mode_change(self, *_args):
        # Rebuild the method-specific parameter row (like refreshing the
        # tuning subwindow) so only the selected detector's knobs are shown.
        self._refresh_detector_field()
        self._schedule_update()

    def _refresh_detector_field(self):
        for widget in getattr(self, "_dyn_widgets", []):
            try:
                widget.destroy()
            except Exception:
                pass
        self._dyn_widgets = []
        fields = [("D2 window (bins)", self.d2window)]
        note = "Second-derivative zero crossings define the peak intervals."
        widgets = []
        for index, (label, var) in enumerate(fields):
            row, pair = divmod(index, 3)
            grid_row, grid_col = 3 + row, pair * 2
            lbl = ttk.Label(self.controls, text=label + ":")
            entry = ttk.Entry(self.controls, textvariable=var, width=10)
            lbl.grid(row=grid_row, column=grid_col, sticky="w", pady=3, padx=(0 if grid_col else 0, 4))
            entry.grid(row=grid_row, column=grid_col + 1, sticky="w", padx=(0, 12), pady=3)
            widgets.extend([lbl, entry])
        if note:
            note_row = 3 + (len(fields) + 2) // 3
            note_label = ttk.Label(self.controls, text=note, foreground="gray")
            note_label.grid(row=note_row, column=0, columnspan=7, sticky="w", pady=3)
            widgets.append(note_label)
        self._dyn_widgets = widgets
        self._dyn_rows_used = 1 + (1 if note else 0)

    def _build_ui(self):
        root = ttk.Frame(self.window, padding=8)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        ttk.Label(
            root,
            text=f"Representative spectrum: {self.source_label}",
            font=("Arial", 12, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            root,
            text=(
                "The plot shows the raw spectrum and the Gaussian-smoothed spectrum used to locate peaks. "
                "Shading marks the integration bounds. The table uses the selected peak limit, SNR, and fractional-m/z filters."
            ),
            foreground="gray",
            wraplength=1200,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(4, 8))

        graph_frame = ttk.Frame(root)
        graph_frame.grid(row=2, column=0, sticky="nsew")
        graph_frame.rowconfigure(0, weight=1)
        graph_frame.columnconfigure(0, weight=1)
        # TIC mass-spectrum graph ported from the Imaging-MS viewer: hover
        # readout, wheel zoom, drag pan, Auto-Y / log controls, Home reset.
        self.graph = SpectrumGraphPanel(
            graph_frame, figsize=(12, 5), overview=False,
            auto_y=bool(self.auto_y_scale.get()), show_controls=False,
        )
        self.graph.frame.grid(row=0, column=0, sticky="nsew")
        self.graph.set_xlabel("m/z")
        self.graph.set_ylabel("Intensity")
        self.figure = self.graph.figure
        self.ax = self.graph.ax
        self.canvas = self.graph.canvas
        self.toolbar = self.graph.toolbar
        # Keep this window's original Auto-scale Y axis checkbox (wired to the
        # preview refresh) sharing the panel's auto-Y flag.
        self.auto_y_scale = self.graph.auto_y_var
        ttk.Checkbutton(
            self.graph.frame,
            text="Auto-scale Y axis",
            variable=self.auto_y_scale,
            command=self.update_preview,
        ).pack(side="left", padx=(12, 0))
        self._overlay_artists = []
        # Keep the ridge-SNR axis autoscaled onto the main axis whenever the
        # user zooms or the preview rescales (SNR 0 always shares intensity 0).

        controls = ttk.LabelFrame(root, text=f"Detection range {self.range_number}", padding=8)
        controls.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.controls = controls
        labels = [
            ("Start m/z", self.mass_min), ("End m/z", self.mass_max),
            ("Gaussian window (bins)", self.gwindow), ("Gaussian sigma (bins)", self.gsigma),
            ("Peak limit (0 = unlimited)", self.peak_limit),
        ]
        for index, (label, var) in enumerate(labels):
            row, column = divmod(index, 3)
            base = column * 2
            ttk.Label(controls, text=label + ":").grid(row=row, column=base, sticky="w", padx=(0, 4), pady=3)
            ttk.Entry(controls, textvariable=var, width=12).grid(row=row, column=base + 1, sticky="w", padx=(0, 12), pady=3)

        row = 2
        ttk.Label(controls, text="Peak detector:").grid(row=row, column=0, sticky="w", pady=3)
        detector_combo = ttk.Combobox(
            controls, textvariable=self.detection_mode,
            values=list(DETECTION_MODE_LABELS.values()), state="readonly", width=24,
        )
        detector_combo.grid(row=row, column=1, columnspan=2, sticky="w", pady=3)
        detector_combo.bind("<<ComboboxSelected>>", self._on_mode_change)
        ttk.Label(controls, text="Peak start/end:").grid(row=row, column=3, sticky="w", padx=(15, 0), pady=3)
        boundary_combo = ttk.Combobox(
            controls, textvariable=self.boundary_mode,
            values=list(BOUNDARY_MODE_LABELS.values()), state="readonly", width=24,
        )
        boundary_combo.grid(row=row, column=4, columnspan=3, sticky="w", pady=3)
        boundary_combo.bind("<<ComboboxSelected>>", self._schedule_update)

        # Method-specific parameter row: rebuilt every time the detector
        # changes so only the parameters that the selected method reads are
        # ever visible/editable (the "subwindow refresh").
        self._dyn_widgets: list = []
        self._refresh_detector_field()

        row = 6
        ttk.Checkbutton(controls, text="SNR filter", variable=self.snr_enabled).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Label(controls, text="Minimum SNR:").grid(row=row, column=1, sticky="e", pady=3)
        ttk.Entry(controls, textvariable=self.minimum_snr, width=10).grid(row=row, column=2, sticky="w", pady=3)
        ttk.Checkbutton(controls, text="Fractional-m/z filter", variable=self.decimal_enabled).grid(row=row, column=3, sticky="w", padx=(15, 0), pady=3)
        ttk.Entry(controls, textvariable=self.decimal_lower, width=8).grid(row=row, column=4, sticky="w", pady=3)
        ttk.Label(controls, text="to").grid(row=row, column=5, sticky="w", padx=3)
        ttk.Entry(controls, textvariable=self.decimal_upper, width=8).grid(row=row, column=6, sticky="w", pady=3)

        ttk.Label(controls, textvariable=self.status, foreground="gray", wraplength=1050).grid(
            row=7, column=0, columnspan=7, sticky="w", pady=(7, 0)
        )
        buttons = ttk.Frame(root)
        buttons.grid(row=4, column=0, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Update preview", command=self.update_preview).pack(side="left", padx=4)
        ttk.Button(buttons, text="Apply settings to this range", command=self.apply).pack(side="left", padx=4)
        ttk.Button(buttons, text="Close", command=self.window.destroy).pack(side="left", padx=4)

    def _schedule_update(self, *_args):
        if self._updating:
            return
        try:
            if getattr(self, "_after_id", None):
                self.window.after_cancel(self._after_id)
        except Exception:
            pass
        self._after_id = self.window.after(350, self.update_preview)

    def current_settings(self) -> Dict[str, Any]:
        try:
            lower = float(self.mass_min.get())
            upper = float(self.mass_max.get())
            gwindow = int(float(self.gwindow.get()))
            gsigma = float(self.gsigma.get())
            d2window = int(float(self.d2window.get()))
            limit = int(float(self.peak_limit.get()))
            min_snr = float(self.minimum_snr.get())
            dec_lo = float(self.decimal_lower.get())
            dec_hi = float(self.decimal_upper.get())
            tolerance = float(self.consensus_tolerance.get())
            min_regions = int(float(self.minimum_regions.get()))
            min_images = int(float(self.minimum_images.get()))
        except ValueError as exc:
            raise ValueError("All detector fields must contain valid numeric values.") from exc
        if upper <= lower:
            raise ValueError("End m/z must be greater than start m/z.")
        if gwindow < 1:
            raise ValueError("Gaussian window must be positive bins.")
        if d2window < 5 or d2window % 2 != 1:
            raise ValueError("Henderson second-derivative window must be odd and at least 5.")
        if not np.isfinite(gsigma) or gsigma <= 0:
            raise ValueError("Gaussian sigma must be positive.")
        if d2window < 1:
            raise ValueError("D2 window must be positive.")
        if limit < 0:
            raise ValueError("Peak limit must be zero or positive.")
        if min_snr < 0:
            raise ValueError("Minimum SNR must be non-negative.")
        if not 0.0 <= dec_lo <= dec_hi <= 1.0:
            raise ValueError("Fractional-m/z bounds must satisfy 0 <= lower <= upper <= 1.")
        settings = {
            "mass_min": lower,
            "mass_max": upper,
            "gwindow": gwindow,
            "gsigma": gsigma,
            "d2window": d2window,
            "detection_mode": normalize_detection_mode_shared(self.detection_mode.get()),
            "boundary_mode": normalize_boundary_mode_shared(self.boundary_mode.get()),
            "num_peaks_limit": limit,
            "snr_filter_enabled": bool(self.snr_enabled.get()),
            "minimum_snr": min_snr,
            "decimal_filter_enabled": bool(self.decimal_enabled.get()),
            "decimal_lower_bound": dec_lo,
            "decimal_upper_bound": dec_hi,
            "consensus_tolerance_mz": tolerance,
            "consensus_min_region_support": min_regions,
            "consensus_min_image_support": min_images,
        }
        return settings

    def update_preview(self):
        old_xlim = self.ax.get_xlim() if self.ax.has_data() else None
        try:
            settings = self.current_settings()
            diagnostics: Dict[str, Any] = {}
            table, mzs, _ranges, stats, smoothed, metadata = detect_peaks_with_qc(
                self.raw_spectrum,
                self.mass_axis,
                [(settings["mass_min"], settings["mass_max"], settings["d2window"])],
                0,
                peak_range_settings=[settings],
                detector_diagnostics=diagnostics,
            )
            mask = (self.mass_axis >= settings["mass_min"]) & (self.mass_axis <= settings["mass_max"])
            x = self.mass_axis[mask]
            raw = self.raw_spectrum[mask]
            processed = np.asarray(smoothed, dtype=np.float64)[mask]
            # The ported viewer graph owns the raw TIC trace, the overview-free
            # main axes, hover readout and Y autoscaling. Detector overlays are
            # redrawn on top of the persistent trace each update.
            self.graph.set_spectrum(x, raw, centroid=False, title=f"Range {self.range_number}: detector preview")
            for artist in self._overlay_artists:
                try:
                    artist.remove()
                except Exception:
                    pass
            self._overlay_artists = []
            overlay, = self.ax.plot(x, processed, linewidth=1.0, color="tab:orange",
                                    label="Gaussian-smoothed spectrum (D2 input)")
            self._overlay_artists.append(overlay)
            if len(mzs):
                peak_y = np.interp(mzs, x, processed)
                self._overlay_artists.append(self.ax.scatter(mzs, peak_y, s=24, marker="o", color="tab:green", label=f"Detected centroids ({len(mzs)})", zorder=5))
                inside_all = np.zeros(x.shape, dtype=bool)
                for peak_row in np.asarray(table, dtype=np.float64):
                    begin_i = max(0, min(int(round(peak_row[0])), self.mass_axis.size - 1))
                    end_i = max(0, min(int(round(peak_row[1])), self.mass_axis.size - 1))
                    inside_all |= (x >= float(self.mass_axis[begin_i])) & (x <= float(self.mass_axis[end_i]))
                if inside_all.any():
                    fill_curve = processed
                    fill_label = "Integration span (smoothed curve)"
                    fill_floor = 0.0
                    if settings.get("boundary_mode") == "d2_hybrid_local_baseline":
                        fill_floor = np.full(x.shape, np.nan)
                        bin_indices = np.flatnonzero(mask)
                        for peak_row, stat in zip(table, stats):
                            inside = (bin_indices >= peak_row[0]) & (bin_indices <= peak_row[1])
                            fill_floor[inside] = stat["baseline_intercept"] + stat["baseline_slope"]*bin_indices[inside]
                        baseline_artist, = self.ax.plot(x,fill_floor,color="tab:gray",linestyle="--",label="Estimated local baseline")
                        self._overlay_artists.append(baseline_artist)
                        fill_curve = np.maximum(raw,fill_floor)
                        fill_label = "Baseline-corrected raw area"
                    self._overlay_artists.append(self.ax.fill_between(
                        x, fill_floor, fill_curve, where=inside_all, color="tab:orange", alpha=0.35,
                        linewidth=0, label=fill_label, zorder=1,
                    ))
            self.ax.grid(True, alpha=0.2)
            self.ax.legend(loc="upper right")
            # Keep the smoothed signal inside the visible-range autoscale.
            self.graph.extra_autoscale_arrays = [processed]
            if old_xlim is not None:
                # Preserve horizontal zoom when it still overlaps the selected range.
                if old_xlim[1] >= settings["mass_min"] and old_xlim[0] <= settings["mass_max"]:
                    self.ax.set_xlim(old_xlim)
                    if not self.auto_y_scale.get():
                        old_ylim = self.ax.get_ylim()
                        self.ax.set_ylim(old_ylim)
            if self.auto_y_scale.get():
                self.graph.autoscale_y()
            self.canvas.draw_idle()
            rejected = metadata.get("rejected", {})
            overlay_note = " Shading shows the integration bounds on the smoothed spectrum."
            if settings.get("boundary_mode") == "d2_hybrid_local_baseline":
                overlay_note = " Dashed line: estimated local baseline; shading: baseline-corrected raw area. Centroid positions remain from the original raw D2 zones."
            message = (
                f"Detected {len(mzs)} peak(s); excluded by SNR: {rejected.get('snr', 0)}, "
                f"fractional m/z: {rejected.get('decimal', 0)}.{overlay_note}"
            )
            if diagnostics.get("input_all_zero"):
                message += (" The spectrum is empty in this mass range: every count value is zero, "
                            "so no detector mode can find peaks here.")
            elif diagnostics.get("input_too_short"):
                message += " The selected mass range is too narrow to peak-pick (fewer than 5 points)."
            self.status.set(message)
        except Exception as exc:
            self.status.set(str(exc))

    def apply(self):
        try:
            settings = self.current_settings()
        except Exception as exc:
            messagebox.showerror("Peak detector tuning", str(exc), parent=self.window)
            return
        if self.on_apply is not None:
            self.on_apply(settings)
        self.window.destroy()


# Descriptive alias for code that does not need the historical class name.
DetectorTuningWindow = SpectrumPreparationWindow
