"""Main application class; behavior is composed from focused mixin modules."""
import csv
import json
import math
import os
import tkinter as tk
from dataclasses import asdict
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib import colormaps
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

from .constants import APP_TITLE, FILE_FORMAT_NAME, SESSION_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar

from .hdf5_data import CanonicalHDF5
from .ui import UIMixin
from .navigation import NavigationMixin
from .roi import ROIMixin
from .optical import OpticalMixin
from .layers import LayersMixin
from .peaks import PeaksMixin
from .overlay import OverlayMixin
from .settings import SettingsMixin, load_global_settings, save_global_settings, normalize_view_settings, settings_config_path, apply_tk_theme, theme_palette
from .exports import ExportMixin
from .batch import BatchMixin
from .undo import UndoRedoMixin
from .database import DatabaseMixin, LIPIDMAPS_ADDUCTS
from .imzml_export import ImzMLExportMixin
from .measurements import MeasurementMixin
from .landmarks import LandmarkRegistrationMixin
from .publication import PublicationExportMixin
from .compare import CompareMixin
from .external_processing import ExternalProcessingMixin
from .about import AboutMixin
from .library import LibraryMixin
from .workspace_recovery import WorkspaceRecoveryMixin
from .shortcuts import ShortcutMixin
from .analysis_ui import AnalysisMixin
from .plot_controls import PlotControlsMixin
from .responsive import ScrollPanel, FlowFrame, fit_dialog
from .workspace_tabs import WorkspaceNotebook
from .plot_clipboard import PlotClipboardMixin


class ExperimentView(PlotClipboardMixin, AnalysisMixin, PlotControlsMixin, UIMixin, NavigationMixin, ROIMixin, OpticalMixin, LayersMixin, OverlayMixin,
                     SettingsMixin, PeaksMixin, DatabaseMixin, ImzMLExportMixin,
                     MeasurementMixin, LandmarkRegistrationMixin, PublicationExportMixin,
                     ExternalProcessingMixin, UndoRedoMixin, ExportMixin, BatchMixin, ttk.Frame):
    """One independently stateful Common HDF5 experiment inside the workspace."""
    def __init__(self, master, on_file_loaded=None, global_settings=None):
        super().__init__(master)
        self._on_file_loaded = on_file_loaded
        self._global_settings = normalize_view_settings(global_settings)

        self.data: Optional[CanonicalHDF5] = None
        self.current_file = ""
        self.current_layer = 0
        self.last_ion_image: Optional[np.ndarray] = None
        self.last_image_title = "Ion image"
        self.last_image_context = {"type": "Ion image"}
        self.current_ion: Optional[IonEntry] = None
        # ``ion_history`` is retained internally/session-wise for backward
        # compatibility; the user-facing feature is now called Overlay.
        self.ion_history: List[IonEntry] = []
        self._overlay_active = False
        self._last_overlay_indices: List[int] = []
        self._overlay_refresh_after = None
        self._updating_overlay_controls = False
        self.rois: List[ROI] = []
        self.active_roi = -1
        self.dragging_brush = False
        self.rectangle_start: Optional[Tuple[int, int]] = None
        self.rectangle_artist: Optional[Rectangle] = None
        self.rectangle_erase = False
        self._busy = False
        self._updating_roi_list = False
        self._updating_layer_list = False
        self._layer_analysis_results = []
        self._layer_analysis_roi_map: Dict[str, int] = {}

        # Spectrum navigation state
        self.view_history: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        self.view_history_index = -1
        self._spectrum_pan = None
        self._overview_drag = False
        self._overview_drag_mode = None
        self._magnifier_active = False
        self._peak_label_artists: List = []
        self._roi_peak_label_artists: List = []
        self._shift_down = False
        self.peak_annotations: Dict[str, str] = {}
        self.peak_metadata: Dict[str, Dict[str, object]] = {}
        self.selected_peaks: List[SelectedPeak] = []
        self._roi_spectra_by_name: Dict[str, np.ndarray] = {}
        self._roi_difference_spectrum: Optional[np.ndarray] = None

        # Optical-image overlay / registration state
        self.optical_path = ""
        self.optical_source: Optional[np.ndarray] = None
        self._optical_drag = None
        self._image_pan = None

        # Vars
        self.mz_var = tk.StringVar(value="100.0")
        self.window_var = tk.StringVar(value="0.01")
        self.unit_var = tk.StringVar(value="m/z")
        self.layer_var = tk.StringVar()
        self.layer_analysis_roi_var = tk.StringVar(value="")
        self.layer_analysis_summary_var = tk.StringVar(value="Select peaks, choose an ROI, then extract peak areas across all layers.")
        self.select_mode_var = tk.StringVar(value="Brush")
        self.brush_size_var = tk.IntVar(value=1)
        self.aggregate_var = tk.StringVar(value="Average")
        self.log_var = tk.BooleanVar(value=False)
        self.auto_y_var = tk.BooleanVar(value=True)
        self.roi_auto_y_var = tk.BooleanVar(value=True)
        self.roi_opacity_var = tk.DoubleVar(value=0.42)
        self.normalization_var = tk.StringVar(value="Raw")
        self.ref_mz_var = tk.StringVar(value="100.0")
        self.ref_window_var = tk.StringVar(value="0.01")
        self.img_scale_var = tk.StringVar(value="Linear")
        self.cmap_var = tk.StringVar(value="viridis")
        self.low_pct_var = tk.DoubleVar(value=1.0)
        self.high_pct_var = tk.DoubleVar(value=99.0)
        self.manual_limits_var = tk.BooleanVar(value=False)
        self.hot_pixel_var = tk.StringVar(value="Off")
        self.vmin_var = tk.StringVar(value="0")
        self.vmax_var = tk.StringVar(value="1")
        self.spatial_crop_vars = [tk.StringVar(value="0") for _ in range(4)]
        self.crop_min_var = tk.StringVar(value="")
        self.crop_max_var = tk.StringVar(value="")
        self.peak_filter_var = tk.StringVar(value="")
        self.peak_intensity_source_var = tk.StringVar(value="TIC")
        self.jump_span_var = tk.StringVar(value="1.0")
        self.optical_visible_var = tk.BooleanVar(value=True)
        self.optical_edit_var = tk.BooleanVar(value=False)
        self.optical_mouse_mode_var = tk.StringVar(value="Move")
        self.optical_opacity_var = tk.DoubleVar(value=0.45)
        self.optical_x_var = tk.DoubleVar(value=-0.5)
        self.optical_y_var = tk.DoubleVar(value=-0.5)
        self.optical_w_var = tk.DoubleVar(value=1.0)
        self.optical_h_var = tk.DoubleVar(value=1.0)
        self.optical_rotation_var = tk.DoubleVar(value=0.0)
        self.optical_crop_left_var = tk.DoubleVar(value=0.0)
        self.optical_crop_right_var = tk.DoubleVar(value=0.0)
        self.optical_crop_top_var = tk.DoubleVar(value=0.0)
        self.optical_crop_bottom_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value=f"Open a {FILE_FORMAT_NAME} file.")
        self.info_var = tk.StringVar(value="No file loaded")
        self.operator_var = tk.StringVar(value="")
        self.sample_var = tk.StringVar(value="")
        self.sample_condition_var = tk.StringVar(value="")
        self.measurement_mode_var = tk.StringVar(value="None")
        self.show_scale_bar_var = tk.BooleanVar(value=False)
        self.scale_bar_um_var = tk.StringVar(value="")
        # Identification settings. The legacy online_database_var is retained for
        # session/backward compatibility, while the Identification tab can query
        # several sources in one operation.
        self.online_database_var = tk.StringVar(value="LIPID MAPS")
        self.lipidmaps_adduct_var = tk.StringVar(value="M+H")
        self.lipidmaps_ppm_var = tk.DoubleVar(value=5.0)
        self.identify_lipidmaps_var = tk.BooleanVar(value=True)
        self.identify_pubchem_var = tk.BooleanVar(value=False)
        self.identify_local_var = tk.BooleanVar(value=True)
        self.identify_name_filter_var = tk.StringVar(value="")
        self.identify_formula_filter_var = tk.StringVar(value="")
        self.identify_max_results_var = tk.IntVar(value=50)
        self.identification_status_var = tk.StringVar(value="Click a peak in a spectrum or select one in Peaks, then press Identify.")
        self._identification_results = []

        # Viewer settings are application-wide and copied into each experiment.
        gs = self._global_settings
        self.mz_decimals_var = tk.IntVar(value=gs["mz_decimals"])
        self.graph_font_size_var = tk.IntVar(value=gs["graph_font_size"])
        self.dark_mode_var = tk.BooleanVar(value=gs.get("dark_mode", False))
        self.centroid_line_width_var = tk.DoubleVar(value=gs.get("centroid_line_width", 0.55))
        self.title_show_type_var = tk.BooleanVar(value=gs["title_show_type"])
        self.title_show_mz_var = tk.BooleanVar(value=gs["title_show_mz"])
        self.title_show_window_var = tk.BooleanVar(value=gs["title_show_window"])
        self.title_show_layer_var = tk.BooleanVar(value=gs["title_show_layer"])
        self.title_show_normalization_var = tk.BooleanVar(value=gs["title_show_normalization"])
        self.title_show_experiment_var = tk.BooleanVar(value=gs["title_show_experiment"])
        self.ion_image_include_pixel_dimensions_var = tk.BooleanVar(value=gs.get("ion_image_include_pixel_dimensions", True))

        # Overlay controls apply to the selected overlay ion(s).
        self.overlay_intensity_var = tk.DoubleVar(value=1.0)
        self.overlay_low_var = tk.DoubleVar(value=0.0)
        self.overlay_high_var = tk.DoubleVar(value=100.0)

        # Batch-processing state. Batch settings are taken from this experiment.
        self.batch_files: List[str] = []
        self.batch_output_dir_var = tk.StringVar(value="")
        self.batch_export_peak_areas_var = tk.BooleanVar(value=True)
        self.batch_export_total_spectra_var = tk.BooleanVar(value=False)
        self.batch_export_roi_spectra_var = tk.BooleanVar(value=False)
        self.batch_export_ion_images_var = tk.BooleanVar(value=False)
        self.batch_roi_var = tk.StringVar(value="Whole image")
        self.batch_status_var = tk.StringVar(value="Select HDF5 files to process.")

        self._init_undo_redo()
        self._init_measurements()
        self._init_landmarks()
        self._build_ui()
        self._init_artists()
        self.apply_view_settings()
        self._bind_events()

    def set_busy(self, busy: bool, message: Optional[str] = None):
        self._busy = busy
        if busy:
            self._cancel_requested = False
        try: self.configure(cursor="watch" if busy else "")
        except tk.TclError: pass
        if message: self.status_var.set(message)
        if hasattr(self, "stop_button"):
            try: self.stop_button.state(["!disabled"] if busy else ["disabled"])
            except Exception: pass
        self.update_idletasks()

    def request_stop(self):
        """Request cooperative cancellation of the current long-running process."""
        if getattr(self, "_busy", False):
            self._cancel_requested = True
            self.status_var.set("Stopping after the current processing step…")
            self.update_idletasks()

    def _check_cancelled(self):
        self.update_idletasks()
        if getattr(self, "_cancel_requested", False):
            raise InterruptedError("Process stopped by user.")

    def _choose_representation(self, path: str, representations: Sequence[str]) -> Optional[str]:
        """Prompt explicitly when a file contains both profile and centroid data."""
        reps = set(representations)
        if len(reps) <= 1:
            return next(iter(reps), None)
        result = {"value": None}
        win = tk.Toplevel(self)
        win.title("Choose spectral data to import")
        win.transient(self.winfo_toplevel()); win.resizable(False, False)
        body = ttk.Frame(win, padding=16); body.pack(fill=tk.BOTH, expand=True)
        ttk.Label(body, text="This HDF5 file contains both centroided and continuous/profile spectra.", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Label(body, text="Choose which representation to import. Centroided data is recommended and is loaded into RAM for fast analysis.", wraplength=560, justify="left").pack(anchor="w", pady=(6, 14))
        def choose(value):
            result["value"] = value
            win.destroy()
        ttk.Button(body, text="Load centroided data (recommended)", command=lambda: choose("centroid")).pack(fill=tk.X, pady=3)
        ttk.Button(body, text="Load continuous/profile data", command=lambda: choose("continuous")).pack(fill=tk.X, pady=3)
        ttk.Button(body, text="Cancel opening file", command=lambda: choose(None)).pack(fill=tk.X, pady=(12, 0))
        win.protocol("WM_DELETE_WINDOW", lambda: choose(None))
        win.update_idletasks()
        x = self.winfo_rootx() + max(0, (self.winfo_width() - win.winfo_width()) // 2)
        y = self.winfo_rooty() + max(0, (self.winfo_height() - win.winfo_height()) // 3)
        win.geometry(f"+{x}+{y}")
        win.grab_set(); win.focus_force(); self.wait_window(win)
        return result["value"]

    def open_file(self):
        path = filedialog.askopenfilename(title=f"Open {FILE_FORMAT_NAME}", filetypes=[("HDF5 files", "*.h5 *.hdf5 *.hdf"), ("All files", "*.*")])
        if path: self.load_file(path)

    def load_file(self, path: str, representation_override=None):
        try:
            representations = CanonicalHDF5.detect_representations(path)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not inspect file:\n\n{exc}"); return
        representation = representation_override if representation_override in representations else self._choose_representation(path, representations)
        if representation is None:
            if representations:
                self.status_var.set("File opening cancelled.")
                return False
            # Let the canonical reader produce the detailed schema error below.
        mode_message = "centroid data will be loaded into RAM" if representation == "centroid" else "continuous/profile data will remain disk-backed"
        self.set_busy(True, f"Opening HDF5 ({mode_message})…")
        try:
            self.data = CanonicalHDF5(path, representation=representation); self.current_file = path; self.current_layer = 0
            self._dp_reset_results_for_new_experiment()
            self._reset_main_analysis()
            self.close_spatial_crop_dialog()
            self.close_optical_crop_dialog()
            self.rois = []; self.active_roi = -1; self.ion_history = []; self.current_ion = None; self.peak_annotations = {}; self.peak_metadata = {}; self.selected_peaks = []; self._roi_spectra_by_name = {}; self._roi_difference_spectrum = None
            self.measurements = []; self.landmarks_ims = []; self.landmarks_optical = []; self._landmark_capture = ""; self._measurement_pending = []
            self._clear_roi_spectrum_display()
            self._overlay_active = False; self._last_overlay_indices = []
            self.optical_source=None; self.optical_path=""; self.optical_artist.set_visible(False)
            self._layer_analysis_results = []
            self.layer_combo["values"] = self.data.layers; self.layer_var.set(self.data.layers[0])
            self._refresh_layer_tree()
            self._configure_image_coordinate_axes()
            memory_note = ""
            if self.data.kind == "centroid":
                gib = self.data.centroid_ram_bytes / (1024 ** 3)
                memory_note = f" | RAM {gib:.2f} GiB"
            self.info_var.set(f"{os.path.basename(path)} | {self.data.representation} | {self.data.storage_layout_label} | {self.data.xpixels}×{self.data.ypixels} px | {len(self.data.layers)} layer(s) | {self.data.mz.size:,} m/z{memory_note}")
            self._set_default_identification_adduct()
            y = self.data.total_spectrum(0); mz0 = float(self.data.mz[int(np.nanargmax(y))]); self.mz_var.set(self._format_mz(mz0)); self.ref_mz_var.set(self._format_mz(mz0))
            if self.data.representation == "centroid": self.window_var.set("0")
            else:
                spacing = float(np.median(np.diff(self.data.mz))) if self.data.mz.size > 1 else 0.01; self.window_var.set(f"{max(spacing/2,1e-6):.6g}")
            self.ref_window_var.set(self.window_var.get()); self.crop_min_var.set(self._format_mz(self.data.mz[0])); self.crop_max_var.set(self._format_mz(self.data.mz[-1]))
            for var,value in zip(self.spatial_crop_vars,(0,self.data.xpixels-1,0,self.data.ypixels-1)):var.set(str(value))
            self.new_roi(name="ROI 1", redraw=False)
            self._refresh_layer_analysis_roi_choices()
            self._refresh_measurements(); self._refresh_landmark_tree(); self.clear_undo_history()
            self._update_total_spectrum(reset_limits=True); self.refresh_peak_list(); self.update_ion_image(); self._load_editable_metadata_vars(); self._update_metadata(); self._refresh_roi_tree(); self._refresh_ion_list(); self._clear_layer_analysis_results()
            self.status_var.set("Ready. Click a peak to image it; Shift-click a peak to add it to the CSV export list.")
            self._refresh_batch_roi_choices()
            if self._on_file_loaded is not None:
                try:
                    self._on_file_loaded(self)
                except Exception:
                    pass
            return True
        except Exception as exc:
            self.data = None; messagebox.showerror(APP_TITLE, f"Could not open file:\n\n{exc}"); self.status_var.set("Failed to open file.")
            return False
        finally: self.set_busy(False)

    def _set_default_identification_adduct(self):
        polarity = str(self.data.metadata.get("polarity", self.data.metadata.get("Polarity", ""))).strip().lower()
        if polarity.startswith("neg") or polarity in {"-", "-1", "negative"}:
            self.lipidmaps_adduct_var.set("M-H")
        elif polarity.startswith("pos") or polarity in {"+", "1", "positive"}:
            self.lipidmaps_adduct_var.set("M+H")

    def _current_total_spectrum(self) -> np.ndarray:
        """Spectrum shown in the main/overview plots for the active normalization."""
        if not self.data:
            return np.zeros(0, dtype=np.float64)
        try:
            norm = self._normalization_args()
            return self.data.normalized_total_spectrum(self.current_layer, *norm)
        except ValueError:
            # Keep navigation usable while a partially edited reference field is
            # temporarily invalid; the explicit normalization-change handler will
            # report the validation error to the user.
            return self.data.total_spectrum(self.current_layer)

    def _normalization_changed(self, _event=None):
        """Apply normalization consistently to image, global spectrum and ROIs."""
        if not self.data or self._busy:
            return
        try:
            self._normalization_args()
        except ValueError as exc:
            messagebox.showwarning(APP_TITLE, str(exc))
            return
        self.set_busy(True, "Applying intensity normalization to image and spectra…")
        try:
            self._update_total_spectrum(reset_limits=False)
            self.refresh_peak_list()
            if self.last_image_context.get('type')=='TIC image':self.show_tic_image()
            else:self.update_ion_image()
            self._update_roi_spectra()
            self._refresh_selected_peak_tree()
            self._clear_layer_analysis_results()
        finally:
            self.set_busy(False)

    def _aggregation_changed(self):
        self._update_roi_spectra()
        self._clear_layer_analysis_results()

    def _update_total_spectrum(self, reset_limits=False):
        if not self.data: return
        y = self._current_total_spectrum()
        self.total_line.set_data(self.data.mz, y); self.overview_line.set_data(self.data.mz, y)
        centroid = self.data.representation == "centroid"
        if centroid:
            seg = _stick_segments(self.data.mz, y)
            self.total_sticks.set_segments(seg); self.total_sticks.set_visible(True); self.total_line.set_visible(False)
            self.overview_sticks.set_segments(seg); self.overview_sticks.set_visible(True); self.overview_line.set_visible(False)
        else:
            self.total_sticks.set_visible(False); self.total_line.set_visible(True)
            self.overview_sticks.set_visible(False); self.overview_line.set_visible(True)
        norm_name = self.normalization_var.get()
        self.ax_total.set_title(f"Layer {self.data.layer_label(self.current_layer)} total spectrum — {norm_name}")
        ylabel = "Intensity" if norm_name == "Raw" else f"Normalized intensity ({norm_name})"
        self.ax_total.set_ylabel(ylabel); self.ax_roi.set_ylabel(ylabel)
        self.ax_overview.set_xlim(float(self.data.mz[0]), float(self.data.mz[-1])); self.ax_overview.relim(); self.ax_overview.autoscale_view(scalex=False, scaley=True)
        if reset_limits:
            self.ax_total.set_xlim(float(self.data.mz[0]), float(self.data.mz[-1]))
            if self.auto_y_var.get(): self._autoscale_total_y()
            else: self.ax_total.relim(); self.ax_total.autoscale_view(scalex=False, scaley=True)
            self._reset_view_history()
        self.refresh_spectrum_style(draw=False); self._update_mz_marker(); self._update_overview_viewport(); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle()

    def _parse_ion(self) -> Tuple[float, float, str]:
        mz = _safe_float(self.mz_var.get(), "m/z"); width = _safe_float(self.window_var.get(), "window")
        if width < 0: raise ValueError("Window must be non-negative.")
        return mz, width, self.unit_var.get()

    def _normalization_args(self):
        mode = self.normalization_var.get(); ref_mz = _safe_float(self.ref_mz_var.get(), "reference m/z"); ref_w = _safe_float(self.ref_window_var.get(), "reference window")
        return mode, ref_mz, max(0.0, ref_w), self.unit_var.get()

    def update_ion_image(self):
        if not self.data: return
        try: center, width, unit = self._parse_ion(); norm = self._normalization_args()
        except ValueError as exc: messagebox.showwarning(APP_TITLE, str(exc)); return
        self.set_busy(True, "Reading ion image…")
        try:
            idx = self.data.mz_indices_for_window(center, width, unit)
            image = self.data.ion_image(self.current_layer, idx, *norm)
            self.current_ion = IonEntry(center, width, unit)
            selected = self.data.mz[idx]
            desc = f"m/z {self._format_mz(center)} ± {width:g} {unit} | {idx.size} point(s)"
            if selected.size: desc += f" [{self._format_mz(selected.min())}–{self._format_mz(selected.max())}]"
            if norm[0] != "Raw": desc += f" | {norm[0]} normalized"
            context = {"type": "Ion image", "mz": center, "window": width, "unit": unit}
            self._set_image(image, self._image_title_from_context(context), context=context); self._update_mz_marker(); self.spec_canvas.draw_idle(); self.status_var.set(desc)
        except Exception as exc: messagebox.showerror(APP_TITLE, f"Could not create ion image:\n\n{exc}")
        finally: self.set_busy(False)

    def show_tic_image(self):
        if not self.data: return
        self.set_busy(True, "Reading TIC image…")
        try:
            context = {"type": "TIC image"}
            mode,ref_mz,ref_width,ref_unit=self._normalization_args()
            image=np.asarray(self.data.tic_vector(self.current_layer),dtype=np.float64).reshape(
                self.data.ypixels,self.data.xpixels).copy()
            if mode!='Raw':
                denom=self.data.normalization_vector(self.current_layer,mode,ref_mz,ref_width,ref_unit).reshape(image.shape)
                image=np.divide(image,denom,out=np.zeros_like(image),where=denom>0)
            title=self._image_title_from_context(context)
            self._set_image(image,title,context=context)
        except Exception as exc: messagebox.showerror(APP_TITLE, f"Could not create TIC image:\n\n{exc}")
        finally: self.set_busy(False)

    def _display_image_data(self, image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image, dtype=np.float64).copy()
        hp = self.hot_pixel_var.get()
        if hp != "Off" and arr.ndim == 2:
            try:
                pct = float(hp.split("%")[0])
                finite = arr[np.isfinite(arr)]
                if finite.size:
                    cap = np.percentile(finite, pct); arr = np.minimum(arr, cap)
            except Exception:
                pass
        mode = self.img_scale_var.get()
        if mode == "Sqrt": return np.sqrt(np.clip(arr, 0, None))
        if mode == "Log": return np.log1p(np.clip(arr, 0, None))
        return arr

    def _display_limits(self, shown: np.ndarray) -> Tuple[float, float]:
        vals = shown[np.isfinite(shown)]
        if not vals.size: return 0.0, 1.0
        if self.manual_limits_var.get():
            vmin = _safe_float(self.vmin_var.get(), "display minimum"); vmax = _safe_float(self.vmax_var.get(), "display maximum")
        else:
            lo = min(max(float(self.low_pct_var.get()), 0), 100); hi = min(max(float(self.high_pct_var.get()), 0), 100)
            if hi <= lo: hi = min(100, lo + 0.5)
            vmin, vmax = np.percentile(vals, [lo, hi])
        if not np.isfinite(vmin): vmin = float(np.nanmin(vals))
        if not np.isfinite(vmax): vmax = float(np.nanmax(vals))
        if vmax <= vmin: vmax = vmin + (abs(vmin)*1e-9 + 1e-12)
        return float(vmin), float(vmax)

    def _set_image(self, image: np.ndarray, title: str, context=None):
        self._overlay_active = False
        self.last_ion_image = np.asarray(image); self.last_image_context = context or {"type": title}; self.last_image_title = title
        shown = self._display_image_data(self.last_ion_image); vmin, vmax = self._display_limits(shown)
        self.ion_artist.set_data(shown); self.ion_artist.set_cmap(self.cmap_var.get()); self.ion_artist.set_clim(vmin, vmax)
        self.colorbar.ax.set_visible(True); self.colorbar.update_normal(self.ion_artist)
        self.ion_artist.set_extent((-0.5, shown.shape[1]-0.5, shown.shape[0]-0.5, -0.5))
        self.ax_img.set_aspect("equal", adjustable="box")
        self.ax_img.set_xlim(-0.5, shown.shape[1]-0.5); self.ax_img.set_ylim(shown.shape[0]-0.5, -0.5); self.ax_img.set_title(title)
        self._fit_image_title()
        self._update_roi_overlays(); self.update_optical_overlay(); self._update_scale_bar(); self._dp_refresh_image_overlay(); self.ax_img.set_aspect("equal", adjustable="box"); self.img_canvas.draw_idle()

    def _manual_limits_entry_changed(self, _event=None):
        """Apply edited manual intensity limits immediately when manual mode is on."""
        if not self.manual_limits_var.get() or self.last_ion_image is None:
            return
        try:
            _safe_float(self.vmin_var.get(), "display minimum")
            _safe_float(self.vmax_var.get(), "display maximum")
        except ValueError:
            return
        self.refresh_image_display()

    def refresh_image_display(self):
        if getattr(self, "_overlay_active", False):
            self.display_overlay()
        elif self.last_ion_image is not None:
            title = self._image_title_from_context(getattr(self, "last_image_context", None))
            self._set_image(self.last_ion_image, title, context=getattr(self, "last_image_context", None))



class ViewerApp(ShortcutMixin, CompareMixin, LibraryMixin, AboutMixin, WorkspaceRecoveryMixin, tk.Tk):
    """Multi-experiment workspace. Each outer tab owns an independent ExperimentView."""
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1700,sw-60)}x{min(1020,sh-110)}+20+20")
        self.minsize(min(780,sw-80), min(520,sh-120))
        self.bind_all('<Map>', fit_dialog, add='+')
        self.global_view_settings = load_global_settings()
        apply_tk_theme(self, self.global_view_settings.get("dark_mode", False))

        top = FlowFrame(self, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(top, text="Open experiment(s)…", command=self.open_experiments).pack(side=tk.LEFT)
        ttk.Button(top, text="Close experiment", command=self.close_current_experiment).pack(side=tk.LEFT, padx=(5, 0))
        self.experiment_notebook = WorkspaceNotebook(self,top)
        self.experiment_notebook.pack(fill=tk.BOTH, expand=True)
        self._experiments: List[ExperimentView] = []
        self._build_compare_tab()
        self.experiment_notebook.add(self.compare_tab, text="Compare",workspace=True)
        # Keep Library | Settings | About adjacent at workspace level.
        self._build_library_tab()
        self.experiment_notebook.add(self.library_tab, text="Library",workspace=True)
        self._build_settings_tab()
        self.experiment_notebook.add(self.settings_tab, text="Settings",workspace=True)
        self._build_about_tab()
        self.experiment_notebook.add(self.about_tab, text="About",workspace=True)
        self._show_welcome_if_empty()
        self.refresh_shortcut_actions()
        self._apply_workspace_theme()
        self._init_recovery()

    def _show_welcome_if_empty(self):
        if self._experiments:
            return
        self._welcome = ttk.Frame(self.experiment_notebook, padding=24)
        ttk.Label(self._welcome, text="No experiments open", font=("TkDefaultFont", 14, "bold")).pack(pady=(50, 8))
        ttk.Label(self._welcome, text=f"Click ‘Open experiment(s)…’ to select one or more {FILE_FORMAT_NAME} files. Each file opens in its own experiment tab.").pack()
        ttk.Button(self._welcome, text="Open experiment(s)…", command=self.open_experiments).pack(pady=16)
        self.experiment_notebook.insert(0, self._welcome, text="Welcome")
        self.experiment_notebook.select(self._welcome)

    def _remove_welcome(self):
        if hasattr(self, "_welcome") and self._welcome.winfo_exists():
            try:
                self.experiment_notebook.forget(self._welcome)
            except tk.TclError:
                pass
            self._welcome.destroy()
            del self._welcome

    def _tab_title_for(self, view):
        if not view.current_file:
            return "Experiment"
        return os.path.basename(view.current_file)

    def _experiment_loaded(self, view):
        try:
            self.experiment_notebook.tab(view, text=self._tab_title_for(view))
        except tk.TclError:
            pass
        self.refresh_compare_experiments()

    def add_experiment(self, path=None):
        self._remove_welcome()
        view = ExperimentView(self.experiment_notebook, on_file_loaded=self._experiment_loaded, global_settings=self.global_view_settings)
        self._experiments.append(view)
        compare_index = self.experiment_notebook.index(self.compare_tab)
        self.experiment_notebook.insert(compare_index, view, text="Experiment")
        self.experiment_notebook.select(view)
        self.refresh_shortcut_actions()
        if path:
            ok = view.load_file(path)
            if not ok:
                self.experiment_notebook.forget(view)
                view.destroy()
                self._experiments.remove(view)
                self._show_welcome_if_empty()
                return None
        return view

    def open_experiments(self):
        paths = filedialog.askopenfilenames(
            parent=self, title=f"Select {FILE_FORMAT_NAME} experiments",
            filetypes=[("HDF5 files", "*.h5 *.H5 *.hdf5 *.HDF5 *.hdf *.HDF"), ("All files", "*.*")],
        )
        for path in paths:
            self.add_experiment(path)

    def load_file(self, path: str):
        """Backward-compatible launcher API: open the file as a new experiment tab."""
        return self.add_experiment(path)

    def current_experiment(self):
        selected = self.experiment_notebook.select()
        for view in self._experiments:
            if str(view) == selected:
                return view
        return None

    def _undo_current_experiment(self, _event=None):
        view = self.current_experiment()
        if view is None:
            return None
        return view.undo()

    def _redo_current_experiment(self, _event=None):
        view = self.current_experiment()
        if view is None:
            return None
        return view.redo()

    def _build_settings_tab(self):
        """Build the persistent application-wide Settings workspace tab."""
        current = normalize_view_settings(self.global_view_settings)
        self.settings_tab = ttk.Frame(self.experiment_notebook, padding=16)
        scroll = ScrollPanel(self.settings_tab); scroll.pack(fill=tk.BOTH, expand=True)
        outer = scroll.inner
        ttk.Label(outer, text="Global viewer settings", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        ttk.Label(outer, text="These settings apply to every open experiment and are reused when the program is started again.", wraplength=920, justify="left").pack(anchor="w", pady=(2,10))
        self.ws_mz_dec_var = tk.IntVar(value=current["mz_decimals"])
        self.ws_font_sz_var = tk.IntVar(value=current["graph_font_size"])
        self.ws_ui_scale_var = tk.IntVar(value=current['ui_scale_percent'])
        self.ws_analysis_memory_var=tk.StringVar(value=str(current['analysis_memory_mib']))
        self.ws_dark_mode_var = tk.BooleanVar(value=current.get("dark_mode", False))
        self.ws_centroid_width_var = tk.DoubleVar(value=current.get("centroid_line_width", 0.55))
        self.ws_pub_dpi_var = tk.IntVar(value=current.get("publication_dpi", 600))
        flag_keys = (
            "title_show_type", "title_show_mz", "title_show_window", "title_show_layer",
            "title_show_normalization", "title_show_experiment",
            "publication_include_title", "publication_include_axes", "publication_include_colorbar", "publication_include_scale_bar",
            "publication_include_annotations", "ion_image_include_pixel_dimensions",
        )
        self.ws_setting_flags = {k: tk.BooleanVar(value=current[k]) for k in flag_keys}
        disp = ttk.LabelFrame(outer, text="Display", padding=10); disp.pack(fill=tk.X)
        ttk.Checkbutton(disp, text="Dark mode", variable=self.ws_dark_mode_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(disp, text="m/z decimal places:").grid(row=1, column=0, sticky="w", pady=(7,0))
        ttk.Spinbox(disp, from_=1, to=10, textvariable=self.ws_mz_dec_var, width=6).grid(row=1, column=1, padx=(8,0), pady=(7,0), sticky="w")
        ttk.Label(disp, text="Graph font size:").grid(row=2, column=0, sticky="w", pady=(7,0))
        ttk.Spinbox(disp, from_=6, to=24, textvariable=self.ws_font_sz_var, width=6).grid(row=2, column=1, padx=(8,0), pady=(7,0), sticky="w")
        ttk.Label(disp, text="Centroid peak line thickness:").grid(row=3, column=0, sticky="w", pady=(7,0))
        ttk.Spinbox(disp, from_=0.1, to=5.0, increment=0.05, textvariable=self.ws_centroid_width_var, width=7).grid(row=3, column=1, padx=(8,0), pady=(7,0), sticky="w")
        ttk.Label(disp,text='Interface scale (% of system DPI):').grid(row=4,column=0,sticky='w',pady=(7,0))
        ttk.Spinbox(disp,from_=80,to=160,increment=10,textvariable=self.ws_ui_scale_var,width=7).grid(row=4,column=1,sticky='w',padx=(8,0),pady=(7,0))
        analysis=ttk.LabelFrame(outer,text='Data analysis',padding=10);analysis.pack(fill=tk.X,pady=(10,0))
        ttk.Label(analysis,text='Estimated working memory allowance (MiB):').grid(row=0,column=0,sticky='w')
        ttk.Entry(analysis,textvariable=self.ws_analysis_memory_var,width=12).grid(row=0,column=1,padx=8,sticky='w')
        ttk.Label(analysis,text='Applies to new runs in every experiment. This is a dense-memory estimate, not a process memory cap.',wraplength=650).grid(row=1,column=0,columnspan=2,sticky='w',pady=(6,0))
        title = ttk.LabelFrame(outer, text="Ion-image title contents", padding=10); title.pack(fill=tk.X, pady=(10,0))
        labels = [("Image type", "title_show_type"), ("m/z or overlay ion list", "title_show_mz"),
                  ("Integration window", "title_show_window"), ("Viewed layer", "title_show_layer"),
                  ("Normalization", "title_show_normalization"), ("Experiment file name", "title_show_experiment")]
        for row, (label, key) in enumerate(labels):
            ttk.Checkbutton(title, text=label, variable=self.ws_setting_flags[key]).grid(row=row, column=0, sticky="w", pady=2)
        pub = ttk.LabelFrame(outer, text="Publication export", padding=10); pub.pack(fill=tk.X, pady=(10,0))
        ttk.Label(pub, text="DPI:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(pub, from_=72, to=2400, textvariable=self.ws_pub_dpi_var, width=7).grid(row=0, column=1, sticky="w", padx=(8,0))
        for row, (label, key) in enumerate((("Include title", "publication_include_title"), ("Include axes", "publication_include_axes"), ("Include colorbar", "publication_include_colorbar"), ("Include scale bar", "publication_include_scale_bar"), ("Include spectrum annotations", "publication_include_annotations"), ("Include pixel dimensions on ion image", "ion_image_include_pixel_dimensions")), start=1):
            ttk.Checkbutton(pub, text=label, variable=self.ws_setting_flags[key]).grid(row=row, column=0, columnspan=2, sticky="w", pady=1)
        ttk.Label(outer, text=f"Saved globally in: {settings_config_path()}", wraplength=920).pack(anchor="w", pady=(10,0))
        buttons = ttk.Frame(outer); buttons.pack(fill=tk.X, pady=(12,0))
        ttk.Button(buttons, text="Apply and save settings", command=self._apply_settings_tab).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Reload saved settings", command=self._reload_settings_tab).pack(side=tk.LEFT, padx=(5,0))
        self._build_keyboard_shortcuts_section(outer)

    def _settings_tab_values(self):
        values = dict(self.global_view_settings)
        values.update({
            "mz_decimals": self.ws_mz_dec_var.get(),
            "graph_font_size": self.ws_font_sz_var.get(),
            'ui_scale_percent': self.ws_ui_scale_var.get(),
            'analysis_memory_mib': float(self.ws_analysis_memory_var.get()),
            "dark_mode": self.ws_dark_mode_var.get(),
            "centroid_line_width": self.ws_centroid_width_var.get(),
            "publication_dpi": self.ws_pub_dpi_var.get(),
            "keyboard_shortcuts": dict(getattr(self, "_shortcut_mappings", values.get("keyboard_shortcuts", {}))),
        })
        values.update({k: v.get() for k, v in self.ws_setting_flags.items()})
        return normalize_view_settings(values)

    def _apply_workspace_theme(self):
        values = normalize_view_settings(self.global_view_settings)
        apply_tk_theme(self, values.get("dark_mode", False))
        self._apply_ui_scale(values['ui_scale_percent'])
        for view in list(self._experiments):
            view.apply_global_settings(values)
            if hasattr(view, "_configure_physical_axes"): view._configure_physical_axes()
        if hasattr(self, "apply_compare_theme"):
            self.apply_compare_theme()
        self.update_idletasks()

    def _apply_settings_tab(self):
        try:
            allowance=float(self.ws_analysis_memory_var.get())
            if not np.isfinite(allowance) or allowance<=0:raise ValueError('Analysis memory allowance must be positive and finite.')
            values = self._settings_tab_values()
        except (ValueError,tk.TclError) as exc:
            messagebox.showerror(APP_TITLE,str(exc),parent=self);return
        self.global_view_settings = values
        try:
            save_global_settings(values)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not save settings:\n\n{exc}", parent=self); return
        self._shortcut_mappings = dict(values.get("keyboard_shortcuts", {}))
        self._apply_workspace_theme()
        self.refresh_shortcut_actions()

    def _apply_ui_scale(self,percent):
        import tkinter.font as tkfont
        if not hasattr(self,'_system_tk_scaling'):
            self._system_tk_scaling=float(self.tk.call('tk','scaling'))
        self.tk.call('tk','scaling',self._system_tk_scaling*percent/100)
        # Refresh cached metrics of existing named fonts after a DPI change.
        for name in tkfont.names(self):
            font=tkfont.nametofont(name,root=self)
            font.configure(size=font.cget('size'))
        height=tkfont.nametofont('TkDefaultFont',root=self).metrics('linespace')+8
        ttk.Style(self).configure('Treeview',rowheight=height)
        ttk.Style(self).configure('Outline.Treeview',rowheight=height)
        def reflow(widget):
            if isinstance(widget,FlowFrame):widget._schedule()
            for child in widget.winfo_children():reflow(child)
        reflow(self)

    def _reload_settings_tab(self):
        values = load_global_settings(); self.global_view_settings = values
        self.ws_ui_scale_var.set(values['ui_scale_percent'])
        self.ws_analysis_memory_var.set(str(values['analysis_memory_mib']))
        self.ws_mz_dec_var.set(values["mz_decimals"]); self.ws_font_sz_var.set(values["graph_font_size"]); self.ws_dark_mode_var.set(values.get("dark_mode",False)); self.ws_centroid_width_var.set(values.get("centroid_line_width",0.55)); self.ws_pub_dpi_var.set(values.get("publication_dpi", 600))
        for key, var in self.ws_setting_flags.items(): var.set(bool(values[key]))
        self._shortcut_mappings = dict(values.get("keyboard_shortcuts", {}))
        self._apply_workspace_theme(); self.refresh_shortcut_actions()

    def open_global_settings(self):
        """Backward-compatible entry point: select the workspace Settings tab."""
        try:
            self.experiment_notebook.select(self.settings_tab)
        except Exception:
            pass

    def close_current_experiment(self):
        view = self.current_experiment()
        if view is None:
            return
        try:
            self.experiment_notebook.forget(view)
        except tk.TclError:
            pass
        if view in self._experiments:
            self._experiments.remove(view)
        try:
            view._stop_external_processing_for_shutdown()
        except Exception:
            pass
        view.destroy()
        self.refresh_compare_experiments()
        self.refresh_shortcut_actions()
        self._show_welcome_if_empty()
