from __future__ import annotations
"""Interactive SUMSPECTRA alignment window."""
import csv, math, copy
import matplotlib
import numpy as np
from scipy.stats import linregress
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from ..settings import LOCK_MASS_WARN_SLOPE_DEVIATION, LOCK_MASS_WARN_RESIDUAL_MZ
from ..alignment import (
    alignment_counts, alignment_mass_axis, delete_bins_shift_pad,
    determine_common_valid_slice, insert_bins_shift, valid_intensity,
)
from ..utils import array_sha256
from ..lockmass_matching import MIN_CORRELATION, AMBIGUITY_MARGIN, PEAK_POSITION_METHOD
from .spectrum_lod import SpectrumLOD

class SumSpectraAlignerWindow:
    """Alignment popup adapted from mass_spectrum_aligner v7.1 for in-memory SUMSPECTRA.

    The drawing, downsampling, zoom, pan, selection, and lock-mass logic mirrors the
    original aligner GUI, but the data are provided by the V3 converter instead of a
    CSV/XLSX file.
    """
    def __init__(
        self,
        root,
        mass_axis,
        data_matrix,
        spectrum_names,
        operations_by_spec,
        reference_spectrum_index=0,
        lock_search_window=0.3,
        on_apply_callback=None,
        on_reference_change_callback=None,
        original_data_matrix=None,
    ):
        self.root = root
        self.root.title("Mass Spectrum Aligner")
        self.root.geometry("2000x1000")
        self.on_apply_callback = on_apply_callback
        self.on_reference_change_callback = on_reference_change_callback

        self.mass_col_name = "m/z"
        self.mass = alignment_mass_axis(mass_axis)
        self.data = alignment_counts(data_matrix, order="F")
        self.unaligned_data = (
            np.asanyarray(original_data_matrix) if original_data_matrix is not None
            else (self.data.copy(order="F") if not any(operations_by_spec or []) else None)
        )
        self.display_lod = SpectrumLOD(self.mass, self.data)
        self.overlay_collection = None
        self.overlay_spec_indices = []
        self.spec_lines = {}
        self.spec_selection_artists = {}
        self._resize_jobs = {}
        self.spectrum_names = [str(s) for s in spectrum_names]
        self.n_rows, self.n_specs = self.data.shape
        self.reference_spectrum_index = max(0, min(int(reference_spectrum_index), max(0, self.n_specs - 1)))
        self.reference_var = tk.IntVar(value=self.reference_spectrum_index)
        self.operations_by_spec = [[dict(op) for op in ops] for ops in (operations_by_spec or [[] for _ in range(self.n_specs)])]
        if len(self.operations_by_spec) != self.n_specs:
            self.operations_by_spec = [[] for _ in range(self.n_specs)]
        # Snapshot the operations as they were when the window opened. Anything
        # that diverges from this snapshot is unapplied until "Use alignment
        # and close" pushes it back to the main window. The close protocol uses
        # it to warn before discarding work such as lock-mass alignment.
        self._baseline_operations = copy.deepcopy(self.operations_by_spec)
        self._baseline_reference_index = int(self.reference_spectrum_index)
        self._external_close_allowed = False

        self.undo_stack = []
        self.redo_stack = []
        self.deletion_log = []
        self.insertion_log = []
        self.selected_bin_indices = set()
        self.selected_bin_spectra = {}
        self.active_spec_idx = 0
        self.lock_mode = False
        self.lock_reference_peaks = []
        self.lock_peak_artists = []
        self.lock_search_window = float(lock_search_window)
        self.lock_search_window_var = tk.DoubleVar(value=self.lock_search_window)
        latest_lock = next(
            (op for ops in reversed(self.operations_by_spec) for op in reversed(ops) if op.get("type") == "lock_mass"),
            {},
        )
        self.min_correlation_var = tk.StringVar(value=str(latest_lock.get("min_correlation", MIN_CORRELATION)))
        self.correlation_margin_var = tk.StringVar(value=str(latest_lock.get("correlation_margin", AMBIGUITY_MARGIN)))
        self.lock_calibration_var = tk.StringVar(value="Polynomial (quadratic)")
        self.overlay_default_xlim = None
        self.overlay_default_ylim = None
        self.overlay_pan_state = None
        self.spec_axes = {}
        self.spec_canvases = {}
        self.spec_figures = {}
        self.spec_default_limits = {}
        self.individual_auto_y = tk.BooleanVar(value=True)
        self.spec_pan_states = {}
        self.spec_headers = {}
        self.point_pick_tolerance_px = 10
        cmap = matplotlib.colormaps.get_cmap("tab20").resampled(self.n_specs if self.n_specs > 1 else 2)
        self.spec_colors = [cmap(i) for i in range(self.n_specs)]
        self.status_var = tk.StringVar(value="Ready.")
        self.selection_info_var = tk.StringVar(value="Click points in the graph to select bins.")
        self.selected_bins_var = tk.StringVar(value="No bins selected.")
        self.show_vars = []
        self.edit_vars = []
        self.edit_boxes = {}
        self.reference_buttons = {}
        self.spectrum_name_labels = {}
        self.overlay_label_artist = None
        self.overlay_measure_points = []
        self.overlay_measure_artists = []
        self.overlay_pick_tolerance_px = 10

        self.build_gui()
        self.bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.request_close)
        self.refresh_all(full_reset=True)

    def is_shift_mouse_event(self, event):
        try:
            if hasattr(event, "guiEvent") and event.guiEvent is not None:
                return bool(event.guiEvent.state & 0x0001)
        except Exception:
            pass
        try:
            return event.key is not None and "shift" in str(event.key).lower()
        except Exception:
            return False

    def get_current_spec_view(self, spec_idx):
        ax = self.spec_axes.get(spec_idx)
        if ax is not None:
            return ax.get_xlim(), ax.get_ylim()
        stored = self.spec_default_limits.get(spec_idx)
        if stored is not None:
            return stored
        y = self.data[:, spec_idx]
        mask = valid_intensity(y)
        if not np.any(mask):
            return (0, 1), (0, 1)
        xs = self.mass[mask]
        ys = y[mask]
        x_min = float(np.min(xs))
        x_max = float(np.max(xs))
        if x_min == x_max:
            x_min -= 1
            x_max += 1
        else:
            xpad = (x_max - x_min) * 0.02
            x_min -= xpad
            x_max += xpad
        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        if y_min == y_max:
            y_min -= 0.5
            y_max += 0.5
        else:
            ypad = (y_max - y_min) * 0.08
            y_min -= ypad
            y_max += ypad
        return (x_min, x_max), (y_min, y_max)

    def build_gui(self):
        root_frame = ttk.Frame(self.root, padding=6)
        root_frame.pack(fill="both", expand=True)

        toolbar = ttk.Frame(root_frame)
        toolbar.pack(fill="x", pady=(0, 6))
        ttk.Button(toolbar, text="Delete selected bins", command=self.delete_selected_bins).pack(side="left", padx=3)
        # 0.7.0 manual bin insert: two buttons so the fill mode is explicit and
        # undo/redo replay needs no extra state.
        ttk.Button(toolbar, text="Insert bin (copy prev)", command=lambda: self.insert_selected_bins("copy_previous")).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Insert bin (zero fill)", command=lambda: self.insert_selected_bins("zero")).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Undo", command=self.undo).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Redo", command=self.redo).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Clear selected bins", command=self.clear_selected_bins).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Reset zoom", command=self.reset_zoom_all).pack(side="left", padx=3)
        ttk.Checkbutton(toolbar, text="Auto Y (individual spectra)", variable=self.individual_auto_y,
                        command=self.refresh_individual_y).pack(side="left", padx=3)
        self.lock_button = ttk.Button(toolbar, text="Select lock peaks", command=self.toggle_lock_peak_mode)
        self.lock_button.pack(side="left", padx=3)
        ttk.Button(toolbar, text="Apply lock-mass alignment", command=self.apply_lock_mass_alignment).pack(side="left", padx=3)
        ttk.Label(toolbar, text="Match tolerance in moving spectra (m/z):").pack(side="left", padx=(12, 3))
        ttk.Entry(toolbar, textvariable=self.lock_search_window_var, width=8).pack(side="left", padx=(0, 3))
        ttk.Button(toolbar, text="Export aligned SUMSPECTRA CSV", command=self.export_aligned_sumspectra_csv).pack(side="left", padx=(18, 3))
        ttk.Button(toolbar, text="Use alignment and close", command=self.finish_and_close).pack(side="left", padx=3)
        ttk.Label(toolbar, textvariable=self.status_var).pack(side="left", padx=12)

        fitbar=ttk.Frame(root_frame)
        fitbar.pack(fill="x",pady=(0,6))
        ttk.Label(fitbar,text="Lock-mass calibration:").pack(side="left",padx=3)
        self.lock_calibration_box=ttk.Combobox(fitbar,textvariable=self.lock_calibration_var,
            values=["Polynomial (quadratic)", "Linear"],state="readonly",width=23)
        self.lock_calibration_box.pack(side="left",padx=4)
        ttk.Button(fitbar, text="Edit calibration coefficients", command=self.edit_calibration_coefficients).pack(side="left", padx=6)
        for label, variable in (
            ("Minimum correlation", self.min_correlation_var),
            ("Correlation margin", self.correlation_margin_var),
        ):
            ttk.Label(fitbar, text=label).pack(side="left", padx=(10, 4))
            ttk.Entry(fitbar, textvariable=variable, width=8).pack(side="left")
        ttk.Label(root_frame, text="Lock positions use three-bin quadratic apex refinement after reference-shape matching.").pack(anchor="w", padx=3, pady=(0, 6))

        main = ttk.PanedWindow(root_frame, orient="horizontal")
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, width=420)
        main.add(left, weight=0)
        right = ttk.Frame(main)
        main.add(right, weight=1)
        self.build_left_panel(left)
        self.build_right_panel(right)

    def build_left_panel(self, parent):
        parent.pack_propagate(False)
        ttk.Label(parent, text="Spectra").pack(anchor="w")
        spec_btns = ttk.Frame(parent)
        spec_btns.pack(fill="x", pady=(4, 2))
        ttk.Button(spec_btns, text="Show all", command=lambda: self.set_show_all(True)).pack(side="left", padx=2)
        ttk.Button(spec_btns, text="Hide all", command=lambda: self.set_show_all(False)).pack(side="left", padx=2)
        ttk.Button(spec_btns, text="Edit all", command=lambda: self.set_edit_all(True)).pack(side="left", padx=2)
        ttk.Button(spec_btns, text="Edit none", command=lambda: self.set_edit_all(False)).pack(side="left", padx=2)

        header = ttk.Frame(parent)
        header.pack(fill="x", pady=(4, 2))
        ttk.Label(header, text="Show", width=6).pack(side="left")
        ttk.Label(header, text="Edit", width=6).pack(side="left")
        ttk.Label(header, text="Reference", width=10).pack(side="left")
        ttk.Label(header, text="Spectrum").pack(side="left", padx=(6, 0))

        spec_outer = ttk.Frame(parent)
        spec_outer.pack(fill="x", pady=(0, 8))
        self.spec_control_canvas = tk.Canvas(spec_outer, height=260, highlightthickness=0)
        self.spec_control_scroll = ttk.Scrollbar(spec_outer, orient="vertical", command=self.spec_control_canvas.yview)
        self.spec_control_inner = ttk.Frame(self.spec_control_canvas)
        self.spec_control_inner.bind("<Configure>", lambda e: self.spec_control_canvas.configure(scrollregion=self.spec_control_canvas.bbox("all")))
        self.spec_control_canvas.create_window((0, 0), window=self.spec_control_inner, anchor="nw")
        self.spec_control_canvas.configure(yscrollcommand=self.spec_control_scroll.set)
        self.spec_control_canvas.pack(side="left", fill="both", expand=True)
        self.spec_control_scroll.pack(side="right", fill="y")
        self.rebuild_spectrum_control_rows()

        ttk.Separator(parent, orient="horizontal").pack(fill="x", pady=6)
        ttk.Label(parent, text="Selection").pack(anchor="w")
        ttk.Label(parent, textvariable=self.selection_info_var, justify="left").pack(anchor="w", pady=(4, 6))
        ttk.Label(parent, textvariable=self.selected_bins_var, justify="left").pack(anchor="w", pady=(0, 6))
        ttk.Label(parent, text="Selected bins list").pack(anchor="w")
        self.selected_bins_tree = ttk.Treeview(parent, columns=("row", "mass", "spectra"), show="headings", selectmode="extended", height=8)
        self.selected_bins_tree.heading("row", text="Row")
        self.selected_bins_tree.heading("mass", text="Mass")
        self.selected_bins_tree.heading("spectra", text="Selected in spectra")
        self.selected_bins_tree.column("row", width=55, anchor="e", stretch=False)
        self.selected_bins_tree.column("mass", width=110, anchor="e", stretch=False)
        self.selected_bins_tree.column("spectra", width=220, anchor="w", stretch=True)
        self.selected_bins_tree.pack(fill="both", expand=True, pady=(4, 6))
        sel_btns = ttk.Frame(parent)
        sel_btns.pack(fill="x", pady=(0, 6))
        ttk.Button(sel_btns, text="Remove highlighted", command=self.remove_highlighted_selected_bins).pack(side="left", padx=2)
        ttk.Button(sel_btns, text="Clear all", command=self.clear_selected_bins).pack(side="left", padx=2)

        ttk.Label(parent, text="Selected lock peaks").pack(anchor="w", pady=(4, 0))
        self.lock_peaks_tree = ttk.Treeview(parent, columns=("n", "mass", "row", "spectrum"), show="headings", selectmode="extended", height=6)
        self.lock_peaks_tree.heading("n", text="#")
        self.lock_peaks_tree.heading("mass", text="Lock mass")
        self.lock_peaks_tree.heading("row", text="Row")
        self.lock_peaks_tree.heading("spectrum", text="Selected from")
        self.lock_peaks_tree.column("n", width=35, anchor="e", stretch=False)
        self.lock_peaks_tree.column("mass", width=110, anchor="e", stretch=False)
        self.lock_peaks_tree.column("row", width=55, anchor="e", stretch=False)
        self.lock_peaks_tree.column("spectrum", width=190, anchor="w", stretch=True)
        self.lock_peaks_tree.pack(fill="both", expand=False, pady=(4, 6))
        lock_btns = ttk.Frame(parent)
        lock_btns.pack(fill="x", pady=(0, 6))
        ttk.Button(lock_btns, text="Remove selected", command=self.remove_selected_lock_peaks).pack(side="left", padx=2)
        ttk.Button(lock_btns, text="Clear all", command=self.clear_lock_peaks).pack(side="left", padx=2)

        ttk.Separator(parent, orient="horizontal").pack(fill="x", pady=6)
        help_text = (
            "How to select bins:\n"
            "- Left click near a point in an individual spectrum to add that mass bin.\n"
            "- Overlay left click shows a spectrum label. Shift-left click measures bin distance.\n"
            "- Select lock peaks toggles overlay left click into lock-peak selection mode.\n"
            "- Right mouse drag = pan.\n"
            "- Mouse wheel = zoom; detail increases automatically as you zoom in.\n"
            "- Rendering uses peak-preserving detail, without changing the data.\n"
            "- Click a spectrum plot to make it active.\n\n"
            "Shortcuts:\n"
            "Delete / Backspace  delete selected bins\n"
            "Ctrl+Z              undo\n"
            "Ctrl+Y              redo\n"
            "Ctrl+S              use alignment and close\n"
            "C                   clear selected bins\n"
            "R                   reset zoom\n"
            "A                   show all spectra\n"
            "H                   hide all spectra"
        )
        ttk.Label(parent, text=help_text, justify="left").pack(anchor="w", pady=(8, 0))

    def build_right_panel(self, parent):
        overlay_frame = ttk.LabelFrame(parent, text="Overlay")
        overlay_frame.pack(fill="x", expand=False, pady=(0, 6))
        self.overlay_fig = Figure(figsize=(12, 3.2), dpi=100)
        self.overlay_ax = self.overlay_fig.add_subplot(111)
        self.overlay_canvas = FigureCanvasTkAgg(self.overlay_fig, master=overlay_frame)
        self.overlay_canvas.get_tk_widget().pack(fill="both", expand=True)

        stack_frame = ttk.LabelFrame(parent, text="Individual spectra")
        stack_frame.pack(fill="both", expand=True)
        self.stack_canvas = tk.Canvas(stack_frame, highlightthickness=0)
        self.stack_scrollbar = ttk.Scrollbar(stack_frame, orient="vertical", command=self.stack_canvas.yview)
        self.stack_inner = ttk.Frame(self.stack_canvas)
        self.stack_inner.bind("<Configure>", lambda e: self.stack_canvas.configure(scrollregion=self.stack_canvas.bbox("all")))
        self.stack_canvas.bind("<Configure>", self.on_stack_canvas_configure)
        self.stack_window = self.stack_canvas.create_window((0, 0), window=self.stack_inner, anchor="nw")
        self.stack_canvas.configure(yscrollcommand=self.stack_scrollbar.set)
        self.stack_canvas.pack(side="left", fill="both", expand=True)
        self.stack_scrollbar.pack(side="right", fill="y")

        self.overlay_canvas.mpl_connect("scroll_event", self.on_scroll)
        self.overlay_canvas.mpl_connect("button_press_event", self.on_overlay_button_press)
        self.overlay_canvas.mpl_connect("motion_notify_event", self.on_overlay_pan_motion)
        self.overlay_canvas.mpl_connect("button_release_event", self.on_overlay_pan_release)
        self.overlay_canvas.mpl_connect("resize_event", self.on_plot_resize)

    def rebuild_spectrum_control_rows(self):
        """Rebuild Show/Edit/Reference controls while preserving user choices."""
        previous_show = [bool(var.get()) for var in getattr(self, "show_vars", [])]
        previous_edit = [bool(var.get()) for var in getattr(self, "edit_vars", [])]
        for child in self.spec_control_inner.winfo_children():
            child.destroy()
        self.show_vars = []
        self.edit_vars = []
        self.edit_boxes = {}
        self.reference_buttons = {}
        self.spectrum_name_labels = {}
        self.reference_var.set(int(self.reference_spectrum_index))
        for i, name in enumerate(self.spectrum_names):
            row = ttk.Frame(self.spec_control_inner)
            row.pack(fill="x", pady=1)
            show_var = tk.BooleanVar(value=previous_show[i] if i < len(previous_show) else True)
            is_reference = i == self.reference_spectrum_index
            edit_default = previous_edit[i] if i < len(previous_edit) else not is_reference
            edit_var = tk.BooleanVar(value=False if is_reference else edit_default)
            self.show_vars.append(show_var)
            self.edit_vars.append(edit_var)
            ttk.Checkbutton(row, variable=show_var, command=self.on_show_edit_changed).pack(
                side="left", padx=(0, 8)
            )
            edit_box = ttk.Checkbutton(row, variable=edit_var)
            edit_box.pack(side="left", padx=(0, 8))
            self.edit_boxes[i] = edit_box
            if is_reference:
                edit_box.state(["disabled"])
            reference_box = ttk.Radiobutton(
                row,
                variable=self.reference_var,
                value=i,
                command=lambda idx=i: self.request_reference_change(idx),
            )
            reference_box.pack(side="left", padx=(3, 16))
            self.reference_buttons[i] = reference_box
            swatch = tk.Canvas(row, width=14, height=14, highlightthickness=1, highlightbackground="#777")
            color = self.rgb01_to_hex(self.spec_colors[i])
            swatch.create_rectangle(0, 0, 14, 14, fill=color, outline=color)
            swatch.pack(side="left", padx=(0, 4))
            display_name = f"{name}  [REFERENCE — fixed]" if is_reference else name
            label = ttk.Label(row, text=display_name)
            label.pack(side="left", anchor="w")
            self.spectrum_name_labels[i] = label

    def request_reference_change(self, reference_index):
        """Reload spectra on the selected file's m/z axis and keep it fixed."""
        try:
            reference_index = int(reference_index)
        except (TypeError, ValueError):
            self.reference_var.set(self.reference_spectrum_index)
            return
        if not 0 <= reference_index < self.n_specs:
            self.reference_var.set(self.reference_spectrum_index)
            return
        previous_index = int(self.reference_spectrum_index)
        if reference_index == previous_index:
            return

        has_alignment_changes = any(bool(items) for items in self.operations_by_spec) or bool(self.undo_stack)
        if has_alignment_changes:
            proceed = messagebox.askyesno(
                "Change reference spectrum",
                "Changing the reference reloads all total spectra on the selected file's m/z axis and clears "
                "the current unsaved alignment operations. Continue?",
                parent=self.root,
            )
            if not proceed:
                self.reference_var.set(previous_index)
                return

        try:
            if callable(self.on_reference_change_callback):
                self.status_var.set("Reloading spectra on the selected reference m/z axis…")
                self.root.update_idletasks()
                payload = self.on_reference_change_callback(reference_index)
                if not isinstance(payload, dict):
                    raise ValueError("The reference reload did not return alignment data.")
                self.replace_reference_data(payload, reference_index)
            else:
                # Fallback used by programmatic/tests where all spectra already share
                # the intended axis. The GUI application supplies the reload callback.
                if previous_index < len(self.edit_vars):
                    self.edit_vars[previous_index].set(True)
                self.reference_spectrum_index = reference_index
                self.reference_var.set(reference_index)
                self.lock_reference_peaks = []
                self.rebuild_spectrum_control_rows()
                self.refresh_all(full_reset=True)
        except Exception as exc:
            self.reference_var.set(previous_index)
            messagebox.showerror("Reference spectrum", f"Could not change the reference spectrum:\n\n{exc}", parent=self.root)
            self.status_var.set("Reference spectrum was not changed.")
            return
        self.status_var.set(
            f"Reference spectrum: {self.spectrum_names[self.reference_spectrum_index]} (fixed m/z values)."
        )

    def replace_reference_data(self, payload, reference_index):
        previous_reference_index = int(self.reference_spectrum_index)
        mass = alignment_mass_axis(payload.get("mass_axis"))
        data = alignment_counts(payload.get("data_matrix"), order="F")
        if mass.ndim != 1 or data.ndim != 2 or data.shape[0] != mass.size:
            raise ValueError("Reloaded reference data have incompatible dimensions.")
        names = [str(item) for item in payload.get("spectrum_names", self.spectrum_names)]
        if data.shape[1] != len(names):
            raise ValueError("Reloaded spectrum names do not match the data matrix.")
        operations = payload.get("operations_by_spec") or [[] for _ in names]
        if len(operations) != len(names):
            operations = [[] for _ in names]

        self.mass = mass
        original = payload.get("original_data_matrix")
        self.unaligned_data = np.asanyarray(original) if original is not None else (data.copy(order="F") if not any(operations) else None)
        self.data = data
        self.display_lod.reset(self.mass, self.data)
        self.spectrum_names = names
        self.n_rows, self.n_specs = data.shape
        self.reference_spectrum_index = max(0, min(int(reference_index), self.n_specs - 1))
        self.reference_var.set(self.reference_spectrum_index)
        self.operations_by_spec = [[dict(op) for op in ops] for ops in operations]
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.deletion_log.clear()
        self.insertion_log.clear()
        self.selected_bin_indices.clear()
        self.selected_bin_spectra.clear()
        self.lock_reference_peaks = []
        self.clear_overlay_measurement()
        self.clear_overlay_label()
        self.active_spec_idx = self.reference_spectrum_index
        self.overlay_default_xlim = None
        self.overlay_default_ylim = None
        self.spec_default_limits.clear()
        cmap = matplotlib.colormaps.get_cmap("tab20").resampled(self.n_specs if self.n_specs > 1 else 2)
        self.spec_colors = [cmap(i) for i in range(self.n_specs)]
        if previous_reference_index < len(self.edit_vars) and previous_reference_index != self.reference_spectrum_index:
            self.edit_vars[previous_reference_index].set(True)
        self.rebuild_spectrum_control_rows()
        self.refresh_all(full_reset=True)
        # A reference reload is pushed to the main window immediately, so the
        # freshly loaded operations are the new "already applied" baseline.
        self._baseline_operations = copy.deepcopy(self.operations_by_spec)
        self._baseline_reference_index = int(self.reference_spectrum_index)

    def rgb01_to_hex(self, rgba):
        r = int(max(0, min(1, rgba[0])) * 255)
        g = int(max(0, min(1, rgba[1])) * 255)
        b = int(max(0, min(1, rgba[2])) * 255)
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def _plot_width(ax):
        """Use screen pixels, rather than dataset length, for display detail."""
        try:
            return max(400.0, float(ax.get_window_extent().width))
        except Exception:
            return 1000.0

    def _display_points(self, spec_idx, xlim, ax):
        indices = self.display_lod.indices(spec_idx, xlim, self._plot_width(ax))
        return self.mass[indices], self.data[indices, spec_idx]

    def on_plot_resize(self, event):
        """Debounce resizing; recompute the LOD for the new pixel width."""
        canvas = event.canvas
        if canvas in self._resize_jobs:
            try:
                self.root.after_cancel(self._resize_jobs.pop(canvas))
            except Exception:
                pass

        def redraw():
            self._resize_jobs.pop(canvas, None)
            if canvas is self.overlay_canvas:
                self.update_overlay_view(self.overlay_ax.get_xlim(), ylim=self.overlay_ax.get_ylim())
                self.overlay_canvas.draw_idle()
                return
            spec_idx = self.find_spec_idx_by_canvas(canvas)
            if spec_idx is not None:
                ax = self.spec_axes[spec_idx]
                self.draw_single_spectrum(ax, spec_idx, xlim=ax.get_xlim(), ylim=ax.get_ylim())
                canvas.draw_idle()

        self._resize_jobs[canvas] = self.root.after(100, redraw)

    def clear_overlay_label(self):
        if self.overlay_label_artist is not None:
            try:
                self.overlay_label_artist.remove()
            except Exception:
                pass
            self.overlay_label_artist = None

    def clear_overlay_measurement(self):
        for artist in self.overlay_measure_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.overlay_measure_artists = []
        self.overlay_measure_points = []

    def handle_overlay_left_click(self, event):
        if self.lock_mode:
            # Pick the trace the user actually clicked. The selected reference is
            # preferred only when traces overlap within a couple of display pixels.
            # This prevents a click on one coloured peak from silently placing the
            # lock marker on a different spectrum.
            picked = self.find_nearest_overlay_point(
                event, preferred_spec_idx=self.reference_spectrum_index
            )
            if picked is None:
                self.status_var.set("Click directly on the selected reference trace to add a lock peak.")
                return
            spec_idx, row_idx = picked
            if int(spec_idx) != int(self.reference_spectrum_index):
                self.status_var.set(
                    f"You clicked {self.spectrum_names[spec_idx]}. Set it as Reference, or click the current "
                    f"reference trace: {self.spectrum_names[self.reference_spectrum_index]}."
                )
                return
            self.add_lock_peak(self.reference_spectrum_index, row_idx)
            return
        picked = self.find_nearest_overlay_point(event)
        if picked is None:
            return
        spec_idx, row_idx = picked
        x = self.mass[row_idx]
        y = self.data[row_idx, spec_idx]
        is_shift = self.is_shift_mouse_event(event)
        if not is_shift:
            self.clear_overlay_label()
            self.overlay_label_artist = self.overlay_ax.annotate(
                self.spectrum_names[spec_idx],
                xy=(x, y), xytext=(8, 8), textcoords="offset points",
                fontsize=9, fontweight="bold", color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="black"), zorder=10,
            )
            self.overlay_canvas.draw_idle()
            return
        if len(self.overlay_measure_points) == 0:
            self.clear_overlay_measurement()
            self.overlay_measure_points = [(spec_idx, row_idx)]
        elif len(self.overlay_measure_points) == 1:
            first_spec, first_row = self.overlay_measure_points[0]
            if spec_idx == first_spec:
                self.clear_overlay_measurement()
                self.overlay_measure_points = [(spec_idx, row_idx)]
            else:
                self.overlay_measure_points.append((spec_idx, row_idx))
                x1 = self.mass[first_row]
                y1 = self.data[first_row, first_spec]
                x2 = self.mass[row_idx]
                y2 = self.data[row_idx, spec_idx]
                line = self.overlay_ax.plot([x1, x2], [y1, y2], color="black", linestyle="--", linewidth=1.0, zorder=9)[0]
                count_diff = abs(row_idx - first_row)
                mass_diff = abs(x2 - x1)
                text = self.overlay_ax.annotate(
                    f"{count_diff} bins | dm/z {mass_diff:.6g}",
                    xy=((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2),
                    xytext=(10, 10), textcoords="offset points",
                    fontsize=9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85), zorder=10,
                )
                self.overlay_measure_artists = [line, text]
        else:
            self.clear_overlay_measurement()
            self.overlay_measure_points = [(spec_idx, row_idx)]
        self.overlay_canvas.draw_idle()

    def toggle_lock_peak_mode(self):
        self.lock_mode = not self.lock_mode
        if self.lock_mode:
            self.clear_overlay_label()
            self.clear_overlay_measurement()
            self.lock_button.configure(text="Stop selecting lock peaks")
            self.status_var.set(
                f"Lock-peak mode ON: select peaks from fixed reference {self.spectrum_names[self.reference_spectrum_index]}."
            )
        else:
            self.lock_button.configure(text="Select lock peaks")
            self.status_var.set("Lock-peak mode OFF: overlay left click shows labels; Shift-left click measures distance.")

    def add_lock_peak(self, spec_idx, row_idx):
        if int(spec_idx) != self.reference_spectrum_index:
            self.status_var.set(
                f"Select lock peaks from the fixed reference spectrum: "
                f"{self.spectrum_names[self.reference_spectrum_index]}."
            )
            return
        if self._validated_lock_tolerance(show_error=False) is None:
            return
        row_idx = max(0, min(int(row_idx), self.mass.size - 1))
        mz = float(self.mass[row_idx])
        # The matching tolerance is deliberately not used to move the selected
        # reference marker. It is used only when searching other spectra.
        if any(abs(float(item.get("mz", np.nan)) - mz) <= np.finfo(float).eps * max(1.0, abs(mz))
               for item in self.lock_reference_peaks if isinstance(item, dict)):
            self.status_var.set(f"A reference lock peak is already selected at m/z {mz:.6f}.")
            return
        self.lock_reference_peaks.append({
            "mz": mz,
            "row_idx": row_idx,
            "spectrum_idx": int(self.reference_spectrum_index),
        })
        self.refresh_lock_peaks_list()
        self.refresh_overlay_plot(full_reset=False)
        self.status_var.set(
            f"Added fixed reference lock peak at m/z {mz:.6f} from "
            f"{self.spectrum_names[self.reference_spectrum_index]}."
        )

    def _validated_lock_tolerance(self, *, show_error=True):
        try:
            value = float(self.lock_search_window_var.get())
        except (TypeError, ValueError, tk.TclError):
            value = float("nan")
        if not np.isfinite(value) or value <= 0:
            if show_error:
                messagebox.showerror("Lock-mass tolerance", "Enter a positive lock-mass search tolerance in m/z.")
            return None
        self.lock_search_window = float(value)
        return self.lock_search_window

    def draw_lock_peak_markers(self):
        self.lock_peak_artists = []
        if not self.lock_reference_peaks:
            return
        ymin, ymax = self.overlay_ax.get_ylim()
        y_text = ymax - (ymax - ymin) * 0.05
        reference_y = self.data[:, self.reference_spectrum_index]
        for i, peak in enumerate(self.lock_reference_peaks, start=1):
            mz = peak["mz"] if isinstance(peak, dict) else float(peak)
            row_idx = int(peak.get("row_idx", np.searchsorted(self.mass, mz))) if isinstance(peak, dict) else int(np.searchsorted(self.mass, mz))
            row_idx = max(0, min(row_idx, self.mass.size - 1))
            line = self.overlay_ax.axvline(mz, color="magenta", linestyle=":", linewidth=1.2, alpha=0.9, zorder=8)
            point = None
            if row_idx < reference_y.size and valid_intensity(reference_y[row_idx]):
                point = self.overlay_ax.scatter(
                    [mz], [reference_y[row_idx]], s=34, facecolors="none", edgecolors="magenta",
                    linewidths=1.3, zorder=10,
                )
            text = self.overlay_ax.annotate(
                f"L{i}", xy=(mz, y_text), xytext=(4, -12), textcoords="offset points",
                fontsize=8, color="magenta", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="magenta", alpha=0.8), zorder=9,
            )
            self.lock_peak_artists.extend([artist for artist in (line, point, text) if artist is not None])

    def refresh_lock_peaks_list(self):
        if not hasattr(self, "lock_peaks_tree"):
            return
        self.lock_peaks_tree.delete(*self.lock_peaks_tree.get_children())
        for i, peak in enumerate(self.lock_reference_peaks):
            mz = peak["mz"] if isinstance(peak, dict) else float(peak)
            row_idx = peak.get("row_idx", "") if isinstance(peak, dict) else ""
            spec_idx = peak.get("spectrum_idx") if isinstance(peak, dict) else None
            spec_name = self.spectrum_names[spec_idx] if isinstance(spec_idx, int) and 0 <= spec_idx < self.n_specs else ""
            self.lock_peaks_tree.insert("", "end", iid=str(i), values=(i + 1, f"{mz:.8g}", row_idx, spec_name))

    def remove_selected_lock_peaks(self):
        if not hasattr(self, "lock_peaks_tree"):
            return
        selected = [int(iid) for iid in self.lock_peaks_tree.selection()]
        if not selected:
            return
        for idx in sorted(selected, reverse=True):
            if 0 <= idx < len(self.lock_reference_peaks):
                del self.lock_reference_peaks[idx]
        self.refresh_lock_peaks_list()
        self.refresh_overlay_plot(full_reset=False)
        self.status_var.set("Removed selected lock peaks.")

    def clear_lock_peaks(self):
        self.lock_reference_peaks = []
        self.refresh_lock_peaks_list()
        self.refresh_overlay_plot(full_reset=False)
        self.status_var.set("Cleared all lock peaks.")

    def get_lock_target_masses(self):
        masses = []
        for peak in self.lock_reference_peaks:
            masses.append(peak["mz"] if isinstance(peak, dict) else float(peak))
        return np.array(sorted(set(masses)), dtype=float)

    def _lock_correlation_settings(self):
        minimum = getattr(self, "min_correlation_var", None)
        margin = getattr(self, "correlation_margin_var", None)
        minimum = MIN_CORRELATION if minimum is None else float(minimum.get())
        margin = AMBIGUITY_MARGIN if margin is None else float(margin.get())
        if not -1.0 <= minimum <= 1.0 or not 0.0 <= margin <= 2.0:
            raise ValueError("Minimum correlation must be between -1 and 1, and its margin between 0 and 2.")
        return dict(min_correlation=minimum, ambiguity_margin=margin)

    def _replace_calibration_coefficients(self, spectrum_index, operation_index, coefficients):
        from ..alignment import apply_alignment_operations
        from ..polynomial_lockmass import evaluate_polynomial_curve

        if self.unaligned_data is None:
            raise ValueError("The original spectrum is unavailable for replay.")
        operations = list(self.operations_by_spec[spectrum_index])
        operation = dict(operations[operation_index])
        observed = np.asarray(operation.get("observed_masses", []), dtype=float)
        target = np.asarray(operation.get("target_masses", []), dtype=float)
        if operation.get("calibration_model") == "polynomial":
            operation["polynomial_coefficients"] = coefficients
            corrected = evaluate_polynomial_curve(observed, operation)
        else:
            slope, intercept = coefficients
            if slope <= 0:
                raise ValueError("The calibration slope must be positive.")
            operation["coeffs"] = coefficients
            corrected = slope * observed + intercept
        operation["residuals"] = (corrected - target).tolist()
        operation["fit_method"] = "manual_coefficients"
        operation.pop("sampled_peak_checks", None)
        operations[operation_index] = operation
        updated = apply_alignment_operations(self.unaligned_data[:, spectrum_index], self.mass, operations)
        if not np.any(valid_intensity(updated)):
            raise ValueError("These coefficients move the entire spectrum outside the displayed axis.")
        self.push_undo()
        self.data[:, spectrum_index] = updated
        self.operations_by_spec[spectrum_index] = operations
        self.refresh_all(full_reset=False)
        self.status_var.set(f"Calibration updated for {self.spectrum_names[spectrum_index]}.")

    def edit_calibration_coefficients(self):
        choices = [
            (index, step) for index, ops in enumerate(self.operations_by_spec)
            for step, op in enumerate(ops) if op.get("type") == "lock_mass"
        ]
        if not choices:
            messagebox.showinfo("Calibration coefficients", "Apply lock-mass alignment to create a calibration first.", parent=self.root)
            return
        win = tk.Toplevel(self.root)
        win.title("Edit calibration coefficients")
        win.transient(self.root)
        frame = ttk.Frame(win, padding=12)
        frame.pack(fill="both", expand=True)
        selector = ttk.Combobox(frame, state="readonly", width=55, values=[
            f"{self.spectrum_names[index]} — operation {step + 1}" for index, step in choices
        ])
        selector.pack(fill="x")
        fields = ttk.Frame(frame)
        fields.pack(fill="x", pady=6)
        variables = []

        def load_selected(_event=None):
            index, step = choices[selector.current()]
            operation = self.operations_by_spec[index][step]
            for child in fields.winfo_children():
                child.destroy()
            variables.clear()
            if operation.get("calibration_model") == "polynomial":
                coefficients = operation["polynomial_coefficients"]
                names = ("Constant c0", "Linear c1", "Quadratic c2")
                center = operation["normalization_center"]
                scale = operation["normalization_scale"]
                equation = f"Corrected m/z = m/z + c0 + c1*u + c2*u², where u = (m/z - {center:.12g}) / {scale:.12g}"
            else:
                coefficients = operation["coeffs"]
                names = ("Slope", "Intercept")
                equation = "Corrected m/z = slope × m/z + intercept"
            ttk.Label(fields, text=equation).grid(row=0, column=0, columnspan=2, sticky="w", pady=4)
            for row, (name, value) in enumerate(zip(names, coefficients), start=1):
                variable = tk.StringVar(win, value=repr(float(value)))
                variables.append(variable)
                ttk.Label(fields, text=name).grid(row=row, column=0, sticky="w")
                ttk.Entry(fields, textvariable=variable, width=26).grid(row=row, column=1, sticky="w")

        def apply_coefficients():
            index, step = choices[selector.current()]
            try:
                coefficients = [float(variable.get()) for variable in variables]
                if not np.isfinite(coefficients).all():
                    raise ValueError("All calibration coefficients must be finite.")
                self._replace_calibration_coefficients(index, step, coefficients)
            except ValueError as exc:
                messagebox.showerror("Calibration coefficients", str(exc), parent=win)
                return
            win.destroy()

        selector.bind("<<ComboboxSelected>>", load_selected)
        active = getattr(self, "active_spec_idx", None)
        selected = next((i for i in reversed(range(len(choices))) if choices[i][0] == active), 0)
        selector.current(selected)
        load_selected()
        ttk.Button(frame, text="Apply coefficients", command=apply_coefficients).pack(anchor="e")
        win.grab_set()

    def find_observed_peak_near_target(self, spectrum_y, target_mz, search_window=None):
        """Match against the fixed reference, retaining diagnostics for the recipe."""
        from ..lockmass_matching import match_lock_peak, LockMatchError
        self._last_lock_match = None
        self._last_lock_match_error = None
        if search_window is None:
            search_window = self.lock_search_window
        try:
            match = match_lock_peak(self.mass, self.data[:, self.reference_spectrum_index],
                                    spectrum_y, target_mz, search_window, **self._lock_correlation_settings())
        except LockMatchError as error:
            self._last_lock_match_error = str(error)
            return None
        self._last_lock_match = match
        return match['observed_mz']

    def fit_lock_mass_correction(self, observed_mz, target_mz):
        observed = np.asarray(observed_mz, dtype=float)
        target = np.asarray(target_mz, dtype=float)
        valid = np.isfinite(observed) & np.isfinite(target)
        observed = observed[valid]
        target = target[valid]
        if observed.size == 0:
            return None
        if observed.size == 1:
            return (1.0, float(target[0] - observed[0]))
        fit = linregress(observed, target)
        a, b = float(fit.slope), float(fit.intercept)
        if not np.isfinite(a) or not np.isfinite(b) or a <= 0:
            return None
        return (a, b)

    def apply_mass_correction_and_resample(self, spectrum_y, coeffs):
        if coeffs is None:
            return spectrum_y.copy()
        a, b = coeffs
        if np.asanyarray(spectrum_y).dtype == np.uint64:
            from ..alignment import apply_mass_correction_and_resample_to_axis
            return apply_mass_correction_and_resample_to_axis(spectrum_y, self.mass, coeffs)
        valid = np.isfinite(spectrum_y) & np.isfinite(self.mass)
        if np.count_nonzero(valid) < 2:
            return spectrum_y.copy()
        observed_mass = self.mass[valid]
        corrected_mass = a * observed_mass + b
        intensity = spectrum_y[valid]
        order = np.argsort(corrected_mass)
        corrected_mass = corrected_mass[order]
        intensity = intensity[order]
        uniq_mass, uniq_idx = np.unique(corrected_mass, return_index=True)
        uniq_intensity = intensity[uniq_idx]
        if len(uniq_mass) < 2:
            return spectrum_y.copy()
        return np.interp(self.mass, uniq_mass, uniq_intensity, left=np.nan, right=np.nan)

    def build_lock_mass_operation(self,observed,target):
        variable=getattr(self,'lock_calibration_var',None)
        selection = variable.get() if variable is not None else 'Linear'
        if selection == 'Polynomial (quadratic)':
            from ..polynomial_lockmass import fit_polynomial_curve, evaluate_polynomial_curve, polynomial_axis_deviation
            operation = fit_polynomial_curve(observed, target)
            corrected = evaluate_polynomial_curve(self.mass, operation)
            if np.any(np.diff(corrected) <= 0):
                raise ValueError('Polynomial calibration must remain strictly increasing')
            deviation = polynomial_axis_deviation(self.mass, operation)
            corrected_observed = evaluate_polynomial_curve(observed, operation)
        else:
            coeffs=self.fit_lock_mass_correction(observed,target)
            if coeffs is None:raise ValueError('Could not fit a valid linear calibration')
            a,b=coeffs
            operation=dict(type='lock_mass',calibration_model='linear',coeffs=[float(a),float(b)],
                           fit_method='shift' if len(observed)==1 else 'linear_least_squares')
            deviation=abs(a-1.0)
            corrected_observed=a*np.asarray(observed,dtype=float)+b
        return operation,deviation,corrected_observed

    def apply_lock_mass_alignment(self):
        tolerance = self._validated_lock_tolerance()
        if tolerance is None:
            return
        try:
            correlation = self._lock_correlation_settings()
        except ValueError as exc:
            messagebox.showerror("Lock-mass alignment", str(exc), parent=getattr(self, "root", None))
            return
        target_peaks = self.get_lock_target_masses()
        if len(target_peaks) == 0:
            messagebox.showinfo("Lock-mass alignment", "No lock peaks selected.")
            return
        fit_variable=getattr(self,'lock_calibration_var',None)
        if fit_variable is not None and fit_variable.get() == 'Polynomial (quadratic)' and len(target_peaks)<3:
            messagebox.showinfo('Lock-mass alignment','Select at least three distinct reference lock peaks for polynomial calibration, or choose Linear calibration.')
            return
        spec_idxs = [idx for idx in self.get_selected_target_specs() if idx != self.reference_spectrum_index]
        if not spec_idxs:
            messagebox.showinfo("Lock-mass alignment", "No spectra selected for editing.")
            return

        self.push_undo()
        n_aligned = 0
        failed = []
        quality_warnings = []
        for spec_idx in spec_idxs:
            spectrum = self.data[:, spec_idx].copy()
            observed = []
            target = []
            matches = []
            rejected_locks = []
            for target_mz in target_peaks:
                observed_mz = self.find_observed_peak_near_target(spectrum, target_mz, tolerance)
                if observed_mz is not None:
                    observed.append(float(observed_mz))
                    target.append(float(target_mz))
                    if getattr(self, '_last_lock_match', None) is not None:
                        matches.append(dict(self._last_lock_match))
                else:
                    reason = getattr(self, '_last_lock_match_error', None) or 'No matching peak'
                    rejected_locks.append(dict(target_mz=float(target_mz), reason=reason))
                    quality_warnings.append(f"{self.spectrum_names[spec_idx]}: skipped lock {target_mz:.8g}: {reason}")
            try:
                operation,deviation,corrected_observed=self.build_lock_mass_operation(observed,target)
            except ValueError as error:
                failed.append(self.spectrum_names[spec_idx])
                quality_warnings.append(f"Rejected {self.spectrum_names[spec_idx]}: {error}")
                continue
            residuals=corrected_observed-np.asarray(target,dtype=float)
            max_residual=float(np.max(np.abs(residuals))) if len(residuals) else 0.0
            if deviation>0.20 or max_residual>tolerance:
                failed.append(self.spectrum_names[spec_idx])
                quality_warnings.append(f"Rejected {self.spectrum_names[spec_idx]}: maximum scale deviation={deviation:.6g}; residual={max_residual:.6g} m/z")
                continue
            if deviation>LOCK_MASS_WARN_SLOPE_DEVIATION or max_residual>LOCK_MASS_WARN_RESIDUAL_MZ:
                quality_warnings.append(f"{self.spectrum_names[spec_idx]}: maximum scale deviation={deviation:.6g}; residual={max_residual:.6g} m/z")
            if operation.get('calibration_model') == 'polynomial':
                from ..alignment import apply_alignment_operations
                updated=apply_alignment_operations(spectrum,self.mass,[operation])
            else:
                updated=self.apply_mass_correction_and_resample(spectrum,operation['coeffs'])
            operation.update(target_masses=[float(v) for v in target],observed_masses=[float(v) for v in observed],
                residuals=[float(v) for v in residuals],search_window=float(tolerance),
                min_correlation=correlation["min_correlation"], correlation_margin=correlation["ambiguity_margin"],
                reference_spectrum_index=int(self.reference_spectrum_index),
                reference_spectrum_name=self.spectrum_names[self.reference_spectrum_index],
                reference_axis_sha256=array_sha256(self.mass))
            if matches:
                # Fitted residuals are not independent accuracy measurements.
                # Check the sampled output separately.
                from ..lockmass_matching import match_lock_peak, LockMatchError
                checks = []
                reference = self.data[:, self.reference_spectrum_index]
                for match in matches:
                    mz = match['target_mz']
                    try:
                        checked = match_lock_peak(self.mass, reference, updated, mz, tolerance, **correlation)
                        residual = checked['observed_mz'] - mz
                        checks.append(dict(target_mz=mz, residual_mz=float(residual),
                                           template_correlation=checked['template_correlation']))
                        bin_width = float(np.interp(mz, self.mass, np.gradient(self.mass)))
                        if abs(residual) > bin_width:
                            quality_warnings.append(f"{self.spectrum_names[spec_idx]}: sampled lock {mz:.8g} still differs by {residual:.6g} m/z")
                    except LockMatchError as error:
                        checks.append(dict(target_mz=mz, residual_mz=None, reason=str(error)))
                        quality_warnings.append(f"{self.spectrum_names[spec_idx]}: could not verify sampled lock {mz:.8g}: {error}")
                operation.update(peak_matching_method='reference_shape_v1',
                                 peak_position_method=PEAK_POSITION_METHOD, peak_matches=matches,
                                 rejected_locks=rejected_locks, sampled_peak_checks=checks)
            self.data[:,spec_idx]=updated
            self.operations_by_spec[spec_idx].append(operation)
            n_aligned += 1

        self.lock_mode = False
        if hasattr(self, "lock_button"):
            self.lock_button.configure(text="Select lock peaks")
        self.refresh_all(full_reset=True)
        message = (
            f"Reference spectrum kept fixed: {self.spectrum_names[self.reference_spectrum_index]}.\n"
            f"Lock-mass alignment applied to {n_aligned} other spectra."
        )
        if failed:
            message += "\nCould not safely align " + str(len(failed)) + " spectra: " + ", ".join(failed[:8])
            if len(failed) > 8:
                message += ", ..."
        if quality_warnings:
            message += "\n\nQuality warnings:\n" + "\n".join(quality_warnings[:10])
            if len(quality_warnings) > 10:
                message += "\n..."
        messagebox.showinfo("Lock-mass alignment", message)
        self.status_var.set("Lock-mass alignment complete; review any quality warnings.")

    def refresh_all(self, full_reset=False):
        # Invalidate cached extrema whenever actual spectrum arrays may have changed.
        self.display_lod.reset(self.mass, self.data)
        self.refresh_selected_bins_list()
        self.refresh_lock_peaks_list()
        self.refresh_overlay_plot(full_reset=full_reset)
        self.refresh_individual_plots(full_reset=full_reset)
        self.update_status()

    def get_selected_bin_spectrum_names(self, idx):
        spec_idxs = sorted(self.selected_bin_spectra.get(idx, set()))
        if not spec_idxs:
            return "-"
        return "; ".join(self.spectrum_names[i] for i in spec_idxs if 0 <= i < self.n_specs)

    def refresh_selected_bins_list(self):
        if not hasattr(self, "selected_bins_tree"):
            return
        self.selected_bins_tree.delete(*self.selected_bins_tree.get_children())
        for idx in sorted(self.selected_bin_indices):
            self.selected_bins_tree.insert("", "end", iid=str(idx), values=(idx, f"{self.mass[idx]:.8g}", self.get_selected_bin_spectrum_names(idx)))

    def update_status(self):
        if self.n_specs == 0:
            return
        sel = sorted(self.selected_bin_indices)
        self.status_var.set(f"Active spectrum: {self.spectrum_names[self.active_spec_idx]} | Selected bins: {len(sel)}")
        if not sel:
            self.selected_bins_var.set("No bins selected.")
        else:
            preview = ", ".join(f"{self.mass[i]:.6g}" for i in sel[:12])
            if len(sel) > 12:
                preview += ", ..."
            self.selected_bins_var.set(f"Selected masses: {preview}")

    def get_visible_spec_indices(self):
        return [i for i, v in enumerate(self.show_vars) if v.get()]

    def update_overlay_view(self, xlim, *, ylim=None):
        """Update existing artists; never rebuild axes while zooming/panning."""
        ax = self.overlay_ax
        mins, maxs, segments = [], [], []
        # Keep work proportional to the canvas when many spectra share it.
        width = min(self._plot_width(ax), 96_000 / max(1, len(self.overlay_spec_indices)))
        for spec_idx in self.overlay_spec_indices:
            indices = self.display_lod.indices(spec_idx, xlim, width)
            ys = self.data[indices, spec_idx]
            segments.append(np.column_stack((self.mass[indices], ys)))
            if ys.size:
                mins.append(float(np.min(ys)))
                maxs.append(float(np.max(ys)))
        if self.overlay_collection is not None:
            self.overlay_collection.set_segments(segments)
        if mins:
            ymin, ymax = min(mins), max(maxs)
            if ymin == ymax:
                ymin -= 0.5
                ymax += 0.5
            else:
                pad = 0.08 * (ymax - ymin)
                ymin -= pad
                ymax += pad
        else:
            ymin, ymax = -1.0, 1.0
        ax.set_xlim(xlim)
        ax.set_ylim(ylim if ylim is not None else (ymin, ymax))
        return (ymin, ymax)

    def refresh_overlay_plot(self, full_reset=False):
        ax = self.overlay_ax
        old_xlim = ax.get_xlim() if (not full_reset and ax.has_data()) else None
        ax.clear()
        self.overlay_spec_indices = self.get_visible_spec_indices()
        self.overlay_collection = LineCollection(
            [], colors=[self.spec_colors[i] for i in self.overlay_spec_indices],
            linewidths=0.8, alpha=0.9, zorder=2,
        )
        ax.add_collection(self.overlay_collection, autolim=False)
        if self.selected_bin_indices:
            for idx in sorted(self.selected_bin_indices):
                ax.axvline(self.mass[idx], color="red", linestyle="--", linewidth=0.8, alpha=0.55, zorder=3)
        ax.set_title("Overlayed spectra")
        ax.set_xlabel(self.mass_col_name)
        ax.set_ylabel("Intensity")
        ax.grid(True, alpha=0.2)
        xfinite = self.mass[np.isfinite(self.mass)]
        if xfinite.size:
            xmin, xmax = float(np.min(xfinite)), float(np.max(xfinite))
            if xmin == xmax:
                xmin -= 1
                xmax += 1
            else:
                pad = 0.02 * (xmax - xmin)
                xmin -= pad
                xmax += pad
        else:
            xmin, xmax = 0.0, 1.0
        self.overlay_default_xlim = (xmin, xmax)
        # Reset zoom must restore the true full-range intensity limits, even
        # when this refresh was triggered while zoomed into a narrow interval.
        self.overlay_default_ylim = self.update_overlay_view(self.overlay_default_xlim)
        if old_xlim is not None and old_xlim != self.overlay_default_xlim:
            self.update_overlay_view(old_xlim)
        self.draw_lock_peak_markers()
        self.overlay_canvas.draw_idle()

    def on_stack_canvas_configure(self, event):
        if hasattr(self, "stack_window"):
            self.stack_canvas.itemconfigure(self.stack_window, width=event.width)

    def clear_individual_plot_widgets(self):
        for canvas in self.spec_canvases.values():
            job = self._resize_jobs.pop(canvas, None)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
        for child in self.stack_inner.winfo_children():
            child.destroy()
        self.spec_axes.clear()
        self.spec_canvases.clear()
        self.spec_figures.clear()
        self.spec_default_limits.clear()
        self.spec_pan_states.clear()
        self.spec_headers.clear()
        self.spec_lines.clear()
        self.spec_selection_artists.clear()

    def refresh_individual_plots(self, full_reset=False):
        visible_specs = self.get_visible_spec_indices()
        self.clear_individual_plot_widgets()
        if not visible_specs:
            ttk.Label(self.stack_inner, text="No spectra are visible.").pack(anchor="center", pady=20)
            return
        for spec_idx in visible_specs:
            self.create_single_spectrum_plot(spec_idx, full_reset=full_reset)

    def create_single_spectrum_plot(self, spec_idx, full_reset=False):
        outer = ttk.Frame(self.stack_inner)
        outer.pack(fill="x", expand=True, pady=3)
        header = ttk.Frame(outer)
        header.pack(fill="x")
        color_box = tk.Canvas(header, width=14, height=14, highlightthickness=1, highlightbackground="#777")
        hex_color = self.rgb01_to_hex(self.spec_colors[spec_idx])
        color_box.create_rectangle(0, 0, 14, 14, fill=hex_color, outline=hex_color)
        color_box.pack(side="left", padx=(2, 4))
        title = self.spectrum_names[spec_idx]
        if spec_idx == self.active_spec_idx:
            title += "  [ACTIVE]"
        name_label = ttk.Label(header, text=title)
        name_label.pack(side="left")
        self.spec_headers[spec_idx] = name_label
        fig = Figure(figsize=(12, 1.9), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=outer)
        canvas.get_tk_widget().pack(fill="x", expand=True)
        if full_reset:
            xlim = None
            ylim = None
        else:
            xlim, ylim = self.get_current_spec_view(spec_idx)
        self.draw_single_spectrum(ax, spec_idx, xlim=xlim, ylim=ylim, full_reset=full_reset)
        canvas.mpl_connect("scroll_event", self.on_scroll)
        canvas.mpl_connect("button_press_event", self.on_spec_button_press)
        canvas.mpl_connect("motion_notify_event", self.on_spec_pan_motion)
        canvas.mpl_connect("button_release_event", self.on_spec_pan_release)
        canvas.mpl_connect("resize_event", self.on_plot_resize)
        self.spec_axes[spec_idx] = ax
        self.spec_canvases[spec_idx] = canvas
        self.spec_figures[spec_idx] = fig

    def draw_single_spectrum(self, ax, spec_idx, xlim=None, ylim=None, full_reset=False):
        """Draw full-fidelity data at the current screen pixel resolution."""
        # Axes/Line2D persist through every wheel and mouse-drag event.
        # Creating a fresh Matplotlib figure/axes on each motion is expensive.
        if spec_idx not in self.spec_lines or self.spec_lines[spec_idx].axes is not ax:
            ax.clear()
            line, = ax.plot([], [], color=self.spec_colors[spec_idx], linewidth=1.0)
            self.spec_lines[spec_idx] = line
            ax.grid(True, alpha=0.25)
            ax.set_ylabel("Intensity")
            ax.set_xlabel(self.mass_col_name)
        line = self.spec_lines[spec_idx]
        y = self.data[:, spec_idx]
        if full_reset or xlim is None:
            finite_mass = self.mass[np.isfinite(self.mass)]
            if finite_mass.size:
                x_min, x_max = float(np.min(finite_mass)), float(np.max(finite_mass))
                if x_min == x_max:
                    x_min -= 1.0
                    x_max += 1.0
                else:
                    pad = 0.02 * (x_max - x_min)
                    x_min -= pad
                    x_max += pad
                xlim_use = (x_min, x_max)
            else:
                xlim_use = (0, 1)
        else:
            xlim_use = xlim
        xs, ys = self._display_points(spec_idx, xlim_use, ax)
        line.set_data(xs, ys)

        # Selection markers are independent of the display decimation: they
        # always point to the exact original bins, including those not drawn.
        old_markers = self.spec_selection_artists.pop(spec_idx, None)
        if old_markers is not None:
            old_markers.remove()
        if self.selected_bin_indices:
            selected = np.fromiter(sorted(self.selected_bin_indices), dtype=np.intp)
            selected = selected[(selected >= 0) & (selected < y.size)]
            selected = selected[valid_intensity(y[selected])]
            selected = selected[(self.mass[selected] >= min(xlim_use)) & (self.mass[selected] <= max(xlim_use))]
            if selected.size:
                artist = ax.scatter(self.mass[selected], y[selected], s=26,
                                    color="red", edgecolors="black", linewidths=0.35, zorder=4)
                self.spec_selection_artists[spec_idx] = artist
        if ys.size:
            y_min, y_max = float(np.min(ys)), float(np.max(ys))
            if y_min == y_max:
                y_min -= 0.5
                y_max += 0.5
            else:
                ypad = (y_max - y_min) * 0.08
                y_min -= ypad
                y_max += ypad
        else:
            y_min, y_max = 0.0, 1.0
        if ylim is not None and not full_reset and not self.individual_auto_y.get():
            y_min, y_max = ylim
        ax.set_xlim(xlim_use)
        ax.set_ylim(y_min, y_max)
        self.spec_default_limits[spec_idx] = (xlim_use, (y_min, y_max))

    def refresh_individual_y(self):
        if self.individual_auto_y.get():
            for spec_idx, ax in self.spec_axes.items():
                self.draw_single_spectrum(ax, spec_idx, xlim=ax.get_xlim())
                self.spec_canvases[spec_idx].draw_idle()

    def on_show_edit_changed(self):
        old_xlim = None
        old_ylim = None
        if self.overlay_ax is not None and self.overlay_ax.has_data():
            old_xlim = self.overlay_ax.get_xlim()
            old_ylim = self.overlay_ax.get_ylim()
        self.refresh_overlay_plot(full_reset=False)
        self.refresh_individual_plots(full_reset=True)
        if old_xlim is not None and old_ylim is not None and self.overlay_ax is not None:
            self.overlay_ax.set_xlim(old_xlim)
            self.overlay_ax.set_ylim(old_ylim)
            self.overlay_canvas.draw_idle()

    def _nearest_overlay_point_for_spectrum(self, spec_idx, event):
        """Return ``(row_index, pixel_distance)`` for one visible trace."""
        if event.xdata is None or event.ydata is None:
            return None
        spec_idx = int(spec_idx)
        if not 0 <= spec_idx < self.n_specs:
            return None
        if spec_idx >= len(self.show_vars) or not self.show_vars[spec_idx].get():
            return None
        y = self.data[:, spec_idx]
        xlim = self.overlay_ax.get_xlim()
        ylim = self.overlay_ax.get_ylim()
        # Limit the exact-distance calculation to ~14 horizontal pixels.
        # Picking is performed on ORIGINAL points, not downsampled display data.
        x0, x1 = self.overlay_ax.transData.inverted().transform(
            [(event.x - max(14, self.overlay_pick_tolerance_px), event.y),
             (event.x + max(14, self.overlay_pick_tolerance_px), event.y)]
        )[:, 0]
        if self.display_lod.sorted_mass:
            left, right = self.display_lod.bounds((min(x0, x1), max(x0, x1)))
            idxs = np.arange(left, right, dtype=np.intp)
            mask = (valid_intensity(y[idxs])
                    & (y[idxs] >= min(ylim)) & (y[idxs] <= max(ylim))
                    & (self.mass[idxs] >= min(xlim)) & (self.mass[idxs] <= max(xlim)))
            idxs = idxs[mask]
        else:
            mask = (valid_intensity(y) & (self.mass >= min(x0, x1)) & (self.mass <= max(x0, x1))
                    & (self.mass >= min(xlim)) & (self.mass <= max(xlim))
                    & (y >= min(ylim)) & (y <= max(ylim)))
            idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            return None
        points = np.column_stack([self.mass[idxs], y[idxs]])
        pixels = self.overlay_ax.transData.transform(points)
        distances = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
        position = int(np.argmin(distances))
        return int(idxs[position]), float(distances[position])

    def find_nearest_reference_overlay_point(self, event):
        """Return the exact clicked reference bin, without snapping from another trace."""
        picked = self.find_nearest_overlay_point(
            event, preferred_spec_idx=self.reference_spectrum_index
        )
        if picked is None or int(picked[0]) != int(self.reference_spectrum_index):
            return None
        return int(picked[1])

    def find_nearest_overlay_point(self, event, preferred_spec_idx=None):
        if event.xdata is None or event.ydata is None:
            return None
        visible_specs = self.get_visible_spec_indices()
        if not visible_specs:
            return None
        candidates = []
        for spec_idx in visible_specs:
            nearest = self._nearest_overlay_point_for_spectrum(spec_idx, event)
            if nearest is not None:
                row_idx, distance = nearest
                candidates.append((float(distance), int(spec_idx), int(row_idx)))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        best_distance, best_spec, best_row = candidates[0]
        if preferred_spec_idx is not None:
            preferred = next(
                (item for item in candidates if item[1] == int(preferred_spec_idx)), None
            )
            # If traces overlap visually, prefer the declared reference. If another
            # trace is clearly closer, keep that result so lock mode can explain the
            # mismatch rather than moving the marker unexpectedly.
            if preferred is not None and preferred[0] <= best_distance + 2.0:
                best_distance, best_spec, best_row = preferred
        if best_distance <= max(14.0, float(self.overlay_pick_tolerance_px)):
            return best_spec, best_row
        return None

    def find_spec_idx_by_canvas(self, canvas):
        for spec_idx, c in self.spec_canvases.items():
            if c == canvas:
                return spec_idx
        return None

    def remove_highlighted_selected_bins(self):
        if not hasattr(self, "selected_bins_tree"):
            return
        selected_items = list(self.selected_bins_tree.selection())
        if not selected_items:
            return
        for item in selected_items:
            try:
                idx = int(item)
            except ValueError:
                continue
            self.selected_bin_indices.discard(idx)
            self.selected_bin_spectra.pop(idx, None)
        self.refresh_selected_bins_after_change()

    def refresh_selected_bins_after_change(self):
        self.refresh_selected_bins_list()
        self.refresh_overlay_plot(full_reset=False)
        for spec_idx, ax in list(self.spec_axes.items()):
            canvas = self.spec_canvases.get(spec_idx)
            if canvas is None:
                continue
            xlim, ylim = self.get_current_spec_view(spec_idx)
            self.draw_single_spectrum(ax, spec_idx, xlim=xlim, ylim=ylim, full_reset=False)
            canvas.draw_idle()
        self.update_status()

    def on_spec_button_press(self, event):
        spec_idx = self.find_spec_idx_by_canvas(event.canvas)
        if spec_idx is None:
            return
        self.active_spec_idx = spec_idx
        self.selection_info_var.set(f"Active spectrum: {self.spectrum_names[spec_idx]}\nLeft click = add/select bin, Right drag = pan")
        if event.button == 3 and event.inaxes is not None:
            self.spec_pan_states[spec_idx] = {"ax": event.inaxes, "x": event.x, "y": event.y, "xlim": event.inaxes.get_xlim(), "ylim": event.inaxes.get_ylim()}
            return
        if event.button == 1 and event.inaxes is not None and event.xdata is not None and event.ydata is not None:
            idx = self.find_nearest_point_index(spec_idx, event)
            if idx is None:
                self.update_status()
                return
            self.selected_bin_indices.add(idx)
            self.selected_bin_spectra.setdefault(idx, set()).add(spec_idx)
            self.refresh_selected_bins_after_change()
            return
        self.update_status()

    def find_nearest_point_index(self, spec_idx, event):
        ax = self.spec_axes.get(spec_idx)
        if ax is None:
            return None
        y = self.data[:, spec_idx]
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x0, x1 = ax.transData.inverted().transform(
            [(event.x - self.point_pick_tolerance_px, event.y),
             (event.x + self.point_pick_tolerance_px, event.y)]
        )[:, 0]
        if self.display_lod.sorted_mass:
            left, right = self.display_lod.bounds((min(x0, x1), max(x0, x1)))
            idxs = np.arange(left, right, dtype=np.intp)
            mask = (valid_intensity(y[idxs])
                    & (y[idxs] >= min(ylim)) & (y[idxs] <= max(ylim))
                    & (self.mass[idxs] >= min(xlim)) & (self.mass[idxs] <= max(xlim)))
            idxs = idxs[mask]
        else:
            mask = (valid_intensity(y) & (self.mass >= min(x0, x1)) & (self.mass <= max(x0, x1))
                    & (self.mass >= min(xlim)) & (self.mass <= max(xlim))
                    & (y >= min(ylim)) & (y <= max(ylim)))
            idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return None
        xpix, ypix = event.x, event.y
        pts = np.column_stack([self.mass[idxs], y[idxs]])
        pix = ax.transData.transform(pts)
        d2 = (pix[:, 0] - xpix) ** 2 + (pix[:, 1] - ypix) ** 2
        min_pos = int(np.argmin(d2))
        min_dist = float(np.sqrt(d2[min_pos]))
        if min_dist <= self.point_pick_tolerance_px:
            return int(idxs[min_pos])
        return None

    def clear_selected_bins(self):
        self.selected_bin_indices.clear()
        self.selected_bin_spectra.clear()
        self.refresh_selected_bins_after_change()

    def get_selected_target_specs(self):
        return [
            i for i, var in enumerate(self.edit_vars)
            if var.get() and i != self.reference_spectrum_index
        ]

    def push_undo(self):
        self.undo_stack.append((self.data.copy(), [[dict(op) for op in ops] for ops in self.operations_by_spec]))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def delete_selected_bins(self):
        bins = sorted(self.selected_bin_indices)
        spec_idxs = self.get_selected_target_specs()
        if not bins:
            messagebox.showinfo("Delete", "No selected bins.")
            return
        if not spec_idxs:
            messagebox.showinfo("Delete", "No spectra selected for editing.")
            return
        self.push_undo()
        masses = [float(self.mass[index]) for index in bins]
        log_entry = {
            "operation": len(self.deletion_log) + 1,
            "bins_deleted_count": len(bins),
            "bin_rows": ";".join(str(i) for i in bins),
            "bin_masses": ";".join(f"{value:.10g}" for value in masses),
            "spectra_count": len(spec_idxs),
            "spectra_names": ";".join(self.spectrum_names[i] for i in spec_idxs),
        }
        for spec_idx in spec_idxs:
            self.data[:, spec_idx] = delete_bins_shift_pad(self.data[:, spec_idx], bins)
            self.operations_by_spec[spec_idx].append({
                "type": "delete_bins",
                "bins": [int(index) for index in bins],
                "masses": masses,
                "reference_axis_sha256": array_sha256(self.mass),
            })
        self.deletion_log.append(log_entry)
        self.selected_bin_indices.clear()
        self.selected_bin_spectra.clear()
        self.refresh_all(full_reset=True)

    def insert_selected_bins(self, fill="copy_previous"):
        """0.7.0 manual alignment: insert one new bin before each selected bin.

        ``fill="copy_previous"`` duplicates the bin to the left of the insertion
        point; ``fill="zero"`` inserts a literal 0 even on a NaN source bin
        (matching the per-pixel re-gather path in alignment.py). The bin count
        stays constant because the last element is dropped - the mirror of
        delete_bins_shift_pad.
        """
        bins = sorted(self.selected_bin_indices)
        spec_idxs = self.get_selected_target_specs()
        fill = "zero" if str(fill).strip().lower() in {"zero", "0", "zeros", "empty"} else "copy_previous"
        if not bins:
            messagebox.showinfo("Insert", "No selected bins.")
            return
        if not spec_idxs:
            messagebox.showinfo("Insert", "No spectra selected for editing.")
            return
        if fill == "copy_previous" and 0 in bins:
            messagebox.showinfo(
                "Insert",
                "The first bin has no bin on its left, so 'copy previous' cannot insert "
                "there. Use 'Insert bin (zero fill)' on bin 0, or start at bin 2 or later.",
            )
            return
        self.push_undo()
        masses = [float(self.mass[index]) for index in bins]
        log_entry = {
            "operation": len(self.insertion_log) + 1,
            "bins_inserted_count": len(bins),
            "insert_fill": fill,
            "bin_rows": ";".join(str(i) for i in bins),
            "bin_masses": ";".join(f"{value:.10g}" for value in masses),
            "spectra_count": len(spec_idxs),
            "spectra_names": ";".join(self.spectrum_names[i] for i in spec_idxs),
        }
        for spec_idx in spec_idxs:
            self.data[:, spec_idx] = insert_bins_shift(self.data[:, spec_idx], bins, fill)
            self.operations_by_spec[spec_idx].append({
                "type": "insert_bins",
                "bins": [int(index) for index in bins],
                "masses": masses,
                "fill": fill,
                "reference_axis_sha256": array_sha256(self.mass),
            })
        self.insertion_log.append(log_entry)
        self.selected_bin_indices.clear()
        self.selected_bin_spectra.clear()
        self.refresh_all(full_reset=True)

    def undo(self):
        if not self.undo_stack:
            messagebox.showinfo("Undo", "Nothing to undo.")
            return
        self.redo_stack.append((self.data.copy(), [[dict(op) for op in ops] for ops in self.operations_by_spec]))
        self.data, self.operations_by_spec = self.undo_stack.pop()
        self.refresh_all(full_reset=True)

    def redo(self):
        if not self.redo_stack:
            messagebox.showinfo("Redo", "Nothing to redo.")
            return
        self.undo_stack.append((self.data.copy(), [[dict(op) for op in ops] for ops in self.operations_by_spec]))
        self.data, self.operations_by_spec = self.redo_stack.pop()
        self.refresh_all(full_reset=True)

    def set_show_all(self, value):
        for var in self.show_vars:
            var.set(bool(value))
        self.on_show_edit_changed()

    def set_edit_all(self, value):
        for index, var in enumerate(self.edit_vars):
            var.set(bool(value) if index != self.reference_spectrum_index else False)
        self.update_status()

    def show_all_spectra(self):
        self.set_show_all(True)

    def hide_all_spectra(self):
        self.set_show_all(False)

    def on_scroll(self, event):
        """Wheel navigation ported from the Imaging-MS viewer spectrum graph.

        Viewer semantics: wheel zooms the m/z axis around the cursor,
        Ctrl+wheel zooms Y around the cursor, Shift+wheel pans horizontally.
        The LOD redraw path is preserved so decimation stays pixel-exact.
        """
        ax = event.inaxes
        if ax is None or event.button not in ("up", "down"):
            return
        factor = 0.80 if event.button == "up" else 1.25
        key = str(getattr(event, "key", "") or "").lower()
        if "shift" in key:
            x0, x1 = ax.get_xlim()
            shift = (x1 - x0) * 0.12 * (-1 if event.button == "up" else 1)
            ax.set_xlim(x0 + shift, x1 + shift)
        elif "control" in key or "ctrl" in key:
            if event.canvas is not self.overlay_canvas and self.individual_auto_y.get():
                return
            if event.ydata is None:
                return
            y0, y1 = ax.get_ylim()
            cy = float(event.ydata)
            ax.set_ylim(cy - (cy - y0) * factor, cy + (y1 - cy) * factor)
        else:
            if event.xdata is None:
                return
            x0, x1 = ax.get_xlim()
            cx = float(event.xdata)
            ax.set_xlim(cx - (cx - x0) * factor, cx + (x1 - cx) * factor)
        if event.canvas == self.overlay_canvas:
            self.update_overlay_view(ax.get_xlim(), ylim=ax.get_ylim())
            self.overlay_canvas.draw_idle()
        else:
            spec_idx = self.find_spec_idx_by_canvas(event.canvas)
            if spec_idx is not None:
                self.draw_single_spectrum(ax, spec_idx, xlim=ax.get_xlim(), ylim=ax.get_ylim())
                event.canvas.draw_idle()

    def on_overlay_button_press(self, event):
        if event.inaxes != self.overlay_ax:
            return
        if event.button == 1:
            self.handle_overlay_left_click(event)
            return
        if event.button == 3:
            self.overlay_pan_state = {"ax": event.inaxes, "x": event.x, "y": event.y, "xlim": event.inaxes.get_xlim(), "ylim": event.inaxes.get_ylim()}

    def on_overlay_pan_motion(self, event):
        if event.inaxes is None:
            return
        state = self.overlay_pan_state
        if state is None or state["ax"] is not event.inaxes:
            return
        ax = state["ax"]
        dx = event.x - state["x"]
        x0, x1 = state["xlim"]
        y0, y1 = state["ylim"]
        px0, py0 = ax.transData.transform((x0, y0))
        px1, py1 = ax.transData.transform((x1, y1))
        if px1 == px0 or py1 == py0:
            return
        data_dx = dx * (x1 - x0) / (px1 - px0)
        new_xlim = (x0 - data_dx, x1 - data_dx)
        self.update_overlay_view(new_xlim)
        self.overlay_canvas.draw_idle()

    def on_overlay_pan_release(self, event):
        self.overlay_pan_state = None

    def on_spec_pan_motion(self, event):
        spec_idx = self.find_spec_idx_by_canvas(event.canvas)
        if spec_idx is None or event.inaxes is None:
            return
        state = self.spec_pan_states.get(spec_idx)
        if state is None or state["ax"] is not event.inaxes:
            return
        ax = state["ax"]
        dx = event.x - state["x"]
        dy = event.y - state["y"]
        x0, x1 = state["xlim"]
        y0, y1 = state["ylim"]
        px0, py0 = ax.transData.transform((x0, y0))
        px1, py1 = ax.transData.transform((x1, y1))
        if px1 == px0 or py1 == py0:
            return
        data_dx = dx * (x1 - x0) / (px1 - px0)
        data_dy = dy * (y1 - y0) / (py1 - py0)
        new_xlim = (x0 - data_dx, x1 - data_dx)
        new_ylim = (y0 - data_dy, y1 - data_dy)
        self.draw_single_spectrum(ax, spec_idx, xlim=new_xlim, ylim=new_ylim, full_reset=False)
        event.canvas.draw_idle()

    def on_spec_pan_release(self, event):
        spec_idx = self.find_spec_idx_by_canvas(event.canvas)
        if spec_idx is not None:
            self.spec_pan_states[spec_idx] = None

    def reset_zoom_all(self):
        self.reset_overlay_zoom()
        for spec_idx, ax in list(self.spec_axes.items()):
            canvas = self.spec_canvases.get(spec_idx)
            if canvas is None:
                continue
            self.draw_single_spectrum(ax, spec_idx, xlim=None, ylim=None, full_reset=True)
            canvas.draw_idle()

    def reset_overlay_zoom(self):
        if self.overlay_default_xlim and self.overlay_default_ylim:
            self.update_overlay_view(self.overlay_default_xlim, ylim=self.overlay_default_ylim)
            self.overlay_canvas.draw_idle()

    def export_aligned_sumspectra_csv(self):
        """Export m/z plus each aligned SUMSPECTRA over the common valid interval."""
        if self.data is None or self.data.size == 0:
            messagebox.showinfo("Export aligned SUMSPECTRA", "No SUMSPECTRA data are loaded.")
            return
        final_i0, final_i1 = determine_common_valid_slice(self.data)
        if final_i1 - final_i0 <= 0:
            messagebox.showerror("Export aligned SUMSPECTRA", "No common valid rows are available to export.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Export aligned SUMSPECTRA as CSV",
            initialfile="aligned_sumspectra.csv",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not save_path:
            return
        try:
            counts = alignment_counts(self.data[final_i0:final_i1, :]).data
            with open(save_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([self.mass_col_name] + list(self.spectrum_names))
                for row_index in range(final_i0, final_i1):
                    row = [f"{float(np.float32(self.mass[row_index])):.9g}"]
                    row.extend(
                        str(int(value)) for value in counts[row_index - final_i0, :]
                    )
                    writer.writerow(row)
        except Exception as exc:
            messagebox.showerror("Export error", f"Could not export aligned SUMSPECTRA:\n\n{exc}")
            return
        messagebox.showinfo("Exported", f"Aligned SUMSPECTRA CSV saved:\n{save_path}")
        self.status_var.set(
            f"Exported aligned SUMSPECTRA CSV: {save_path} "
            f"({final_i1 - final_i0} common bins)"
        )

    def _unapplied_changes_summary(self):
        """Describe window-local alignment work that never reached the main window."""
        items = []
        if self.operations_by_spec != self._baseline_operations:
            baseline_types = sorted(
                {str(op.get("type", "?")) for ops in self._baseline_operations for op in ops}
            )
            current_types = sorted(
                {str(op.get("type", "?")) for ops in self.operations_by_spec for op in ops}
            )
            kinds = []
            if "lock_mass" in current_types and "lock_mass" not in baseline_types:
                kinds.append("mass locking (lock-mass alignment)")
            if "delete_bins" in current_types and "delete_bins" not in baseline_types:
                kinds.append("deleted bins")
            if "insert_bins" in current_types and "insert_bins" not in baseline_types:
                kinds.append("inserted bins")
            if not kinds:
                kinds.append("alignment operations")
            items.append("New " + " and ".join(kinds) + " computed in this window")
        pending_locks = int(len(self.lock_reference_peaks or []))
        if pending_locks:
            items.append(f"{pending_locks} selected lock peak(s) never used by an alignment")
        return items

    def request_close(self):
        """Close requested via the window manager (X button or Alt+F4)."""
        if not self._external_close_allowed:
            items = self._unapplied_changes_summary()
            if items:
                proceed = messagebox.askyesno(
                    "Alignment not applied",
                    "The alignment in this window has NOT been applied to the converter.\n\n"
                    + "\n".join("  - " + item for item in items)
                    + "\n\nOnly \"Use alignment and close\" (or Ctrl+S) applies the result.\n\n"
                    "Close the window and discard these changes?",
                    parent=self.root,
                )
                if not proceed:
                    return
        self.root.destroy()

    def finish_and_close(self):
        if callable(self.on_apply_callback):
            payload = (
                self.data.copy(),
                [[dict(op) for op in ops] for ops in self.operations_by_spec],
                int(self.reference_spectrum_index),
                float(self.lock_search_window_var.get()),
            )
            try:
                self.on_apply_callback(*payload)
            except TypeError:
                # Compatibility for callers using the older two-argument callback.
                self.on_apply_callback(payload[0], payload[1])
        self._external_close_allowed = True
        self.root.destroy()

    def bind_shortcuts(self):
        self.root.bind("<Delete>", lambda e: self.delete_selected_bins())
        self.root.bind("<BackSpace>", lambda e: self.delete_selected_bins())
        self.root.bind("<Key-i>", lambda e: self.insert_selected_bins("copy_previous"))
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-y>", lambda e: self.redo())
        self.root.bind("<Control-s>", lambda e: self.finish_and_close())
        self.root.bind("<Control-e>", lambda e: self.export_aligned_sumspectra_csv())
        self.root.bind("<Key-c>", lambda e: self.clear_selected_bins())
        self.root.bind("<Key-r>", lambda e: self.reset_zoom_all())
        self.root.bind("<Key-a>", lambda e: self.show_all_spectra())
        self.root.bind("<Key-h>", lambda e: self.hide_all_spectra())
