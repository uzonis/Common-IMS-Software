"""Tk/Matplotlib widget construction and event wiring."""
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
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageOps

from .constants import APP_TITLE, SESSION_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar, SpectrumNavigationToolbar
from .responsive import FlowFrame, ScrollPanel, OutlineTreeview
from .panel_tabs import PanelTabs
from .designer_ui import build_shell, build_plot_panes


class UIMixin:
    def _build_ui(self):
        build_shell(self)
        self._build_viewer_tab()
        self._build_experiment_tab()

    def _build_viewer_tab(self):
        controls = FlowFrame(self.viewer_tab, padding=(7, 5))
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Viewed layer:").pack(side=tk.LEFT)
        ttk.Button(controls, text="◀", width=3, command=lambda: self._step_layer(-1)).pack(side=tk.LEFT, padx=(3, 0))
        self.layer_combo = ttk.Combobox(controls, textvariable=self.layer_var, width=9, state="readonly")
        self.layer_combo.pack(side=tk.LEFT, padx=2)
        self.layer_combo.bind("<<ComboboxSelected>>", self._layer_changed)
        ttk.Button(controls, text="▶", width=3, command=lambda: self._step_layer(1)).pack(side=tk.LEFT)
        ttk.Separator(controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(controls, text="m/z:").pack(side=tk.LEFT)
        ttk.Entry(controls, textvariable=self.mz_var, width=11).pack(side=tk.LEFT, padx=(2, 5))
        ttk.Label(controls, text="Ion window ±:").pack(side=tk.LEFT)
        ttk.Entry(controls, textvariable=self.window_var, width=7).pack(side=tk.LEFT, padx=(2, 2))
        ttk.Combobox(controls, textvariable=self.unit_var, values=("m/z", "ppm"), width=5, state="readonly").pack(side=tk.LEFT)
        ttk.Button(controls, text="Show ion image", command=self.update_ion_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(controls, text="Show TIC image", command=self.show_tic_image).pack(side=tk.LEFT)
        ttk.Button(controls, text="Add current ion to overlay", command=self.add_current_ion).pack(side=tk.LEFT, padx=5)

        ttk.Separator(controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(controls, text="Intensity normalization:").pack(side=tk.LEFT)
        ncombo = ttk.Combobox(controls, textvariable=self.normalization_var,
                             values=("Raw", "TIC", "RMS", "Reference ion"), width=12, state="readonly")
        ncombo.pack(side=tk.LEFT, padx=(2, 5)); ncombo.bind("<<ComboboxSelected>>", self._normalization_changed)
        ttk.Label(controls, text="Reference ion m/z:").pack(side=tk.LEFT)
        ref_mz_entry = ttk.Entry(controls, textvariable=self.ref_mz_var, width=9); ref_mz_entry.pack(side=tk.LEFT, padx=(2, 2))
        ttk.Label(controls, text="± window:").pack(side=tk.LEFT)
        ref_window_entry = ttk.Entry(controls, textvariable=self.ref_window_var, width=6); ref_window_entry.pack(side=tk.LEFT, padx=(2, 5))
        ref_mz_entry.bind("<Return>", self._normalization_changed); ref_window_entry.bind("<Return>", self._normalization_changed)

        ttk.Separator(controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(controls, text="Ion-image scale:").pack(side=tk.LEFT)
        combo = ttk.Combobox(controls, textvariable=self.img_scale_var, values=("Linear", "Sqrt", "Log"), width=7, state="readonly")
        combo.pack(side=tk.LEFT); combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_image_display())
        cmap_combo = ttk.Combobox(controls, textvariable=self.cmap_var,
                                  values=("viridis", "magma", "inferno", "plasma", "cividis", "gray", "turbo"), width=8, state="readonly")
        cmap_combo.pack(side=tk.LEFT, padx=(4, 0)); cmap_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_image_display())

        controls2 = FlowFrame(self.viewer_tab, padding=(7, 2))
        controls2.pack(side=tk.TOP, fill=tk.X)
        ttk.Checkbutton(controls2, text="Logarithmic spectrum Y-axis", variable=self.log_var, command=self.refresh_spectrum_style).pack(side=tk.LEFT)
        ttk.Checkbutton(controls2, text="Autoscale spectrum Y-axis", variable=self.auto_y_var, command=self._auto_y_toggled).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Separator(controls2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(controls2, text="Ion-image contrast percentiles:").pack(side=tk.LEFT, padx=(0, 2))
        low = ttk.Spinbox(controls2, from_=0, to=100, increment=0.5, textvariable=self.low_pct_var, width=5, command=self.refresh_image_display)
        high = ttk.Spinbox(controls2, from_=0, to=100, increment=0.5, textvariable=self.high_pct_var, width=5, command=self.refresh_image_display)
        low.pack(side=tk.LEFT); high.pack(side=tk.LEFT, padx=(2, 0))
        ttk.Checkbutton(controls2, text="Use manual intensity limits", variable=self.manual_limits_var, command=self.refresh_image_display).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(controls2, text="Minimum:").pack(side=tk.LEFT, padx=(5,2))
        vmin_entry = ttk.Entry(controls2, textvariable=self.vmin_var, width=7); vmin_entry.pack(side=tk.LEFT, padx=(0, 3))
        ttk.Label(controls2, text="Maximum:").pack(side=tk.LEFT, padx=(2,2))
        vmax_entry = ttk.Entry(controls2, textvariable=self.vmax_var, width=7); vmax_entry.pack(side=tk.LEFT, padx=(0, 5))
        for entry in (vmin_entry, vmax_entry):
            entry.bind("<Return>", self._manual_limits_entry_changed)
            entry.bind("<FocusOut>", self._manual_limits_entry_changed)
        ttk.Label(controls2, text="Hot-pixel display cap:").pack(side=tk.LEFT, padx=(5,2))
        hp=ttk.Combobox(controls2, textvariable=self.hot_pixel_var, values=("Off","99.9% cap","99.5% cap","99% cap"), width=9, state="readonly"); hp.pack(side=tk.LEFT); hp.bind("<<ComboboxSelected>>", lambda e:self.refresh_image_display())

        paned,left,center,right = build_plot_panes(self)
        self.viewer_paned = paned
        paned.bind('<ButtonPress-1>', self._start_pane_drag, add='+')
        paned.bind('<ButtonRelease-1>', self._finish_pane_drag, add='+')
        paned.bind('<Configure>',self._responsive_plot_panes,add='+')

        # Fixed subplot geometry avoids constrained-layout reflow when labels are
        # clipped by manual Y zoom. This keeps all spectrum panels stationary.
        self.spec_fig = Figure(figsize=(8, 8), dpi=100, constrained_layout=False)
        self.spec_fig.subplots_adjust(left=0.09, right=0.94, top=0.92, bottom=0.11, hspace=0.55)
        gs = self.spec_fig.add_gridspec(3, 1, height_ratios=(4.0, 1.0, 4.0))
        self.ax_total = self.spec_fig.add_subplot(gs[0, 0])
        self.ax_overview = self.spec_fig.add_subplot(gs[1, 0])
        self.ax_roi = self.spec_fig.add_subplot(gs[2, 0], sharex=self.ax_total)
        self.spec_canvas = FigureCanvasTkAgg(self.spec_fig, master=left)
        self.spec_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        nav = SpectrumNavigationToolbar(self.spec_canvas, left, self.reset_spectrum_view, pack_toolbar=False); nav.update(); nav.pack(side=tk.BOTTOM,fill=tk.X,before=self.spec_canvas.get_tk_widget())
        self._add_plot_controls(left, "spectrum")

        self.img_fig = Figure(figsize=(7, 8), dpi=100, constrained_layout=True)
        self.ax_img = self.img_fig.add_subplot(111)
        self.img_canvas = FigureCanvasTkAgg(self.img_fig, master=center)
        self.img_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        nav2 = ImageNavigationToolbar(self.img_canvas, center, self.reset_image_view, pack_toolbar=False); nav2.update(); nav2.pack(side=tk.BOTTOM,fill=tk.X,before=self.img_canvas.get_tk_widget())
        self._add_plot_controls(center, "image")

        self._build_side_panel(right)

    def _build_side_panel(self, parent):
        self.side_panel_tabs=PanelTabs(parent)
        self.side_panel_tabs.pack(fill=tk.BOTH,expand=True)
        self.side_notebook=self.side_panel_tabs.notebook
        nb=self.side_notebook
        titles = ('Batch', 'Data Processing', 'Export', 'Identification', 'Layers',
                  'Measure', 'Optical', 'Overlay', 'Peaks', 'ROIs')
        self.side_pages = {}
        panels = {}
        for title in titles:
            panel = ScrollPanel(nb, padding=5)
            self.side_panel_tabs.add(panel,title)
            self.side_pages[title] = panel
            panels[title] = panel.inner
        nb.select(self.side_pages['Layers'])
        layer_tab, roi_tab, peak_tab = (panels[t] for t in ('Layers','ROIs','Peaks'))
        identification_tab, ions_tab, optical_tab = (panels[t] for t in ('Identification','Overlay','Optical'))
        measure_tab, export_tab, batch_tab, data_processing_tab = (panels[t] for t in ('Measure','Export','Batch','Data Processing'))

        layer_analysis = ttk.LabelFrame(layer_tab, text="Peak areas across all layers", padding=5); layer_analysis.pack(fill=tk.BOTH, expand=True, pady=(6,0))
        ttk.Label(layer_analysis, text="Spatial region used for every layer:").pack(anchor="w")
        self.layer_analysis_roi_combo = ttk.Combobox(layer_analysis, textvariable=self.layer_analysis_roi_var, state="readonly")
        self.layer_analysis_roi_combo.pack(fill=tk.X, pady=(2,4))
        ar = ttk.Frame(layer_analysis); ar.pack(fill=tk.X)
        ttk.Label(ar, text="ROI spectrum aggregation:").pack(side=tk.LEFT)
        layer_agg = ttk.Combobox(ar, textvariable=self.aggregate_var, values=("Average", "Sum", "Median"), width=9, state="readonly")
        layer_agg.pack(side=tk.LEFT, padx=(4,0)); layer_agg.bind("<<ComboboxSelected>>", lambda e: self._aggregation_changed())
        ttk.Label(layer_analysis, text="The ROI mask uses the same x/y pixels on every layer. Peak areas use the current normalization and ion integration window.", wraplength=245).pack(fill=tk.X, pady=(5,3))
        selected_layer_peaks = ttk.LabelFrame(layer_analysis, text="Selected peaks", padding=3); selected_layer_peaks.pack(fill=tk.X, pady=(2,4))
        self.layer_selected_peak_tree = OutlineTreeview(selected_layer_peaks, columns=("mz", "annotation", "source"), show="headings", height=5, selectmode="browse")
        self.layer_selected_peak_tree.heading("mz", text="m/z")
        self.layer_selected_peak_tree.heading("annotation", text="Annotation")
        self.layer_selected_peak_tree.heading("source", text="Selected from")
        self.layer_selected_peak_tree.column("mz", width=82, anchor="e")
        self.layer_selected_peak_tree.column("annotation", width=105)
        self.layer_selected_peak_tree.column("source", width=95)
        self.layer_selected_peak_tree.pack(fill=tk.X)
        ttk.Label(selected_layer_peaks, text="Shift+click a peak in the total or ROI spectrum to add it here. Shift+click adds the peak without changing the ion image.", wraplength=245).pack(fill=tk.X, pady=(3,0))
        ttk.Button(layer_analysis, text="Extract selected peaks", command=self.extract_layer_peak_areas).pack(fill=tk.X, pady=(2,4))
        ttk.Label(layer_analysis, textvariable=self.layer_analysis_summary_var, wraplength=245).pack(fill=tk.X, pady=(0,4))
        result_frame = ttk.Frame(layer_analysis); result_frame.pack(fill=tk.BOTH, expand=True)
        self.layer_analysis_tree = OutlineTreeview(result_frame, columns=("mz","annotation"), show="headings", height=7)
        self.layer_analysis_tree.heading("mz", text="m/z"); self.layer_analysis_tree.heading("annotation", text="Annotation")
        self.layer_analysis_tree.column("mz", width=90, anchor="e"); self.layer_analysis_tree.column("annotation", width=120)
        layer_xscroll = ttk.Scrollbar(result_frame, orient=tk.HORIZONTAL, command=self.layer_analysis_tree.xview)
        self.layer_analysis_tree.configure(xscrollcommand=layer_xscroll.set)
        self.layer_analysis_tree.pack(fill=tk.BOTH, expand=True); layer_xscroll.pack(fill=tk.X)
        ttk.Button(layer_analysis, text="Export cross-layer peak-area table to CSV…", command=self.export_layer_peak_areas_csv).pack(fill=tk.X, pady=(4,0))

        layer_spectra = ttk.LabelFrame(layer_tab, text="Spectra from all layers", padding=5); layer_spectra.pack(fill=tk.X, pady=(6,0))
        ttk.Label(layer_spectra, text="Exports use the current intensity normalization. ROI spectra also use the ROI selected above and the current pixel aggregation.", wraplength=245).pack(fill=tk.X, pady=(0,4))
        ttk.Button(layer_spectra, text="Export total/TIC spectra from all layers to CSV…", command=self.export_all_layer_total_spectra_csv).pack(fill=tk.X)
        ttk.Button(layer_spectra, text="Export selected ROI spectra from all layers to CSV…", command=self.export_all_layer_roi_spectra_csv).pack(fill=tk.X, pady=(4,0))

        tools = ttk.LabelFrame(roi_tab, text="ROI drawing tools", padding=5); tools.pack(fill=tk.X, pady=(0, 5))
        row = ttk.Frame(tools); row.pack(fill=tk.X)
        ttk.Label(row, text="ROI drawing mode:").pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.select_mode_var, values=("Brush", "Rectangle"), width=10, state="readonly").pack(side=tk.LEFT, padx=(4, 8))
        ttk.Label(row, text="Brush size:").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=1, to=50, textvariable=self.brush_size_var, width=4).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(tools, text="Brush size is the exact square width: 1 = 1×1 pixel, 2 = 2×2, 3 = 3×3, etc. Hold Shift while drawing to add pixels. Hold Shift+Ctrl while drawing to erase pixels.", wraplength=245).pack(fill=tk.X, pady=(4, 0))

        self.roi_tree = OutlineTreeview(roi_tab, columns=("pixels", "show"), show="tree headings", height=10, selectmode="extended")
        self.roi_tree.heading("#0", text="ROI name"); self.roi_tree.heading("pixels", text="Selected pixels"); self.roi_tree.heading("show", text="Visible")
        self.roi_tree.column("#0", width=115); self.roi_tree.column("pixels", width=85, anchor="e"); self.roi_tree.column("show", width=50, anchor="center")
        self.roi_tree.pack(fill=tk.BOTH, expand=True); self.roi_tree.bind("<<TreeviewSelect>>", self._roi_selected); self.roi_tree.bind("<Double-1>", self._toggle_roi_visibility)

        manage = ttk.LabelFrame(roi_tab, text="Selected ROI", padding=5); manage.pack(fill=tk.X, pady=(5, 0))
        rowm1 = ttk.Frame(manage); rowm1.pack(fill=tk.X)
        ttk.Button(rowm1, text="Create new ROI…", command=self.new_roi).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(rowm1, text="Rename selected ROI…", command=self.rename_roi).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        rowm2 = ttk.Frame(manage); rowm2.pack(fill=tk.X, pady=(4,0))
        ttk.Button(rowm2, text="Change ROI color…", command=self.change_roi_color).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(rowm2, text="Clear selected ROI pixels", command=self.clear_active_roi).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Button(manage, text="Delete selected ROI", command=self.delete_roi).pack(fill=tk.X, pady=(4,0))
        roi_io = ttk.Frame(manage); roi_io.pack(fill=tk.X, pady=(4,0))
        ttk.Button(roi_io, text="Export ROIs…", command=self.export_roi_definitions).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(roi_io, text="Import ROIs…", command=self.import_roi_definitions).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Label(manage, text="ROI overlay opacity:").pack(anchor="w", pady=(5,0))
        ttk.Scale(manage, from_=0.0, to=1.0, variable=self.roi_opacity_var, command=self._roi_opacity_changed).pack(fill=tk.X)

        spectra = ttk.LabelFrame(roi_tab, text="ROI spectra", padding=5); spectra.pack(fill=tk.X, pady=(5,0))
        rowa = ttk.Frame(spectra); rowa.pack(fill=tk.X)
        ttk.Label(rowa, text="Pixel aggregation:").pack(side=tk.LEFT)
        agg = ttk.Combobox(rowa, textvariable=self.aggregate_var, values=("Average", "Sum", "Median"), width=9, state="readonly")
        agg.pack(side=tk.LEFT, padx=(4,0)); agg.bind("<<ComboboxSelected>>", lambda e: self._aggregation_changed())
        ttk.Checkbutton(spectra, text="Autoscale ROI spectra Y-axis", variable=self.roi_auto_y_var, command=self._roi_auto_y_toggled).pack(anchor="w", pady=(5,0))
        ttk.Label(spectra, text="Ctrl+wheel adjusts the Y-axis under the cursor: ROI spectra use the left axis; processing results use the right axis.", wraplength=245).pack(fill=tk.X, pady=(2,0))
        ttk.Button(spectra, text="Show statistics for all ROIs", command=self.show_roi_statistics).pack(fill=tk.X, pady=(5,0))
        ttk.Button(spectra, text="Show difference spectrum: upper selected ROI − lower selected ROI", command=self.subtract_selected_rois).pack(fill=tk.X, pady=(4,0))
        ttk.Label(spectra, text="For a difference spectrum, select exactly two ROIs. The spectrum of the lower ROI in the list is subtracted from the upper ROI.", wraplength=245).pack(fill=tk.X, pady=(4,0))
        ttk.Label(roi_tab, text="Double-click an ROI in the list to show or hide its overlay and spectrum.", wraplength=245).pack(fill=tk.X, pady=(5, 0))

        f = ttk.Frame(peak_tab); f.pack(fill=tk.X)
        ttk.Label(f, text="Filter by integer m/z:").pack(side=tk.LEFT); ent = ttk.Entry(f, textvariable=self.peak_filter_var, width=10); ent.pack(side=tk.LEFT, padx=3); ent.bind("<KeyRelease>", lambda e: self.refresh_peak_list())
        ttk.Button(f, text="Refresh peak list", command=self.refresh_peak_list).pack(side=tk.LEFT)
        ttk.Button(f, text="TIC", width=5, command=lambda: self._set_peak_intensity_source("TIC")).pack(side=tk.LEFT, padx=(5,0))
        ttk.Button(f, text="ROI", width=5, command=lambda: self._set_peak_intensity_source("ROI")).pack(side=tk.LEFT, padx=(2,0))
        self.peak_tree = OutlineTreeview(peak_tab, columns=("mz", "intensity", "annotation", "formula", "adduct", "database", "ppm_error"), show="headings", height=12, selectmode="extended")
        headings = (("mz","m/z",92),("intensity","Intensity",92),("annotation","Annotation",145),("formula","Formula",100),("adduct","Adduct",70),("database","Database",105),("ppm_error","Error ppm",70))
        for col, label, width in headings:
            self.peak_tree.heading(col, text=label); self.peak_tree.column(col, width=width)
        self.peak_tree.pack(fill=tk.BOTH, expand=True, pady=(5, 0)); self.peak_tree.bind("<Double-1>", self._peak_tree_double_click); self.peak_tree.bind("<Return>", self._peak_tree_activate); self.peak_tree.bind("<<TreeviewSelect>>", self._peak_tree_select)
        self.peak_tree.bind("<Control-c>", self.copy_selected_peaks_to_clipboard); self.peak_tree.bind("<Control-C>", self.copy_selected_peaks_to_clipboard)
        self.peak_tree.bind("<Button-3>", self._peak_tree_context_menu)
        self.peak_tree.bind("<Button-1>", self._peak_tree_mouse_click, add="+")
        ttk.Label(peak_tab, text="Left-click a peak to image one ion. Shift+left-click peaks to image multiple ions together. Ctrl+left-click adds peaks to the export list.", wraplength=245).pack(fill=tk.X, pady=(3,0))
        details_row = ttk.Frame(peak_tab); details_row.pack(fill=tk.X, pady=(4,0))
        ttk.Button(details_row, text="Edit annotation…", command=self.edit_selected_peak_annotation).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(details_row, text="Edit peak details…", command=self.edit_selected_peak_details).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        picked = ttk.LabelFrame(peak_tab, text="Selected peaks for export and cross-layer analysis", padding=4); picked.pack(fill=tk.X, pady=(5,0))
        self.selected_peak_tree = OutlineTreeview(picked, columns=("mz","source","area"), show="headings", height=5, selectmode="extended")
        self.selected_peak_tree.heading("mz", text="m/z"); self.selected_peak_tree.heading("source", text="Spectrum source"); self.selected_peak_tree.heading("area", text="Peak area")
        self.selected_peak_tree.column("mz", width=78); self.selected_peak_tree.column("source", width=100); self.selected_peak_tree.column("area", width=90)
        self.selected_peak_tree.pack(fill=tk.X, expand=False)
        ttk.Button(picked, text="Add selected Peaks-tab rows to this list", command=self.add_peak_tree_selection_to_export_list).pack(fill=tk.X, pady=(3,0))
        picked_buttons=ttk.Frame(picked); picked_buttons.pack(fill=tk.X, pady=(3,0))
        ttk.Button(picked_buttons, text="Remove selected", command=self.remove_selected_export_peaks).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(picked_buttons, text="Clear list", command=self.clear_selected_export_peaks).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Button(picked, text="Export selected peaks from viewed layer to CSV…", command=self.export_selected_peaks_csv).pack(fill=tk.X, pady=(3,0))

        jump = ttk.LabelFrame(peak_tab, text="Spectrum navigation", padding=4); jump.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(jump, text="Jump view width (Da):").pack(side=tk.LEFT); ttk.Entry(jump, textvariable=self.jump_span_var, width=7).pack(side=tk.LEFT, padx=3); ttk.Button(jump, text="Center view on entered m/z", command=self.jump_to_mz).pack(side=tk.LEFT)
        ttk.Label(peak_tab, text="Click a labeled/hovered peak to image it · Shift+click adds it to a multi-ion image · Ctrl+click adds it to the CSV list · Wheel: zoom X · Ctrl+wheel: Y zoom for the panel under the cursor · Shift+wheel: pan m/z · Home/double-click: reset total spectrum", wraplength=245).pack(fill=tk.X, pady=5)

        self.build_identification_tab(identification_tab)

        ttk.Label(ions_tab, text="Add ions from the Viewer. Toggle Display for every ion that should contribute to the overlay; selecting a row edits that ion's colour/intensity settings.", wraplength=245).pack(fill=tk.X, pady=(0,4))
        self.overlay_tree = OutlineTreeview(ions_tab, columns=("display", "ion", "colour"), show="headings", height=9, selectmode="extended")
        self.overlay_tree.heading("display", text="Display")
        self.overlay_tree.heading("ion", text="Ion")
        self.overlay_tree.heading("colour", text="Colour")
        self.overlay_tree.column("display", width=55, anchor="center")
        self.overlay_tree.column("ion", width=120)
        self.overlay_tree.column("colour", width=70, anchor="center")
        self.overlay_tree.pack(fill=tk.BOTH, expand=True)
        self.overlay_tree.bind("<Button-1>", self._overlay_tree_click, add="+")
        self.overlay_tree.bind("<Double-1>", lambda e: self.show_selected_history_ion())
        self.overlay_tree.bind("<<TreeviewSelect>>", self._overlay_selection_changed)
        row = ttk.Frame(ions_tab); row.pack(fill=tk.X, pady=4)
        ttk.Button(row, text="Show selected ion image", command=self.show_selected_history_ion).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="Remove selected", command=self.remove_history_ion).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Button(ions_tab, text="Choose colour for selected ion(s)…", command=self.choose_overlay_ion_color).pack(fill=tk.X, pady=(0,4))
        self.overlay_color_label = ttk.Label(ions_tab, text="#ff0000", anchor="center")
        self.overlay_color_label.pack(fill=tk.X, pady=(0,4))
        ttk.Button(ions_tab, text="Display overlay", command=self.display_overlay).pack(fill=tk.X, pady=(0,7))

        overlay_controls = ttk.LabelFrame(ions_tab, text="Selected ion overlay settings", padding=5)
        overlay_controls.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(overlay_controls, text="Intensity").pack(anchor="w")
        ttk.Scale(overlay_controls, from_=0.0, to=2.0, variable=self.overlay_intensity_var, command=self._overlay_control_changed).pack(fill=tk.X)
        ttk.Label(overlay_controls, text="Low intensity cutoff (% of maximum)").pack(anchor="w", pady=(4,0))
        ttk.Scale(overlay_controls, from_=0.0, to=100.0, variable=self.overlay_low_var, command=self._overlay_control_changed).pack(fill=tk.X)
        ttk.Label(overlay_controls, text="High intensity cutoff (% of maximum)").pack(anchor="w", pady=(4,0))
        ttk.Scale(overlay_controls, from_=0.0, to=100.0, variable=self.overlay_high_var, command=self._overlay_control_changed).pack(fill=tk.X)

        ttk.Button(optical_tab, text="Load optical image…", command=self.load_optical_image).pack(fill=tk.X)
        rowo = ttk.Frame(optical_tab); rowo.pack(fill=tk.X, pady=(4, 4))
        ttk.Checkbutton(rowo, text="Visible", variable=self.optical_visible_var, command=self.update_optical_overlay).pack(side=tk.LEFT)
        ttk.Checkbutton(rowo, text="Interactive optical registration", variable=self.optical_edit_var).pack(side=tk.LEFT, padx=(5,0))
        mouse_tools = ttk.LabelFrame(optical_tab, text="Mouse registration tool", padding=4); mouse_tools.pack(fill=tk.X, pady=(0,4))
        for label in ("Move", "Stretch", "Rotate"):
            ttk.Radiobutton(mouse_tools, text=label, value=label, variable=self.optical_mouse_mode_var).pack(side=tk.LEFT, padx=(0,5))
        ttk.Label(optical_tab, text="Optical image opacity:").pack(anchor="w")
        ttk.Scale(optical_tab, from_=0.0, to=1.0, variable=self.optical_opacity_var, command=lambda _=None:self.update_optical_overlay()).pack(fill=tk.X)
        grid = ttk.Frame(optical_tab); grid.pack(fill=tk.X, pady=(4,0))
        fields = [
            ("Left X (pixels)", self.optical_x_var), ("Top Y (pixels)", self.optical_y_var),
            ("Displayed width (pixels)", self.optical_w_var), ("Displayed height (pixels)", self.optical_h_var),
            ("Rotation (degrees)", self.optical_rotation_var),
            ("Crop left (%)", self.optical_crop_left_var), ("Crop right (%)", self.optical_crop_right_var),
            ("Crop top (%)", self.optical_crop_top_var), ("Crop bottom (%)", self.optical_crop_bottom_var),
        ]
        for i,(label,var) in enumerate(fields):
            ttk.Label(grid, text=label).grid(row=i, column=0, sticky="w"); e=ttk.Entry(grid, textvariable=var, width=10); e.grid(row=i, column=1, sticky="ew"); e.bind("<Return>", lambda _e:self.update_optical_overlay())
        grid.columnconfigure(1, weight=1)
        ro = ttk.Frame(optical_tab); ro.pack(fill=tk.X, pady=(5,0))
        ttk.Button(ro, text="Apply optical transform", command=self.update_optical_overlay).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ro, text="Fit optical image to IMS field", command=self.fit_optical_to_ims).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        landmark = ttk.LabelFrame(optical_tab, text="Landmark registration", padding=5); landmark.pack(fill=tk.X, pady=(6,0))
        ttk.Label(landmark, text="Add corresponding IMS/optical points, then fit translation + rotation + uniform scale.", wraplength=240).pack(fill=tk.X)
        self.landmark_tree = OutlineTreeview(landmark, columns=("ims","optical"), show="headings", height=4, selectmode="extended")
        self.landmark_tree.heading("ims", text="IMS target (x,y)"); self.landmark_tree.heading("optical", text="Optical point (x,y)")
        self.landmark_tree.column("ims", width=110); self.landmark_tree.column("optical", width=110); self.landmark_tree.pack(fill=tk.X, pady=(3,0))
        ttk.Button(landmark, text="Add landmark pair (two clicks)", command=self.start_landmark_pair).pack(fill=tk.X, pady=(3,0))
        lrow = ttk.Frame(landmark); lrow.pack(fill=tk.X, pady=(3,0))
        ttk.Button(lrow, text="Remove selected", command=self.remove_selected_landmarks).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(lrow, text="Clear", command=self.clear_landmarks).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Button(landmark, text="Apply landmark registration", command=self.apply_landmark_registration).pack(fill=tk.X, pady=(3,0))
        ttk.Button(optical_tab, text="Remove optical image", command=self.remove_optical_image).pack(fill=tk.X, pady=(4,0))
        ttk.Label(optical_tab, text="Interactive registration: drag yellow edge handles to stretch width or height independently. Move/Rotate tools and wheel modifiers remain available. Numeric controls allow precise adjustment.", wraplength=230).pack(fill=tk.X, pady=(6,0))
        self._init_optical_interaction_controls(optical_tab)

        scale = ttk.LabelFrame(measure_tab, text="Scale bar", padding=5); scale.pack(fill=tk.X)
        ttk.Checkbutton(scale, text="Show scale bar on ion image", variable=self.show_scale_bar_var, command=self._redraw_scale_bar).pack(anchor="w")
        srow = ttk.Frame(scale); srow.pack(fill=tk.X, pady=(4,0)); ttk.Label(srow, text="Length (µm, must be > 0):").pack(side=tk.LEFT); se=ttk.Entry(srow, textvariable=self.scale_bar_um_var, width=8); se.pack(side=tk.RIGHT); se.bind("<Return>", self._scale_bar_value_changed); se.bind("<FocusOut>", self._scale_bar_value_changed)
        measure = ttk.LabelFrame(measure_tab, text="Measurements", padding=5); measure.pack(fill=tk.BOTH, expand=True, pady=(6,0))
        ttk.Button(measure, text="Measure distance (click 2 points)", command=self.start_distance_measurement).pack(fill=tk.X)
        ttk.Button(measure, text="Measure active ROI area", command=self.measure_active_roi_area).pack(fill=tk.X, pady=(4,0))
        self.measurement_tree = OutlineTreeview(measure, columns=("type","value","unit"), show="headings", height=8, selectmode="extended")
        for c,l,w in (("type","Measurement",120),("value","Value",80),("unit","Unit",60)):
            self.measurement_tree.heading(c,text=l); self.measurement_tree.column(c,width=w)
        self.measurement_tree.pack(fill=tk.BOTH, expand=True, pady=(5,0))
        mrow=ttk.Frame(measure); mrow.pack(fill=tk.X, pady=(4,0))
        ttk.Button(mrow,text="Delete selected",command=self.delete_selected_measurement).pack(side=tk.LEFT,fill=tk.X,expand=True)
        ttk.Button(mrow,text="Clear all",command=self.clear_measurements).pack(side=tk.LEFT,fill=tk.X,expand=True,padx=(4,0))
        ttk.Button(measure,text="Export measurements to CSV…",command=self.export_measurements_csv).pack(fill=tk.X,pady=(4,0))

        spatial = ttk.LabelFrame(export_tab, text="Crop image (spatial)", padding=5)
        spatial.pack(fill=tk.X,pady=(0,8))
        ttk.Button(spatial,text="Crop image and export HDF5…",command=self.open_spatial_crop_dialog).pack(fill=tk.X)
        crop = ttk.LabelFrame(export_tab, text="Crop mass spectrum", padding=5); crop.pack(fill=tk.X)
        ttk.Label(crop, text="Min m/z").grid(row=0, column=0, sticky="w"); ttk.Entry(crop, textvariable=self.crop_min_var, width=12).grid(row=0, column=1, sticky="ew")
        ttk.Label(crop, text="Max m/z").grid(row=1, column=0, sticky="w"); ttk.Entry(crop, textvariable=self.crop_max_var, width=12).grid(row=1, column=1, sticky="ew")
        ttk.Button(crop, text="Use current spectrum view", command=self.crop_from_view).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 2))
        ttk.Button(crop, text="Export cropped HDF5…", command=self.export_cropped_hdf5).grid(row=3, column=0, columnspan=2, sticky="ew")
        crop.columnconfigure(1, weight=1)
        ttk.Separator(export_tab).pack(fill=tk.X, pady=8)
        ttk.Button(export_tab, text="Export ROI masks + spectra…", command=self.export_rois).pack(fill=tk.X)
        ttk.Button(export_tab, text="Export imzML (.imzML + .ibd)…", command=self.export_imzml).pack(fill=tk.X, pady=(4, 0))
        pub = ttk.LabelFrame(export_tab, text="Publication-quality figures", padding=5); pub.pack(fill=tk.X, pady=(8,0))
        ttk.Button(pub, text="Export ion image / overlay…", command=self.export_publication_ion_image).pack(fill=tk.X)
        ttk.Button(pub, text="Export total mass spectrum…", command=self.export_publication_total_spectrum).pack(fill=tk.X, pady=(4,0))
        ttk.Button(pub, text="Export ROI spectra…", command=self.export_publication_roi_spectra).pack(fill=tk.X, pady=(4,0))
        ttk.Label(pub, text="DPI and title/axes/colorbar/scale-bar options are set in global Settings.", wraplength=235).pack(fill=tk.X, pady=(4,0))
        ttk.Button(export_tab, text="Legacy quick ion-image figure export…", command=self.export_ion_figure).pack(fill=tk.X, pady=(8, 0))

        self.build_batch_tab(batch_tab)
        self.build_processing_tabs(data_processing_tab)

    def _build_experiment_tab(self):
        frame = ttk.Frame(self.experiment_tab, padding=8); frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text="Experiment metadata", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Double-click a field below to edit it. Changes are saved to the open HDF5 file.").pack(anchor="w", pady=(0, 5))
        editable = ttk.LabelFrame(frame, text="Editable experiment metadata", padding=7); editable.pack(fill=tk.X, pady=(0,7))
        for row, (label, var) in enumerate((("Operator", self.operator_var), ("Sample", self.sample_var), ("Sample condition", self.sample_condition_var))):
            ttk.Label(editable, text=label + ":").grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(editable, textvariable=var).grid(row=row, column=1, sticky="ew", padx=(7,7), pady=2)
        ttk.Button(editable, text="Save editable metadata to HDF5", command=self.save_editable_metadata).grid(row=0, column=2, rowspan=3, sticky="nsew")
        editable.columnconfigure(1, weight=1)
        ttk.Button(frame, text="Edit selected field…", command=self.edit_selected_metadata).pack(anchor="w", pady=(0, 5))
        paned = ttk.Panedwindow(frame, orient=tk.VERTICAL); paned.pack(fill=tk.BOTH, expand=True)
        mf = ttk.Frame(paned); sf = ttk.Frame(paned); paned.add(mf, weight=2); paned.add(sf, weight=1)
        self.meta_tree = OutlineTreeview(mf, columns=("value",), show="tree headings")
        self.meta_tree.heading("#0", text="Field"); self.meta_tree.heading("value", text="Value")
        self.meta_tree.column("#0", width=280); self.meta_tree.column("value", width=900)
        ysb = ttk.Scrollbar(mf, orient="vertical", command=self.meta_tree.yview); self.meta_tree.configure(yscrollcommand=ysb.set)
        self.meta_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); ysb.pack(side=tk.RIGHT, fill=tk.Y)
        self.meta_tree.bind("<Double-1>", self.edit_selected_metadata)
        self.meta_tree.bind("<Return>", self.edit_selected_metadata)
        self.structure_tree = OutlineTreeview(sf, columns=("path","type"), show="headings")
        self.structure_tree.heading("path", text="HDF5 path"); self.structure_tree.heading("type", text="Type / shape")
        self.structure_tree.column("path", width=650); self.structure_tree.column("type", width=400)
        self.structure_tree.pack(fill=tk.BOTH, expand=True)

    def _init_artists(self):
        # Create persistent artists once. Normal refreshes only update data/properties.
        self.total_line, = self.ax_total.plot([], [], linewidth=0.8)
        self.total_sticks = LineCollection([], linewidths=self._centroid_line_width(), colors=[self.total_line.get_color()], zorder=2)
        self.ax_total.add_collection(self.total_sticks); self.total_sticks.set_visible(False)
        self.marker_line = self.ax_total.axvline(0, linestyle="--", linewidth=1.0, visible=False)
        self.window_span = self.ax_total.axvspan(0, 0, alpha=0.12, visible=False)
        self.hover_peak_marker, = self.ax_total.plot([], [], marker="o", linestyle="None", markersize=5, visible=False, zorder=8)
        self.hover_annotation = self.ax_total.annotate("", xy=(0,0), xytext=(8,8), textcoords="offset points", fontsize=8, bbox=dict(boxstyle="round,pad=0.2", alpha=0.75), visible=False, annotation_clip=True); self.hover_annotation.set_clip_path(self.ax_total.patch)
        self.ax_total.set_title("Layer total spectrum — click peak to image; Shift-click adds peak to export list")
        self.ax_total.set_ylabel("Intensity"); self.ax_total.grid(True, alpha=0.18)

        self.overview_line, = self.ax_overview.plot([], [], linewidth=0.6)
        self.overview_sticks = LineCollection([], linewidths=self._centroid_line_width(), colors=[self.overview_line.get_color()], zorder=2)
        self.ax_overview.add_collection(self.overview_sticks); self.overview_sticks.set_visible(False)
        self.ax_overview.set_ylabel("Overview", fontsize=8); self.ax_overview.tick_params(axis="y", labelleft=False); self.ax_overview.grid(True, alpha=0.12)
        self.overview_viewport = Rectangle((0,0), 0, 1, transform=self.ax_overview.get_xaxis_transform(), fill=True, alpha=0.15, linewidth=1.0, zorder=5)
        self.ax_overview.add_patch(self.overview_viewport)

        self.ax_roi.set_title("ROI spectra"); self.ax_roi.set_xlabel("m/z"); self.ax_roi.set_ylabel("Intensity"); self.ax_roi.grid(True, alpha=0.18)
        self.empty_roi_text = self.ax_roi.text(0.5, 0.5, "Create/select an ROI and paint image pixels", transform=self.ax_roi.transAxes, ha="center", va="center")
        self.roi_lines: List = []
        self.roi_stick_collections: List[LineCollection] = []
        self.difference_line, = self.ax_roi.plot([], [], linestyle="--", linewidth=1.0, visible=False, label="ROI difference")
        self.difference_sticks = LineCollection([], linewidths=self._centroid_line_width(), linestyles="dashed", colors=[self.difference_line.get_color()], zorder=2)
        self.ax_roi.add_collection(self.difference_sticks); self.difference_sticks.set_visible(False)
        self.roi_hover_peak_marker, = self.ax_roi.plot([], [], marker="o", linestyle="None", markersize=5, visible=False, zorder=8)
        self.roi_hover_annotation = self.ax_roi.annotate("", xy=(0,0), xytext=(8,8), textcoords="offset points", fontsize=8, bbox=dict(boxstyle="round,pad=0.2", alpha=0.75), visible=False, annotation_clip=True); self.roi_hover_annotation.set_clip_path(self.ax_roi.patch)

        self.ion_artist = self.ax_img.imshow(np.zeros((2, 2)), origin="upper", interpolation="nearest", aspect="equal", cmap=self.cmap_var.get(), zorder=1)
        self.optical_artist = self.ax_img.imshow(np.zeros((2,2,4), dtype=float), origin="upper", interpolation="bilinear", aspect="auto", visible=False, zorder=3)
        self.ax_img.set_aspect("equal", adjustable="box")
        self.ax_img.set_title("Ion image")

        # Keep image data coordinates in pixel units, but present the pixel axes on
        # the top/right.  Secondary bottom/left axes display physical Width/Height in
        # micrometres when the HDF5 metadata contains spatial calibration.
        self.ax_img.set_xlabel("x pixel")
        self.ax_img.xaxis.set_label_position("top")
        self.ax_img.xaxis.tick_top()
        self.ax_img.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax_img.set_ylabel("y pixel")
        self.ax_img.yaxis.set_label_position("right")
        self.ax_img.yaxis.tick_right()
        self.ax_img.yaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax_img_um_x = self.ax_img.secondary_xaxis("bottom", functions=(lambda x: x, lambda x: x))
        self.ax_img_um_y = self.ax_img.secondary_yaxis("left", functions=(lambda y: y, lambda y: y))
        self.ax_img_um_x.set_xlabel("Width (µm)")
        self.ax_img_um_y.set_ylabel("Height (µm)")
        self.ax_img_um_x.set_visible(False)
        self.ax_img_um_y.set_visible(False)

        # Leave room between the right-side pixel axis and the intensity colorbar.
        self.colorbar = self.img_fig.colorbar(self.ion_artist, ax=self.ax_img, fraction=0.046, pad=0.10); self.colorbar.set_label("Intensity")
        self.roi_overlay_artists: List = []

        # Hold-Z magnifier is a persistent inset; only data/limits change.
        self.ax_magnifier = self.ax_total.inset_axes([0.67, 0.54, 0.31, 0.42])
        self.magnifier_line, = self.ax_magnifier.plot([], [], linewidth=0.8)
        self.magnifier_sticks = LineCollection([], linewidths=self._centroid_line_width(), colors=[self.magnifier_line.get_color()], zorder=2)
        self.ax_magnifier.add_collection(self.magnifier_sticks); self.magnifier_sticks.set_visible(False)
        self.ax_magnifier.tick_params(labelsize=7); self.ax_magnifier.grid(True, alpha=0.15); self.ax_magnifier.set_visible(False)
        self.spec_canvas.draw(); self.img_canvas.draw()

    def _configure_image_coordinate_axes(self):
        """Configure top/right pixel axes and bottom/left physical Width/Height axes.

        The Common HDF5 format stores image data in pixel coordinates.  Spatial
        calibration, when available, is represented by pixel_size_*_um or FOV
        metadata.  The secondary axes transform pixel *edges* so -0.5 maps to
        0 µm and N-0.5 maps to the full physical field of view.
        """
        self.ax_img.set_xlabel("x pixel")
        self.ax_img.xaxis.set_label_position("top")
        self.ax_img.xaxis.tick_top()
        self.ax_img.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax_img.set_ylabel("y pixel")
        self.ax_img.yaxis.set_label_position("right")
        self.ax_img.yaxis.tick_right()
        self.ax_img.yaxis.set_major_locator(MaxNLocator(integer=True))

        sx = getattr(self.data, "pixel_size_x_um", None) if self.data else None
        sy = getattr(self.data, "pixel_size_y_um", None) if self.data else None
        include_dims = bool(getattr(self, "ion_image_include_pixel_dimensions_var", None).get()) if hasattr(self, "ion_image_include_pixel_dimensions_var") else True
        self.ax_img.xaxis.set_visible(include_dims)
        self.ax_img.yaxis.set_visible(include_dims)
        if include_dims and sx is not None and float(sx) > 0:
            sx = float(sx)
            self.ax_img_um_x.set_functions((
                lambda x, scale=sx: (np.asarray(x) + 0.5) * scale,
                lambda u, scale=sx: np.asarray(u) / scale - 0.5,
            ))
            self.ax_img_um_x.set_visible(True)
            self.ax_img_um_x.set_xlabel("Width (µm)")
        else:
            self.ax_img_um_x.set_visible(False)

        if include_dims and sy is not None and float(sy) > 0:
            sy = float(sy)
            self.ax_img_um_y.set_functions((
                lambda y, scale=sy: (np.asarray(y) + 0.5) * scale,
                lambda u, scale=sy: np.asarray(u) / scale - 0.5,
            ))
            self.ax_img_um_y.set_visible(True)
            self.ax_img_um_y.set_ylabel("Height (µm)")
        else:
            self.ax_img_um_y.set_visible(False)

        self.img_canvas.draw_idle()

    def _bind_events(self):
        self.ax_total.callbacks.connect('xlim_changed',self._spectrum_xlim_changed)
        self.ax_roi.callbacks.connect('xlim_changed',self._spectrum_xlim_changed)
        self.spec_canvas.mpl_connect('resize_event',self._spectrum_resized)
        self.spec_canvas.mpl_connect("button_press_event", self._spectrum_press)
        self.spec_canvas.mpl_connect("button_release_event", self._spectrum_release)
        self.spec_canvas.mpl_connect("motion_notify_event", self._spectrum_motion)
        self.spec_canvas.mpl_connect("scroll_event", self._scroll_zoom)
        self.spec_canvas.mpl_connect("key_press_event", self._spectrum_key_press)
        self.spec_canvas.mpl_connect("key_release_event", self._spectrum_key_release)
        self.img_canvas.mpl_connect("scroll_event", self._scroll_zoom)
        self.img_canvas.mpl_connect("button_press_event", self._image_press)
        self.img_canvas.mpl_connect("motion_notify_event", self._image_motion)
        self.img_canvas.mpl_connect("button_release_event", self._image_release)
        self.img_canvas.mpl_connect("key_press_event", self._image_key_press)
        self.img_canvas.mpl_connect('resize_event',self._fit_image_title)
        img_widget = self.img_canvas.get_tk_widget()
        img_widget.bind("<Enter>", lambda _e: img_widget.focus_set())
        img_widget.bind("<KeyPress-Shift_L>", self._tk_shift_press, add="+")
        img_widget.bind("<KeyPress-Shift_R>", self._tk_shift_press, add="+")
        img_widget.bind("<KeyRelease-Shift_L>", self._tk_shift_release, add="+")
        img_widget.bind("<KeyRelease-Shift_R>", self._tk_shift_release, add="+")
        img_widget.bind("<Escape>", self._cancel_image_tool, add="+")
        spec_widget = self.spec_canvas.get_tk_widget()
        spec_widget.bind("<Enter>", lambda _e:spec_widget.focus_set())
        # TkAgg can lose Matplotlib's ``event.dblclick`` flag when the first
        # click causes a redraw (for example, selecting a new ion image).
        # Bind Tk's native double-click event as a backend-independent fallback.
        spec_widget.bind("<Double-Button-1>", self._tk_spectrum_double_click, add="+")

    def _cancel_image_tool(self, _event=None):
        self.close_spatial_crop_dialog()
        self.close_optical_crop_dialog()
        self.measurement_mode_var.set("None")
        self._measurement_pending = []
        self._landmark_capture = ""
        self._landmark_temp_ims = None
        self.status_var.set("Image measurement/landmark capture cancelled.")
        return "break"

    def _tk_spectrum_double_click(self, event):
        """Reliably reset the main spectrum view on a left-button double click.

        Tk reports Y coordinates from the top of the canvas whereas Matplotlib
        axes bounding boxes use a bottom-left origin.  We only reset when the
        double click lands inside the main total-spectrum axes, not the overview
        or ROI spectrum.  ``after_idle`` makes the reset occur after any normal
        Matplotlib button callback generated by the same physical click.
        """
        try:
            widget = self.spec_canvas.get_tk_widget()
            x = float(event.x)
            y = float(widget.winfo_height() - event.y)
            if self.ax_total.bbox.contains(x, y):
                self.after_idle(self.reset_spectrum_view)
        except (tk.TclError, AttributeError, TypeError, ValueError):
            pass

    def _tk_shift_press(self, _event=None):
        self._shift_down = True

    def _tk_shift_release(self, _event=None):
        self._shift_down = False
        if getattr(self, "_roi_edit_pending", False):
            self._roi_edit_pending = False
            self._roi_changed()

    def _event_has_shift(self, event) -> bool:
        """Return True when Shift is held for a Matplotlib/Tk mouse event."""
        if self._shift_down:
            return True
        key = str(getattr(event, "key", "") or "").lower()
        if "shift" in key:
            return True
        gui = getattr(event, "guiEvent", None)
        try:
            # Tk's Shift modifier mask is bit 0 (0x0001).
            return bool(int(getattr(gui, "state", 0)) & 0x0001)
        except Exception:
            return False

    def _event_has_control(self, event) -> bool:
        """Return True when Ctrl/Control is held for a Matplotlib/Tk event."""
        key = str(getattr(event, "key", "") or "").lower()
        if "control" in key or "ctrl" in key:
            return True
        gui = getattr(event, "guiEvent", None)
        try:
            # Tk's Control modifier mask is bit 2 (0x0004).
            return bool(int(getattr(gui, "state", 0)) & 0x0004)
        except Exception:
            return False

