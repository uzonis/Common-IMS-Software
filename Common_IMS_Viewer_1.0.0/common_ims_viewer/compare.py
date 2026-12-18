"""Workspace-level comparison of open experiments."""
from __future__ import annotations

import csv
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .responsive import OutlineTreeview, OutlineListbox
from .constants import APP_TITLE
from .settings import theme_palette


class CompareMixin:
    def _build_compare_tab(self):
        self.compare_tab = ttk.Frame(self.experiment_notebook, padding=8)
        main = ttk.Panedwindow(self.compare_tab, orient=tk.HORIZONTAL); main.pack(fill=tk.BOTH, expand=True)
        controls = ttk.Frame(main, padding=5); display = ttk.Frame(main, padding=5); main.add(controls, weight=1); main.add(display, weight=4)
        ttk.Label(controls, text="Compare open experiments", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        ttk.Label(controls, text="Select two or more open experiments. The current viewed layer and normalization of each experiment are used.", wraplength=280).pack(fill=tk.X, pady=(3,6))
        src = ttk.Frame(controls); src.pack(fill=tk.X, pady=(0,6))
        ttk.Label(src, text="Reference experiment:").pack(side=tk.LEFT)
        self.compare_source_var = tk.StringVar(value="")
        self.compare_source_combo = ttk.Combobox(src, textvariable=self.compare_source_var, state="readonly", width=24)
        self.compare_source_combo.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5,0))
        self.compare_list = OutlineListbox(controls, selectmode=tk.EXTENDED, exportselection=False, height=10)
        self.compare_list.pack(fill=tk.X)
        ttk.Button(controls, text="Refresh experiment list", command=self.refresh_compare_experiments).pack(fill=tk.X, pady=(4,0))
        self.compare_ppm_var = tk.DoubleVar(value=5.0)
        row = ttk.Frame(controls); row.pack(fill=tk.X, pady=(8,0)); ttk.Label(row, text="Peak match tolerance (ppm):").pack(side=tk.LEFT); ttk.Entry(row, textvariable=self.compare_ppm_var, width=8).pack(side=tk.RIGHT)
        self.compare_normalize_display_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text="Normalize spectra to maximum for display", variable=self.compare_normalize_display_var).pack(anchor="w", pady=(5,0))
        ttk.Button(controls, text="Overlay selected total spectra", command=self.compare_plot_spectra).pack(fill=tk.X, pady=(8,0))
        ttk.Button(controls, text="Compare selected peaks", command=self.compare_selected_peaks).pack(fill=tk.X, pady=(4,0))
        ttk.Button(controls, text="Export comparison table to CSV…", command=self.export_compare_csv).pack(fill=tk.X, pady=(4,0))
        ttk.Label(controls, text="Peak comparison matches the selected peak list from the reference experiment to each selected experiment by ppm tolerance.", wraplength=280).pack(fill=tk.X, pady=(7,0))

        self.compare_fig = Figure(figsize=(9,7), dpi=100, constrained_layout=True); self.compare_ax = self.compare_fig.add_subplot(111)
        self.compare_ax.set_xlabel("m/z"); self.compare_ax.set_ylabel("Intensity"); self.compare_ax.grid(True, alpha=0.15)
        self.compare_canvas = FigureCanvasTkAgg(self.compare_fig, master=display); self.compare_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        nav = NavigationToolbar2Tk(self.compare_canvas, display, pack_toolbar=False); nav.update(); nav.pack(fill=tk.X)
        tf = ttk.LabelFrame(display, text="Peak comparison", padding=4); tf.pack(fill=tk.BOTH, expand=False, pady=(6,0))
        self.compare_tree = OutlineTreeview(tf, show="headings", height=8); self.compare_tree.pack(fill=tk.BOTH, expand=True)
        self._compare_rows = []; self.refresh_compare_experiments(); self.apply_compare_theme()

    def apply_compare_theme(self):
        if not hasattr(self, "compare_ax"):
            return
        settings = getattr(self, "global_view_settings", {}) or {}
        p = theme_palette(bool(settings.get("dark_mode", False)))
        self.compare_fig.patch.set_facecolor(p["plot_bg"])
        self.compare_ax.set_facecolor(p["plot_bg"])
        self.compare_ax.tick_params(colors=p["fg"])
        self.compare_ax.xaxis.label.set_color(p["fg"]); self.compare_ax.yaxis.label.set_color(p["fg"]); self.compare_ax.title.set_color(p["fg"])
        for spine in self.compare_ax.spines.values(): spine.set_color(p["edge"])
        if self.compare_ax.get_legend() is not None:
            leg=self.compare_ax.get_legend(); leg.get_frame().set_facecolor(p["plot_bg"]); leg.get_frame().set_edgecolor(p["edge"])
            for t in leg.get_texts(): t.set_color(p["fg"])
        if hasattr(self, "compare_canvas"): self.compare_canvas.draw_idle()

    def refresh_compare_experiments(self):
        if not hasattr(self, "compare_list"): return
        previous = set(self.compare_list.curselection())
        self.compare_list.delete(0, tk.END)
        names = [os.path.basename(view.current_file) if view.current_file else f"Experiment {i+1}" for i, view in enumerate(self._experiments)]
        for name in names:
            self.compare_list.insert(tk.END, name)
        if hasattr(self, "compare_source_combo"):
            old = self.compare_source_var.get()
            self.compare_source_combo["values"] = names
            if old in names:
                self.compare_source_var.set(old)
            elif names:
                self.compare_source_var.set(names[0])
            else:
                self.compare_source_var.set("")
        for i in range(len(self._experiments)):
            if i in previous: self.compare_list.selection_set(i)

    def _compare_selected_views(self):
        inds = list(self.compare_list.curselection()) if hasattr(self, "compare_list") else []
        return [self._experiments[i] for i in inds if 0 <= i < len(self._experiments)]

    def compare_plot_spectra(self):
        views = self._compare_selected_views()
        if not views:
            messagebox.showinfo(APP_TITLE, "Select one or more experiments in the Compare tab.", parent=self); return
        self.compare_ax.clear(); self.compare_ax.grid(True, alpha=0.15); self.compare_ax.set_xlabel("m/z")
        normalized = bool(self.compare_normalize_display_var.get())
        for view in views:
            if not view.data: continue
            x = view.data.mz; y = np.asarray(view._current_total_spectrum(), dtype=float)
            if normalized:
                maximum = np.nanmax(y) if y.size else 0
                if maximum > 0: y = y/maximum
            label = os.path.basename(view.current_file)
            if view.data.representation == "centroid":
                # LineCollection-like vlines preserve the stick-spectrum convention.
                self.compare_ax.vlines(x, 0, y, linewidth=float(getattr(self, "global_view_settings", {}).get("centroid_line_width", 0.55)), alpha=0.65, label=label)
            else:
                self.compare_ax.plot(x, y, linewidth=0.75, label=label)
        self.compare_ax.set_ylabel("Relative intensity" if normalized else "Intensity")
        self.compare_ax.legend(fontsize=8, frameon=False); self.apply_compare_theme(); self.compare_canvas.draw_idle()

    def _compare_source_view(self):
        name = self.compare_source_var.get() if hasattr(self, "compare_source_var") else ""
        for i, view in enumerate(self._experiments):
            label = os.path.basename(view.current_file) if view.current_file else f"Experiment {i+1}"
            if label == name:
                return view
        return self._experiments[0] if self._experiments else None

    def compare_selected_peaks(self):
        source = self._compare_source_view()
        if source is None or not source.selected_peaks:
            messagebox.showinfo(APP_TITLE, "Select peaks in the reference experiment first.", parent=self); return
        views = self._compare_selected_views()
        if not views:
            messagebox.showinfo(APP_TITLE, "Select experiments to compare.", parent=self); return
        try: tol = max(0.0, float(self.compare_ppm_var.get()))
        except Exception: tol = 5.0
        targets = []
        seen = set()
        for peak in source.selected_peaks:
            key = source._peak_key(peak.mz)
            if key not in seen:
                targets.append((float(peak.mz), source.peak_annotations.get(key, ""))); seen.add(key)
        names = [os.path.basename(v.current_file) for v in views]
        cols = ("mz","annotation") + tuple(f"e{i}" for i in range(len(views)))
        self.compare_tree.configure(columns=cols)
        for c in self.compare_tree.get_children(): self.compare_tree.delete(c)
        self.compare_tree.heading("mz", text="Reference m/z"); self.compare_tree.column("mz", width=100)
        self.compare_tree.heading("annotation", text="Annotation"); self.compare_tree.column("annotation", width=150)
        for i,name in enumerate(names): self.compare_tree.heading(f"e{i}", text=name); self.compare_tree.column(f"e{i}", width=125)
        rows=[]
        for target, annotation in targets:
            row = {"mz":target,"annotation":annotation}
            vals=[]
            for view,name in zip(views,names):
                mzs = view.data.mz; pos = int(np.argmin(np.abs(mzs-target)))
                ppm = abs(float(mzs[pos])-target)/abs(target)*1e6 if target else float("inf")
                if ppm <= tol:
                    intensity = float(view._current_total_spectrum()[pos]); row[name] = intensity; row[name+" matched_mz"] = float(mzs[pos]); vals.append(f"{intensity:.7g}")
                else:
                    row[name] = float("nan"); row[name+" matched_mz"] = float("nan"); vals.append("")
            self.compare_tree.insert("", "end", values=(source._format_mz(target), annotation, *vals)); rows.append(row)
        self._compare_rows = rows

    def export_compare_csv(self):
        if not self._compare_rows:
            messagebox.showinfo(APP_TITLE, "Run a peak comparison first.", parent=self); return
        path = filedialog.asksaveasfilename(parent=self, title="Export experiment comparison", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path: return
        keys=[]
        for row in self._compare_rows:
            for key in row:
                if key not in keys: keys.append(key)
        with open(path,"w",newline="",encoding="utf-8") as fh:
            w=csv.DictWriter(fh,fieldnames=keys); w.writeheader(); w.writerows(self._compare_rows)
