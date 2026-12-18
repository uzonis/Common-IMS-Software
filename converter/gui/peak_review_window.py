from __future__ import annotations
"""Interactive master-peak review plot and sortable table."""
import json
from typing import Optional, Dict, Any
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from ..peak_tables import export_master_peak_table_to_file
from ..peak_provenance import peak_source_details
from ..review_logic import _master_peak_metadata_rows
from .spectrum_graph import SpectrumGraphPanel

class PeakReviewWindow:
    """Interactive review of a generated global or per-file peak table."""

    def __init__(
        self,
        parent,
        mass_axis: np.ndarray,
        peaktable: np.ndarray,
        master_mzs: np.ndarray,
        source_metadata: Optional[Dict[str, Any]] = None,
        source_spectrum: Optional[np.ndarray] = None,
        title: str = "Detected master peaks",
        on_delete=None,
    ):
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.geometry("1240x820")
        self.window.minsize(950, 620)
        self.mass_axis = np.asarray(mass_axis, dtype=np.float64)
        self.peaktable = np.asarray(peaktable, dtype=np.float64)
        self.mzs = np.asarray(master_mzs, dtype=np.float64)
        self.metadata = source_metadata or {}
        self.source_spectrum = None if source_spectrum is None else np.asarray(source_spectrum, dtype=np.float64)
        self.selected_marker = None
        self.selected_begin_marker = None
        self.selected_end_marker = None
        self._last_selected_index: Optional[int] = None
        self._sort_ascending: Dict[str, bool] = {}
        self.on_delete = on_delete
        self._checked_rows = set()
        self._delete_anchor = None
        self._delete_drag_start = None
        self._delete_drag_checked = None
        self._delete_drag_value = True
        self._delete_drag_changed = False

        outer = ttk.Frame(self.window, padding=6)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(1, weight=3)
        outer.rowconfigure(2, weight=2)
        outer.columnconfigure(0, weight=1)

        summary_frame = ttk.Frame(outer)
        summary_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 6))
        summary_frame.columnconfigure(0, weight=1)
        self.summary_label = ttk.Label(summary_frame, text=self._build_summary_text(), justify="left", wraplength=930)
        self.summary_label.grid(row=0, column=0, sticky=(tk.W, tk.E))
        ttk.Button(summary_frame, text="Export peak table…", command=self._export_peak_table).grid(row=0, column=2, sticky=tk.E, padx=(8, 0))

        plot_frame = ttk.Frame(outer)
        plot_frame.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.W, tk.E))
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)
        # TIC mass-spectrum graph ported from the Imaging-MS viewer: main
        # spectrum, hover readout, wheel zoom, drag pan,
        # Auto-Y / log controls and a Home-reset toolbar.
        self.graph = SpectrumGraphPanel(
            plot_frame, figsize=(10.5, 4.5), overview=False, auto_y=True,
            on_click=self._on_plot_click,
        )
        self.graph.frame.grid(row=0, column=0, sticky=(tk.N, tk.S, tk.W, tk.E))
        self.graph.set_xlabel("m/z")
        self.graph.set_ylabel("Intensity")
        self.figure = self.graph.figure
        self.ax = self.graph.ax
        self.canvas = self.graph.canvas
        self.toolbar = self.graph.toolbar
        self._peak_trace_artists = []

        table_frame = ttk.Frame(outer)
        table_frame.grid(row=2, column=0, sticky=(tk.N, tk.S, tk.W, tk.E), pady=(6, 0))
        table_frame.rowconfigure(1, weight=1)
        table_frame.columnconfigure(0, weight=1)
        table_controls = ttk.Frame(table_frame)
        table_controls.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        self.peak_source_button = ttk.Button(
            table_controls, text="Peak Source", command=self._show_peak_source,
            state=tk.DISABLED,
        )
        self.peak_source_button.pack(side=tk.LEFT)
        ttk.Label(table_controls, text="Select a peak, then click Peak Source to view supporting images.").pack(
            side=tk.LEFT, padx=(10, 0)
        )
        self.columns = (
            "delete", "peak", "mz", "width_bins", "begin_mz", "end_mz", "area", "snr",
            "regions", "images", "candidates", "mz_std",
        )
        self.tree = ttk.Treeview(table_frame, columns=self.columns, show="headings", selectmode="browse")
        headings = {
            "delete": "Delete peak", "peak": "Peak", "mz": "Centroid m/z", "width_bins": "Width bins",
            "begin_mz": "Begin m/z", "end_mz": "End m/z", "area": "Area/proxy", "snr": "SNR",
            "regions": "Region support", "images": "Image support", "candidates": "Local candidates", "mz_std": "m/z std",
        }
        widths = {"delete": 85, "peak": 55, "mz": 105, "width_bins": 75, "begin_mz": 105, "end_mz": 105, "area": 105, "snr": 85, "regions": 85, "images": 80, "candidates": 95, "mz_std": 85}
        for col in self.columns:
            self.tree.heading(col, text=headings[col])
            if col != "delete":
                self.tree.heading(col, command=lambda c=col: self._sort_table(c))
            self.tree.column(col, width=widths[col], anchor=tk.CENTER if col in ("delete", "peak", "width_bins") else tk.E)
        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.W, tk.E))
        yscroll.grid(row=1, column=1, sticky=(tk.N, tk.S))
        xscroll.grid(row=2, column=0, sticky=(tk.W, tk.E))

        controls = ttk.Frame(table_frame)
        controls.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        self.delete_button = ttk.Button(
            controls, text="Delete selected peaks", command=self._delete_selected_peaks, state=tk.DISABLED,
        )
        self.delete_button.pack(side=tk.LEFT)
        ttk.Label(controls, text="Tick boxes, drag across rows, or Shift-click to mark a range.").pack(
            side=tk.LEFT, padx=8,
        )
        self.tree.bind("<Button-1>", self._start_delete_range)
        self.tree.bind("<B1-Motion>", self._drag_delete_range)
        self.tree.bind("<ButtonRelease-1>", self._finish_delete_range)
        self.tree.bind("<space>", self._toggle_focused_delete_row)

        self.cluster_rows = _master_peak_metadata_rows(self.metadata, len(self.mzs))
        self.table_df = self._build_table_dataframe()
        self._populate_table_from_dataframe()
        self._draw_plot()
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)

    def _build_table_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Peak review table requires pandas. Install with: pip install pandas") from exc
        rows = []
        for i, mz in enumerate(self.mzs):
            row = self.peaktable[i]
            stats = self.cluster_rows[i] if i < len(self.cluster_rows) else {}
            b = max(0, min(int(round(row[0])), self.mass_axis.size - 1))
            e = max(0, min(int(round(row[1])), self.mass_axis.size - 1))
            rows.append({
                "peak": int(i + 1), "mz": float(mz), "width_bins": int(e - b + 1),
                "begin_mz": float(self.mass_axis[b]), "end_mz": float(self.mass_axis[e]),
                "area": float(stats.get("median_local_area", stats.get("area", row[4])) or 0.0),
                "snr": np.nan if stats.get("median_snr", stats.get("snr")) is None else float(stats.get("median_snr", stats.get("snr"))),
                "regions": stats.get("region_support", np.nan), "images": stats.get("image_support", np.nan),
                "candidates": stats.get("candidate_count", np.nan), "mz_std": stats.get("mz_std", np.nan),
                "source_index": int(i),
            })
        return pd.DataFrame(rows, columns=(*self.columns[1:], "source_index"))

    def _format_cell(self, col, value):
        if value is None:
            return ""
        if isinstance(value, float) and np.isnan(value):
            return ""
        if isinstance(value, float) and np.isposinf(value):
            return "inf"
        if isinstance(value, float) and np.isneginf(value):
            return "-inf"
        if col in ("peak", "width_bins", "regions", "images", "candidates"):
            try: return str(int(value))
            except Exception: return ""
        if col in ("mz", "begin_mz", "end_mz"):
            return f"{float(value):.8f}"
        if col in ("area",): return f"{float(value):.5g}"
        if col in ("snr",): return f"{float(value):.3g}"
        if col in ("mz_std",): return f"{float(value):.4g}"
        return str(value)

    def _populate_table_from_dataframe(self):
        self.tree.delete(*self.tree.get_children())
        if hasattr(self, "peak_source_button"):
            self.peak_source_button.configure(state=tk.DISABLED)
        for _, row in self.table_df.iterrows():
            source_index = int(row["source_index"])
            values = (
                self._delete_checkbox(str(source_index)),
                *(self._format_cell(col, row[col]) for col in self.columns[1:]),
            )
            self.tree.insert("", tk.END, iid=str(source_index), values=values)

    def _delete_checkbox(self, row):
        if self.on_delete is None:
            return ""
        return "\u2611" if row in self._checked_rows else "\u2610"

    def _set_checked_rows(self, rows):
        changed = self._checked_rows ^ rows
        self._checked_rows = rows
        for row in changed:
            if self.tree.exists(row):
                self.tree.set(row, "delete", self._delete_checkbox(row))
        self.delete_button.configure(state=tk.NORMAL if rows and self.on_delete else tk.DISABLED)

    def _rows_between(self, first, last):
        rows = self.tree.get_children()
        low, high = sorted((self.tree.index(first), self.tree.index(last)))
        return set(rows[low:high + 1])

    def _start_delete_range(self, event):
        row = self.tree.identify_row(event.y)
        if not row or self.tree.identify_region(event.x, event.y) not in {"tree", "cell"} or self.on_delete is None:
            return
        if event.state & 0x0001 and self._delete_anchor:
            self._set_checked_rows(self._checked_rows | self._rows_between(self._delete_anchor, row))
            return "break"
        self._delete_anchor = self._delete_drag_start = row
        self._delete_drag_checked = self._checked_rows.copy()
        checkbox = self.tree.identify_column(event.x) == "#1"
        self._delete_drag_value = not checkbox or row not in self._checked_rows
        if checkbox:
            self._toggle_focused_delete_row(row=row)
            self.tree.focus(row)
            self.tree.focus_set()
            return "break"

    def _drag_delete_range(self, event):
        if self._delete_drag_start is None:
            return
        y = event.y
        if y >= self.tree.winfo_height():
            self.tree.yview_scroll(1, "units")
            y = self.tree.winfo_height() - 3
        elif y < 0:
            self.tree.yview_scroll(-1, "units")
            y = next((bbox[1] for item in self.tree.get_children() if (bbox := self.tree.bbox(item))), 0)
        row = self.tree.identify_row(y)
        if row and (row != self._delete_drag_start or self._delete_drag_changed):
            self._delete_drag_changed = True
            span = self._rows_between(self._delete_drag_start, row)
            original = self._delete_drag_checked
            self._set_checked_rows(original | span if self._delete_drag_value else original - span)
        return "break"

    def _finish_delete_range(self, _event):
        self._delete_drag_start = None
        self._delete_drag_checked = None
        self._delete_drag_changed = False

    def _toggle_focused_delete_row(self, _event=None, *, row=None):
        row = row or self.tree.focus()
        if row and self.on_delete:
            self._delete_anchor = row
            self._set_checked_rows(self._checked_rows ^ {row})
        return "break"

    def _delete_selected_peaks(self):
        if self._checked_rows and self.on_delete:
            self.on_delete(sorted(int(row) for row in self._checked_rows))

    def _sort_table(self, column: str):
        if self.table_df.empty or column not in self.table_df.columns:
            return
        ascending = not self._sort_ascending.get(column, False)
        self._sort_ascending[column] = ascending
        try:
            self.table_df = self.table_df.sort_values(column, ascending=ascending, na_position="last", kind="mergesort")
        except Exception:
            return
        self._populate_table_from_dataframe()

    def _build_summary_text(self) -> str:
        source_mode = str((self.metadata or {}).get("source_mode", "peak table"))
        review = (self.metadata or {}).get("review_filter", {}) or {}
        extra = ""
        if review:
            extra = f" | review filter: {review.get('input_peak_count', len(self.mzs)):,} → {review.get('output_peak_count', len(self.mzs)):,} peaks"
        if "spatial_consensus" in source_mode:
            region = "ROI" if source_mode.endswith("_roi") else "grid"
            trace_description = f"the mean of the TIC-normalized {region} spectra"
        elif source_mode.startswith("per_file"):
            trace_description = "the aligned total spectrum for this input"
        else:
            trace_description = "the mean aligned total spectrum across inputs"
        deleted = len(self.metadata.get("deleted_peaks", []))
        if deleted:
            extra += f" | {deleted:,} deleted"
        return (
            f"{len(self.mzs):,} detected peaks | source: {source_mode}{extra}. "
            f"The background trace is {trace_description}. Use the toolbar to zoom/pan; "
            "click a centroid marker to select its table row. Click a table heading to sort."
        )

    def _plot_peak_heights(self) -> np.ndarray:
        if self.source_spectrum is not None and self.source_spectrum.size == self.mass_axis.size and len(self.mzs):
            heights = np.interp(self.mzs,self.mass_axis,self.source_spectrum)
            return np.nan_to_num(heights, nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray([float(self.cluster_rows[i].get("median_local_area", self.peaktable[i, 4]) or 0.0) for i in range(len(self.mzs))], dtype=np.float64)

    def _draw_plot(self) -> None:
        source_mode = str((self.metadata or {}).get("source_mode", ""))
        per_file = source_mode.startswith("per_file")
        # Feed the TIC spectrum through the ported viewer graph (main trace +
        # peak markers are drawn on top afterwards.
        if self.source_spectrum is not None and self.source_spectrum.size == self.mass_axis.size:
            y = np.nan_to_num(self.source_spectrum, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            y = np.zeros_like(self.mass_axis)
        is_spatial = "spatial_consensus" in source_mode
        self.graph.set_ylabel("TIC-normalized intensity" if is_spatial else "Intensity")
        self.graph.set_spectrum(
            self.mass_axis, y, centroid=False,
            title="Per-file peak table" if per_file else "Master peak table",
        )
        for artist in self._peak_trace_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._peak_trace_artists = []
        heights = self._plot_peak_heights()
        marker_heights = np.zeros_like(self.mass_axis)
        if self.mass_axis.size and self.mzs.size:
            rows = np.clip(np.searchsorted(self.mass_axis, self.mzs), 0, self.mass_axis.size - 1)
            np.maximum.at(marker_heights, rows, heights)
        self.graph.extra_autoscale_arrays = [marker_heights]
        # 0.7.0 colour invariant (mirrors spectrum_graph.py _ensure_main_artists
        # and its 0.6.0 colour-cycle flicker note): every artist this window
        # creates — the recreate-per-refresh centroid scatter and peak vlines
        # below, the persistent selection markers, and the master preview fed
        # through the reused tuning-window SpectrumGraphPanel whose line and
        # stick artists are pinned tab:blue — must carry an explicit colour.
        # The teardown just above recreates the trace artists on every refresh,
        # so an artist left on the axes property cycle would advance the cycle
        # iterator and shift colour with each refresh.
        if len(self.mzs):
            self._peak_trace_artists.append(self.ax.scatter(self.mzs, heights, s=18, marker="o", color="tab:red", label="Detected peak centroids", zorder=3))
            self._peak_trace_artists.append(self.ax.vlines(self.mzs, 0.0, heights, linewidth=0.45, alpha=0.45, color="tab:red", zorder=2))
        self.ax.grid(True, alpha=0.18)
        if self.source_spectrum is not None or len(self.mzs):
            self.ax.legend(loc="upper right")
        # Selection markers persist across refreshes: creating them per draw
        # leaked the previous refresh's axvlines onto the axes permanently.
        # They pin explicit colours for the same 0.7.0 invariant: peaks are
        # tab:red, so the selected centroid line is tab:purple and the
        # begin/end integral bounds pair tab:orange — never a cycle colour.
        if self.selected_marker is None:
            self.selected_marker = self.ax.axvline(0.0, linewidth=1.3, linestyle="--", visible=False, label="Selected centroid", color="tab:purple")
            self.selected_begin_marker = self.ax.axvline(0.0, linewidth=1.0, linestyle=":", visible=False, color="tab:orange")
            self.selected_end_marker = self.ax.axvline(0.0, linewidth=1.0, linestyle=":", visible=False, color="tab:orange")
        else:
            self.selected_marker.set_visible(False)
            self.selected_begin_marker.set_visible(False)
            self.selected_end_marker.set_visible(False)
        if self.graph.auto_y_var.get():
            self.graph.autoscale_y()
        self.canvas.draw_idle()


    def update_data(
        self,
        mass_axis: np.ndarray,
        peaktable: np.ndarray,
        master_mzs: np.ndarray,
        *,
        source_metadata: Optional[Dict[str, Any]] = None,
        source_spectrum: Optional[np.ndarray] = None,
        title: Optional[str] = None,
        on_delete=None,
    ) -> None:
        """Refresh the existing review window without recreating the Toplevel."""
        old_xlim = self.ax.get_xlim() if self.ax.has_data() else None
        old_ylim = self.ax.get_ylim() if self.ax.has_data() else None
        self.mass_axis = np.asarray(mass_axis, dtype=np.float64)
        self.peaktable = np.asarray(peaktable, dtype=np.float64)
        self.mzs = np.asarray(master_mzs, dtype=np.float64)
        self.metadata = source_metadata or {}
        self.source_spectrum = None if source_spectrum is None else np.asarray(source_spectrum, dtype=np.float64)
        self.cluster_rows = _master_peak_metadata_rows(self.metadata, len(self.mzs))
        self.table_df = self._build_table_dataframe()
        self._last_selected_index = None
        self.on_delete = on_delete
        self._set_checked_rows(set())
        self._delete_anchor = None
        self._finish_delete_range(None)
        if title:
            self.window.title(title)
        self.summary_label.configure(text=self._build_summary_text())
        self._populate_table_from_dataframe()
        self._draw_plot()
        if old_xlim is not None and self.mass_axis.size:
            axis_min, axis_max = float(self.mass_axis[0]), float(self.mass_axis[-1])
            if old_xlim[1] >= axis_min and old_xlim[0] <= axis_max:
                self.ax.set_xlim(old_xlim)
                if self.graph.auto_y_var.get():
                    self.graph.autoscale_y()
                elif old_ylim is not None:
                    self.ax.set_ylim(old_ylim)
                self.canvas.draw_idle()
            else:
                self.graph.reset_view()
        self.window.deiconify()
        self.window.lift()

    def _export_peak_table(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.window, title="Export reusable master peak table", defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("Excel workbook", "*.xlsx")])
        if not path: return
        try:
            saved = export_master_peak_table_to_file(path, self.peaktable, self.mzs, self.mass_axis, source_metadata=self.metadata)
            messagebox.showinfo("Peak table exported", f"Saved reusable peak table:\n{saved}", parent=self.window)
        except Exception as exc:
            messagebox.showerror("Peak table export", str(exc), parent=self.window)

    def _select_peak(self, index: int, *, update_tree: bool = True) -> None:
        index = int(index)
        if not (0 <= index < len(self.mzs)): return
        iid = str(index)
        if update_tree and self.tree.exists(iid):
            self.tree.selection_set(iid); self.tree.focus(iid); self.tree.see(iid)
        if self._last_selected_index == index: return
        self._last_selected_index = index
        self.peak_source_button.configure(state=tk.NORMAL)
        mz = float(self.mzs[index])
        if self.selected_marker is not None:
            self.selected_marker.set_xdata([mz, mz]); self.selected_marker.set_visible(True)
        row = self.peaktable[index]
        begin_i = max(0, min(int(round(row[0])), self.mass_axis.size - 1))
        end_i = max(0, min(int(round(row[1])), self.mass_axis.size - 1))
        begin_mz = float(self.mass_axis[begin_i])
        end_mz = float(self.mass_axis[end_i])
        if self.selected_begin_marker is not None:
            self.selected_begin_marker.set_xdata([begin_mz, begin_mz]); self.selected_begin_marker.set_visible(True)
        if self.selected_end_marker is not None:
            self.selected_end_marker.set_xdata([end_mz, end_mz]); self.selected_end_marker.set_visible(True)
        self.ax.set_title(
            f"Selected peak {index + 1}: centroid {mz:.8f} | integrated {begin_mz:.8f}–{end_mz:.8f} m/z"
        )
        self.canvas.draw_idle()

    def _on_plot_click(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or len(self.mzs) == 0 or getattr(self.toolbar, "mode", ""):
            return
        x = float(event.xdata); pos = int(np.searchsorted(self.mzs, x, side="left")); candidates = []
        if pos < len(self.mzs): candidates.append(pos)
        if pos > 0: candidates.append(pos - 1)
        if not candidates: return
        index = min(candidates, key=lambda i: abs(float(self.mzs[i]) - x))
        peak_x_px = float(self.ax.transData.transform((float(self.mzs[index]), 0.0))[0])
        if event.x is not None and abs(peak_x_px - float(event.x)) > 10.0: return
        self._select_peak(index, update_tree=True)

    def _show_peak_source(self, _event=None) -> None:
        """Show stored provenance for the selected, stable (unsorted) peak index."""
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Peak Source", "Select a peak in the table first.", parent=self.window)
            return
        index = int(selected[0])
        if not (0 <= index < len(self.mzs)):
            return
        stat = self.cluster_rows[index] if index < len(self.cluster_rows) else {}
        details = peak_source_details(stat)
        popup = tk.Toplevel(self.window)
        popup.title(f"Peak Source — peak {index + 1} | m/z {self.mzs[index]:.8f}")
        popup.geometry("920x410")
        popup.minsize(600, 310)
        popup.transient(self.window)
        frame = ttk.Frame(popup, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text=f"Peak {index + 1} — centroid {self.mzs[index]:.8f} m/z",
                  font=("TkDefaultFont", 11, "bold")).pack(anchor=tk.W, pady=(0, 5))
        mode = str((self.metadata or {}).get("source_mode", ""))
        evidence = str(stat.get("source_evidence", ""))
        note = ("Spatial consensus: listed images contain one or more supporting local-region peaks."
                if "spatial_consensus" in mode else
                "Combined SUMSPECTRA: each listed image has a separately detected matching peak."
                if mode == "all_sumspectra" else
                "Source identities as recorded in the generated/imported peak table.")
        ttk.Label(frame, text=note, wraplength=860).pack(anchor=tk.W, pady=(0, 8))
        if not details:
            ttk.Label(frame, text=(
                "No supporting-image identity is recorded for this peak. "
                "For combined spectra, this can mean no individual image passed the peak detector "
                "at the same mass; imported and older tables may lack provenance."
            ), wraplength=850).pack(anchor=tk.W)
        else:
            ttk.Label(frame, text=f"Supporting images: {len(details)}", font=("TkDefaultFont", 10, "bold")).pack(
                anchor=tk.W, pady=(0, 6))
            list_frame = ttk.Frame(frame)
            list_frame.pack(fill=tk.BOTH, expand=True)
            list_frame.columnconfigure(0, weight=1)
            list_frame.rowconfigure(0, weight=1)
            columns = ("image", "source", "path")
            tree = ttk.Treeview(list_frame, columns=columns, show="headings", selectmode="browse")
            for column, title, width in (("image", "Image", 270),
                                          ("source", "Source #", 80), ("path", "Source path", 520)):
                tree.heading(column, text=title)
                tree.column(column, width=width, anchor=tk.W)
            for row_number, item in enumerate(details):
                idx = item.get("image_index")
                tree.insert("", tk.END, iid=str(row_number), values=(
                    item.get("name", item.get("display_name", "")),
                    "" if idx is None else int(idx) + 1,
                    item.get("path", ""),
                ))
            scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=tree.yview)
            xscroll = ttk.Scrollbar(list_frame, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=scrollbar.set, xscrollcommand=xscroll.set)
            tree.grid(row=0, column=0, sticky="nsew")
            scrollbar.grid(row=0, column=1, sticky="ns")
            xscroll.grid(row=1, column=0, sticky="ew")
        ttk.Button(frame, text="Close", command=popup.destroy).pack(anchor=tk.E, pady=(8, 0))

    def _on_tree_select(self, _event=None) -> None:
        selected = self.tree.selection()
        if selected:
            try: self._select_peak(int(selected[0]), update_tree=False)
            except Exception: pass
