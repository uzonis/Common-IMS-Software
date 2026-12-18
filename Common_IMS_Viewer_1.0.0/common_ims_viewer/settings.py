"""Global persistent viewer settings, themes and plot/title formatting."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .constants import DEFAULT_VIEW_SETTINGS


def settings_config_path() -> Path:
    override = os.environ.get("IMAGING_MS_VIEWER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".imaging_ms_viewer" / "config.json"


def normalize_view_settings(values=None):
    out = dict(DEFAULT_VIEW_SETTINGS)
    if isinstance(values, dict):
        # Keep nested shortcut mappings intact while ignoring unknown top-level
        # keys from future/older releases.
        out.update({k: values[k] for k in out if k in values})
    try:
        out["mz_decimals"] = max(1, min(10, int(out["mz_decimals"])))
    except Exception:
        out["mz_decimals"] = DEFAULT_VIEW_SETTINGS["mz_decimals"]
    try:
        out["graph_font_size"] = max(6, min(24, int(out["graph_font_size"])))
    except Exception:
        out["graph_font_size"] = DEFAULT_VIEW_SETTINGS["graph_font_size"]
    try:
        out["centroid_line_width"] = max(0.1, min(5.0, float(out["centroid_line_width"])))
    except Exception:
        out["centroid_line_width"] = DEFAULT_VIEW_SETTINGS["centroid_line_width"]
    try:
        memory=float(out['analysis_memory_mib'])
        if not 0<memory<float('inf'):raise ValueError('Memory allowance must be positive and finite.')
        out['analysis_memory_mib']=memory
    except (TypeError,ValueError):out['analysis_memory_mib']=1024.
    out["dark_mode"] = bool(out.get("dark_mode", False))
    try:
        out['ui_scale_percent'] = max(80,min(160,int(out['ui_scale_percent'])))
    except (ValueError,TypeError):
        out['ui_scale_percent'] = 100
    dividers = out["pane_dividers"]
    if (isinstance(dividers, (tuple, list)) and len(dividers) == 2
            and all(type(value) in (float, int) for value in dividers)
            and 0 <= dividers[0] <= dividers[1] <= 1):
        out["pane_dividers"] = tuple(dividers)
    else:
        out["pane_dividers"] = DEFAULT_VIEW_SETTINGS["pane_dividers"]
    shortcuts = out.get("keyboard_shortcuts", {})
    out["keyboard_shortcuts"] = {
        str(k): str(v).strip() for k, v in shortcuts.items()
        if str(k).strip() and str(v).strip()
    } if isinstance(shortcuts, dict) else {}
    for key in (
        "title_show_type", "title_show_mz", "title_show_window", "title_show_layer",
        "title_show_normalization", "title_show_experiment",
        "publication_include_title", "publication_include_axes",
        "publication_include_colorbar", "publication_include_scale_bar",
        "publication_include_annotations", "ion_image_include_pixel_dimensions",
    ):
        out[key] = bool(out[key])
    try:
        out["publication_dpi"] = max(72, min(2400, int(out["publication_dpi"])))
    except Exception:
        out["publication_dpi"] = DEFAULT_VIEW_SETTINGS["publication_dpi"]
    return out


def load_global_settings():
    path = settings_config_path()
    try:
        with path.open("r", encoding="utf-8") as fh:
            return normalize_view_settings(json.load(fh))
    except Exception:
        return normalize_view_settings()


def save_global_settings(values):
    values = normalize_view_settings(values)
    path = settings_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(values, fh, indent=2)
    tmp.replace(path)
    return path


def theme_palette(dark: bool):
    if dark:
        return {
            "bg": "#202124", "panel": "#252629", "field": "#303134",
            "fg": "#e8eaed", "muted": "#bdc1c6", "select": "#3c4043",
            "plot_bg": "#202124", "grid": "#5f6368", "edge": "#9aa0a6",
        }
    return {
        "bg": "#f0f0f0", "panel": "#f7f7f7", "field": "#ffffff",
        "fg": "#202124", "muted": "#5f6368", "select": "#d9e7f7",
        "plot_bg": "#ffffff", "grid": "#b0b0b0", "edge": "#444444",
    }


def apply_tk_theme(root, dark: bool):
    """Apply a consistent light/dark palette to ttk and classic Tk widgets."""
    import tkinter as tk
    from tkinter import ttk

    p = theme_palette(bool(dark))
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure(".", background=p["bg"], foreground=p["fg"], fieldbackground=p["field"])
    style.configure("TFrame", background=p["bg"])
    style.configure("TLabelframe", background=p["bg"], foreground=p["fg"])
    style.configure("TLabelframe.Label", background=p["bg"], foreground=p["fg"])
    style.configure("TLabel", background=p["bg"], foreground=p["fg"])
    style.configure("TButton", background=p["panel"], foreground=p["fg"])
    style.map("TButton", background=[("active", p["select"]), ("pressed", p["select"])])
    style.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
    style.configure("TRadiobutton", background=p["bg"], foreground=p["fg"])
    style.configure("TNotebook", background=p["bg"], borderwidth=0)
    style.configure("TNotebook.Tab", background=p["panel"], foreground=p["fg"], padding=(8, 4))
    style.map("TNotebook.Tab", background=[("selected", p["select"]), ("active", p["select"])])
    style.configure("Treeview", background=p["field"], fieldbackground=p["field"], foreground=p["fg"])
    style.configure("Outline.Treeview", background=p["field"], fieldbackground=p["field"],
                    foreground=p["fg"], outlinecolor=("#7ebeff" if dark else "#1466b8"))
    style.map("Outline.Treeview", background=[("selected",p["field"])], foreground=[])
    style.configure("Treeview.Heading", background=p["panel"], foreground=p["fg"])
    style.map("Treeview", background=[("selected", p["select"])])
    style.configure("TEntry", fieldbackground=p["field"], foreground=p["fg"])
    style.configure("TCombobox", fieldbackground=p["field"], foreground=p["fg"])
    style.configure("TSpinbox", fieldbackground=p["field"], foreground=p["fg"])
    try:
        root.configure(background=p["bg"])
    except Exception:
        pass

    def walk(widget):
        for child in widget.winfo_children():
            try:
                if isinstance(child, tk.Text):
                    child.configure(background=p["field"], foreground=p["fg"], insertbackground=p["fg"], selectbackground=p["select"])
                elif isinstance(child, tk.Listbox):
                    child.configure(background=p["field"], foreground=p["fg"], selectbackground=p["select"], selectforeground=p["fg"])
                    from .responsive import OutlineListbox
                    if isinstance(child,OutlineListbox):child.configure(selectbackground=p['field'])
                elif isinstance(child, tk.Canvas):
                    # Matplotlib canvases manage their own plot backgrounds.
                    pass
            except tk.TclError:
                pass
            walk(child)
    walk(root)
    return p


class SettingsMixin:
    def _mz_decimals(self) -> int:
        try:
            return max(1, min(10, int(self.mz_decimals_var.get())))
        except Exception:
            return 6

    def _format_mz(self, value: float) -> str:
        return f"{float(value):.{self._mz_decimals()}f}"

    def _centroid_line_width(self) -> float:
        try:
            return max(0.1, min(5.0, float(self.centroid_line_width_var.get())))
        except Exception:
            return 0.55

    def current_view_settings(self):
        base = dict(getattr(self, "_global_settings", {}) or {})
        base.update({
            "mz_decimals": int(self.mz_decimals_var.get()),
            "graph_font_size": int(self.graph_font_size_var.get()),
            "dark_mode": bool(getattr(self, "dark_mode_var", None).get()) if hasattr(self, "dark_mode_var") else bool(base.get("dark_mode", False)),
            "centroid_line_width": self._centroid_line_width(),
            "title_show_type": bool(self.title_show_type_var.get()),
            "title_show_mz": bool(self.title_show_mz_var.get()),
            "title_show_window": bool(self.title_show_window_var.get()),
            "title_show_layer": bool(self.title_show_layer_var.get()),
            "title_show_normalization": bool(self.title_show_normalization_var.get()),
            "title_show_experiment": bool(self.title_show_experiment_var.get()),
            "ion_image_include_pixel_dimensions": bool(getattr(self, "ion_image_include_pixel_dimensions_var", None).get()) if hasattr(self, "ion_image_include_pixel_dimensions_var") else bool(base.get("ion_image_include_pixel_dimensions", True)),
        })
        return normalize_view_settings(base)

    def apply_global_settings(self, values, redraw=True):
        values = normalize_view_settings(values)
        self._global_settings = dict(values)
        self.mz_decimals_var.set(values["mz_decimals"])
        self.graph_font_size_var.set(values["graph_font_size"])
        self.dark_mode_var.set(values["dark_mode"])
        self.centroid_line_width_var.set(values["centroid_line_width"])
        self.title_show_type_var.set(values["title_show_type"])
        self.title_show_mz_var.set(values["title_show_mz"])
        self.title_show_window_var.set(values["title_show_window"])
        self.title_show_layer_var.set(values["title_show_layer"])
        self.title_show_normalization_var.set(values["title_show_normalization"])
        self.title_show_experiment_var.set(values["title_show_experiment"])
        if hasattr(self, "ion_image_include_pixel_dimensions_var"): self.ion_image_include_pixel_dimensions_var.set(values["ion_image_include_pixel_dimensions"])
        if redraw:
            self.apply_view_settings()

    def _image_title_from_context(self, context=None) -> str:
        context = context or getattr(self, "last_image_context", None) or {"type": "Ion image"}
        parts = []
        kind = str(context.get("type", "Ion image"))
        if self.title_show_type_var.get():
            parts.append(kind)

        if self.title_show_mz_var.get():
            ions = context.get("ions")
            if ions:
                formatted = [self._format_mz(m) for m in ions]
                if len(formatted) <= 5:
                    parts.append("m/z " + ", ".join(formatted))
                else:
                    parts.append(f"{len(formatted)} ions")
            elif context.get("mz") is not None:
                parts.append(f"m/z {self._format_mz(context['mz'])}")

        if self.title_show_window_var.get() and context.get("window") is not None:
            parts.append(f"± {context['window']:g} {context.get('unit', 'Da')}")

        if self.title_show_layer_var.get() and getattr(self, "data", None) is not None:
            parts.append(f"Layer {self.data.layer_label(self.current_layer)}")

        if self.title_show_normalization_var.get() and (kind != "TIC image" or self.normalization_var.get()!='Raw'):
            parts.append(str(self.normalization_var.get()) + " normalization")

        if self.title_show_experiment_var.get() and getattr(self, "current_file", ""):
            parts.append(os.path.basename(self.current_file))

        return " — ".join(parts) if parts else kind

    def _apply_plot_theme(self):
        if not hasattr(self, "spec_fig"):
            return
        p = theme_palette(bool(self.dark_mode_var.get()))
        axes = [self.ax_total, self.ax_overview, self.ax_roi, self.ax_img, self.ax_magnifier]
        if hasattr(self, "ax_roi_results"):
            axes.append(self.ax_roi_results)
        for fig in (self.spec_fig, self.img_fig):
            fig.patch.set_facecolor(p["plot_bg"])
        for ax in axes:
            ax.set_facecolor(p["plot_bg"])
            ax.tick_params(colors=p["fg"])
            ax.xaxis.label.set_color(p["fg"]); ax.yaxis.label.set_color(p["fg"]); ax.title.set_color(p["fg"])
            for spine in ax.spines.values(): spine.set_color(p["edge"])
        for sec in (self.ax_img_um_x, self.ax_img_um_y):
            sec.tick_params(colors=p["fg"])
            sec.xaxis.label.set_color(p["fg"]); sec.yaxis.label.set_color(p["fg"])
            for spine in sec.spines.values(): spine.set_color(p["edge"])
        self.colorbar.ax.tick_params(colors=p["fg"])
        self.colorbar.ax.yaxis.label.set_color(p["fg"])
        try:
            self.colorbar.outline.set_edgecolor(p["edge"])
        except Exception:
            pass
        for text in (self.empty_roi_text, self.hover_annotation, self.roi_hover_annotation):
            text.set_color(p["fg"])
        for art in getattr(self, "_peak_label_artists", []): art.set_color(p["fg"])
        for art in getattr(self, "_roi_peak_label_artists", []): art.set_color(p["fg"])

    def _apply_centroid_line_width(self):
        if not hasattr(self, "total_sticks"):
            return
        lw = self._centroid_line_width()
        for collection in (self.total_sticks, self.overview_sticks, self.magnifier_sticks, self.difference_sticks):
            collection.set_linewidths(lw)
        for collection in getattr(self, "roi_stick_collections", []):
            collection.set_linewidths(lw)
        for collection in getattr(self, "_dp_spectrum_overlay_sticks", []):
            collection.set_linewidths(lw)

    def apply_view_settings(self):
        """Apply global display settings without rebuilding Matplotlib figures."""
        if not hasattr(self, "ax_total"):
            return
        try:
            fs = max(6, min(24, int(self.graph_font_size_var.get())))
        except Exception:
            fs = 9
        small = max(6, fs - 2)
        axes = [self.ax_total, self.ax_roi, self.ax_img]
        if hasattr(self, "ax_roi_results"):
            axes.append(self.ax_roi_results)
        for ax in axes:
            ax.title.set_fontsize(fs + 1)
            ax.xaxis.label.set_fontsize(fs)
            ax.yaxis.label.set_fontsize(fs)
            ax.tick_params(labelsize=max(6, fs - 1))
        self.ax_overview.xaxis.label.set_fontsize(small)
        self.ax_overview.yaxis.label.set_fontsize(small)
        self.ax_overview.tick_params(labelsize=small)
        self.ax_magnifier.tick_params(labelsize=small)
        self.ax_img_um_x.xaxis.label.set_fontsize(fs)
        self.ax_img_um_y.yaxis.label.set_fontsize(fs)
        self.ax_img_um_x.tick_params(labelsize=max(6, fs - 1))
        self.ax_img_um_y.tick_params(labelsize=max(6, fs - 1))
        self.colorbar.ax.tick_params(labelsize=max(6, fs - 1))
        self.colorbar.ax.yaxis.label.set_fontsize(fs)
        self.hover_annotation.set_fontsize(max(6, fs - 1))
        self.roi_hover_annotation.set_fontsize(max(6, fs - 1))
        for art in getattr(self, "_peak_label_artists", []): art.set_fontsize(small)
        for art in getattr(self, "_roi_peak_label_artists", []): art.set_fontsize(small)
        self._apply_centroid_line_width()
        self._apply_plot_theme()
        if hasattr(self, "apply_data_processing_theme"):
            self.apply_data_processing_theme(draw=False)

        if getattr(self, "last_image_context", None) is not None:
            self.last_image_title = self._image_title_from_context(self.last_image_context)
            self.ax_img.set_title(self.last_image_title)
            self._fit_image_title()
        if getattr(self, "data", None) is not None:
            self.refresh_peak_list()
            self._refresh_selected_peak_tree()
            self._update_peak_labels()
            self._update_roi_peak_labels()
            if self.auto_y_var.get(): self._autoscale_total_y()
            if self.roi_auto_y_var.get(): self._autoscale_roi_y()
        self.spec_canvas.draw_idle()
        self.img_canvas.draw_idle()
