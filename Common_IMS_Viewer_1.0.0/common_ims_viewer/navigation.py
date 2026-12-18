"""Spectrum and ion-image navigation, peak hit-testing, and ROI drawing gestures."""
import csv
import json
import math
import os
import tkinter as tk
from dataclasses import asdict
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from .spectrum_limits import set_y_limits, zoom_y,intensity_tick
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib import colormaps
from matplotlib.transforms import Affine2D
from PIL import Image, ImageOps

from .constants import APP_TITLE, SESSION_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar
from .peak_label_layout import place_full_peak_label


class NavigationMixin:
    def _is_roi_spectrum_axis(self, axis) -> bool:
        """Return True for the ROI axis or its processing-result twin axis."""
        return axis is self.ax_roi or axis is getattr(self, "ax_roi_results", None)

    def _base_spectrum_axis(self, axis):
        """Map the processing-result twin axis to the ROI axis for shared navigation."""
        return self.ax_roi if self._is_roi_spectrum_axis(axis) else axis

    def _reset_view_history(self):
        if not self.data: return
        self.view_history=[]; self.view_history_index=-1; self._record_view(force=True)

    def _view_state(self):
        return (tuple(map(float,self.ax_total.get_xlim())), tuple(map(float,self.ax_total.get_ylim())))

    def _record_view(self, force=False):
        state=self._view_state()
        if not force and self.view_history and all(abs(a-b)<1e-12 for p,q in zip(state,self.view_history[self.view_history_index]) for a,b in zip(p,q)):
            return
        if self.view_history_index < len(self.view_history)-1:
            self.view_history=self.view_history[:self.view_history_index+1]
        self.view_history.append(state); self.view_history=self.view_history[-100:]; self.view_history_index=len(self.view_history)-1

    def _restore_history(self, step):
        if not self.view_history: return
        ni=max(0,min(len(self.view_history)-1,self.view_history_index+step))
        if ni==self.view_history_index:return
        self.view_history_index=ni; xlim,ylim=self.view_history[ni]; self.ax_total.set_xlim(*xlim)
        if not self.auto_y_var.get(): set_y_limits(self.ax_total,*ylim)
        self._navigation_changed(record=False)

    def _navigation_changed(self, record=True):
        pending=getattr(self,'_spectrum_refresh_after',None)
        if pending is not None:
            self.after_cancel(pending);self._spectrum_refresh_after=None
        if self.auto_y_var.get():
            self._autoscale_total_y()
        # Keep ROI Y autoscaling in the same navigation path as the total
        # spectrum.  Because ax_roi shares the m/z axis with ax_total, every
        # horizontal zoom/pan changes the visible ROI interval as well.
        if self.roi_auto_y_var.get():
            self._autoscale_roi_y()
        if record:self._record_view()
        # The ROI spectrum shares the total-spectrum X axis.  Any horizontal
        # zoom/pan therefore changes which ROI peaks should be labelled too.
        # Refresh both label sets in the same navigation pass; previously only
        # the total-spectrum labels were refreshed, so ROI labels could remain
        # stale/hidden until the ROI Auto-Y checkbox triggered another update.
        self._update_overview_viewport()
        self._update_peak_labels()
        self._update_roi_peak_labels()
        if self._main_display_active():self._dp_refresh_spectrum_overlay()
        self.spec_canvas.draw_idle()

    def _spectrum_label_headroom(self, ax):
        # Plot heights and annotation lengths must not inflate the data range.
        # Labels fit beside/below peaks instead of shrinking every peak to make
        # space above the tallest one (especially destructive on a log axis).
        return 0.10

    def _peak_label_text(self,mz,annotation,ax,available=None):
        """Fit rotated labels to the actual panel height; hover keeps full text."""
        from matplotlib.font_manager import FontProperties
        fs=max(6,int(self.graph_font_size_var.get())-2)
        props=FontProperties(size=fs);renderer=self.spec_canvas.get_renderer()
        text=self._format_mz(mz)+(f'  {annotation}' if annotation else '')
        text=text.replace('\n',' ')
        available=max(0,float(ax.bbox.height)*.78 if available is None else available)
        if renderer.get_text_width_height_descent(text,props,False)[0]<=available:return text
        low,high=0,len(text)
        while low<high:
            mid=(low+high+1)//2
            if renderer.get_text_width_height_descent(text[:mid]+'…',props,False)[0]<=available:low=mid
            else:high=mid-1
        return text[:low]+'…'

    def _place_peak_label(self,art,mz,intensity,annotation,ax):
        fs=max(6,int(self.graph_font_size_var.get())-2)
        place_full_peak_label(art,mz,intensity,self._format_mz(mz),annotation,ax,
            self.spec_canvas.get_renderer(),fontsize=fs,occupied=ax._peak_label_boxes)

    def _spectrum_xlim_changed(self,axis):
        if not self.data or self._busy or getattr(self,'_spectrum_refresh_after',None) is not None:return
        self._spectrum_refresh_after=self.after_idle(self._refresh_spectrum_after_limits)

    def _refresh_spectrum_after_limits(self):
        self._spectrum_refresh_after=None
        if self.data and not self._busy:self._navigation_changed(record=False)

    def _spectrum_resized(self,event=None):
        self._fit_spectrum_y_labels()
        self._spectrum_xlim_changed(self.ax_total)

    def _fit_spectrum_y_labels(self):
        size=max(6,int(self.graph_font_size_var.get()))
        narrow=self.spec_fig.bbox.width<600
        from matplotlib.ticker import AutoLocator,MaxNLocator
        for axis in (self.ax_total,self.ax_roi):
            axis.tick_params(axis='y',labelsize=max(6,size-(2 if narrow else 1)),pad=1,length=2 if narrow else 3.5)
            axis.yaxis.label.set_fontsize(max(6,size-(1 if narrow else 0)))
            axis.yaxis.labelpad=0
            if axis.get_yscale()=='linear':
                axis.yaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,5,10]) if self.spec_fig.bbox.width<420 else AutoLocator())
        if hasattr(self,'ax_roi_results'):
            right=self.ax_roi_results
            right.yaxis.label.set_fontsize(self.ax_roi.yaxis.label.get_fontsize())
            ticks=self.ax_roi.get_yticklabels()
            right.tick_params(axis='y',labelsize=ticks[0].get_fontsize() if ticks else max(6,size-1),pad=1)

    def _autoscale_spectrum_axis(self, ax, spectra, *, allow_negative_baseline=False):
        """Shared visible-range Y autoscaling for total and ROI spectra.

        Both spectrum panels use this exact calculation so their navigation and
        autoscale behavior cannot drift apart. Extra headroom is deliberately
        reserved for vertical peak labels/annotations.
        """
        if not self.data:
            return False
        x0, x1 = sorted(ax.get_xlim())
        mz = self.data.mz
        lo = max(0, int(np.searchsorted(mz, x0, side="left")))
        hi = min(mz.size, int(np.searchsorted(mz, x1, side="right")))
        if hi <= lo:
            return False
        chunks = []
        for yy in spectra:
            yy = np.asarray(yy, dtype=float)
            if yy.size >= hi:
                part = yy[lo:hi]
                if np.any(np.isfinite(part)):
                    chunks.append(part[np.isfinite(part)])
        if not chunks:
            if ax.get_yscale()=='log':set_y_limits(ax,.1,1.)
            return False
        finite = np.concatenate(chunks)
        if not finite.size:
            return False
        if self.log_var.get():
            positive = finite[finite > 0]
            if not positive.size:
                set_y_limits(ax,.1,1.)
                return True
            ymin = max(float(np.min(positive)) * 0.8, np.finfo(float).tiny)
            max_positive = float(np.max(positive))
            headroom = self._spectrum_label_headroom(ax)
            log_lo = math.log10(ymin)
            log_peak = math.log10(max_positive)
            span_log = max(log_peak - log_lo, 1e-9)
            ymax = 10.0 ** min(307.,log_lo + span_log / max(1e-3, 1.0 - headroom))
            if ymax <= ymin:
                ymax = ymin * 10.0
        else:
            ymin_data = float(np.min(finite))
            ymax_data = float(np.max(finite))
            baseline = ymin_data if allow_negative_baseline and ymin_data < 0 else min(0.0, ymin_data)
            span = max(ymax_data - baseline, abs(ymax_data) * 1e-12, 1e-30)
            ymin = baseline - span * 0.06 if baseline < 0 else 0.0
            headroom = self._spectrum_label_headroom(ax)
            ymax = baseline + span / max(1e-3, 1.0 - headroom)
            if ymax <= ymin:
                ymax = ymin + 1.0
        set_y_limits(ax,ymin,ymax)
        return True

    def _autoscale_total_y(self):
        """Autoscale the total spectrum over the currently visible m/z range."""
        if not self.data:
            return
        self._autoscale_spectrum_axis(self.ax_total, [self._current_total_spectrum()])

    def _auto_y_toggled(self):
        if self.auto_y_var.get():
            self._autoscale_total_y()
            self._update_peak_labels()
            self._record_view(force=True)
        self.spec_canvas.draw_idle()

    def _roi_autoscale_arrays(self):
        spectra = [np.asarray(y, dtype=float) for y in self._roi_spectra_by_name.values()]
        difference_visible = self.difference_line.get_visible() or self.difference_sticks.get_visible()
        if difference_visible and self._roi_difference_spectrum is not None:
            spectra.append(np.asarray(self._roi_difference_spectrum, dtype=float))
        return spectra, difference_visible

    def _autoscale_roi_y(self):
        """Autoscale ROI spectra using the same function as the total spectrum."""
        if not self.data:
            return
        spectra, difference_visible = self._roi_autoscale_arrays()
        self._autoscale_spectrum_axis(self.ax_roi, spectra, allow_negative_baseline=difference_visible)

    def _roi_auto_y_toggled(self):
        if self.roi_auto_y_var.get():
            self._autoscale_roi_y()
        self._update_roi_peak_labels()
        self.spec_canvas.draw_idle()

    def _update_overview_viewport(self):
        x0,x1=self.ax_total.get_xlim(); self.overview_viewport.set_x(min(x0,x1)); self.overview_viewport.set_width(abs(x1-x0))

    def reset_spectrum_view(self):
        """Restore the original full m/z view for both mass-spectrum panels."""
        if not self.data:
            return
        lo, hi = float(self.data.mz[0]), float(self.data.mz[-1])
        self.ax_total.set_xlim(lo, hi)  # ax_roi shares this X axis
        # Home/reset means original full view, so restore sensible full-range Y
        # limits even when manual autoscaling toggles are currently off.
        self._autoscale_spectrum_axis(self.ax_total, [self._current_total_spectrum()])
        roi_arrays, difference_visible = self._roi_autoscale_arrays()
        if roi_arrays:
            self._autoscale_spectrum_axis(self.ax_roi, roi_arrays, allow_negative_baseline=difference_visible)
        else:
            set_y_limits(self.ax_roi,0.0,1.0)
        self._update_overview_viewport()
        self._update_peak_labels()
        self._update_roi_peak_labels()
        if hasattr(self, "_dp_refresh_spectrum_overlay"):
            self._dp_refresh_spectrum_overlay()
        self._record_view(force=True)
        self.spec_canvas.draw_idle()
        self.status_var.set("Mass-spectrum views reset to the full m/z range.")

    def jump_to_mz(self):
        if not self.data:return
        try:center=_safe_float(self.mz_var.get(),"m/z"); span=max(_safe_float(self.jump_span_var.get(),"view width"),1e-12)
        except ValueError as exc:messagebox.showwarning(APP_TITLE,str(exc));return
        self.ax_total.set_xlim(center-span/2,center+span/2); self._navigation_changed()

    def _update_mz_marker(self):
        if not self.data: return
        try: center, width, unit = self._parse_ion()
        except ValueError: return
        self.marker_line.set_xdata([center, center]); self.marker_line.set_visible(True)
        half = width if unit in ("m/z", "Da") else abs(center) * width * 1e-6
        self.window_span.set_x(center-half); self.window_span.set_width(2*half); self.window_span.set_visible(half > 0)

    def _nearest_peak_index(self, x: float) -> int:
        if not self.data:return -1
        peaks=self.data.peak_indices(self.current_layer)
        if not peaks.size:return int(np.argmin(np.abs(self.data.mz-x)))
        return int(peaks[int(np.argmin(np.abs(self.data.mz[peaks]-x)))])

    def _nearest_peak_mz(self, x: float) -> float:
        idx=self._nearest_peak_index(x); return x if idx<0 else float(self.data.mz[idx])

    def _snap_peak(self, event, threshold_px=10):
        """Return a detected peak only when its displayed X position is close to the cursor."""
        if (
            not self.data
            or event.xdata is None
            or not (event.inaxes is self.ax_total or self._is_roi_spectrum_axis(event.inaxes))
        ):
            return None
        idx = self._nearest_peak_index(float(event.xdata))
        if idx < 0:
            return None
        x = float(self.data.mz[idx])
        xp = event.inaxes.transData.transform((x, 0))[0]
        return idx if abs(float(event.x) - xp) <= threshold_px else None

    def _roi_source_at_peak(self, event, peak_index):
        """Return the visible ROI spectrum nearest the mouse vertically at a peak."""
        if not self._roi_spectra_by_name:
            return None, None
        candidates = []
        for name, y in self._roi_spectra_by_name.items():
            if peak_index >= len(y):
                continue
            val = float(y[peak_index])
            if not np.isfinite(val):
                continue
            yp = self.ax_roi.transData.transform((float(self.data.mz[peak_index]), val))[1]
            dist = abs(float(event.y) - yp) if event.y is not None else 0.0
            candidates.append((dist, name, val))
        if not candidates:
            return None, None
        _, name, val = min(candidates, key=lambda t: t[0])
        return name, val

    def _spectrum_press(self, event):
        if not self.data:
            return
        if event.inaxes == self.ax_overview and event.button == 1 and event.xdata is not None:
            self._overview_drag = True
            x0, x1 = sorted(self.ax_total.get_xlim()); px = float(event.x)
            left_px = self.ax_overview.transData.transform((x0, 0))[0]; right_px = self.ax_overview.transData.transform((x1, 0))[0]
            if abs(px-left_px) <= 10: self._overview_drag_mode = "left"
            elif abs(px-right_px) <= 10: self._overview_drag_mode = "right"
            else: self._overview_drag_mode = "move"; self._move_view_from_overview(float(event.xdata))
            return
        if not (event.inaxes is self.ax_total or self._is_roi_spectrum_axis(event.inaxes)):
            return
        if event.dblclick and event.button == 1:
            self.reset_spectrum_view()
            return
        if event.button in (2, 3):
            self._hide_processing_hover()
            for artist in (self.hover_peak_marker,self.hover_annotation,self.roi_hover_peak_marker,self.roi_hover_annotation):
                artist.set_visible(False)
            # A visible twinx() axis receives the mouse event over the ROI panel.
            # Pan the shared/base ROI axis so normal ROI navigation is preserved.
            ax = self._base_spectrum_axis(event.inaxes)
            self._spectrum_pan = (ax, float(event.x), float(event.y), tuple(ax.get_xlim()), tuple(ax.get_ylim()))
            return
        if event.button == 1 and event.xdata is not None:
            pidx = self._snap_peak(event)
            if pidx is None:
                return
            mz = float(self.data.mz[pidx])
            self.mz_var.set(self._format_mz(mz))
            if self._event_has_control(event):
                if self._is_roi_spectrum_axis(event.inaxes):
                    roi_name, _ = self._roi_source_at_peak(event, pidx)
                    self._add_peak_to_export_list(mz, "ROI spectrum", roi_name or "")
                else:
                    self._add_peak_to_export_list(mz, "Total spectrum", "")
                self._select_peak_in_tree(mz, preserve_multiple=True)
                return
            if self._event_has_shift(event):
                self._select_peak_in_tree(mz, preserve_multiple=True)
                self._image_peak_list_selection()
                return
            self.update_ion_image()
            self._select_peak_in_tree(mz, preserve_multiple=True)

    def _spectrum_release(self,event):
        if self._spectrum_pan is not None:
            self._spectrum_pan=None; self._navigation_changed()
        if self._overview_drag:
            self._overview_drag=False; self._overview_drag_mode=None; self._navigation_changed()

    def _move_view_from_overview(self,x):
        x0,x1=self.ax_total.get_xlim(); w=abs(x1-x0); self.ax_total.set_xlim(x-w/2,x+w/2); self._navigation_changed(record=False)

    def _spectrum_motion(self,event):
        if self._overview_drag and event.inaxes==self.ax_overview and event.xdata is not None:
            x=float(event.xdata); x0,x1=sorted(self.ax_total.get_xlim())
            if self._overview_drag_mode=="left" and x<x1:self.ax_total.set_xlim(x,x1)
            elif self._overview_drag_mode=="right" and x>x0:self.ax_total.set_xlim(x0,x)
            else:self._move_view_from_overview(x)
            self._navigation_changed(record=False); return
        if self._spectrum_pan is not None:
            # Spectrum drag-panning is intentionally horizontal-only.  Allowing the
            # mouse drag to translate the Y limits could move the complete mass
            # spectrum (including the zero baseline) outside the visible axes.
            ax,xpix,ypix,xlim,ylim=self._spectrum_pan
            inv=ax.transData.inverted()
            start=inv.transform((xpix,ypix))
            now=inv.transform((float(event.x),float(event.y)))
            dx=now[0]-start[0]
            ax.set_xlim(xlim[0]-dx,xlim[1]-dx)
            # Preserve the Y range exactly during drag-panning.  Deliberate Y-axis
            # zoom remains available with Ctrl+wheel.
            set_y_limits(ax,*ylim)
            self._navigation_changed(record=False)
            return
        self._spectrum_hover(event)
        if self._magnifier_active:self._update_magnifier(event)

    def _spectrum_hover(self, event):
        self._hide_processing_hover()
        if (
            not self.data
            or not (event.inaxes is self.ax_total or self._is_roi_spectrum_axis(event.inaxes))
            or event.xdata is None
        ):
            self.hover_peak_marker.set_visible(False); self.hover_annotation.set_visible(False)
            self.roi_hover_peak_marker.set_visible(False); self.roi_hover_annotation.set_visible(False)
            return
        if self._is_roi_spectrum_axis(event.inaxes) and self._processing_spectrum_hover(event):return
        idx = int(np.argmin(np.abs(self.data.mz - float(event.xdata))))
        pidx = self._snap_peak(event)
        if event.inaxes is self.ax_total:
            self.roi_hover_peak_marker.set_visible(False); self.roi_hover_annotation.set_visible(False)
            y = self._current_total_spectrum()[idx]
            if pidx is not None:
                px = float(self.data.mz[pidx]); py = float(self._current_total_spectrum()[pidx])
                self.hover_peak_marker.set_data([px], [py]); self.hover_peak_marker.set_visible(True)
                self.hover_annotation.xy = (px, py)
                ann = self.peak_annotations.get(self._peak_key(px), "")
                self.hover_annotation.set_text(f"m/z {self._format_mz(px)}\n{py:.6g}" + (f"\n{ann}" if ann else "")); self.hover_annotation.set_visible(True)
                self._fit_hover_box(self.hover_annotation)
                self.status_var.set(f"Peak m/z {self._format_mz(px)} | intensity {py:.6g}" + (f" | {ann}" if ann else ""))
            else:
                self.hover_peak_marker.set_visible(False); self.hover_annotation.set_visible(False)
                self.status_var.set(f"m/z {self._format_mz(self.data.mz[idx])} | spectrum intensity {y:.6g}")
        else:
            self.hover_peak_marker.set_visible(False); self.hover_annotation.set_visible(False)
            if pidx is not None:
                roi_name, py = self._roi_source_at_peak(event, pidx)
                if roi_name is not None:
                    px = float(self.data.mz[pidx])
                    self.roi_hover_peak_marker.set_data([px], [py]); self.roi_hover_peak_marker.set_visible(True)
                    self.roi_hover_annotation.xy = (px, py)
                    ann = self.peak_annotations.get(self._peak_key(px), "")
                    self.roi_hover_annotation.set_text(f"{roi_name}\nm/z {self._format_mz(px)}\n{py:.6g}" + (f"\n{ann}" if ann else "")); self.roi_hover_annotation.set_visible(True)
                    self._fit_hover_box(self.roi_hover_annotation)
                    self.status_var.set(f"{roi_name} | peak m/z {self._format_mz(px)} | intensity {py:.6g}" + (f" | {ann}" if ann else ""))
                else:
                    self.roi_hover_peak_marker.set_visible(False); self.roi_hover_annotation.set_visible(False)
            else:
                self.roi_hover_peak_marker.set_visible(False); self.roi_hover_annotation.set_visible(False)
                self.status_var.set(f"m/z {self._format_mz(self.data.mz[idx])} | ROI spectrum cursor")
        self.spec_canvas.draw_idle()

    def _update_magnifier(self,event):
        if not self.data or event.inaxes!=self.ax_total or event.xdata is None:return
        x=float(event.xdata); span=abs(self.ax_total.get_xlim()[1]-self.ax_total.get_xlim()[0]); half=max(span*0.03,(self.data.mz[-1]-self.data.mz[0])*1e-6)
        lo=np.searchsorted(self.data.mz,x-half); hi=np.searchsorted(self.data.mz,x+half,side="right"); y=self._current_total_spectrum(); self.magnifier_line.set_data(self.data.mz[lo:hi],y[lo:hi]); self.ax_magnifier.set_xlim(x-half,x+half)
        if self.data.representation == "centroid":
            self.magnifier_sticks.set_segments(_stick_segments(self.data.mz[lo:hi], y[lo:hi])); self.magnifier_sticks.set_visible(True); self.magnifier_line.set_visible(False)
        else:
            self.magnifier_sticks.set_visible(False); self.magnifier_line.set_visible(True)
        if hi>lo:self.ax_magnifier.set_ylim(0,max(float(np.max(y[lo:hi]))*1.08,1e-30))
        self.ax_magnifier.set_visible(True); self.spec_canvas.draw_idle()

    def _spectrum_key_press(self,event):
        key=str(event.key or "").lower()
        if self._plot_key(event, 'spectrum'):return
        if key=='z':self._magnifier_active=True; return
        if key=='home':self.reset_spectrum_view();return
        if key=='backspace' or key=='alt+left':self._restore_history(-1);return
        if key=='alt+right':self._restore_history(1);return
        if key in ('left','right','shift+left','shift+right'):
            step=10 if key.startswith('shift+') else 1; step*=(-1 if key.endswith('left') else 1); self._step_peak(step);return
        if key in ('enter','return'):self.update_ion_image();return
        if key==' ':self.add_current_ion(update_first=True);return
        if key in ('+','=') : self._keyboard_zoom(0.8);return
        if key=='-': self._keyboard_zoom(1.25);return

    def _spectrum_key_release(self,event):
        if str(event.key or '').lower()=='z':self._magnifier_active=False; self.ax_magnifier.set_visible(False); self.spec_canvas.draw_idle()

    def _keyboard_zoom(self,factor):
        if not self.data:return
        try:center=float(self.mz_var.get())
        except Exception:center=sum(self.ax_total.get_xlim())/2
        x0,x1=self.ax_total.get_xlim(); self.ax_total.set_xlim(center-(center-x0)*factor,center+(x1-center)*factor); self._navigation_changed()

    def _step_peak(self,step):
        if not self.data:return
        peaks=self.data.peak_indices(self.current_layer);
        if not peaks.size:return
        try:m=float(self.mz_var.get())
        except Exception:m=float(self.data.mz[peaks[0]])
        pos=int(np.argmin(np.abs(self.data.mz[peaks]-m))); pos=max(0,min(len(peaks)-1,pos+step)); idx=int(peaks[pos]); mz=float(self.data.mz[idx]); self.mz_var.set(self._format_mz(mz)); self._update_mz_marker(); self._select_peak_in_tree(mz)
        x0,x1=self.ax_total.get_xlim(); w=abs(x1-x0);
        if mz<x0 or mz>x1:self.ax_total.set_xlim(mz-w/2,mz+w/2); self._navigation_changed()
        else:self.spec_canvas.draw_idle()
        # Arrow-key peak navigation is an imaging action, not just a cursor move.
        # Keep the ion image synchronized with every peak passed through.
        self.update_ion_image()

    def _peak_key(self, mz: float) -> str:
        return f"{float(mz):.6f}"

    def _update_peak_labels(self):
        self.ax_total._peak_label_boxes=[]
        for t in self._peak_label_artists:
            t.set_visible(False)
        if not self.data:
            return
        x0,x1=sorted(self.ax_total.get_xlim()); full=max(float(self.data.mz[-1]-self.data.mz[0]),1e-12); frac=(x1-x0)/full
        peaks=self.data.peak_indices(self.current_layer); mask=(self.data.mz[peaks]>=x0)&(self.data.mz[peaks]<=x1); visible=peaks[mask]
        if not len(visible):
            return
        y=self._current_total_spectrum()
        annotated=np.asarray([idx for idx in visible if self.peak_annotations.get(self._peak_key(self.data.mz[idx]), "")], dtype=np.int64)
        normal=np.zeros(0,dtype=np.int64)
        if frac<=0.15:
            maxn=8 if frac>0.03 else 18
            normal=visible[np.argsort(y[visible])[-maxn:]]
        inds=np.unique(np.concatenate((normal,annotated))) if (normal.size or annotated.size) else np.zeros(0,dtype=np.int64)
        inds=inds[np.argsort(y[inds])[::-1]]
        while len(self._peak_label_artists)<len(inds):
            self._peak_label_artists.append(self.ax_total.text(0,0,"",fontsize=7,rotation=90,va='bottom',ha='center',clip_on=True))
        for art,idx in zip(self._peak_label_artists,inds):
            mz=float(self.data.mz[idx]); ann=self.peak_annotations.get(self._peak_key(mz), "")
            self._place_peak_label(art,mz,float(y[idx]),ann,self.ax_total)
        for art in self._peak_label_artists[len(inds):]: art.set_visible(False)

    def _update_roi_peak_labels(self):
        self.ax_roi._peak_label_boxes=[]
        for t in self._roi_peak_label_artists:
            t.set_visible(False)
        if not self.data or not self._roi_spectra_by_name:
            return
        x0, x1 = sorted(self.ax_roi.get_xlim())
        full = max(float(self.data.mz[-1] - self.data.mz[0]), 1e-12); frac = (x1 - x0) / full
        peaks = self.data.peak_indices(self.current_layer)
        visible = peaks[(self.data.mz[peaks] >= x0) & (self.data.mz[peaks] <= x1)]
        if not len(visible):
            return
        ys = list(self._roi_spectra_by_name.values())
        stack = np.vstack([np.asarray(y, dtype=float) for y in ys])
        ymax = np.nanmax(stack[:, visible], axis=0)
        annotated = np.asarray([idx for idx in visible if self.peak_annotations.get(self._peak_key(self.data.mz[idx]), "")], dtype=np.int64)
        normal = np.zeros(0, dtype=np.int64)
        if frac <= 0.15:
            maxn = 8 if frac > 0.03 else 18
            normal = visible[np.argsort(np.nan_to_num(ymax, nan=-np.inf))[-maxn:]]
        inds = np.unique(np.concatenate((normal, annotated))) if (normal.size or annotated.size) else np.zeros(0, dtype=np.int64)
        if inds.size:
            values=np.nanmax(stack[:,inds],axis=0)
            inds=inds[np.argsort(values)[::-1]]
        while len(self._roi_peak_label_artists) < len(inds):
            art = self.ax_roi.text(0,0,"",fontsize=7,rotation=90,va="bottom",ha="center",clip_on=True)
            art.set_clip_path(self.ax_roi.patch); self._roi_peak_label_artists.append(art)
        for art, idx in zip(self._roi_peak_label_artists, inds):
            vals = np.asarray([float(y[idx]) for y in ys], dtype=float)
            k = int(np.nanargmax(vals)) if np.any(np.isfinite(vals)) else 0
            mz = float(self.data.mz[idx]); ann = self.peak_annotations.get(self._peak_key(mz), "")
            self._place_peak_label(art,mz,float(vals[k]),ann,self.ax_roi)
        for art in self._roi_peak_label_artists[len(inds):]: art.set_visible(False)

    def refresh_spectrum_style(self, draw=True):
        self._fit_spectrum_y_labels()
        scale = "log" if self.log_var.get() else "linear"
        # Repair stale limits before a logarithmic locator can run on redraw.
        for ax in (self.ax_total,self.ax_roi):
            if scale=='log':
                from .spectrum_limits import positive_limits
                ax.set_ylim(*positive_limits(*ax.get_ylim()))
            ax.set_yscale(scale)
            set_y_limits(ax,*ax.get_ylim())
            if scale=='linear':
                from matplotlib.ticker import FuncFormatter
                ax.yaxis.set_major_formatter(FuncFormatter(intensity_tick))
            ax.tick_params(axis='y',pad=1)
            ax.yaxis.labelpad=0
        self._fit_spectrum_y_labels()
        if self.auto_y_var.get(): self._autoscale_total_y()
        if self.roi_auto_y_var.get(): self._autoscale_roi_y()
        if draw: self.spec_canvas.draw_idle()

    def _scroll_zoom(self, event):
        if event.inaxes is None:
            return
        key=str(event.key or '').lower(); factor=0.80 if event.button=='up' else 1.25
        if event.inaxes==self.ax_img and self.optical_edit_var.get() and self.optical_source is not None:
            mult=1.0/factor
            if 'shift' in key:self.optical_w_var.set(max(1e-6,self.optical_w_var.get()*mult))
            elif 'control' in key or 'ctrl' in key:self.optical_h_var.set(max(1e-6,self.optical_h_var.get()*mult))
            else:self.optical_w_var.set(max(1e-6,self.optical_w_var.get()*mult)); self.optical_h_var.set(max(1e-6,self.optical_h_var.get()*mult))
            self.update_optical_overlay(); return
        if event.inaxes is self.ax_total or self._is_roi_spectrum_axis(event.inaxes):
            event_axis = event.inaxes
            ax = self._base_spectrum_axis(event_axis)
            if 'shift' in key:
                x0,x1=self.ax_total.get_xlim(); shift=(x1-x0)*0.12*(-1 if event.button=='up' else 1); self.ax_total.set_xlim(x0+shift,x1+shift); self._navigation_changed(); return
            if ('control' in key or 'ctrl' in key):
                if event.ydata is None:return
                # Ctrl+wheel over the external-result twin axis adjusts only the
                # right-hand result scale. Other ROI navigation continues to use
                # the base axis and its existing Auto-Y setting.
                y_axis = event_axis if event_axis is getattr(self, "ax_roi_results", None) else ax
                y0,y1=y_axis.get_ylim(); cy=float(event.ydata)
                if y_axis is self.ax_total:
                    if self.auto_y_var.get(): self.auto_y_var.set(False)
                elif y_axis is self.ax_roi:
                    if self.roi_auto_y_var.get(): self.roi_auto_y_var.set(False)
                zoom_y(y_axis,factor,cy)
                # Y zoom is local to the panel under the cursor. It must not
                # alter the other spectrum panel or trigger layout reflow.
                if y_axis is self.ax_total:
                    self._record_view()
                    self._update_peak_labels()
                elif y_axis is self.ax_roi:
                    self._update_roi_peak_labels()
                self.spec_canvas.draw_idle(); return
            if event.xdata is None:return
            x0,x1=self.ax_total.get_xlim(); cx=float(event.xdata); self.ax_total.set_xlim(cx-(cx-x0)*factor,cx+(x1-cx)*factor); self._navigation_changed(); return
        if event.inaxes==self.ax_img and event.xdata is not None and event.ydata is not None:
            ax=self.ax_img; x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim(); cx,cy=float(event.xdata),float(event.ydata); ax.set_xlim(cx-(cx-x0)*factor,cx+(x1-cx)*factor); ax.set_ylim(cy-(cy-y0)*factor,cy+(y1-cy)*factor); self.img_canvas.draw_idle()

    def _select_peak_in_tree(self, mz, preserve_multiple=False):
        if not self.data:
            return
        peaks = self.data.peak_indices(self.current_layer)
        if not len(peaks):
            return
        idx = int(peaks[int(np.argmin(np.abs(self.data.mz[peaks] - float(mz))))])
        item = str(idx)
        if item in self.peak_tree.get_children():
            if not preserve_multiple:
                self.peak_tree.selection_set(item)
            self.peak_tree.see(item)

    def reset_image_view(self):
        """Restore the IMS image axes to the full original pixel extent.

        This deliberately changes only the view limits; it does not regenerate the
        ion image, alter optical registration, or require pressing TIC/Ion image.
        """
        if not self.data:
            return
        self.ax_img.set_xlim(-0.5, self.data.xpixels - 0.5)
        self.ax_img.set_ylim(self.data.ypixels - 0.5, -0.5)
        self.ax_img.set_aspect("equal", adjustable="box")
        self.img_canvas.draw_idle()
        self.status_var.set("Ion image view reset to full IMS pixel extent.")

    def _coords(self, event) -> Optional[Tuple[int,int]]:
        if not self.data or event.inaxes != self.ax_img or event.xdata is None or event.ydata is None: return None
        x, y = int(math.floor(event.xdata+0.5)), int(math.floor(event.ydata+0.5))
        return (x,y) if 0 <= x < self.data.xpixels and 0 <= y < self.data.ypixels else None

    def _active_roi_obj(self) -> Optional[ROI]:
        return self.rois[self.active_roi] if 0 <= self.active_roi < len(self.rois) else None

    def _image_press(self, event):
        if self.data and event.button==3:
            if self._show_plot_copy_menu(event,'image'):return
        if self._busy or not self.data or event.button != 1:
            return
        if event.inaxes != self.ax_img:
            return
        if self._spatial_crop_press(event):return
        # Landmark and measurement capture intentionally override navigation.
        if event.xdata is not None and event.ydata is not None:
            if getattr(self, "_landmark_capture", ""):
                if self._landmark_click(event.xdata, event.ydata): return
            if getattr(self, "measurement_mode_var", None) is not None and self.measurement_mode_var.get() == "Distance":
                if self._measurement_click(event.xdata, event.ydata): return
        if self._optical_interaction_press(event):return
        # Optical registration has first priority when explicitly enabled.
        if self.optical_edit_var.get() and self.optical_source is not None and event.xdata is not None and event.ydata is not None:
            self.checkpoint("Adjust optical registration")
            mode = str(self.optical_mouse_mode_var.get() or "Move")
            ex, ey = float(event.xdata), float(event.ydata)
            ox, oy = float(self.optical_x_var.get()), float(self.optical_y_var.get())
            ow, oh = float(self.optical_w_var.get()), float(self.optical_h_var.get())
            rot = float(self.optical_rotation_var.get())
            if mode == "Rotate":
                cx, cy = ox + ow / 2.0, oy + oh / 2.0
                a0 = math.degrees(math.atan2(ey - cy, ex - cx))
                self._optical_drag = ("Rotate", ex, ey, ox, oy, ow, oh, rot, cx, cy, a0)
            elif mode == "Stretch":
                self._optical_drag = ("Stretch", ex, ey, ox, oy, ow, oh, rot)
            else:
                self._optical_drag = ("Move", ex, ey, ox, oy, ow, oh, rot)
            return
        # ROI drawing is deliberately modifier-gated so ordinary dragging can pan.
        if self._event_has_shift(event):
            self.checkpoint("Erase ROI pixels" if self._event_has_control(event) else "Paint ROI pixels")
            erase = self._event_has_control(event)
            coord = self._coords(event); roi = self._active_roi_obj()
            if coord is None or roi is None:
                return
            mode = self.select_mode_var.get(); x, y = coord
            if mode == "Brush":
                self.dragging_brush = True
                self._paint_square(x, y, value=not erase)
                self._roi_changed(spectrum=False)
            else:
                self.rectangle_start = coord; self.rectangle_erase = erase
                if self.rectangle_artist is None:
                    self.rectangle_artist = Rectangle((x-0.5, y-0.5), 0, 0, fill=False, linewidth=1.5)
                    self.ax_img.add_patch(self.rectangle_artist)
                self.rectangle_artist.set_visible(True)
                self.rectangle_artist.set_xy((x-0.5, y-0.5))
                self.rectangle_artist.set_width(0); self.rectangle_artist.set_height(0)
                self.img_canvas.draw_idle()
            return

        # Ordinary left-button drag pans the ion image.  Store display-pixel
        # coordinates so panning keeps working even near/outside the data extent.
        toolbar = getattr(self.img_canvas, "toolbar", None)
        if toolbar is not None and str(getattr(toolbar, "mode", "")):
            return
        self._image_pan = (float(event.x), float(event.y), self.ax_img.get_xlim(), self.ax_img.get_ylim())

    def _image_motion(self, event):
        if self._spatial_crop_motion(event):return
        if self._optical_interaction_motion(event):return
        if not self.data:
            return
        if self._optical_drag is not None and event.inaxes == self.ax_img and event.xdata is not None and event.ydata is not None:
            mode = self._optical_drag[0]
            ex, ey = float(event.xdata), float(event.ydata)
            if mode == "Move":
                _, sx, sy, ox, oy, ow, oh, rot = self._optical_drag
                self.optical_x_var.set(ox + ex - sx)
                self.optical_y_var.set(oy + ey - sy)
            elif mode == "Stretch":
                _, sx, sy, ox, oy, ow, oh, rot = self._optical_drag
                self.optical_w_var.set(max(0.05, ow + ex - sx))
                self.optical_h_var.set(max(0.05, oh + ey - sy))
            elif mode == "Rotate":
                _, sx, sy, ox, oy, ow, oh, rot, cx, cy, a0 = self._optical_drag
                a1 = math.degrees(math.atan2(ey - cy, ex - cx))
                self.optical_rotation_var.set(rot + (a1 - a0))
            self.update_optical_overlay()
            return
        if self._image_pan is not None:
            sx, sy, xlim0, ylim0 = self._image_pan
            bbox = self.ax_img.bbox
            if bbox.width > 0 and bbox.height > 0:
                dx = (float(event.x) - sx) / float(bbox.width) * (xlim0[1] - xlim0[0])
                dy = (float(event.y) - sy) / float(bbox.height) * (ylim0[1] - ylim0[0])
                self.ax_img.set_xlim(xlim0[0] - dx, xlim0[1] - dx)
                self.ax_img.set_ylim(ylim0[0] - dy, ylim0[1] - dy)
                self.img_canvas.draw_idle()
            return
        coord = self._coords(event)
        if coord is None:
            return
        mode = self.select_mode_var.get()
        if mode == "Brush" and self.dragging_brush:
            if self._event_has_shift(event):
                self._paint_square(*coord, value=not self._event_has_control(event))
                self._roi_changed(spectrum=False)
        elif mode == "Rectangle" and self.rectangle_start and self.rectangle_artist is not None:
            x0, y0 = self.rectangle_start; x1, y1 = coord
            left, right = sorted((x0, x1)); top, bottom = sorted((y0, y1))
            self.rectangle_artist.set_xy((left-0.5, top-0.5))
            self.rectangle_artist.set_width(right-left+1); self.rectangle_artist.set_height(bottom-top+1)
            self.img_canvas.draw_idle()

    def _image_release(self, event):
        if self._spatial_crop_release(event):return
        if self._optical_interaction_release(event):return
        if not self.data or event.button != 1:
            return
        if self._optical_drag is not None:
            self._optical_drag = None; self.update_optical_overlay(); return
        if self._image_pan is not None:
            self._image_pan = None
            return
        roi = self._active_roi_obj(); mode = self.select_mode_var.get()
        if roi is None:
            return
        if mode == "Brush" and self.dragging_brush:
            self.dragging_brush = False; self._roi_edit_pending = True; self._roi_changed(spectrum=False)
        elif mode == "Rectangle" and self.rectangle_start:
            coord = self._coords(event)
            if coord and self._event_has_shift(event):
                x0, y0 = self.rectangle_start; x1, y1 = coord
                left, right = sorted((x0, x1)); top, bottom = sorted((y0, y1))
                roi.mask[top:bottom+1, left:right+1] = not self.rectangle_erase
            self.rectangle_start = None
            if self.rectangle_artist is not None:
                self.rectangle_artist.set_visible(False)
            self._roi_edit_pending = True
            self._roi_changed(spectrum=False)

    def _paint_square(self, x: int, y: int, value: bool = True):
        roi = self._active_roi_obj()
        if roi is None or not self.data:
            return
        requested = max(1, int(self.brush_size_var.get()))
        # Keep the painted footprint exactly N×N whenever the image is at least
        # N pixels wide/high. Near an edge the square shifts inward rather than
        # being clipped to a smaller brush.
        size = min(requested, self.data.xpixels, self.data.ypixels)
        x0 = x - size // 2
        y0 = y - size // 2
        x0 = min(max(0, x0), self.data.xpixels - size)
        y0 = min(max(0, y0), self.data.ypixels - size)
        roi.mask[y0:y0 + size, x0:x0 + size] = bool(value)

