"""Optical image loading and registration overlay controls."""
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

from .constants import APP_TITLE, SESSION_VERSION, ROI_COLORS
from .models import IonEntry, ROI, SelectedPeak
from .utils import _decode, _jsonable, _safe_float, _stick_segments
from .toolbar import ImageNavigationToolbar
from .optical_interaction import OpticalInteractionMixin
from .optical_geometry import registered_points


class OpticalMixin(OpticalInteractionMixin):
    def load_optical_image(self):
        path=filedialog.askopenfilename(title="Load optical image", filetypes=[("Image files","*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),("All files","*.*")])
        if not path:return
        self.checkpoint("Load optical image")
        try:
            self.close_optical_crop_dialog()
            with Image.open(path) as im:
                im=ImageOps.exif_transpose(im).convert("RGBA"); self.optical_source=np.asarray(im).copy()
            self.optical_path=path; self.optical_visible_var.set(True); self.fit_optical_to_ims(); self.status_var.set(f"Loaded optical image: {os.path.basename(path)}")
        except Exception as exc:messagebox.showerror(APP_TITLE,f"Could not load optical image:\n\n{exc}")

    def remove_optical_image(self):
        if self.optical_source is not None: self.checkpoint("Remove optical image")
        self.close_optical_crop_dialog()
        self.optical_source=None; self.optical_path=""; self.optical_artist.set_visible(False); self._refresh_optical_handles(); self.img_canvas.draw_idle()

    def fit_optical_to_ims(self):
        if not self.data or self.optical_source is None:return
        self.close_optical_crop_dialog()
        self.checkpoint("Fit optical image")
        self.optical_x_var.set(-0.5); self.optical_y_var.set(-0.5); self.optical_w_var.set(float(self.data.xpixels)); self.optical_h_var.set(float(self.data.ypixels)); self.optical_rotation_var.set(0.0)
        self.optical_crop_left_var.set(0); self.optical_crop_right_var.set(0); self.optical_crop_top_var.set(0); self.optical_crop_bottom_var.set(0); self.update_optical_overlay()

    def _cropped_optical(self):
        if self.optical_source is None:return None
        x0,y0,x1,y1=self._optical_pixel_bounds()
        return self.optical_source[y0:y1,x0:x1]

    def update_optical_overlay(self):
        if self.optical_source is None:
            self.optical_artist.set_visible(False); self._refresh_optical_handles(); self.img_canvas.draw_idle(); return
        try:
            arr=self._cropped_optical(); x,y,w,h,rot=self._optical_geometry(); registered_points((x,y,w,h,rot),[[0,0]]); alpha=max(0,min(1,float(self.optical_opacity_var.get())))
        except Exception as exc:self.status_var.set(f"Optical transform error: {exc}");return
        self.optical_artist.set_data(arr); self.optical_artist.set_extent((x,x+w,y+h,y)); self.optical_artist.set_alpha(alpha); self.optical_artist.set_visible(bool(self.optical_visible_var.get()))
        cx=x+w/2; cy=y+h/2; self.optical_artist.set_transform(Affine2D().rotate_deg_around(cx,cy,rot)+self.ax_img.transData); self._refresh_optical_handles(); self.img_canvas.draw_idle()

