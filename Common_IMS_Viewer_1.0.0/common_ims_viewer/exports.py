"""Metadata display, data/figure export, crop export, and session persistence."""
import base64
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


from .spatial_crop_ui import SpatialCropMixin


class ExportMixin(SpatialCropMixin):
    def edit_selected_metadata(self, event=None):
        if not self.data or self._busy:
            return
        rows = self.meta_tree.selection()
        if event and event.type == tk.EventType.ButtonPress:
            if self.meta_tree.identify_element(event.x, event.y).endswith("indicator"):
                return
            item = self.meta_tree.identify_row(event.y)
        else:
            item = rows[0] if rows else ""
        if not item:
            return
        while parent := self.meta_tree.parent(item):
            item = parent
        name = self.meta_tree.item(item, "text")
        if name == "viewer_detected_hdf5_layout":
            messagebox.showinfo(APP_TITLE, "The viewer determines this field from the file structure.", parent=self)
            return
        value = _jsonable(self.data.metadata[name])
        initial = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
        dialog = tk.Toplevel(self)
        dialog.title(f"Edit metadata · {name}")
        dialog.transient(self.winfo_toplevel())
        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text=name).pack(anchor="w")
        editor = tk.Text(frame, width=65, height=10, wrap="word", undo=True)
        editor.pack(fill=tk.BOTH, expand=True, pady=5)
        editor.insert("1.0", initial)

        def save():
            text = editor.get("1.0", "end-1c")
            if text == initial:
                dialog.destroy()
                return
            try:
                self.data.edit_metadata_value(name, text)
            except Exception as exc:
                messagebox.showerror(APP_TITLE, f"Could not save metadata to the HDF5 file:\n\n{exc}", parent=dialog)
                return
            dialog.destroy()
            self._metadata_saved(name)

        buttons = ttk.Frame(frame)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="Save to HDF5", command=save).pack(side=tk.RIGHT)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side=tk.RIGHT, padx=5)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        editor.focus_set()
        return "break"

    def _metadata_saved(self, name):
        self._load_editable_metadata_vars(name)
        self._update_metadata()
        self._configure_image_coordinate_axes()
        self._redraw_scale_bar()
        if name.lower() == "polarity":
            self._set_default_identification_adduct()
        for item in self.meta_tree.get_children():
            if self.meta_tree.item(item, "text") == name:
                self.meta_tree.selection_set(item)
                self.meta_tree.see(item)
                break
        self.status_var.set(f"Saved {name} to the HDF5 file.")

    def _load_editable_metadata_vars(self, changed=None):
        if not self.data:
            return
        meta = self.data.metadata
        if changed in (None, "operator"):
            self.operator_var.set(str(_decode(meta.get("operator", "")) or ""))
        if changed in (None, "sample"):
            self.sample_var.set(str(_decode(meta.get("sample", "")) or ""))
        if changed in (None, "sample_condition", "sample condition", "samplecondition"):
            cond = meta.get("sample_condition", meta.get("sample condition", meta.get("samplecondition", "")))
            self.sample_condition_var.set(str(_decode(cond) or ""))

    def save_editable_metadata(self):
        if not self.data:
            return
        values = {
            "operator": self.operator_var.get().strip(),
            "sample": self.sample_var.get().strip(),
            "sample_condition": self.sample_condition_var.get().strip(),
        }
        try:
            self.data.update_metadata_fields(values)
            self._update_metadata()
            self.status_var.set("Saved operator, sample, and sample condition metadata to the HDF5 file.")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not save metadata to the HDF5 file:\n\n{exc}", parent=self)

    def _update_metadata(self):
        if not self.data:return
        for item in self.meta_tree.get_children():self.meta_tree.delete(item)
        for key in sorted(self.data.metadata):
            val=self.data.metadata[key]
            parent=self.meta_tree.insert("","end",text=key,values=(self._short_value(val),))
            if isinstance(val, (dict, list)):
                self._insert_json_tree(parent, val)
            elif isinstance(val,str):
                try:
                    parsed=json.loads(val)
                    if isinstance(parsed,(dict,list)):self._insert_json_tree(parent,parsed)
                except Exception:pass
        for item in self.structure_tree.get_children():self.structure_tree.delete(item)
        for path,kind in self.data.structure_summary():self.structure_tree.insert("","end",values=(path,kind))

    def _short_value(self,v):
        s=json.dumps(_jsonable(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else str(_decode(v))
        return s if len(s)<=500 else s[:497]+"…"

    def _insert_json_tree(self,parent,obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                item=self.meta_tree.insert(parent,"end",text=str(k),values=(self._short_value(v),));
                if isinstance(v,(dict,list)):self._insert_json_tree(item,v)
        elif isinstance(obj,list):
            for i,v in enumerate(obj):
                item=self.meta_tree.insert(parent,"end",text=f"[{i}]",values=(self._short_value(v),));
                if isinstance(v,(dict,list)):self._insert_json_tree(item,v)

    def crop_from_view(self):
        lo,hi=self.ax_total.get_xlim(); self.crop_min_var.set(f"{min(lo,hi):.6f}"); self.crop_max_var.set(f"{max(lo,hi):.6f}")

    def export_cropped_hdf5(self):
        if not self.data:return
        try:lo=_safe_float(self.crop_min_var.get(),"crop minimum");hi=_safe_float(self.crop_max_var.get(),"crop maximum")
        except ValueError as exc:messagebox.showwarning(APP_TITLE,str(exc));return
        dest=filedialog.asksaveasfilename(title="Export cropped HDF5",defaultextension=".h5",filetypes=[("HDF5","*.h5")],initialfile=os.path.splitext(os.path.basename(self.current_file))[0]+"_cropped.h5")
        if not dest:return
        self.set_busy(True,"Exporting cropped HDF5…")
        try:
            self.data.export_cropped_hdf5(dest,lo,hi,progress=lambda li,start,nl,npix:self.status_var.set(f"Exporting layer {li+1}/{nl}: {min(start+1024,npix):,}/{npix:,} pixels"))
            messagebox.showinfo(APP_TITLE,f"Cropped dataset exported:\n{dest}"); self.status_var.set("Cropped HDF5 export complete.")
        except Exception as exc:
            messagebox.showerror(APP_TITLE,f"Export failed:\n\n{exc}")
        finally:self.set_busy(False)

    def export_rois(self):
        if not self.data or not self.rois:return
        folder=filedialog.askdirectory(title="Choose folder for ROI export")
        if not folder:return
        try:norm=self._normalization_args()
        except ValueError as exc:messagebox.showwarning(APP_TITLE,str(exc));return
        self.set_busy(True,"Exporting ROIs…")
        try:
            for i,roi in enumerate(self.rois,1):
                base="".join(c if c.isalnum() or c in "-_" else "_" for c in roi.name) or f"ROI_{i}"
                np.savetxt(os.path.join(folder,base+"_mask.csv"),roi.mask.astype(np.uint8),fmt="%d",delimiter=",")
                pixels=np.flatnonzero(roi.mask.ravel(order="C")); spec=self.data.spectrum_for_pixels(self.current_layer,pixels,*norm,aggregate=self.aggregate_var.get()) if pixels.size else np.zeros_like(self.data.mz)
                with open(os.path.join(folder,base+"_spectrum.csv"),"w",newline="",encoding="utf-8") as f:
                    w=csv.writer(f);w.writerow(["mz","intensity"]);w.writerows(zip(self.data.mz,spec))
            messagebox.showinfo(APP_TITLE,f"Exported {len(self.rois)} ROI mask(s) and spectra to:\n{folder}")
        finally:self.set_busy(False)

    def export_ion_figure(self):
        if self.last_ion_image is None:return
        path=filedialog.asksaveasfilename(title="Save ion image figure",defaultextension=".png",filetypes=[("PNG","*.png"),("TIFF","*.tif"),("SVG","*.svg"),("PDF","*.pdf")])
        if path:
            self.img_fig.savefig(path,dpi=300,bbox_inches="tight");self.status_var.set(f"Saved figure: {path}")

    def save_session(self):
        if not self.data:return
        path=filedialog.asksaveasfilename(title="Save viewer session",defaultextension=".imsviewer.json",filetypes=[("IMS Viewer session","*.imsviewer.json"),("JSON","*.json")])
        if not path:return
        rois=[]
        for r in self.rois:
            packed=np.packbits(r.mask.ravel(order="C")).tobytes();rois.append({"name":r.name,"color":r.color,"visible":r.visible,"opacity":float(r.opacity),"shape":list(r.mask.shape),"mask_b64":base64.b64encode(packed).decode("ascii")})
        optical={"path":self.optical_path,"visible":self.optical_visible_var.get(),"opacity":self.optical_opacity_var.get(),"x":self.optical_x_var.get(),"y":self.optical_y_var.get(),"width":self.optical_w_var.get(),"height":self.optical_h_var.get(),"rotation":self.optical_rotation_var.get(),"crop_left":self.optical_crop_left_var.get(),"crop_right":self.optical_crop_right_var.get(),"crop_top":self.optical_crop_top_var.get(),"crop_bottom":self.optical_crop_bottom_var.get()}
        obj={
            "session_version":SESSION_VERSION,
            "hdf5_path":self.current_file,
            "representation":getattr(self.data, "kind", getattr(self.data, "representation", "")),
            "layer":self.layer_var.get(),"mz":self.mz_var.get(),"window":self.window_var.get(),"unit":self.unit_var.get(),
            "normalization":self.normalization_var.get(),"reference_mz":self.ref_mz_var.get(),"reference_window":self.ref_window_var.get(),
            "image_scale":self.img_scale_var.get(),"cmap":self.cmap_var.get(),"hot_pixel":self.hot_pixel_var.get(),
            "low_pct":self.low_pct_var.get(),"high_pct":self.high_pct_var.get(),"manual_limits":self.manual_limits_var.get(),
            "vmin":self.vmin_var.get(),"vmax":self.vmax_var.get(),"auto_y":self.auto_y_var.get(),"roi_auto_y":self.roi_auto_y_var.get(),
            "aggregate":self.aggregate_var.get(),
            "peak_annotations":self.peak_annotations,
            "peak_metadata":getattr(self, "peak_metadata", {}),
            "selected_peaks":[asdict(e) for e in self.selected_peaks],
            "layer_analysis_roi":self.layer_analysis_roi_var.get(),
            "ions":[asdict(e) for e in self.ion_history],"rois":rois,"optical":optical,
            "operator":self.operator_var.get(),"sample":self.sample_var.get(),"sample_condition":self.sample_condition_var.get(),
            "measurements":[dict(x) for x in getattr(self, "measurements", [])],
            "landmarks_ims":[list(x) for x in getattr(self, "landmarks_ims", [])],
            "landmarks_optical":[list(x) for x in getattr(self, "landmarks_optical", [])],
            "show_scale_bar":bool(self.show_scale_bar_var.get()) if hasattr(self, "show_scale_bar_var") else False,
            "scale_bar_um":self.scale_bar_um_var.get() if hasattr(self, "scale_bar_um_var") else "",
        }
        try:
            with open(path,"w",encoding="utf-8") as f:
                json.dump(obj,f,indent=2)
            self.status_var.set(f"Session saved: {path}")
            messagebox.showinfo(APP_TITLE, f"Session saved:\n{path}", parent=self)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not save session:\n\n{exc}", parent=self)

    def load_session(self):
        path=filedialog.askopenfilename(title="Load viewer session",filetypes=[("IMS Viewer session","*.imsviewer.json *.json"),("All files","*.*")])
        if not path:return
        try:
            with open(path,"r",encoding="utf-8") as f:obj=json.load(f)
            h5path=obj.get("hdf5_path","")
            if not os.path.exists(h5path):
                h5path=filedialog.askopenfilename(title="Locate session HDF5 file",filetypes=[("HDF5","*.h5 *.hdf5 *.hdf")])
            if not h5path:return
            rep = obj.get("representation")
            if rep == "profile": rep = "continuous"
            self.load_file(h5path, representation_override=rep)
            if not self.data:return
            if obj.get("layer") in self.data.layers:self.layer_var.set(obj["layer"]);self._layer_changed()
            for var,key in [(self.mz_var,"mz"),(self.window_var,"window"),(self.unit_var,"unit"),(self.normalization_var,"normalization"),(self.ref_mz_var,"reference_mz"),(self.ref_window_var,"reference_window"),(self.img_scale_var,"image_scale"),(self.cmap_var,"cmap"),(self.hot_pixel_var,"hot_pixel")]:
                if key in obj:
                    var.set("m/z" if key == "unit" and obj[key] == "Da" else obj[key])
            self.low_pct_var.set(obj.get("low_pct",1.0));self.high_pct_var.set(obj.get("high_pct",99.0));self.manual_limits_var.set(bool(obj.get("manual_limits",False)));self.vmin_var.set(obj.get("vmin","0"));self.vmax_var.set(obj.get("vmax","1"));self.auto_y_var.set(bool(obj.get("auto_y", True)));self.roi_auto_y_var.set(bool(obj.get("roi_auto_y",True)));self.aggregate_var.set(obj.get("aggregate", self.aggregate_var.get()));self.ion_history=[IonEntry(**x) for x in obj.get("ions",[])]
            if self.normalization_var.get() == "Median": self.normalization_var.set("Raw")
            self.peak_annotations={str(k):str(v) for k,v in obj.get("peak_annotations",{}).items()}
            self.peak_metadata={str(k):dict(v) for k,v in obj.get("peak_metadata",{}).items() if isinstance(v,dict)}
            self.operator_var.set(obj.get("operator", self.operator_var.get())); self.sample_var.set(obj.get("sample", self.sample_var.get())); self.sample_condition_var.set(obj.get("sample_condition", self.sample_condition_var.get()))
            self.measurements=[dict(x) for x in obj.get("measurements",[]) if isinstance(x,dict)]
            self.landmarks_ims=[tuple(x) for x in obj.get("landmarks_ims",[]) if isinstance(x,(list,tuple)) and len(x)>=2]
            self.landmarks_optical=[tuple(x) for x in obj.get("landmarks_optical",[]) if isinstance(x,(list,tuple)) and len(x)>=2]
            if hasattr(self, "show_scale_bar_var"):
                self.show_scale_bar_var.set(bool(obj.get("show_scale_bar", False))); self.scale_bar_um_var.set(obj.get("scale_bar_um", ""))
            self.selected_peaks=[SelectedPeak(**x) for x in obj.get("selected_peaks",[]) if isinstance(x,dict) and "mz" in x]
            self.rois=[]
            for r in obj.get("rois",[]):
                shape=tuple(r["shape"]); raw=base64.b64decode(r["mask_b64"]); bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8))[:int(np.prod(shape))];mask=bits.reshape(shape).astype(bool)
                if mask.shape==(self.data.ypixels,self.data.xpixels):self.rois.append(ROI(r["name"],r.get("color",ROI_COLORS[len(self.rois)%10]),mask,bool(r.get("visible",True)),float(r.get("opacity",0.42))))
            if not self.rois:self.new_roi(name="ROI 1",redraw=False)
            opt=obj.get("optical",{}); opath=opt.get("path","")
            if opath and os.path.exists(opath):
                try:
                    with Image.open(opath) as im:self.optical_source=np.asarray(ImageOps.exif_transpose(im).convert("RGBA")).copy()
                    self.optical_path=opath; self.optical_visible_var.set(bool(opt.get("visible",True))); self.optical_opacity_var.set(opt.get("opacity",0.45)); self.optical_x_var.set(opt.get("x",-0.5)); self.optical_y_var.set(opt.get("y",-0.5)); self.optical_w_var.set(opt.get("width",self.data.xpixels)); self.optical_h_var.set(opt.get("height",self.data.ypixels)); self.optical_rotation_var.set(opt.get("rotation",0)); self.optical_crop_left_var.set(opt.get("crop_left",0)); self.optical_crop_right_var.set(opt.get("crop_right",0)); self.optical_crop_top_var.set(opt.get("crop_top",0)); self.optical_crop_bottom_var.set(opt.get("crop_bottom",0)); self.update_optical_overlay()
                except Exception:pass
            self.active_roi=0; self.roi_opacity_var.set(float(self.rois[0].opacity)); self._refresh_roi_tree(); self._refresh_layer_analysis_roi_choices()
            saved_analysis_roi=obj.get("layer_analysis_roi","")
            if saved_analysis_roi in self.layer_analysis_roi_combo["values"]: self.layer_analysis_roi_var.set(saved_analysis_roi)
            self.apply_view_settings(); self._refresh_ion_list(); self.refresh_peak_list(); self._refresh_selected_peak_tree(); self.update_ion_image(); self._update_roi_spectra(); self._update_peak_labels(); self._clear_layer_analysis_results();
            if hasattr(self, "_refresh_measurements"): self._refresh_measurements()
            if hasattr(self, "_refresh_landmark_tree"): self._refresh_landmark_tree()
            if hasattr(self, "_update_scale_bar"): self._update_scale_bar()
            if hasattr(self, "clear_undo_history"): self.clear_undo_history()
            self.status_var.set(f"Session loaded: {path}")
        except Exception as exc:messagebox.showerror(APP_TITLE,f"Could not load session:\n\n{exc}")

