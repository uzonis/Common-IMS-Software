"""Pixel-bound controls and background export for rectangular image crops."""
import math
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog,messagebox,ttk
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from .constants import APP_TITLE
from .spatial_crop import SpatialCropCancelled


class SpatialCropMixin:
    def open_spatial_crop_dialog(self):
        if not self.data:return
        old=getattr(self,'_spatial_crop_dialog',None)
        if old is not None and old.winfo_exists():old.lift();return
        if hasattr(self,'close_optical_crop_dialog'):self.close_optical_crop_dialog()
        dialog=tk.Toplevel(self.winfo_toplevel());self._spatial_crop_dialog=dialog
        dialog.title('Crop image and export HDF5');dialog.transient(self.winfo_toplevel())
        box=ttk.Frame(dialog,padding=12);box.pack(fill=tk.BOTH,expand=True)
        for row,(label,var) in enumerate(zip(('X first pixel','X last pixel','Y first pixel','Y last pixel'),self.spatial_crop_vars)):
            ttk.Label(box,text=label).grid(row=row,column=0,sticky='w',pady=2)
            entry=ttk.Entry(box,textvariable=var,width=12)
            entry.grid(row=row,column=1,sticky='ew',padx=(12,0))
            entry.bind('<Return>',lambda e:self.preview_spatial_crop())
        ttk.Label(box,text='Drag the yellow edges/corners to resize; drag inside to move.\nOr draw a new rectangle outside the selection.\nPixel bounds are zero-based and inclusive.\nAll masses and layers are preserved.',wraplength=350).grid(row=4,column=0,columnspan=2,sticky='w',pady=8)
        actions=[('Use current image view',self.spatial_crop_from_view),('Preview crop rectangle',self.preview_spatial_crop),
                 ('Export spatial crop HDF5…',self.export_spatial_cropped_hdf5),('Cancel export',self.cancel_spatial_crop),('Close',self.close_spatial_crop_dialog)]
        for row,(label,command) in enumerate(actions,start=5):
            ttk.Button(box,text=label,command=command).grid(row=row,column=0,columnspan=2,sticky='ew',pady=2)
        ttk.Label(box,textvariable=self.status_var,wraplength=320).grid(row=10,column=0,columnspan=2,sticky='w',pady=8)
        box.columnconfigure(1,weight=1)
        dialog.protocol('WM_DELETE_WINDOW',self.close_spatial_crop_dialog)
        self._spatial_crop_editing=True
        if hasattr(self,'_refresh_optical_handles'):self._refresh_optical_handles()
        # Crop selection owns pointer drags until the dialog is closed or Esc.
        toolbar=getattr(self.img_canvas,'toolbar',None)
        if toolbar is not None:
            if str(toolbar.mode)=='pan/zoom':toolbar.pan()
            elif str(toolbar.mode)=='zoom rect':toolbar.zoom()
        self._image_pan=None
        self.reset_image_view()
        self.preview_spatial_crop()

    def close_spatial_crop_dialog(self):
        self._spatial_crop_editing=False
        if hasattr(self,'_refresh_optical_handles'):self._refresh_optical_handles()
        selector=getattr(self,'_spatial_crop_selector',None)
        if selector is not None:
            selector.set_active(False);selector.set_visible(False)
        dialog=getattr(self,'_spatial_crop_dialog',None)
        if dialog is not None and dialog.winfo_exists():dialog.destroy()
        self._spatial_crop_dialog=None
        if hasattr(self,'img_canvas'):self.img_canvas.draw_idle()

    def _spatial_crop_press(self,event):
        return bool(getattr(self,'_spatial_crop_editing',False))

    def _spatial_crop_motion(self,event):
        return bool(getattr(self,'_spatial_crop_editing',False))

    def _spatial_crop_release(self,event):
        return bool(getattr(self,'_spatial_crop_editing',False))

    def _spatial_crop_selected(self,start,end):
        if not self.data:return
        selector=self._spatial_crop_selector
        left,right,top,bottom=selector.extents
        # Select pixel centres. Snap both draggable edges to the pixel grid.
        x0=max(0,min(self.data.xpixels-1,math.ceil(left-1e-9)))
        x1=max(x0,min(self.data.xpixels-1,math.floor(right+1e-9)))
        y0=max(0,min(self.data.ypixels-1,math.ceil(top-1e-9)))
        y1=max(y0,min(self.data.ypixels-1,math.floor(bottom+1e-9)))
        for var,value in zip(self.spatial_crop_vars,(x0,x1,y0,y1)):var.set(str(value))
        selector.extents=(x0-.5,x1+.5,y0-.5,y1+.5)
        self.status_var.set(f'Crop selection: {x1-x0+1} × {y1-y0+1} pixels; all masses and layers.')

    def _spatial_bounds(self):
        try:
            x0,xlast,y0,ylast=(int(v.get()) for v in self.spatial_crop_vars)
        except ValueError as exc:
            raise ValueError('Enter whole-number pixel bounds (first and last pixel, inclusive).') from exc
        if not self.data or not(0<=x0<=xlast<self.data.xpixels and 0<=y0<=ylast<self.data.ypixels):
            raise ValueError('Crop bounds must lie inside the image and include at least one pixel.')
        return x0,y0,xlast+1,ylast+1

    def spatial_crop_from_view(self):
        if not self.data:return
        left,right=sorted(self.ax_img.get_xlim());top,bottom=sorted(self.ax_img.get_ylim())
        values=(max(0,math.ceil(left)),min(self.data.xpixels-1,math.floor(right)),
                max(0,math.ceil(top)),min(self.data.ypixels-1,math.floor(bottom)))
        if values[0]>values[1] or values[2]>values[3]:
            messagebox.showwarning(APP_TITLE,'The current view contains no pixel centres.');return
        for var,value in zip(self.spatial_crop_vars,values):var.set(str(value))
        self.preview_spatial_crop()

    def preview_spatial_crop(self):
        if not self.data:return
        try:x0,y0,x1,y1=self._spatial_bounds()
        except ValueError as exc:messagebox.showwarning(APP_TITLE,str(exc));return
        selector=getattr(self,'_spatial_crop_selector',None)
        if selector is None:
            selector=RectangleSelector(self.ax_img,self._spatial_crop_selected,useblit=False,
                button=[1],interactive=True,drag_from_anywhere=True,
                props=dict(fill=False,edgecolor='yellow',linestyle='--',linewidth=2,zorder=30),
                handle_props=dict(markeredgecolor='yellow',markerfacecolor='black',markersize=7))
            self._spatial_crop_selector=selector
        selector.extents=(x0-.5,x1-.5,y0-.5,y1-.5)
        selector.set_active(bool(getattr(self,'_spatial_crop_editing',False)))
        selector.set_visible(True)
        self._spatial_crop_artist=selector.artists[0]
        self.img_canvas.draw_idle()
        self.status_var.set(f'Crop preview: {x1-x0} × {y1-y0} pixels; all masses and layers.')

    def cancel_spatial_crop(self):
        event=getattr(self,'_spatial_crop_cancel',None)
        if event is not None and getattr(self,'_spatial_crop_running',False):
            event.set();self.status_var.set('Cancelling spatial crop…')

    def export_spatial_cropped_hdf5(self):
        if not self.data or getattr(self,'_spatial_crop_running',False):return
        try:bounds=self._spatial_bounds()
        except ValueError as exc:messagebox.showwarning(APP_TITLE,str(exc));return
        destination=filedialog.asksaveasfilename(title='Export spatially cropped HDF5',defaultextension='.h5',
                filetypes=[('HDF5','*.h5')],initialfile=os.path.splitext(os.path.basename(self.current_file))[0]+'_spatial_crop.h5')
        if not destination:return
        source=self.data
        self._spatial_crop_cancel=threading.Event();self._spatial_crop_events=queue.Queue()
        self._spatial_crop_running=True;self.set_busy(True,'Exporting spatial crop…')
        def work():
            try:
                source.export_spatial_crop(destination,*bounds,overwrite=True,cancel_event=self._spatial_crop_cancel,
                                          progress=lambda done,total:self._spatial_crop_events.put(('progress',(done,total))))
                self._spatial_crop_events.put(('done',destination))
            except SpatialCropCancelled:self._spatial_crop_events.put(('cancelled',None))
            except Exception as exc:self._spatial_crop_events.put(('error',str(exc)))
        threading.Thread(target=work,daemon=True,name='spatial-crop-export').start()
        self.after(100,self._poll_spatial_crop)

    def _poll_spatial_crop(self):
        if not self.winfo_exists():self.cancel_spatial_crop();return
        last=None
        while True:
            try:event,value=self._spatial_crop_events.get_nowait()
            except queue.Empty:break
            if event=='progress':last=value;continue
            self._spatial_crop_running=False;self.set_busy(False)
            if event=='done':
                self.status_var.set('Spatial crop exported.')
                messagebox.showinfo(APP_TITLE,f'Spatially cropped dataset exported:\n{value}')
            elif event=='cancelled':self.status_var.set('Spatial crop cancelled; destination left unchanged.')
            else:
                self.status_var.set('Spatial crop failed; destination left unchanged.')
                messagebox.showerror(APP_TITLE,f'Spatial crop failed:\n\n{value}')
            return
        if last is not None:
            done,total=last;self.status_var.set(f'Exporting spatial crop: {100*done/max(1,total):.1f}%')
        self.after(100,self._poll_spatial_crop)
