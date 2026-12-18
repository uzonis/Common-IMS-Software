"""Draggable optical registration bounds and non-destructive optical crops."""
import math
import tkinter as tk
from tkinter import messagebox,ttk
import numpy as np
from .constants import APP_TITLE
from .optical_geometry import (registered_points,point_fraction,resized_transform,
                               crop_pixel_bounds,cropped_transform,moved_crop)

_HANDLES=('NW','N','NE','E','SE','S','SW','W')
_FRACTIONS=np.array([[0,0],[.5,0],[1,0],[1,.5],[1,1],[.5,1],[0,1],[0,.5]])


class OpticalInteractionMixin:
    def _init_optical_interaction_controls(self,parent):
        self._optical_handle_drag=None;self._optical_crop_editing=False;self._optical_crop_dialog=None
        self._optical_interaction_destroyed=False
        self.bind('<Destroy>',self._optical_interaction_shutdown,add='+')
        self._optical_crop_selection=(0.,0.,1.,1.)
        self.optical_edit_var.trace_add('write',lambda *args:self._refresh_optical_handles())
        self.optical_mouse_mode_var.trace_add('write',lambda *args:self._refresh_optical_handles())
        actions=ttk.Frame(parent);actions.pack(fill=tk.X,pady=(6,0))
        ttk.Button(actions,text='Crop optical image…',command=self.open_optical_crop_dialog).pack(fill=tk.X)
        ttk.Button(actions,text='Reset optical crop',command=self.reset_optical_crop).pack(fill=tk.X,pady=(3,0))
        ttk.Label(parent,text='Yellow dotted side handles stretch width or height independently. '
                  'Corner handles adjust both dimensions without locking the aspect ratio. '
                  'Optical crops preserve the registration of retained pixels and the source file.',
                  wraplength=250).pack(fill=tk.X,pady=(4,0))

    def _optical_crop_variables(self):
        return (self.optical_crop_left_var,self.optical_crop_right_var,self.optical_crop_top_var,self.optical_crop_bottom_var)

    def _optical_geometry(self):
        return tuple(float(var.get()) for var in (self.optical_x_var,self.optical_y_var,
            self.optical_w_var,self.optical_h_var,self.optical_rotation_var))

    def _set_optical_geometry(self,values):
        for variable,value in zip((self.optical_x_var,self.optical_y_var,self.optical_w_var,
                                   self.optical_h_var,self.optical_rotation_var),values):variable.set(float(value))

    def _optical_pixel_bounds(self):
        return crop_pixel_bounds(self.optical_source.shape,[var.get() for var in self._optical_crop_variables()])

    def _optical_outline(self,prefix):
        line=getattr(self,prefix+'_line',None)
        if line is None:
            line,=self.ax_img.plot([],[],color='yellow',linestyle=':',linewidth=2,zorder=45,clip_on=True)
            handles,=self.ax_img.plot([],[],linestyle='None',marker='s',markersize=7,
                markerfacecolor='#202020',markeredgecolor='yellow',markeredgewidth=1.4,zorder=46,clip_on=True)
            setattr(self,prefix+'_line',line);setattr(self,prefix+'_handles',handles)
        return line,getattr(self,prefix+'_handles')

    def _refresh_optical_handles(self):
        if getattr(self,'_optical_interaction_destroyed',False):return
        if not hasattr(self,'ax_img') or not hasattr(self,'optical_artist'):return
        available=self.optical_source is not None and self.optical_visible_var.get()
        cropping=bool(getattr(self,'_optical_crop_editing',False))
        editing=available and (cropping or self.optical_edit_var.get()) and not getattr(self,'_spatial_crop_editing',False)
        for prefix,is_crop in (('_optical_bounds',False),('_optical_crop_bounds',True)):
            line,handles=self._optical_outline(prefix);visible=editing and cropping==is_crop
            if visible:
                try:
                    left,top,right,bottom=self._optical_crop_selection if cropping else (0,0,1,1)
                    fractions=_FRACTIONS*np.array([right-left,bottom-top])+np.array([left,top])
                    points=registered_points(self._optical_geometry(),fractions)
                    corners=points[[0,2,4,6,0]];line.set_data(corners[:,0],corners[:,1])
                    handles.set_data(points[:,0],points[:,1])
                except (ValueError,tk.TclError):visible=False
            line.set_visible(bool(visible));handles.set_visible(bool(visible))
        self.img_canvas.draw_idle()

    def _optical_event_point(self,event):
        if event.xdata is not None and event.ydata is not None:return np.array([event.xdata,event.ydata],float)
        if event.x is None or event.y is None:return None
        return self.ax_img.transData.inverted().transform((event.x,event.y))

    def _optical_hit_handle(self,geometry,selection,event):
        left,top,right,bottom=selection
        fractions=_FRACTIONS*np.array([right-left,bottom-top])+np.array([left,top])
        points=self.ax_img.transData.transform(registered_points(geometry,fractions));cursor=np.asarray([event.x,event.y],float)
        distances=np.linalg.norm(points-cursor,axis=1);nearest=int(np.argmin(distances))
        if distances[nearest]<=9:return _HANDLES[nearest]
        for first,last,name in ((0,2,'N'),(2,4,'E'),(4,6,'S'),(6,0,'W')):
            start,end=points[first],points[last];segment=end-start;denominator=float(segment@segment)
            if denominator<=0:continue
            proportion=float(np.clip((cursor-start)@segment/denominator,0,1))
            if np.linalg.norm(cursor-(start+proportion*segment))<=7:return name
        return None

    def _optical_interaction_press(self,event):
        cropping=bool(getattr(self,'_optical_crop_editing',False));editing=cropping or self.optical_edit_var.get()
        if not editing or self.optical_source is None or not self.optical_visible_var.get() or event.button!=1:return False
        if event.inaxes is not self.ax_img:return False
        toolbar=getattr(self.img_canvas,'toolbar',None)
        if toolbar is not None and str(getattr(toolbar,'mode','')):return True
        point=self._optical_event_point(event)
        if point is None:return True
        geometry=self._optical_geometry();fraction=point_fraction(geometry,point)
        selection=self._optical_crop_selection if cropping else (0,0,1,1)
        handle=self._optical_hit_handle(geometry,selection,event);left,top,right,bottom=selection
        inside=left<=fraction[0]<=right and top<=fraction[1]<=bottom;mode=str(self.optical_mouse_mode_var.get())
        if cropping:action=handle or ('MOVE' if inside else None)
        elif handle:action=handle
        elif inside and mode in ('Move','Rotate'):action=mode
        else:action=None
        self._image_pan=None;self._optical_drag=None
        if action is None:
            if mode=='Stretch':self.status_var.set('Drag a yellow optical edge handle to stretch width or height independently.')
            return True
        if not cropping:self.checkpoint('Adjust optical registration')
        self._optical_handle_drag=dict(geometry=geometry,point=point,fraction=fraction,action=action,selection=selection,cropping=cropping)
        return True

    def _optical_interaction_motion(self,event):
        drag=getattr(self,'_optical_handle_drag',None)
        if drag is None:return bool(getattr(self,'_optical_crop_editing',False))
        point=self._optical_event_point(event)
        if point is None:return True
        geometry=drag['geometry'];action=drag['action']
        if drag['cropping']:
            x0,y0,x1,y1=self._optical_pixel_bounds();delta=point_fraction(geometry,point)-drag['fraction']
            self._optical_crop_selection=moved_crop(drag['selection'],action,delta,(1/(x1-x0),1/(y1-y0)))
            self._refresh_optical_handles();self._update_optical_crop_note();return True
        if action=='Move':
            delta=point-drag['point'];values=list(geometry);values[0]+=delta[0];values[1]+=delta[1]
        elif action=='Rotate':
            x,y,w,h,angle=geometry;centre=np.asarray([x+w/2,y+h/2]);start=drag['point']-centre;end=point-centre
            delta=math.degrees(math.atan2(end[1],end[0])-math.atan2(start[1],start[0]))
            values=(*geometry[:4],angle+(delta+180)%360-180)
        else:values=resized_transform(geometry,action,drag['point'],point)
        self._set_optical_geometry(values);self.update_optical_overlay();return True

    def _optical_interaction_release(self,event):
        if event.button!=1:return False
        if getattr(self,'_optical_handle_drag',None) is not None:
            self._optical_interaction_motion(event);self._optical_handle_drag=None;return True
        return bool(getattr(self,'_optical_crop_editing',False))

    def open_optical_crop_dialog(self):
        if self.optical_source is None:
            messagebox.showinfo(APP_TITLE,'Load an optical image before cropping it.',parent=self);return
        try:
            self._optical_pixel_bounds();registered_points(self._optical_geometry(),[[0,0]])
        except Exception as exc:
            messagebox.showerror(APP_TITLE,f'Correct the optical crop/transform controls before cropping:\n\n{exc}',parent=self);return
        old=getattr(self,'_optical_crop_dialog',None)
        if old is not None and old.winfo_exists():old.lift();return
        if hasattr(self,'close_spatial_crop_dialog'):self.close_spatial_crop_dialog()
        self._landmark_capture='';self.measurement_mode_var.set('None')
        self._image_pan=None;self._optical_drag=None;self._optical_handle_drag=None
        toolbar=getattr(self.img_canvas,'toolbar',None)
        if toolbar is not None:
            if str(toolbar.mode)=='pan/zoom':toolbar.pan()
            elif str(toolbar.mode)=='zoom rect':toolbar.zoom()
        self._optical_crop_selection=(0.,0.,1.,1.);self._optical_crop_editing=True
        dialog=tk.Toplevel(self.winfo_toplevel());self._optical_crop_dialog=dialog
        dialog.title('Crop optical image');dialog.transient(self.winfo_toplevel())
        box=ttk.Frame(dialog,padding=12);box.pack(fill=tk.BOTH,expand=True)
        ttk.Label(box,text='Drag the yellow dotted edges or square handles to select the optical image area.\n'
                  'Drag inside the rectangle to move it. Rotation is respected.\n'
                  'Apply keeps the retained pixels registered in place; the source image file is unchanged.',
                  wraplength=380,justify='left').pack(fill=tk.X)
        self._optical_crop_note=tk.StringVar()
        ttk.Label(box,textvariable=self._optical_crop_note,wraplength=380).pack(fill=tk.X,pady=8)
        ttk.Button(box,text='Apply optical crop',command=self.apply_optical_crop).pack(fill=tk.X,pady=2)
        ttk.Button(box,text='Reset selection',command=self._reset_optical_crop_selection).pack(fill=tk.X,pady=2)
        ttk.Button(box,text='Cancel',command=self.close_optical_crop_dialog).pack(fill=tk.X,pady=2)
        dialog.protocol('WM_DELETE_WINDOW',self.close_optical_crop_dialog)
        dialog.bind('<Escape>',lambda event:self.close_optical_crop_dialog())
        self._refresh_optical_handles();self._update_optical_crop_note()

    def _reset_optical_crop_selection(self):
        self._optical_crop_selection=(0.,0.,1.,1.);self._optical_handle_drag=None
        self._refresh_optical_handles();self._update_optical_crop_note()

    def _optical_selected_pixel_bounds(self):
        x0,y0,x1,y1=self._optical_pixel_bounds();left,top,right,bottom=self._optical_crop_selection
        nx0=min(x1-1,max(x0,int(round(x0+left*(x1-x0)))))
        ny0=min(y1-1,max(y0,int(round(y0+top*(y1-y0)))))
        nx1=min(x1,max(nx0+1,int(round(x0+right*(x1-x0)))))
        ny1=min(y1,max(ny0+1,int(round(y0+bottom*(y1-y0)))))
        return nx0,ny0,nx1,ny1

    def _update_optical_crop_note(self):
        if not getattr(self,'_optical_crop_editing',False):return
        x0,y0,x1,y1=self._optical_selected_pixel_bounds()
        self._optical_crop_note.set(f'Retain {x1-x0} × {y1-y0} optical source pixels; X {x0}…{x1-1}, Y {y0}…{y1-1}.')

    def _apply_optical_pixel_bounds(self,bounds):
        geometry=cropped_transform(self._optical_geometry(),self._optical_pixel_bounds(),bounds)
        h,w=self.optical_source.shape[:2];x0,y0,x1,y1=bounds;self._set_optical_geometry(geometry)
        for variable,value in zip(self._optical_crop_variables(),(100*x0/w,100*(w-x1)/w,100*y0/h,100*(h-y1)/h)):
            variable.set(float(value))
        self.update_optical_overlay()

    def apply_optical_crop(self):
        if self.optical_source is None or not getattr(self,'_optical_crop_editing',False):return
        try:
            bounds=self._optical_selected_pixel_bounds();self.checkpoint('Crop optical image')
            self._apply_optical_pixel_bounds(bounds);self.close_optical_crop_dialog()
            self.status_var.set('Optical crop applied; retained pixels stay registered. Source image unchanged.')
        except Exception as exc:messagebox.showerror(APP_TITLE,f'Could not crop optical image:\n\n{exc}',parent=self)

    def reset_optical_crop(self):
        if self.optical_source is None:return
        try:
            self.close_optical_crop_dialog();self.checkpoint('Reset optical crop')
            h,w=self.optical_source.shape[:2];self._apply_optical_pixel_bounds((0,0,w,h))
            self.status_var.set('Full optical image restored; registration preserved.')
        except Exception as exc:messagebox.showerror(APP_TITLE,f'Could not reset optical crop:\n\n{exc}',parent=self)

    def close_optical_crop_dialog(self):
        self._optical_crop_editing=False;self._optical_handle_drag=None
        dialog=getattr(self,'_optical_crop_dialog',None)
        if dialog is not None and dialog.winfo_exists():dialog.destroy()
        self._optical_crop_dialog=None;self._refresh_optical_handles()

    def _optical_interaction_shutdown(self,event):
        if event.widget is not self:return
        # The owned crop Toplevel belongs to the root rather than this experiment.
        # Its canvas children may already be destroyed when this callback runs.
        self._optical_interaction_destroyed=True
        self._optical_crop_editing=False;self._optical_handle_drag=None
        dialog=getattr(self,'_optical_crop_dialog',None);self._optical_crop_dialog=None
        if dialog is not None:
            try:
                if dialog.winfo_exists():dialog.destroy()
            except tk.TclError:pass
