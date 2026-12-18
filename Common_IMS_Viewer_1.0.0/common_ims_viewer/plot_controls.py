"""Visible plot controls plus canvas-local keys for trackpad/laptop use."""
import textwrap
import tkinter as tk
from tkinter import ttk
from .settings import load_global_settings, save_global_settings
from .responsive import FlowFrame
from .spectrum_limits import pan_y,zoom_y


class PlotControlsMixin:
    def _fit_image_title(self,event=None):
        full=getattr(self,'last_image_title','Ion image')
        if self._main_display_active():full=getattr(self,'_main_image_title',full)
        size=self.ax_img.title.get_fontsize()*self.img_fig.dpi/72
        width=max(18,int(self.img_canvas.get_tk_widget().winfo_width()*.76/max(1,size*.55)))
        self.ax_img.set_title('\n'.join(textwrap.fill(line,width) for line in full.splitlines()))
        self.img_canvas.draw_idle()

    def _add_plot_controls(self, parent, target):
        canvas=self.img_canvas if target=='image' else self.spec_canvas
        row=FlowFrame(parent);row.pack(side=tk.BOTTOM,fill=tk.X,before=canvas.get_tk_widget())
        if target=='image':self.image_plot_controls=row
        else:self.spectrum_plot_controls=row
        for label,action in (('−','out'),('+','in'),('←','left'),('→','right'),
                             ('↑','up'),('↓','down'),('Reset','reset')):
            ttk.Button(row,text=label,width=5 if action=='reset' else 3,
                       command=lambda a=action,t=target:self._plot_action(t,a)).pack(side=tk.LEFT)
        if target=='spectrum':
            ttk.Button(row,text='Y−',width=3,command=lambda:self._plot_action('spectrum','yout')).pack(side=tk.LEFT)
            ttk.Button(row,text='Y+',width=3,command=lambda:self._plot_action('spectrum','yin')).pack(side=tk.LEFT)
            self._add_spectrum_copy_button(row)
        ttk.Label(row,text='Keys: + / −, Ctrl+arrows, Home').pack(side=tk.LEFT)

    def _start_pane_drag(self, event):
        panes = self.viewer_paned
        if str(panes.identify(event.x, event.y)) in ('0', '1'):
            self._drag_start = (panes.sashpos(0), panes.sashpos(1))

    def _finish_pane_drag(self, event):
        start = getattr(self, '_drag_start', None)
        self._drag_start = None
        if start is None:
            return
        panes = self.viewer_paned
        width = panes.winfo_width()
        end = (panes.sashpos(0), panes.sashpos(1))
        if end == start or width <= 1:
            return
        dividers = tuple(position / width for position in end)
        self._global_settings['pane_dividers'] = dividers
        workspace = self.winfo_toplevel()
        if hasattr(workspace, 'global_view_settings'):
            workspace.global_view_settings['pane_dividers'] = dividers
        settings = load_global_settings()
        settings['pane_dividers'] = dividers
        try:
            save_global_settings(settings)
        except OSError as exc:
            self.status_var.set(f'Could not save pane widths: {exc}')

    def _responsive_plot_panes(self, event):
        if event.width <= 1 or event.width == getattr(self, '_last_plot_pane_width', None):
            return
        self._last_plot_pane_width = event.width
        def position():
            panes = self.viewer_paned
            if not panes.winfo_exists() or getattr(self, '_drag_start', None) is not None:
                return
            settings = getattr(self.winfo_toplevel(), 'global_view_settings', self._global_settings)
            width = panes.winfo_width()
            first, second = (round(width * f) for f in settings['pane_dividers'])
            # Make room before moving the left divider past the former right divider.
            panes.sashpos(1, second)
            panes.sashpos(0, first)
            panes.sashpos(1, second)
        self.after_idle(position)

    def _image_key_press(self,event):
        self._plot_key(event,'image')

    def _plot_key(self,event,target):
        key=str(event.key or '').lower().replace('control+','ctrl+')
        action={'+':'in','=':'in','-':'out','home':'reset','ctrl+left':'left',
                'ctrl+right':'right','ctrl+up':'up','ctrl+down':'down',
                'ctrl++':'yin','ctrl+=':'yin','ctrl+-':'yout'}.get(key)
        if target=='image':action=action or {'left':'left','right':'right','up':'up','down':'down'}.get(key)
        if action:
            self._plot_action(target,action,axis=getattr(event,'inaxes',None));return True
        return False

    def _plot_action(self,target,action,axis=None):
        if not self.data:return
        if action=='reset':
            (self.reset_image_view if target=='image' else self.reset_spectrum_view)();return
        ax=self.ax_img if target=='image' else self.ax_total
        x0,x1=ax.get_xlim();y0,y1=ax.get_ylim()
        if action in ('in','out'):
            factor=.8 if action=='in' else 1.25
            cx,cy=(x0+x1)/2,(y0+y1)/2
            ax.set_xlim(cx+(x0-cx)*factor,cx+(x1-cx)*factor)
            if target=='image':ax.set_ylim(cy+(y0-cy)*factor,cy+(y1-cy)*factor)
        elif action in ('left','right'):
            delta=(x1-x0)*.12*(-1 if action=='left' else 1)
            ax.set_xlim(x0+delta,x1+delta)
        else:
            if target=='spectrum' and self._is_roi_spectrum_axis(axis):ax=axis
            y0,y1=ax.get_ylim()
            if target=='spectrum':
                if ax is self.ax_total:self.auto_y_var.set(False)
                elif ax is self.ax_roi:self.roi_auto_y_var.set(False)
            if action in ('yin','yout'):
                zoom_y(ax,.8 if action=='yin' else 1.25)
                self.spec_canvas.draw_idle()
                return
            delta=(y1-y0)*.12*(-1 if action=='up' else 1)
            # Image Y limits run downwards. For spectra, Up means higher values.
            if target=='spectrum':delta=-delta
            if target=='spectrum':pan_y(ax,.12 if action=='up' else -.12)
            else:ax.set_ylim(y0+delta,y1+delta)
        if target=='image':self.img_canvas.draw_idle()
        elif action in ('up','down'):
            self._record_view();self.spec_canvas.draw_idle()
        else:self._navigation_changed()
