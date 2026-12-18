"""Custom Matplotlib/Tk toolbar helpers."""
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
import tkinter as tk


class CompactTooltip:
    """Content-sized tooltip; no inherited application geometry/minimum size."""
    def __init__(self, widget, text):
        self.widget=widget; self.text=text; self.window=None; self.pending=None
        widget.bind("<Enter>",self.schedule,add="+")
        widget.bind("<Leave>",self.hide,add="+")
        widget.bind("<ButtonPress>",self.hide,add="+")
        widget.bind("<Destroy>",self.hide,add="+")
    def schedule(self,event=None):
        self.hide();self.pending=self.widget.after(500,self.show)
    def show(self):
        self.pending=None
        if not self.widget.winfo_exists():return
        window=self.window=tk.Toplevel(self.widget)
        window.wm_overrideredirect(True);window.minsize(1,1)
        tk.Label(window,text=self.text,justify="left",wraplength=260,
                 background="#ffffe0",foreground="black",relief="solid",borderwidth=1,
                 padx=4,pady=2,font="TkDefaultFont").pack()
        window.update_idletasks()
        x=min(self.widget.winfo_rootx()+12,window.winfo_screenwidth()-window.winfo_reqwidth()-4)
        y=min(self.widget.winfo_rooty()+self.widget.winfo_height()+4,window.winfo_screenheight()-window.winfo_reqheight()-4)
        window.geometry(f"+{max(0,x)}+{max(0,y)}")
    def hide(self,event=None):
        if self.pending is not None:
            self.widget.after_cancel(self.pending);self.pending=None
        if self.window is not None:
            self.window.destroy();self.window=None



class CallbackHomeToolbar(NavigationToolbar2Tk):
    """Toolbar whose Home button delegates to an application reset callback."""
    def __init__(self, canvas, window, home_callback, **kwargs):
        self._home_callback = home_callback
        super().__init__(canvas, window, **kwargs)
        # Replace Matplotlib's inherited tooltips, whose Toplevel geometry can
        # inherit the viewer's window sizing/theme rules.
        self._compact_tooltips=[]
        for label,description,icon,callback in self.toolitems:
            button=self._buttons.get(label)
            if button is None or description is None:continue
            button.unbind('<Enter>');button.unbind('<Leave>')
            self._compact_tooltips.append(CompactTooltip(button,description))

    def home(self, *args):
        if self._home_callback is not None:
            self._home_callback()
        else:
            super().home(*args)


class ImageNavigationToolbar(CallbackHomeToolbar):
    """Home restores the full IMS pixel-coordinate view."""


class SpectrumNavigationToolbar(CallbackHomeToolbar):
    """Home restores the full total/ROI mass-spectrum view."""
