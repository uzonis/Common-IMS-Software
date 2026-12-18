"""Tk layout helpers for small screens, high DPI, and outline-only selection."""
import tkinter as tk
from tkinter import ttk


class FlowFrame(ttk.Frame):
    """Wrap packed controls onto additional rows instead of clipping them."""
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._flow_widgets = []
        self._layout_pending = False
        self.bind('<Configure>', self._schedule)
        self.after_idle(self._layout)

    def _schedule(self, _event=None):
        if not self._layout_pending:
            self._layout_pending = True
            self.after_idle(self._layout)

    def _layout(self):
        self._layout_pending = False
        if not self.winfo_exists():
            return
        for widget in self.pack_slaves():
            widget.pack_forget()
            self._flow_widgets.append(widget)
        width = max(100, self.winfo_width()-12)
        x, y, height = 4, 3, 0
        for widget in self._flow_widgets:
            w, h = widget.winfo_reqwidth(), widget.winfo_reqheight()
            if x > 4 and x+w > width:
                x, y, height = 4, y+height+4, 0
            widget.place(x=x, y=y, width=min(w, width), height=h)
            x += w+5
            height = max(height, h)
        desired = y+height+3
        if self.winfo_reqheight() != desired:
            self.configure(height=desired)


class ScrollPanel(ttk.Frame):
    """A keyboard-scrollable panel with both scrollbars, no global wheel capture."""
    def __init__(self, master, **kwargs):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, width=280, height=180, takefocus=True)
        self.inner = ttk.Frame(self.canvas, **kwargs)
        self.window = self.canvas.create_window(0, 0, window=self.inner, anchor='nw')
        ybar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        xbar = ttk.Scrollbar(self, orient='horizontal', command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.canvas.grid(row=0, column=0, sticky='nsew'); ybar.grid(row=0, column=1, sticky='ns')
        xbar.grid(row=1, column=0, sticky='ew')
        self.rowconfigure(0, weight=1); self.columnconfigure(0, weight=1)
        self.inner.bind('<Configure>', self._layout)
        self.canvas.bind('<Configure>', self._layout)
        self.canvas.bind('<Next>', lambda e:self.canvas.yview_scroll(1,'pages'))
        self.canvas.bind('<Prior>', lambda e:self.canvas.yview_scroll(-1,'pages'))
        self.canvas.bind('<MouseWheel>', lambda e:self.canvas.yview_scroll(-1 if e.delta>0 else 1, 'units'))
        self.canvas.bind('<Button-4>', lambda e:self.canvas.yview_scroll(-1,'units'))
        self.canvas.bind('<Button-5>', lambda e:self.canvas.yview_scroll(1,'units'))

    def _layout(self, _event=None):
        self.canvas.itemconfigure(self.window, width=max(self.canvas.winfo_width(), self.inner.winfo_reqwidth()))
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))


def scrollbars(widget):
    """Wrap an already packed result list/text in two working scrollbars."""
    # A Tk widget cannot be reparented. The bars can share its original master;
    # an enclosing frame should therefore be dedicated to this one result box.
    widget.pack_forget()
    frame = widget.master
    y = ttk.Scrollbar(frame, orient='vertical', command=widget.yview)
    x = ttk.Scrollbar(frame, orient='horizontal', command=widget.xview)
    widget.configure(yscrollcommand=y.set, xscrollcommand=x.set)
    widget.grid(row=0, column=0, sticky='nsew')
    y.grid(row=0, column=1, sticky='ns'); x.grid(row=1, column=0, sticky='ew')
    frame.columnconfigure(0, weight=1); frame.rowconfigure(0, weight=1)


class OutlineTreeview(ttk.Treeview):
    """Keep tag colours readable; draw a thick unfilled outline per selected row."""
    def __init__(self, master, **kwargs):
        super().__init__(master, style='Outline.Treeview', **kwargs)
        self._outlines = []
        self._outline_pending = False
        # Keep outline events independent of application selection callbacks,
        # which may replace the widget's own <<TreeviewSelect>> binding.
        tag='Outline'+str(self)
        self.bindtags((tag,)+self.bindtags())
        for event in ('<<TreeviewSelect>>', '<Map>', '<Configure>', '<ButtonRelease-1>', '<KeyRelease>', '<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.bind_class(tag,event,self._schedule_outline,add='+')

    def _schedule_outline(self, _event=None):
        if not self._outline_pending:
            self._outline_pending = True
            self.after_idle(self._draw_outlines)

    def yview(self, *args):
        result = super().yview(*args)
        self._schedule_outline()
        return result

    def xview(self, *args):
        result = super().xview(*args)
        self._schedule_outline()
        return result

    def _draw_outlines(self):
        self._outline_pending = False
        if not self.winfo_exists():
            return
        for border in self._outlines:
            border.destroy()
        self._outlines = []
        color = ttk.Style(self).lookup('Outline.Treeview', 'outlinecolor') or '#1466b8'
        for item in self.selection():
            bounds = self.bbox(item)
            if not bounds:
                continue
            _, y, _, h = bounds
            w = self.winfo_width()-4
            for x0,y0,width,height in ((2,y,w,3),(2,y+h-3,w,3),(2,y,3,h),(w-1,y,3,h)):
                border = tk.Frame(self, bg=color, borderwidth=0)
                border.place(x=x0,y=y0,width=width,height=height)
                # Preserve row actions even on the border itself.
                border.bind('<Button-1>', lambda e,row=item:self._outline_click(row))
                self._outlines.append(border)

    def _outline_click(self,row):
        self.selection_set(row)


class OutlineListbox(tk.Listbox):
    """Outline-only selection for processing image lists."""
    _schedule_outline=OutlineTreeview._schedule_outline
    _draw_outlines=OutlineTreeview._draw_outlines

    def __init__(self,master,**kwargs):
        super().__init__(master,**kwargs)
        self._outlines=[];self._outline_pending=False
        self.configure(selectborderwidth=0, activestyle='none',
                       selectbackground=self.cget('background'), selectforeground=self.cget('foreground'))
        tag='Outline'+str(self);self.bindtags((tag,)+self.bindtags())
        for event in ('<<ListboxSelect>>','<Map>','<Configure>','<ButtonRelease-1>','<KeyRelease>','<MouseWheel>','<Button-4>','<Button-5>'):
            self.bind_class(tag,event,self._schedule_outline,add='+')

    def selection(self):
        return self.curselection()

    def selection_set(self, first, last=None):
        super().selection_set(first, last)
        self._schedule_outline()

    def selection_clear(self, first, last=None):
        super().selection_clear(first, last)
        self._schedule_outline()

    def delete(self, first, last=None):
        super().delete(first, last)
        self._schedule_outline()

    def _outline_click(self,row):
        self.selection_clear(0,tk.END);self.selection_set(row)
        self.event_generate('<<ListboxSelect>>')

    def yview(self,*args):
        result=super().yview(*args);self._schedule_outline();return result

    def xview(self,*args):
        result=super().xview(*args);self._schedule_outline();return result


def preferred_dialog_geometry(win,width,height,owner=None):
    """Fit an intentional initial size to the screen and centre over the owner."""
    sw,sh=win.winfo_screenwidth(),win.winfo_screenheight()
    width=max(1,min(int(width),sw-48));height=max(1,min(int(height),sh-100))
    if owner is not None and owner.winfo_exists():
        x=owner.winfo_rootx()+(owner.winfo_width()-width)//2
        y=owner.winfo_rooty()+(owner.winfo_height()-height)//2
    else:x,y=(sw-width)//2,(sh-height)//2
    x=max(0,min(x,sw-width-24));y=max(0,min(y,sh-height-70))
    return f'{width}x{height}+{x}+{y}'


def fit_dialog(event):
    """Keep newly mapped dialogs within the screen; permit subsequent resizing."""
    win = event.widget
    if not isinstance(win, tk.Toplevel) or getattr(win, '_screen_fitted', False):
        return
    # Tooltips and popup menus size themselves to their text, not as dialogs.
    if win.overrideredirect():
        return
    win._screen_fitted = True
    def fit():
        if not win.winfo_exists():
            return
        preferred=getattr(win,'_preferred_initial_size',None)
        if preferred is not None:
            # Paned containers may initially request almost no space. Preserve
            # their declared size instead of replacing it with that transient
            # request, which collapsed the results window on its first mapping.
            win.geometry(preferred_dialog_geometry(win,*preferred,owner=getattr(win,'_initial_window_owner',None)))
            return
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        w, h = min(win.winfo_reqwidth(), sw-48), min(win.winfo_reqheight(), sh-100)
        x = max(0, min(win.winfo_x(), sw-w-24)); y = max(0, min(win.winfo_y(), sh-h-70))
        win.geometry(f'{max(240,w)}x{max(180,h)}+{x}+{y}')
    win.after_idle(fit)
