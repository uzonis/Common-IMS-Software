"""Native notebook tabs in a scrollable strip, with a width-independent body."""
import tkinter as tk
from tkinter import ttk


class PanelTabs(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent)
        strip=ttk.Frame(self);strip.pack(fill=tk.X)
        ttk.Button(strip,text='‹',width=2,command=lambda:self.canvas.xview_scroll(-1,'units')).pack(side=tk.LEFT)
        ttk.Button(strip,text='›',width=2,command=lambda:self.canvas.xview_scroll(1,'units')).pack(side=tk.RIGHT)
        self.canvas=tk.Canvas(strip,width=200,height=30,highlightthickness=0,takefocus=True)
        self.canvas.pack(fill=tk.X,expand=True)
        self.header=ttk.Notebook(self.canvas)
        self.window=self.canvas.create_window(0,0,window=self.header,anchor='nw')
        style=ttk.Style(self);style.layout('PanelBody.TNotebook.Tab',[])
        self.notebook=ttk.Notebook(self,style='PanelBody.TNotebook')
        self.notebook.pack(fill=tk.BOTH,expand=True)
        self._syncing=False
        self.header.bind('<<NotebookTabChanged>>',self._from_header)
        self.notebook.bind('<<NotebookTabChanged>>',self._from_body)
        self.header.bind('<Configure>',self._layout)
        self.canvas.bind('<Configure>',self._layout)
        self.canvas.bind('<Left>',lambda e:self.canvas.xview_scroll(-1,'units'))
        self.canvas.bind('<Right>',lambda e:self.canvas.xview_scroll(1,'units'))
        self.canvas.configure(xscrollincrement=80)

    def add(self,page,title):
        self.header.add(ttk.Frame(self.header,width=1,height=1),text=title)
        self.notebook.add(page,text=title)

    def _layout(self,event=None):
        width=max(self.canvas.winfo_width(),self.header.winfo_reqwidth())
        height=self.header.winfo_reqheight()
        self.canvas.configure(height=height,scrollregion=(0,0,width,height))
        self.canvas.itemconfigure(self.window,width=width,height=height)

    def _from_header(self,event=None):
        if self._syncing or not self.header.select():return
        self._syncing=True
        try:self.notebook.select(self.header.index(self.header.select()))
        finally:self._syncing=False

    def _from_body(self,event=None):
        if self._syncing or not self.notebook.select():return
        self._syncing=True
        try:
            index=self.notebook.index(self.notebook.select());self.header.select(index)
            count=len(self.header.tabs());width=max(1,self.header.winfo_width())
            visible=self.canvas.winfo_width()/width
            self.canvas.xview_moveto(max(0,min(1-visible,(index+.5)/max(1,count)-visible/2)))
        finally:self._syncing=False
