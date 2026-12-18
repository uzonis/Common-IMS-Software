"""Workspace tabs beside file controls; experiment tabs in their own row."""
import tkinter as tk
from tkinter import ttk


class WorkspaceNotebook(ttk.Notebook):
    def __init__(self,parent,utility_parent):
        style=ttk.Style(parent);style.layout('WorkspaceBody.TNotebook.Tab',[])
        super().__init__(parent,style='WorkspaceBody.TNotebook')
        self._utility=set();self._headers={};self._pending=None
        self.utility_header=ttk.Notebook(utility_parent,height=1)
        self.utility_header.pack(side=tk.LEFT,padx=(10,0))
        self.strip=ttk.Frame(parent);self.strip.pack(fill=tk.X)
        self.canvas=tk.Canvas(self.strip,height=28,highlightthickness=0)
        ttk.Button(self.strip,text='‹',width=2,command=lambda:self.canvas.xview_scroll(-1,'units')).pack(side=tk.LEFT)
        ttk.Button(self.strip,text='›',width=2,command=lambda:self.canvas.xview_scroll(1,'units')).pack(side=tk.RIGHT)
        self.canvas.pack(fill=tk.X,expand=True)
        self.experiment_header=ttk.Notebook(self.canvas,height=1)
        self._window=self.canvas.create_window(0,0,window=self.experiment_header,anchor='nw')
        self.canvas.configure(xscrollincrement=100)
        for header in (self.utility_header,self.experiment_header):
            header.bind('<ButtonRelease-1>',lambda e,h=header:self._from_header(h))
            header.bind('<KeyRelease>',lambda e,h=header:self._from_header(h))
        self.bind('<<NotebookTabChanged>>',self._schedule,add='+')
        self.canvas.bind('<Configure>',self._layout)
        self.experiment_header.bind('<Configure>',self._layout)

    def _layout(self,event=None):
        width=max(self.canvas.winfo_width(),self.experiment_header.winfo_reqwidth())
        height=self.experiment_header.winfo_reqheight()
        self.canvas.configure(height=height,scrollregion=(0,0,width,height))
        self.canvas.itemconfigure(self._window,width=width,height=height)

    def _schedule(self,event=None):
        if self._pending is None:self._pending=self.after_idle(self._sync)

    def add(self,child,**kw):
        if kw.pop('workspace',False):self._utility.add(str(child))
        result=super().add(child,**kw);self._schedule();return result

    def insert(self,pos,child,**kw):
        result=super().insert(pos,child,**kw);self._schedule();return result

    def forget(self,tab_id):
        result=super().forget(tab_id);self._schedule();return result

    def tab(self,tab_id,option=None,**kw):
        result=super().tab(tab_id,option,**kw)
        if kw:self._schedule()
        return result

    def _sync(self):
        self._pending=None
        if not self.winfo_exists():return
        pages=super().tabs()
        for page in list(self._headers):
            if page not in pages:
                self._headers.pop(page).destroy()
        for page in pages:
            header=self.utility_header if page in self._utility else self.experiment_header
            dummy=self._headers.get(page)
            if dummy is None:
                dummy=ttk.Frame(header,width=1,height=1);self._headers[page]=dummy
            header.insert('end',dummy,text=super().tab(page,'text'))
        selected=super().select()
        if selected in self._headers:
            dummy=self._headers[selected];dummy.master.select(dummy)
            if selected not in self._utility:
                experiments=[page for page in pages if page not in self._utility]
                total=max(1,self.experiment_header.winfo_reqwidth())
                fraction=min(1,self.canvas.winfo_width()/total)
                self.canvas.xview_moveto(max(0,min(1-fraction,
                    (experiments.index(selected)+.5)/len(experiments)-fraction/2)))
        self._layout()
        if hasattr(self.utility_header.master,'_schedule'):self.utility_header.master._schedule()

    def _from_header(self,header):
        selected=header.select()
        for page,dummy in self._headers.items():
            if str(dummy)==selected:
                self.select(page);break
