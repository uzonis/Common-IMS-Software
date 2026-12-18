"""Encode the current plot and publish real image formats to the clipboard."""
from dataclasses import dataclass
from io import BytesIO
import os
import shutil
import subprocess
import sys
import time
import struct
import uuid
from pathlib import Path
import tkinter as tk
from tkinter import messagebox,ttk

import matplotlib
from matplotlib.transforms import Bbox
from PIL import Image

from .constants import APP_TITLE

FORMATS=('png','jpg','tiff','svg')
MIME={'png':'image/png','jpg':'image/jpeg','tiff':'image/tiff','svg':'image/svg+xml'}


@dataclass(frozen=True)
class ClipboardImage:
    format: str
    data: bytes
    png: bytes


def encode_plot(figure,format,*,axes=None,dpi=200):
    """Copy visible plot content without changing limits or artist visibility.

    axes=None includes the complete image figure and colourbar. A spectrum
    selection includes that panel and its result twin axis, excluding other
    spectrum panels. SVG retains vector lines/text and embeds image pixels.
    """
    format=str(format).lower().lstrip('.')
    format={'jpeg':'jpg','tif':'tiff'}.get(format,format)
    if format not in FORMATS:raise ValueError('Choose PNG, JPEG, TIFF or SVG.')
    if not 50<=float(dpi)<=1200:raise ValueError('Copy resolution must be between 50 and 1200 DPI.')
    original=[(axis,axis.get_visible()) for axis in figure.axes]
    try:
        if axes is not None:
            selected=set(axes)
            for axis,visible in original:axis.set_visible(visible and axis in selected)
        figure.canvas.draw()
        bbox='tight'
        if axes is not None:
            renderer=figure.canvas.get_renderer()
            boxes=[axis.get_tightbbox(renderer) for axis in axes if axis.get_visible()]
            boxes=[box for box in boxes if box is not None]
            if not boxes:raise ValueError('There is no visible spectrum to copy.')
            bbox=Bbox.union(boxes).transformed(figure.dpi_scale_trans.inverted()).padded(.04)
        png=BytesIO()
        figure.savefig(png,format='png',dpi=dpi,bbox_inches=bbox,pad_inches=.04,
                       facecolor=figure.get_facecolor())
        preview=png.getvalue()
        if format=='png':data=preview
        elif format=='svg':
            output=BytesIO()
            with matplotlib.rc_context({'svg.fonttype':'none'}):
                figure.savefig(output,format='svg',bbox_inches=bbox,pad_inches=.04,
                               facecolor=figure.get_facecolor(),metadata={'Date':None})
            data=output.getvalue()
        else:
            output=BytesIO()
            with Image.open(BytesIO(preview)) as source:
                image=source.convert('RGB')
                options={'quality':95,'subsampling':0} if format=='jpg' else {'compression':'tiff_lzw'}
                image.save(output,format='JPEG' if format=='jpg' else 'TIFF',dpi=(dpi,dpi),**options)
            data=output.getvalue()
        return ClipboardImage(format,data,preview)
    finally:
        for axis,visible in original:axis.set_visible(visible)
        figure.canvas.draw_idle()


def windows_payloads(image, file_path=None):
    """Most descriptive encoding first, followed by interoperable raster forms."""
    names={'png':('PNG','image/png'),'jpg':('JFIF','image/jpeg'),
           'tiff':(6,'image/tiff'),'svg':('image/svg+xml','SVG')}
    payloads=[(name,image.data) for name in names[image.format]]
    if image.format=='png':
        output=BytesIO()
        with Image.open(BytesIO(image.png)) as source:source.convert('RGB').save(output,format='BMP')
        payloads.append((8,output.getvalue()[14:]))
    if file_path is not None:payloads.append((15,file_drop(file_path)))
    return payloads


def file_drop(path):
    return struct.pack('<IiiII',20,0,0,0,1)+(str(Path(path).resolve())+'\0\0').encode('utf-16-le')


def clipboard_file(data,extension):
    folder=Path(__file__).resolve().parents[1]/'.cache/clipboard'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'viewer_{uuid.uuid4().hex}.{extension}'
    path.write_bytes(data)
    return path


def copy_csv(text,owner):
    path=clipboard_file(text.encode('utf-8-sig'),'csv')
    if sys.platform=='win32':
        _write_windows([('CSV',text.encode('utf-8')+b'\0'),(13,(text+'\0').encode('utf-16-le')),
                        (15,file_drop(path))],owner)
    elif sys.platform.startswith('linux'):
        subprocess.run(linux_clipboard_command('text/plain;charset=utf-8'),input=text.encode('utf-8'),
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,check=True)
    else:raise RuntimeError('Clipboard support is available on Windows and Linux.')
    return path


def _windows_api():
    import ctypes
    from ctypes import wintypes
    user=ctypes.WinDLL('user32',use_last_error=True)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    for name,args,result in (
        ('OpenClipboard',[wintypes.HWND],wintypes.BOOL),
        ('CloseClipboard',[],wintypes.BOOL),('EmptyClipboard',[],wintypes.BOOL),
        ('RegisterClipboardFormatW',[wintypes.LPCWSTR],wintypes.UINT),
        ('SetClipboardData',[wintypes.UINT,wintypes.HANDLE],wintypes.HANDLE)):
        function=getattr(user,name);function.argtypes=args;function.restype=result
    for name,args,result in (
        ('GlobalAlloc',[wintypes.UINT,ctypes.c_size_t],wintypes.HANDLE),
        ('GlobalLock',[wintypes.HANDLE],ctypes.c_void_p),
        ('GlobalUnlock',[wintypes.HANDLE],wintypes.BOOL),
        ('GlobalFree',[wintypes.HANDLE],wintypes.HANDLE)):
        function=getattr(kernel,name);function.argtypes=args;function.restype=result
    return user,kernel


def _write_windows(payloads,owner,*,api=None):
    import ctypes
    if not owner:raise ValueError('A valid window owner is required for the clipboard.')
    user,kernel=api if api is not None else _windows_api()
    allocated=[];opened=False
    try:
        # Prepare all allocations before clearing the existing clipboard.
        for name,data in payloads:
            identifier=name if isinstance(name,int) else user.RegisterClipboardFormatW(name)
            if not identifier:raise OSError('Could not register the clipboard image format.')
            handle=kernel.GlobalAlloc(0x0002,len(data))  # GMEM_MOVEABLE
            if not handle:raise MemoryError('Could not allocate clipboard image memory.')
            allocated.append([identifier,handle])
            address=kernel.GlobalLock(handle)
            if not address:raise OSError('Could not lock clipboard image memory.')
            try:ctypes.memmove(address,data,len(data))
            finally:kernel.GlobalUnlock(handle)
        for _ in range(10):
            if user.OpenClipboard(owner):opened=True;break
            time.sleep(.02)
        if not opened:raise OSError('The clipboard is busy. Try copying again.')
        if not user.EmptyClipboard():raise OSError('Could not prepare the clipboard.')
        for entry in allocated:
            identifier,handle=entry
            if not user.SetClipboardData(identifier,handle):raise OSError('Could not place image data on the clipboard.')
            entry[1]=None  # Windows owns successful allocations until replaced.
    finally:
        if opened:user.CloseClipboard()
        for _,handle in allocated:
            if handle:kernel.GlobalFree(handle)


def linux_clipboard_command(mime,*,environ=None,which=None):
    environ=os.environ if environ is None else environ
    which=shutil.which if which is None else which
    if environ.get('WAYLAND_DISPLAY') and which('wl-copy'):
        return [which('wl-copy'),'--type',mime]
    if environ.get('DISPLAY') and which('xclip'):
        return [which('xclip'),'-selection','clipboard','-target',mime]
    raise RuntimeError('Image clipboard support requires wl-clipboard (Wayland) or xclip (X11). '
                       'Install the helper for your desktop session and try again.')


def copy_image(image,owner):
    if sys.platform=='win32':
        path=clipboard_file(image.data,image.format)
        _write_windows(windows_payloads(image,path),owner)
    elif sys.platform.startswith('linux'):
        command=linux_clipboard_command(MIME[image.format])
        try:
            # Both helpers fork by default to retain ownership. No captured
            # output pipes are inherited by that background clipboard owner.
            subprocess.run(command,input=image.data,stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,timeout=10,check=True)
        except (OSError,subprocess.SubprocessError) as exc:
            raise RuntimeError('Could not copy the image. Check that your desktop clipboard service is running.') from exc
    else:raise RuntimeError('Image clipboard support is available on Windows and Linux.')


class PlotClipboardMixin:
    def _add_spectrum_copy_button(self,parent):
        self.spectrum_copy_button=ttk.Menubutton(parent,text='Copy')
        menu=tk.Menu(self.spectrum_copy_button,tearoff=False)
        for label,target in (('TIC / total spectrum','total'),('ROI spectra / processing results','roi'),('Overview','overview')):
            formats=tk.Menu(menu,tearoff=False)
            for format in FORMATS:
                formats.add_command(label={'png':'PNG (.png)','jpg':'JPEG (.jpg)',
                    'tiff':'TIFF (.tiff)','svg':'SVG (.svg)'}[format],
                    command=lambda target=target,format=format:self.copy_plot_to_clipboard(target,format))
            formats.add_separator()
            formats.add_command(label='CSV (.csv)',command=lambda target=target:self.copy_spectrum_csv(target))
            menu.add_cascade(label=label,menu=formats)
        self.spectrum_copy_button.configure(menu=menu)
        self.spectrum_copy_button.pack(side=tk.LEFT)
        self.spectrum_copy_menu=menu

    def _show_plot_copy_menu(self,event,target):
        canvas=self.img_canvas if target=='image' else self.spec_canvas
        toolbar=getattr(canvas,'toolbar',None)
        if toolbar is not None and str(getattr(toolbar,'mode','')):return False
        previous=getattr(self,'_plot_copy_menu',None)
        if previous is not None:previous.destroy()
        menu=tk.Menu(self,tearoff=False);formats=tk.Menu(menu,tearoff=False)
        for format in FORMATS:
            formats.add_command(label={'png':'PNG (.png)','jpg':'JPEG (.jpg)',
                'tiff':'TIFF (.tiff)','svg':'SVG (.svg)'}[format],
                command=lambda value=format:self.copy_plot_to_clipboard(target,value))
        menu.add_cascade(label='Copy image',menu=formats)
        self._plot_copy_menu=menu
        native=getattr(event,'guiEvent',None)
        x=getattr(native,'x_root',self.winfo_pointerx());y=getattr(native,'y_root',self.winfo_pointery())
        try:menu.tk_popup(x,y)
        finally:menu.grab_release()
        return True

    def copy_plot_to_clipboard(self,target,format):
        try:
            if not self.data:raise ValueError('Load an experiment before copying a plot.')
            if target=='image':figure=self.img_fig;axes=None
            else:
                figure=self.spec_fig
                axis={'total':self.ax_total,'roi':self.ax_roi,'overview':self.ax_overview}[target]
                axes=[axis]
                if target=='roi' and self.ax_roi_results.get_visible():axes.append(self.ax_roi_results)
            dpi=int(self._global_settings.get('publication_dpi',600))
            image=encode_plot(figure,format,axes=axes,dpi=dpi)
            copy_image(image,self.winfo_toplevel().winfo_id())
            self.status_var.set(f'Copied {target} plot as {image.format.upper()} image. Paste into another application.')
        except Exception as exc:messagebox.showerror(APP_TITLE,f'Could not copy plot image:\n\n{exc}',parent=self)

    def copy_spectrum_csv(self,target):
        from .spectrum_csv import spectra_csv,displayed_spectra
        try:
            if not self.data:raise ValueError('Load an experiment before copying spectra.')
            text=spectra_csv(displayed_spectra(self,target))
            path=copy_csv(text,self.winfo_toplevel().winfo_id())
            self.status_var.set(f'Copied CSV: paste into a spreadsheet or paste the .csv file into a folder. File: {path}')
        except Exception as exc:messagebox.showerror(APP_TITLE,f'Could not copy spectrum CSV:\n\n{exc}',parent=self)
