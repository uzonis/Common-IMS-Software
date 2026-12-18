import ctypes
from io import BytesIO
import os
from types import SimpleNamespace
import tkinter as tk
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from PIL import Image

from common_ims_viewer import plot_clipboard as clipboard
from test_viewer480_gui import gui,settle
from test_viewer481 import bundle


@pytest.mark.parametrize('format',['png','jpg','tiff','svg'])
def test_valid_image_encodings_and_unchanged_figure(format):
    figure=Figure(figsize=(4,3));FigureCanvasAgg(figure)
    axis=figure.add_subplot();axis.vlines([1,2,3],0,[4,-2,7]);axis.set_title('Selected spectrum')
    axis.set_xlim(1.5,3.5);axis.set_ylim(-3,8)
    before=(axis.get_xlim(),axis.get_ylim(),axis.get_visible())
    image=clipboard.encode_plot(figure,format,dpi=100)
    assert image.format==format and image.png.startswith(b'\x89PNG')
    if format=='svg':
        tree=ET.fromstring(image.data);assert tree.tag.endswith('svg')
        assert b'Selected spectrum' in image.data and b'<path' in image.data
    else:
        with Image.open(BytesIO(image.data)) as result:
            assert result.format=={'png':'PNG','jpg':'JPEG','tiff':'TIFF'}[format]
            result.load();assert result.width>100 and result.height>100
    assert (axis.get_xlim(),axis.get_ylim(),axis.get_visible())==before


def test_spectrum_copy_contains_only_selected_panel_and_twin():
    figure=Figure(figsize=(4,6));FigureCanvasAgg(figure)
    top=figure.add_subplot(211);bottom=figure.add_subplot(212);twin=bottom.twinx()
    top.set_title('TOTAL_ONLY');bottom.set_title('ROI_ONLY');twin.set_ylabel('LOADING_AXIS')
    top.plot([1,2],[2,3]);bottom.plot([1,2],[3,4]);twin.vlines([1,2],0,[-1,1])
    exported=clipboard.encode_plot(figure,'svg',axes=[bottom,twin],dpi=100)
    assert b'ROI_ONLY' in exported.data and b'LOADING_AXIS' in exported.data
    assert b'TOTAL_ONLY' not in exported.data
    assert top.get_visible() and bottom.get_visible() and twin.get_visible()


@pytest.mark.parametrize('format',['png','jpg','tiff','svg'])
def test_windows_payload_contains_selected_encoding_without_unwanted_fallback(format):
    figure=Figure(figsize=(2,2));FigureCanvasAgg(figure);figure.add_subplot().plot([1,2],[2,1])
    image=clipboard.encode_plot(figure,format,dpi=80)
    payloads=clipboard.windows_payloads(image);mapping=dict(payloads)
    assert payloads[0][1]==image.data
    if format=='png':assert mapping[8][:4]==b'\x28\x00\x00\x00'
    else:assert 8 not in mapping and 'PNG' not in mapping and 'image/png' not in mapping
    if format=='svg':assert mapping['image/svg+xml']==image.data
    if format=='tiff':assert mapping[6]==image.data
    if format=='png':
        with Image.open(BytesIO(b'BM'+b'\0'*12+mapping[8])) as result:
            result.load();assert result.width>0 and result.height>0


class FakeWindows:
    def __init__(self,*,fail_at=None):
        self.buffers={};self.formats={};self.published={};self.freed=[];self.closed=False
        self.fail_at=fail_at;self.emptied=False;self._next=100
    def GlobalAlloc(self,flags,size):
        assert flags==2;self._next+=1;self.buffers[self._next]=ctypes.create_string_buffer(size)
        return self._next
    def GlobalLock(self,handle):return ctypes.addressof(self.buffers[handle])
    def GlobalUnlock(self,handle):return True
    def GlobalFree(self,handle):self.freed.append(handle);return 0
    def RegisterClipboardFormatW(self,name):
        self.formats.setdefault(name,50000+len(self.formats));return self.formats[name]
    def OpenClipboard(self,owner):assert owner==123;return True
    def EmptyClipboard(self):self.emptied=True;return True
    def CloseClipboard(self):self.closed=True;return True
    def SetClipboardData(self,identifier,handle):
        if len(self.published)==self.fail_at:return 0
        self.published[identifier]=handle;return handle


def test_windows_writer_transfers_exact_binary_bytes_and_ownership():
    native=FakeWindows();payloads=[('image/png',b'abc\x00def'),(8,b'bitmap')]
    clipboard._write_windows(payloads,123,api=(native,native))
    assert native.emptied and native.closed and not native.freed
    for identifier,handle in native.published.items():
        expected=b'bitmap' if identifier==8 else b'abc\x00def'
        assert native.buffers[handle].raw==expected


def test_windows_writer_closes_and_only_frees_unpublished_allocations():
    native=FakeWindows(fail_at=1)
    with pytest.raises(OSError,match='place image'):
        clipboard._write_windows([('image/png',b'png'),(8,b'bitmap')],123,api=(native,native))
    assert native.closed and len(native.freed)==1
    assert not set(native.freed)&set(native.published.values())


@pytest.mark.skipif(os.name!='nt',reason='Win32 pointer ABI check')
def test_native_windows_memory_api_uses_full_pointer_width_without_touching_clipboard():
    user,kernel=clipboard._windows_api()
    handle=kernel.GlobalAlloc(2,7)
    assert handle
    try:
        pointer=kernel.GlobalLock(handle);assert pointer
        try:ctypes.memmove(pointer,b'abc\0def',7);assert ctypes.string_at(pointer,7)==b'abc\0def'
        finally:kernel.GlobalUnlock(handle)
    finally:kernel.GlobalFree(handle)
    assert user.SetClipboardData.restype is not None


@pytest.mark.parametrize('environ,tools,expected',[
    ({'WAYLAND_DISPLAY':'wayland-0','DISPLAY':':0'},{'wl-copy':'/bin/wl-copy','xclip':'/bin/xclip'},
     ['/bin/wl-copy','--type','image/svg+xml']),
    ({'DISPLAY':':0'},{'xclip':'/bin/xclip'},['/bin/xclip','-selection','clipboard','-target','image/svg+xml']),
    ({'WAYLAND_DISPLAY':'wayland-0','DISPLAY':':0'},{'xclip':'/bin/xclip'},
     ['/bin/xclip','-selection','clipboard','-target','image/svg+xml'])])
def test_linux_clipboard_helper_selection(environ,tools,expected):
    assert clipboard.linux_clipboard_command('image/svg+xml',environ=environ,which=tools.get)==expected


def test_linux_missing_helper_has_actionable_error():
    with pytest.raises(RuntimeError,match='wl-clipboard.*xclip'):
        clipboard.linux_clipboard_command('image/png',environ={},which=lambda name:None)


@pytest.mark.parametrize('target',['image'])
def test_right_click_menus_choose_formats_without_starting_pan(gui,monkeypatch,target):
    root,view,_,errors=gui
    events=[];monkeypatch.setattr(tk.Menu,'tk_popup',lambda menu,x,y:events.append((menu,x,y)))
    copies=[];monkeypatch.setattr(view,'copy_plot_to_clipboard',lambda destination,format:copies.append((destination,format)))
    axis={'image':view.ax_img,'total':view.ax_total,'roi':view.ax_roi}[target]
    canvas=view.img_canvas if target=='image' else view.spec_canvas
    canvas.draw();x,y=axis.transAxes.transform((.5,.5))
    event=MouseEvent('button_press_event',canvas,x,y,button=3)
    if target=='image':view._image_press(event)
    else:view._spectrum_press(event)
    assert events and view._spectrum_pan is None and view._image_pan is None
    menu=events[0][0];formats=root.nametowidget(menu.entrycget(0,'menu'))
    assert [formats.entrycget(i,'label') for i in range(4)]==['PNG (.png)','JPEG (.jpg)','TIFF (.tiff)','SVG (.svg)']
    for index in range(4):formats.invoke(index)
    assert copies==[(target,format) for format in clipboard.FORMATS]
    assert not errors


def test_roi_clipboard_copy_includes_processing_loading_and_preserves_view(gui,tmp_path,monkeypatch):
    root,view,_,errors=gui
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run);settle(root)
    view.ax_total.set_xlim(100.5,104);settle(root)
    before=[(axis,axis.get_visible(),axis.get_xlim(),axis.get_ylim()) for axis in view.spec_fig.axes]
    copied=[];monkeypatch.setattr(clipboard,'copy_image',lambda image,owner:copied.append(image))
    view.copy_plot_to_clipboard('roi','svg');settle(root)
    assert copied and copied[0].format=='svg'
    assert b'PCA component' in copied[0].data and b'Layer total spectrum' not in copied[0].data
    for axis,visible,xlim,ylim in before:
        assert axis.get_visible()==visible
        np.testing.assert_allclose(axis.get_xlim(),xlim);np.testing.assert_allclose(axis.get_ylim(),ylim)
    assert 'Copied roi plot as SVG' in view.status_var.get() and not errors


def test_failed_encoding_restores_visibility():
    figure=Figure();FigureCanvasAgg(figure);a=figure.add_subplot(211);b=figure.add_subplot(212)
    with pytest.raises(ValueError):clipboard.encode_plot(figure,'png',axes=[],dpi=100)
    assert a.get_visible() and b.get_visible()
