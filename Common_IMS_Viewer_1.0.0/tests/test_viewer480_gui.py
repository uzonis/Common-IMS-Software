from pathlib import Path
from types import SimpleNamespace
import json
import os
import time
import tkinter as tk
import numpy as np
import h5py
import pytest
from matplotlib.backend_bases import MouseEvent, KeyEvent
from common_ims_viewer.app import ViewerApp
from test_converter_compat import fixture


@pytest.fixture
def gui(tmp_path,monkeypatch):
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk requires a display.')
    monkeypatch.setenv('IMAGING_MS_VIEWER_CONFIG',str(tmp_path/'settings.json'))
    monkeypatch.setenv('IMAGING_MS_VIEWER_DISABLE_RECOVERY','1')
    from common_ims_viewer import app as appmodule
    errors=[]
    monkeypatch.setattr(appmodule.messagebox,'showerror',lambda *a,**k:errors.append(a))
    root=ViewerApp();root.geometry('1280x760+0+0')
    path=tmp_path/'input.h5';axis,matrix=fixture(path)
    view=root.load_file(str(path));assert view is not None,errors
    root.update()
    yield root,view,path,errors
    root.destroy()


def settle(root):
    for _ in range(4):root.update_idletasks();root.update()


def test_reset_bounds_and_frame_fit_after_resize(gui,tmp_path):
    root,view,_,errors=gui
    for width,height in ((1280,760),(1024,700),(1600,900)):
        root.geometry(f'{width}x{height}');settle(root)
        view.ax_img.set_xlim(-8,20);view.ax_img.set_ylim(30,-10)
        view.reset_image_view();view.img_canvas.draw()
        np.testing.assert_allclose(view.ax_img.get_xlim(),[-.5,2.5])
        np.testing.assert_allclose(view.ax_img.get_ylim(),[1.5,-.5])
        assert view.ax_img.get_adjustable()=='box'
        assert view.ax_img.bbox.width/view.ax_img.bbox.height==pytest.approx(3/2,rel=1e-5)
    view.img_fig.savefig(tmp_path/'reset_image.png')
    assert not errors


def test_crop_appears_immediately_drags_and_does_not_paint_roi(gui):
    root,view,_,errors=gui
    view.open_spatial_crop_dialog();settle(root)
    selector=view._spatial_crop_selector
    assert selector.active and selector.get_visible()
    assert selector.extents==(-.5,2.5,-.5,1.5)
    before=view.rois[0].mask.copy()
    # Drag the lower-right handle inward; use real Matplotlib callbacks so the
    # selector and existing pan/ROI handlers all receive the same gestures.
    view.img_canvas.draw()
    def event(name,x,y):
        px,py=view.ax_img.transData.transform((x,y))
        e=MouseEvent(name,view.img_canvas,px,py,button=1)
        view.img_canvas.callbacks.process(name,e)
    event('button_press_event',2.48,1.48)
    event('motion_notify_event',1.4,.4)
    event('button_release_event',1.4,.4)
    assert [v.get() for v in view.spatial_crop_vars]==['0','1','0','0']
    np.testing.assert_array_equal(view.rois[0].mask,before)
    assert view._image_pan is None
    view.close_spatial_crop_dialog()
    assert not selector.active and not selector.get_visible()
    assert not errors


def test_processing_subtabs_dynamic_options_scrollbars_and_order(gui):
    root,view,_,errors=gui
    titles=[view.side_notebook.tab(t,'text') for t in view.side_notebook.tabs()]
    assert titles==sorted(titles,key=str.casefold)
    assert [view.processing_notebook.tab(t,'text') for t in view.processing_notebook.tabs()]==['Main','External data processing']
    for method,key in [('PCA','components'),('k-means','clusters'),('UMAP','neighbors'),('NMF','tol')]:
        view.main_method_var.set(method);view._main_method_changed()
        assert key in view.main_parameter_vars
        if method!='k-means':assert 'clusters' not in view.main_parameter_vars
    for widget in (view.dp_image_result_list,view.dp_spectrum_result_list,view.dp_artifact_result_list,view.main_results_list):
        assert widget.cget('xscrollcommand') and widget.cget('yscrollcommand')
    assert not errors


def test_keyboard_and_buttons_zoom_image_and_spectrum(gui):
    root,view,_,errors=gui
    view.reset_image_view();view.img_canvas.draw();initial=np.ptp(view.ax_img.get_xlim())
    e=KeyEvent('key_press_event',view.img_canvas,key='+')
    view.img_canvas.callbacks.process('key_press_event',e)
    assert np.ptp(view.ax_img.get_xlim())==pytest.approx(initial*.8)
    view._plot_action('image','right')
    assert np.mean(view.ax_img.get_xlim())>1
    view._image_key_press(SimpleNamespace(key='home',inaxes=view.ax_img))
    assert np.ptp(view.ax_img.get_xlim())==pytest.approx(initial)
    span=np.ptp(view.ax_total.get_xlim());view._plot_action('spectrum','in')
    assert np.ptp(view.ax_total.get_xlim())==pytest.approx(span*.8)
    view._plot_action('spectrum','yin');assert not view.auto_y_var.get()
    assert not errors


def test_outline_selection_and_small_screen_reflow(gui):
    root,view,_,errors=gui
    view.side_notebook.select(view.side_pages['ROIs']);settle(root)
    view.roi_tree.selection_set('0');settle(root)
    assert len(view.roi_tree._outlines)==4,dict(selection=view.roi_tree.selection(),bounds=view.roi_tree.bbox('0'),
        mapped=view.roi_tree.winfo_ismapped(),height=view.roi_tree.winfo_height(),width=view.roi_tree.winfo_width(),
        page=view.side_notebook.tab(view.side_notebook.select(),'text'),canvas=view.side_pages['ROIs'].canvas.winfo_height())
    style=__import__('tkinter.ttk',fromlist=['Style']).Style(view)
    assert style.lookup('Outline.Treeview','background',('selected',))==style.lookup('Outline.Treeview','background')
    root.geometry('1024x700');settle(root)
    assert view.side_pages['ROIs'].canvas.cget('yscrollcommand')
    # Every plot still gets a meaningful width, rather than the tab headings
    # forcing either plot to collapse on a laptop.
    assert view.spec_canvas.get_tk_widget().winfo_width()>150
    assert view.img_canvas.get_tk_widget().winfo_width()>150
    assert not errors


def test_main_worker_results_and_cancellation(gui,tmp_path,monkeypatch):
    root,view,path,errors=gui
    view.main_parameter_vars['components'].set('2')
    view.start_main_analysis();deadline=time.monotonic()+90
    while view._main_process is not None and time.monotonic()<deadline:root.update();time.sleep(.02)
    assert view._main_process is None and view._main_result is not None,errors
    assert view._main_result['scores'].shape==(6,2)
    assert view._main_metadata['source']==str(path.resolve())
    result_dir=view._main_result_dir
    from common_ims_viewer import analysis_ui
    out=tmp_path/'results.zip'
    monkeypatch.setattr(analysis_ui.filedialog,'asksaveasfilename',lambda **kw:str(out))
    view.save_main_results()
    import zipfile
    with zipfile.ZipFile(out) as archive:
        assert {'results.npz','metadata.json','analysis.log','pixels.npy','request.json'}<=set(archive.namelist())
    view.view_main_results();settle(root)
    assert view._main_plot_windows==[]
    assert view._main_image_artist.get_visible() and view.ax_roi_results.get_visible()
    view.start_main_analysis();view.stop_main_analysis();deadline=time.monotonic()+15
    while view._main_process is not None and time.monotonic()<deadline:root.update();time.sleep(.02)
    assert view._main_process is None and 'stopped' in view.main_status_var.get()
    assert view._main_result_dir==result_dir  # A cancelled run must not replace the saved results.
    view.save_main_results()
    with zipfile.ZipFile(out) as archive:
        assert json.loads(archive.read('metadata.json'))['method']=='PCA'
    import hashlib
    original=hashlib.sha256(path.read_bytes()).digest()
    monkeypatch.setattr(analysis_ui.filedialog,'asksaveasfilename',lambda **kw:str(path))
    view.save_main_results()
    assert errors and hashlib.sha256(path.read_bytes()).digest()==original
    errors.clear()
    assert not errors


def test_laptop_visual_layout_and_interface_scaling(gui,tmp_path):
    root,view,_,errors=gui
    path=tmp_path/'square.h5'
    rng=np.random.default_rng(8);values=rng.uniform(0,100,size=(64*64,8))
    with h5py.File(path,'w') as f:
        f.attrs.update(xpixels=64,ypixels=64,layers=1,export_complete=1)
        f['centroid/mass_range/mz']=np.arange(8.)+100
        f['centroid/layer/1/intensity']=values
    assert view.load_file(str(path))
    root.geometry('1280x760');view.reset_image_view();settle(root)
    view.side_notebook.select(view.side_pages['Data Processing']);settle(root)
    for scale in (100,120,80,100):
        root._apply_ui_scale(scale);settle(root)
        assert view.img_canvas.get_tk_widget().winfo_width()>150
        assert view.spec_canvas.get_tk_widget().winfo_width()>150
    qa=os.environ.get('IMS_VIEWER_QA_DIR')
    if qa and os.name=='nt':
        from PIL import ImageGrab
        folder=Path(qa);folder.mkdir(parents=True,exist_ok=True)
        root.update()
        import ctypes
        ctypes.windll.user32.GetParent.argtypes=[ctypes.c_void_p]
        ctypes.windll.user32.GetParent.restype=ctypes.c_void_p
        hwnd=ctypes.windll.user32.GetParent(root.winfo_id())
        ImageGrab.grab(window=hwnd).save(folder/'laptop_processing.png')
        view.open_spatial_crop_dialog();settle(root)
        ImageGrab.grab(window=hwnd).save(folder/'laptop_crop.png')
        crop_hwnd=ctypes.windll.user32.GetParent(view._spatial_crop_dialog.winfo_id())
        ImageGrab.grab(window=crop_hwnd).save(folder/'crop_controls.png')
    assert not errors
