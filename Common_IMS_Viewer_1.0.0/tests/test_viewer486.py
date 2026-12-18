import hashlib
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import h5py
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from test_viewer480_gui import gui,settle
from test_viewer481 import bundle
from test_viewer482 import spectral_input


def test_mass_fields_share_row_and_result_opacity_blends_source(gui,tmp_path):
    root,view,_,errors=gui
    view.side_notebook.select(view.side_pages['Data Processing']);settle(root)
    left,right=view.main_mass_entries
    assert left.winfo_y()==right.winfo_y()
    assert abs(left.winfo_width()-right.winfo_width())<=1
    def controls(widget):
        return [child for child in widget.winfo_children()]+[item for child in widget.winfo_children() for item in controls(child)]
    texts=[str(child.cget('text')) for child in controls(view.processing_main_tab) if isinstance(child,ttk.Button)]
    assert not any(text in texts for text in ('Show analysis results','Show result image','Show loading / cluster centre in ROI spectra'))
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run);settle(root)
    source=view.ion_artist.get_array().copy()
    view.main_opacity_slider.set(.35);settle(root)
    assert view._main_image_artist.get_alpha()==pytest.approx(.35)
    assert view.ion_artist.get_visible()
    np.testing.assert_array_equal(view.ion_artist.get_array(),source)
    view.main_opacity_slider.set(1);settle(root)
    assert not view.ion_artist.get_visible() and not errors


@pytest.mark.parametrize('target',['total','roi'])
def test_right_drag_pans_spectra_and_copy_button_keeps_formats(gui,tmp_path,monkeypatch,target):
    root,view,_,errors=gui;spectral_input(view,tmp_path)
    monkeypatch.setattr(tk.Menu,'tk_popup',lambda *args:pytest.fail('Spectrum right-click must not open a copy menu.'))
    view.ax_total.set_xlim(120,150);settle(root);view.spec_canvas.draw()
    axis=view.ax_total if target=='total' else view.ax_roi
    x,y=axis.transAxes.transform((.5,.5));before=view.ax_total.get_xlim()
    view._spectrum_press(MouseEvent('button_press_event',view.spec_canvas,x,y,button=3))
    assert view._spectrum_pan is not None
    view._spectrum_motion(MouseEvent('motion_notify_event',view.spec_canvas,x+30,y,button=3))
    view._spectrum_release(MouseEvent('button_release_event',view.spec_canvas,x+30,y,button=3))
    assert view._spectrum_pan is None and view.ax_total.get_xlim()!=before
    copied=[];monkeypatch.setattr(view,'copy_plot_to_clipboard',lambda target,format:copied.append((target,format)))
    assert view.spectrum_copy_button.master is view.spectrum_plot_controls
    for index,name in enumerate(('total','roi','overview')):
        formats=root.nametowidget(view.spectrum_copy_menu.entrycget(index,'menu'))
        for option in range(4):formats.invoke(option)
    assert copied==[(name,format) for name in ('total','roi','overview') for format in ('png','jpg','tiff','svg')]
    assert not errors


def test_processing_hover_uses_signed_result_values_and_full_identification(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run);settle(root)
    annotation='PC(18:0_20:4) full identification with database information'
    view.peak_annotations[view._peak_key(101.)]=annotation
    view.spec_canvas.draw();x,y=view.ax_roi_results.transData.transform((101.,-2.))
    event=MouseEvent('motion_notify_event',view.spec_canvas,x,y)
    view._spectrum_hover(event);view.spec_canvas.draw()
    assert view.processing_hover_marker.get_visible()
    np.testing.assert_allclose(view.processing_hover_marker.get_data(),[[101.],[-2.]])
    text=view.processing_hover_annotation.get_text()
    assert ''.join(annotation.split()) in ''.join(text.split())
    assert 'PCA component 1' not in text and '-2' in text
    assert not view.processing_hover_annotation.get_clip_on()
    view._spectrum_hover(MouseEvent('motion_notify_event',view.spec_canvas,0,0))
    assert not view.processing_hover_marker.get_visible() and not errors


def test_result_axis_font_matches_left_immediately_and_after_resize(gui,tmp_path):
    root,view,_,errors=gui
    view.graph_font_size_var.set(14)
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run);settle(root)
    for width,height in ((1280,760),(1024,700)):
        root.geometry(f'{width}x{height}');settle(root);view.spec_canvas.draw()
        assert view.ax_roi_results.yaxis.label.get_fontsize()==view.ax_roi.yaxis.label.get_fontsize()
        left=view.ax_roi.get_yticklabels();right=view.ax_roi_results.get_yticklabels()
        assert left and right and left[0].get_fontsize()==right[0].get_fontsize()
    assert not errors


@pytest.mark.parametrize('mode',['Raw','TIC','RMS','Reference ion'])
def test_tic_image_follows_normalization_without_changing_to_ion_image(gui,tmp_path,mode):
    root,view,_,errors=gui
    source=tmp_path/'tic_normalization.h5'
    matrix=np.array([[0,0,0],[3,4,0],[5,1,2],[1,2,3]],float)
    with h5py.File(source,'w') as handle:
        handle.attrs.update(xpixels=2,ypixels=2,layers=1,export_complete=1)
        handle['centroid/mass_range/mz']=np.array([100.,101.,102.])
        handle['centroid/layer/1/intensity']=matrix
    assert view.load_file(str(source));before=hashlib.sha256(source.read_bytes()).digest()
    view.show_tic_image();view.ref_mz_var.set('100');view.ref_window_var.set('0')
    view.normalization_var.set(mode);view._normalization_changed();settle(root)
    assert view.last_image_context['type']=='TIC image'
    denominator={'Raw':np.ones(4),'TIC':matrix.sum(1),'RMS':np.sqrt((matrix*matrix).mean(1)),
                 'Reference ion':matrix[:,0]}[mode]
    expected=np.divide(matrix.sum(1),denominator,out=np.zeros(4),where=denominator>0).reshape(2,2)
    np.testing.assert_allclose(view.last_ion_image,expected)
    if mode!='Raw':assert mode in view.last_image_title
    assert hashlib.sha256(source.read_bytes()).digest()==before and not errors


def test_peak_labels_keep_complete_identification_as_one_box(gui,tmp_path):
    root,view,_,errors=gui;spectral_input(view,tmp_path)
    identification='Phosphatidylcholine PC(18:0_20:4) [M+H]+'
    view.peak_annotations[view._peak_key(110.)]=identification
    view.auto_y_var.set(False);view.ax_total.set_xlim(109.5,110.5);view.ax_total.set_ylim(0,15e6)
    view._update_peak_labels();view.spec_canvas.draw();settle(root)
    labels=[art for art in view._peak_label_artists if art.get_visible()]
    assert labels
    art=next(art for art in labels if identification in getattr(art,'_full_peak_label_text',''))
    assert ''.join(identification.split()) in ''.join(art.get_text().split())
    assert art.get_bbox_patch() is not None and '…' not in art.get_text()
    x,y=view.ax_total.transData.transform((110.,6e6))
    view._spectrum_hover(MouseEvent('motion_notify_event',view.spec_canvas,x,y))
    view.spec_canvas.draw()
    assert ''.join(identification.split()) in ''.join(view.hover_annotation.get_text().split())
    assert not view.hover_annotation.get_clip_on() and not errors


def test_tic_self_normalization_retains_float64_totals(gui,monkeypatch):
    root,view,_,errors=gui
    totals=np.array([1e50,2e50,0.,3e50,4e50,5e50])
    monkeypatch.setattr(view.data,'tic_vector',lambda layer:totals)
    monkeypatch.setattr(view.data,'tic_image',lambda layer:pytest.fail('Do not downcast to float32 before normalizing.'))
    view.normalization_var.set('TIC');view.show_tic_image();settle(root)
    np.testing.assert_array_equal(view.last_ion_image,[[1,1,0],[1,1,1]])
    assert np.isfinite(view.last_ion_image).all() and not errors


def test_full_hover_box_fits_on_first_display_and_after_moving(gui):
    root,view,_,errors=gui
    view.ax_total.set_xlim(100,200);view.ax_total.set_ylim(0,1);view.spec_canvas.draw()
    artist=view.hover_annotation;identifier='W'*75+' [M+H]+ COMPLETE IDENTIFICATION'
    for anchor in ((101,.99),(199,.01),(150,.5)):
        artist.xy=anchor;artist.set_text(identifier);artist.set_visible(True)
        view._fit_hover_box(artist);view.spec_canvas.draw()
        bounds=artist.get_bbox_patch().get_window_extent(view.spec_canvas.get_renderer())
        frame=view.spec_fig.bbox
        assert bounds.xmin>=frame.xmin and bounds.xmax<=frame.xmax
        assert bounds.ymin>=frame.ymin and bounds.ymax<=frame.ymax
        assert ''.join(identifier.split())==''.join(artist.get_text().split())
    assert not errors


def test_optical_and_hdf5_crop_modes_are_mutually_exclusive(gui):
    root,view,_,errors=gui
    view.optical_source=np.ones((20,30,4));view.optical_visible_var.set(True)
    view.fit_optical_to_ims();view.optical_edit_var.set(True);view.update_optical_overlay();settle(root)
    assert view._optical_bounds_line.get_visible()
    view.open_optical_crop_dialog();settle(root)
    assert view._optical_crop_editing and view._optical_crop_bounds_line.get_visible()
    view.open_spatial_crop_dialog();settle(root)
    assert not view._optical_crop_editing and view._optical_crop_dialog is None
    assert not view._optical_bounds_line.get_visible() and not view._optical_crop_bounds_line.get_visible()
    view.close_spatial_crop_dialog();settle(root)
    assert view._optical_bounds_line.get_visible() and not errors


def test_current_processing_and_optical_controls_visuals(gui,tmp_path):
    root,view,_,errors=gui
    qa=os.environ.get('IMS_VIEWER_QA_DIR')
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run)
    root.geometry('1280x800');view.side_notebook.select(view.side_pages['Data Processing']);settle(root)
    def capture(name):
        if not qa or os.name!='nt':return
        import ctypes
        from PIL import ImageGrab
        ctypes.windll.user32.GetParent.argtypes=[ctypes.c_void_p]
        ctypes.windll.user32.GetParent.restype=ctypes.c_void_p
        target=Path(qa);target.mkdir(parents=True,exist_ok=True)
        root.update();ImageGrab.grab(window=ctypes.windll.user32.GetParent(root.winfo_id())).save(target/name)
    capture('processing_controls.png')
    view.side_pages['Data Processing'].canvas.yview_moveto(1);settle(root)
    capture('processing_opacity.png')
    y,x=np.mgrid[:80,:100]
    view.optical_source=np.stack([x/100,y/80,np.full_like(x,.5,dtype=float),np.ones_like(x)],axis=-1)
    view.optical_visible_var.set(True);view.fit_optical_to_ims();view.optical_edit_var.set(True)
    view.optical_mouse_mode_var.set('Stretch');view.side_notebook.select(view.side_pages['Optical'])
    view.ax_img.set_xlim(-1,3);view.ax_img.set_ylim(2,-1);view.update_optical_overlay();settle(root)
    capture('optical_registration_handles.png')
    view.open_optical_crop_dialog();view._optical_crop_selection=(.15,.1,.85,.9)
    view._refresh_optical_handles();settle(root);capture('optical_crop_selection.png')
    view.close_optical_crop_dialog()
    assert not errors
