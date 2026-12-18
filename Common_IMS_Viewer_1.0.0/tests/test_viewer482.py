from pathlib import Path
from types import SimpleNamespace
import os
import h5py
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from test_viewer480_gui import gui,settle
from test_viewer481 import bundle


def spectral_input(view,tmp_path,kind='centroid'):
    axis=np.linspace(100,200,1001);row=np.ones(1001)
    row[100]=1e6;row[800]=1e3
    path=tmp_path/f'{kind}_range.h5'
    with h5py.File(path,'w') as f:
        f.attrs.update(xpixels=3,ypixels=2,layers=1,export_complete=1)
        f[f'{kind}/mass_range/mz']=axis;f[f'{kind}/layer/1/intensity']=np.tile(row,(6,1))
    assert view.load_file(str(path))
    view.rois[0].mask[:]=True;view._update_roi_spectra()
    return axis,row


def test_results_reuse_main_image_and_roi_axes_without_windows(gui,tmp_path):
    root,view,_,errors=gui
    image_axis,roi_axis=view.ax_img,view.ax_roi_results
    bundle(view,tmp_path/'pca');view._load_main_results(tmp_path/'pca')
    for kind in ('map','spectrum'):view.view_main_result_plot(kind);settle(root)
    assert view._main_plot_windows==[] and view.ax_img is image_axis and view.ax_roi_results is roi_axis
    assert view.ax_roi_results.get_visible()
    view.main_method_var.set('UMAP');view._main_method_changed()
    bundle(view,tmp_path/'umap','UMAP');view._load_main_results(tmp_path/'umap')
    view.view_main_results();settle(root)
    assert view.ax_img is image_axis and not view.ax_roi_results.get_visible()
    assert not errors



@pytest.mark.parametrize('kind',['centroid','continuous'])
@pytest.mark.parametrize('logarithmic',[False,True])
def test_native_limit_changes_autoscale_both_panels_without_custom_handler(gui,tmp_path,kind,logarithmic):
    root,view,_,errors=gui
    axis,row=spectral_input(view,tmp_path,kind)
    view.log_var.set(logarithmic);view.refresh_spectrum_style();settle(root)
    limits=[]
    for first,last,peak in ((105,115,1e6),(175,185,1e3),(105,115,1e6)):
        # Native Matplotlib zoom/pan/history changes X directly. Do not call the
        # application's custom navigation handler here: that was the missing path.
        view.ax_total.set_xlim(first,last);settle(root);view.spec_canvas.draw()
        pair=[]
        for ax,maximum in ((view.ax_total,peak*6),(view.ax_roi,peak)):
            lower,upper=ax.get_ylim()
            assert upper>=maximum and np.isfinite([lower,upper]).all()
            fraction=(np.log10(maximum)-np.log10(lower))/(np.log10(upper)-np.log10(lower)) if logarithmic else (maximum-lower)/(upper-lower)
            assert .8<=fraction<=.98
            pair.append(upper)
        limits.append(pair)
    assert limits[1][0]<limits[0][0]/100 and limits[1][1]<limits[0][1]/100
    np.testing.assert_allclose(limits[0],limits[2])
    np.testing.assert_array_equal(view._roi_spectra_by_name['ROI 1'],row)
    assert not errors


def test_visible_roi_ticks_show_actual_intensities_after_zoom(gui,tmp_path):
    root,view,_,errors=gui
    spectral_input(view,tmp_path)
    ranges=[]
    for first,last in ((105,115),(175,185)):
        view.ax_roi.set_xlim(first,last);settle(root);view.spec_canvas.draw()
        ticks=view.ax_roi.get_yticks();labels=view.ax_roi.get_yticklabels()
        for value,label in zip(ticks,labels):assert float(label.get_text())==pytest.approx(value,rel=1e-5,abs=1e-10)
        assert view.ax_roi.yaxis.get_offset_text().get_text()==''
        ranges.append([label.get_text() for label in labels])
    assert ranges[0]!=ranges[1] and not errors


def test_tall_annotations_do_not_suppress_peaks_and_stay_inside_axes(gui,tmp_path):
    root,view,_,errors=gui
    spectral_input(view,tmp_path)
    view.peak_annotations[view._peak_key(110.)]='Very long identification annotation '*8
    for width,height in ((1280,760),(1024,700)):
        root.geometry(f'{width}x{height}');settle(root)
        view.ax_total.set_xlim(105,115);settle(root);view.spec_canvas.draw()
        maximum=6e6;lo,hi=view.ax_total.get_ylim()
        assert (maximum-lo)/(hi-lo)>.8
        renderer=view.spec_canvas.get_renderer()
        for ax,artists in ((view.ax_total,view._peak_label_artists),(view.ax_roi,view._roi_peak_label_artists)):
            for art in artists:
                if not art.get_visible():continue
                bounds=art.get_window_extent(renderer)
                assert bounds.ymin>=ax.bbox.ymin-1 and bounds.ymax<=ax.bbox.ymax+1
    assert not errors


def test_native_toolbar_rectangle_zoom_updates_total_and_roi(gui,tmp_path):
    root,view,_,errors=gui
    spectral_input(view,tmp_path);settle(root);view.spec_canvas.draw()
    toolbar=view.spec_canvas.toolbar
    toolbar.push_current()
    x0,y0=view.ax_total.transData.transform((175,1e5))
    x1,y1=view.ax_total.transData.transform((185,5e6))
    press=MouseEvent('button_press_event',view.spec_canvas,x0,y0,button=1)
    release=MouseEvent('button_release_event',view.spec_canvas,x1,y1,button=1)
    toolbar.press_zoom(press);toolbar.release_zoom(release);settle(root)
    assert view.ax_total.get_ylim()[1]<1e4
    assert view.ax_roi.get_ylim()[1]<2e3
    toolbar.back();settle(root)
    assert view.ax_total.get_ylim()[1]>6e6 and view.ax_roi.get_ylim()[1]>1e6
    assert not errors


def test_manual_y_mode_is_preserved_while_x_changes(gui,tmp_path):
    root,view,_,errors=gui
    spectral_input(view,tmp_path)
    view.auto_y_var.set(False);view.roi_auto_y_var.set(False)
    view.ax_total.set_ylim(0,8e6);view.ax_roi.set_ylim(0,3e6)
    view.ax_total.set_xlim(175,185);settle(root)
    np.testing.assert_allclose(view.ax_total.get_ylim(),[0,8e6])
    np.testing.assert_allclose(view.ax_roi.get_ylim(),[0,3e6])
    view.auto_y_var.set(True);view._auto_y_toggled()
    view.roi_auto_y_var.set(True);view._roi_auto_y_toggled();settle(root)
    assert view.ax_total.get_ylim()[1]<1e4 and view.ax_roi.get_ylim()[1]<2e3
    assert not errors


