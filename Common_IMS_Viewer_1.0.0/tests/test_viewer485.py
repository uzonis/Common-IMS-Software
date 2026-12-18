import json
import os
from pathlib import Path
import tkinter as tk
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from common_ims_viewer.analysis import run_analysis
from common_ims_viewer.analysis_ui import PARAMETERS
from common_ims_viewer.analysis_display import component_title
from test_viewer480_gui import gui,settle
from test_viewer481 import bundle
from test_viewer482 import spectral_input


def test_default_seed_is_42_and_explicit_seed_is_preserved(gui):
    root,view,_,errors=gui
    for method,options in PARAMETERS.items():
        assert next(value for key,_,value in options if key=='seed')==42
        view.main_method_var.set(method);view._main_method_changed()
        assert view.main_parameter_vars['seed'].get()=='42'
    x=np.array([[1,3],[2,1],[6,7]],float)
    assert run_analysis(x,'PCA',settings={'components':1})['metadata']['seed']==42
    assert run_analysis(x,'PCA',settings={'components':1,'seed':0})['metadata']['seed']==0
    assert not errors


def test_workspace_tabs_are_in_file_control_row_and_switch_pages(gui):
    root,view,_,errors=gui;settle(root)
    notebook=root.experiment_notebook
    header=notebook.utility_header
    assert [header.tab(tab,'text') for tab in header.tabs()]==['Compare','Library','Settings','About']
    names=[notebook.experiment_header.tab(tab,'text') for tab in notebook.experiment_header.tabs()]
    assert names==[Path(view.current_file).name]
    assert header.winfo_rooty()<notebook.experiment_header.winfo_rooty()
    assert header.winfo_ismapped() and header.winfo_width()>=header.winfo_reqwidth()
    for index,page in enumerate((root.compare_tab,root.library_tab,root.settings_tab,root.about_tab)):
        header.select(index);notebook._from_header(header);settle(root)
        assert notebook.select()==str(page) and page.winfo_ismapped()
    root.experiment_notebook.select(view);settle(root)
    assert root.current_experiment() is view
    root.close_current_experiment();settle(root)
    assert [notebook.experiment_header.tab(t,'text') for t in notebook.experiment_header.tabs()]==['Welcome']
    assert notebook.select()==str(root._welcome)
    assert not errors


def test_pca_maps_and_stick_loadings_use_main_canvases_with_variance(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'pca';scores,factors,metadata=bundle(view,run)
    metadata['explained_variance_ratio']=[.75,.25]
    (run/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    before={str(w) for w in root.winfo_children() if isinstance(w,tk.Toplevel)}
    view._load_main_results(run);view.view_main_results();settle(root)
    assert view._main_plot_windows==[] and 'scatter' not in view._main_plot_buttons
    assert {str(w) for w in root.winfo_children() if isinstance(w,tk.Toplevel)}==before
    np.testing.assert_array_equal(view._main_image_artist.get_array().ravel(),scores[:,0])
    assert '75.00% explained variance' in ' '.join(view.ax_img.get_title().split())
    assert view.ax_roi_results.get_visible() and not view.ion_artist.get_visible()
    sticks=view._dp_spectrum_overlay_sticks
    assert len(sticks)==1 and isinstance(sticks[0],LineCollection)
    np.testing.assert_array_equal(np.asarray(sticks[0].get_segments())[:,1,1],factors[0])
    view.main_results_list.selection_clear(0,tk.END);view.main_results_list.selection_set(1)
    view._main_result_selection_changed();settle(root)
    np.testing.assert_array_equal(view._main_image_artist.get_array().ravel(),scores[:,1])
    assert '25.00% explained variance' in ' '.join(view.ax_img.get_title().split())
    np.testing.assert_array_equal(np.asarray(view._dp_spectrum_overlay_sticks[0].get_segments())[:,1,1],factors[1])
    # Original ROI spectra and source mass data remain available on the left axis.
    view.rois[0].mask[:]=True;view._update_roi_spectra();settle(root)
    assert view._roi_spectra_by_name and view.ax_roi_results.get_visible()
    view.main_show_results_var.set(False);view._main_redraw_results();settle(root)
    assert view.ion_artist.get_visible() and not view._main_image_artist.get_visible()
    assert not view.ax_roi_results.get_visible() and view.colorbar.mappable is view.ion_artist
    assert not errors


@pytest.mark.parametrize('method',['k-means','NMF','UMAP'])
def test_all_method_maps_use_main_image_with_correct_spectra(gui,tmp_path,method):
    root,view,_,errors=gui
    run=tmp_path/'run';scores,factors,_=bundle(view,run,method,k=3)
    view.main_method_var.set(method);view._main_method_changed();view._load_main_results(run);settle(root)
    if method=='k-means':
        np.testing.assert_array_equal(view.colorbar.get_ticks(),[1,2,3])
        assert view._main_image_artist.get_cmap().N==3
        assert len(view._dp_spectrum_overlay_sticks)==3
        for index,sticks in enumerate(view._dp_spectrum_overlay_sticks):
            np.testing.assert_array_equal(np.asarray(sticks.get_segments())[:,1,1],factors[index])
            np.testing.assert_allclose(sticks.get_colors()[0],view._main_image_artist.get_cmap()(index))
        assert 'preprocessed' in view.ax_roi_results.get_ylabel()
        view.main_results_list.selection_clear(0,tk.END);view.main_results_list.selection_set(2)
        view._main_result_selection_changed();settle(root)
        np.testing.assert_array_equal(view._main_image_artist.get_array().ravel(),scores[:,1])
        assert len(view._dp_spectrum_overlay_sticks)==1
    elif method=='UMAP':
        assert not view.ax_roi_results.get_visible() and not view._dp_spectrum_overlay_sticks
        assert 'not a loading spectrum' in view.main_result_note.get()
    else:
        assert view.ax_roi_results.get_visible()
        np.testing.assert_array_equal(np.asarray(view._dp_spectrum_overlay_sticks[0].get_segments())[:,1,1],factors[0])
    assert not errors


@pytest.mark.parametrize('logarithmic',[False,True])
def test_tall_vertical_peak_labels_stay_above_or_beside_peaks(gui,tmp_path,logarithmic):
    root,view,_,errors=gui;spectral_input(view,tmp_path)
    view.log_var.set(logarithmic);view.refresh_spectrum_style()
    view.peak_annotations[view._peak_key(110.)]='Long annotation '*20
    view.peak_annotations[view._peak_key(180.)]='Small peak'
    view.ax_total.set_xlim(109,181);view._navigation_changed();view.spec_canvas.draw();settle(root)
    for artist in view._peak_label_artists:
        if not artist.get_visible():continue
        # Label anchors can move sideways to fit; retain the actual peak mass.
        tipx,tip=view.ax_total.transData.transform((artist._peak_label_mz,artist._peak_label_intensity))
        bounds=artist.get_window_extent(view.spec_canvas.get_renderer())
        assert bounds.ymin>=view.ax_total.bbox.ymin-1 and bounds.ymax<=view.ax_total.bbox.ymax+1
        if artist._peak_label_alongside:
            assert tipx<bounds.xmin or tipx>bounds.xmax
        else:assert bounds.ymin>=tip+2
        assert artist.get_rotation()==90
    # Manually fill the axis almost to the top; the tallest label is hidden,
    # rather than being forced downward through the spectrum.
    view.auto_y_var.set(False)
    peak=float(view._current_total_spectrum()[100])
    view.ax_total.set_ylim(1 if logarithmic else 0,peak*1.001)
    view._update_peak_labels();view.spec_canvas.draw()
    tallest=[artist for artist in view._peak_label_artists
             if artist.get_text().startswith('110.') and artist.get_visible()]
    assert not tallest and not errors


def test_normalized_nonnegative_kmeans_centres_and_centered_signed_centres():
    x=np.array([[1,2],[2,1],[10,12],[12,10]],float)
    positive=run_analysis(x,'k-means','None',{'clusters':2},intensity_normalization='TIC')
    assert np.min(positive['factors'])>=-1e-14
    signed=run_analysis(x,'k-means','Mean-centering',{'clusters':2})
    assert np.any(signed['factors']<0)


def test_external_results_can_take_over_and_main_results_can_return(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'pca';bundle(view,run);view._load_main_results(run);settle(root)
    np.save(tmp_path/'external.npy',np.full((2,3),99.))
    view._dp_result_base_dir=tmp_path
    view._dp_result_images=[{'label':'External image','data_file':'external.npy'}]
    view._dp_result_spectra=[{'label':'External spectrum','mz':[100,101,103,105],
                             'intensity':[1,2,3,4],'representation':'centroid'}]
    view.dp_image_result_list.insert(tk.END,'External image');view.dp_image_result_list.selection_set(0)
    view.dp_spectrum_result_list.insert(tk.END,'External spectrum');view.dp_spectrum_result_list.selection_set(0)
    view._dp_result_selection_changed()
    # Run the scheduled redraw directly so the test does not depend on timing.
    if view._dp_plot_after is not None:view.after_cancel(view._dp_plot_after)
    view._dp_draw_result_plots();settle(root)
    assert not view._main_display_active() and not view._main_image_artist.get_visible()
    assert view._dp_image_overlay_artists[0].get_visible()
    np.testing.assert_array_equal(view._dp_image_overlay_artists[0].get_array(),99)
    np.testing.assert_array_equal(np.asarray(view._dp_spectrum_overlay_sticks[0].get_segments())[:,1,1],[1,2,3,4])
    view.view_main_results();settle(root)
    assert view._main_display_active() and view._main_image_artist.get_visible()
    assert not view._dp_image_overlay_artists[0].get_visible() and not errors


def test_roi_analysis_masks_unselected_pixels_and_keeps_source_roi_spectra(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'roi';bundle(view,run)
    with np.load(run/'results.npz',allow_pickle=False) as saved:data={key:saved[key] for key in saved.files}
    selected=np.array([0,2,5])
    data['pixels']=selected;data['scores']=data['scores'][selected]
    np.savez_compressed(run/'results.npz',**data)
    metadata=json.loads((run/'metadata.json').read_text(encoding='utf-8'))
    metadata['n_pixels']=3;metadata['region']='Selected ROI'
    (run/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    view._load_main_results(run);settle(root)
    image=view._main_image_artist.get_array().ravel()
    np.testing.assert_array_equal(np.ma.getmaskarray(image),[False,True,False,True,True,False])
    view.rois[0].mask[:]=True;view._update_roi_spectra();settle(root)
    assert view._roi_spectra_by_name and view.ax_roi_results.get_visible() and not errors


def test_integrated_results_visual_capture(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'pca';_,_,metadata=bundle(view,run)
    metadata['explained_variance_ratio']=[.73,.27]
    (run/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    view._load_main_results(run);view.side_notebook.select(view.side_pages['Data Processing']);settle(root)
    root.geometry('1280x800');settle(root);view.spec_canvas.draw();view.img_canvas.draw();root.update()
    qa=os.environ.get('IMS_VIEWER_QA_DIR')
    if qa and os.name=='nt':
        import ctypes
        from PIL import ImageGrab
        ctypes.windll.user32.GetParent.argtypes=[ctypes.c_void_p]
        ctypes.windll.user32.GetParent.restype=ctypes.c_void_p
        target=Path(qa);target.mkdir(parents=True,exist_ok=True)
        ImageGrab.grab(window=ctypes.windll.user32.GetParent(root.winfo_id())).save(target/'integrated_results.png')
    assert not errors
