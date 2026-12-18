import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from common_ims_viewer.analysis_history import context_key,source_signature,read_history,record_result,load_result
from common_ims_viewer.analysis_plots import cluster_colours
from common_ims_viewer.external_processing import _external_run_root
from test_viewer480_gui import gui,settle


def bundle(view,path,method='PCA',k=2,offset=0):
    path.mkdir()
    n,p=view.data.n_pixels,len(view.data.mz)
    scores=np.arange(n*k,dtype=float).reshape(n,k)+offset
    factors=np.arange(k*p,dtype=float).reshape(k,p)-3
    labels=np.arange(n,dtype='i8')%k if method=='k-means' else np.array([],dtype='i8')
    if method=='UMAP':factors=np.empty((0,p))
    request={'source':view.current_file,'method':method,'representation':view.data.representation,
        'settings':{'clusters':k} if method=='k-means' else {'components':k},
        'preprocessing':'Mean-centering','layer':view.current_layer,'mass_range':[100,105],
        'region':'Whole image','source_signature':source_signature(view.current_file),
        'context_key':view._main_context_key()}
    metadata={**request,'layer':view.data.layer_label(view.current_layer),'n_pixels':n,'n_features':p,
        'image_shape':[view.data.ypixels,view.data.xpixels],'created_utc':f'2026-11-09T12:00:{offset:02d}+00:00','warnings':[]}
    np.savez_compressed(path/'results.npz',scores=scores,factors=factors,labels=labels,
        pixels=np.arange(n,dtype='i8'),mz=view.data.mz)
    (path/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
    (path/'request.json').write_text(json.dumps(request),encoding='utf-8')
    return scores,factors,metadata


def test_real_panel_tabs_remain_visible_and_scroll(gui):
    root,view,_,errors=gui
    strip=view.side_panel_tabs
    names=[strip.header.tab(t,'text') for t in strip.header.tabs()]
    assert names==sorted(names,key=str.casefold)
    assert strip.header.winfo_ismapped() and strip.header.winfo_width()>strip.canvas.winfo_width()
    strip.header.select(9);settle(root)
    assert view.side_notebook.tab(view.side_notebook.select(),'text')=='ROIs'
    assert strip.canvas.xview()[0]>0
    view.side_notebook.select(view.side_pages['Data Processing']);settle(root)
    assert strip.header.tab(strip.header.select(),'text')=='Data Processing'
    assert not hasattr(view,'side_tab_var')
    assert not errors


def test_log_spectrum_pan_zoom_reset_and_empty_roi_do_not_raise(gui):
    root,view,_,errors=gui
    callback_errors=[]
    root.report_callback_exception=lambda *exc:callback_errors.append(exc)
    view.ax_total.set_ylim(-20,-10);view.ax_roi.set_ylim(-10,-1)
    view.auto_y_var.set(False);view.roi_auto_y_var.set(False)
    view.log_var.set(True);view.refresh_spectrum_style()
    for _ in range(20):
        for action in ('down','up','yout','yin'):view._plot_action('spectrum',action)
        view._scroll_zoom(SimpleNamespace(inaxes=view.ax_total,key='control',button='down',ydata=0.,xdata=101.))
    view.reset_spectrum_view();view._clear_roi_spectrum_display()
    view.ax_total.set_xlim(500,501);view._navigation_changed()
    view.spec_canvas.draw();settle(root)
    for axis in (view.ax_total,view.ax_roi):
        low,high=axis.get_ylim()
        assert 0<low<high and np.isfinite([low,high]).all()
    assert not callback_errors and not errors


def test_log_all_zero_and_negative_spectra_have_valid_empty_view(gui):
    root,view,_,errors=gui
    view.log_var.set(True);view.refresh_spectrum_style()
    for axis in (view.ax_total,view.ax_roi):
        for values in (np.zeros_like(view.data.mz),-np.ones_like(view.data.mz)):
            axis.set_xlim(view.data.mz[0],view.data.mz[-1])
            view._autoscale_spectrum_axis(axis,[values]);view.spec_canvas.draw()
            lo,hi=axis.get_ylim();assert 0<lo<hi
    view.log_var.set(False);view.refresh_spectrum_style();view.spec_canvas.draw()
    assert view.ax_roi.get_yscale()=='linear' and not errors


def test_memory_allowance_is_global_saved_setting(gui):
    root,view,_,errors=gui
    assert not hasattr(view,'main_memory_var')
    root.ws_analysis_memory_var.set('256');root._apply_settings_tab()
    assert view._global_settings['analysis_memory_mib']==256
    import os
    settings=json.loads(Path(os.environ['IMAGING_MS_VIEWER_CONFIG']).read_text(encoding='utf-8'))
    assert settings['analysis_memory_mib']==256
    root.ws_analysis_memory_var.set('0');root._apply_settings_tab()
    assert errors and root.global_view_settings['analysis_memory_mib']==256
    errors.clear()


def test_method_switch_restores_saved_results_and_restart_without_running(gui,tmp_path,monkeypatch):
    root,view,path,errors=gui
    pca=tmp_path/'pca';umap=tmp_path/'umap'
    pca_scores,_,_=bundle(view,pca)
    view._load_main_results(pca)
    view.main_method_var.set('UMAP');view._main_method_changed()
    assert view._main_result is None
    umap_scores,_,_=bundle(view,umap,'UMAP',offset=5)
    view._load_main_results(umap)
    monkeypatch.setattr(view,'start_main_analysis',lambda:pytest.fail('Viewing saved results must not start a run.'))
    for method,expected in [('PCA',pca_scores),('UMAP',umap_scores),('PCA',pca_scores)]:
        view.main_method_var.set(method);view._main_method_changed()
        np.testing.assert_array_equal(view._main_result['scores'],expected)
        assert view._main_metadata['method']==method
    root.close_current_experiment();view2=root.load_file(str(path))
    np.testing.assert_array_equal(view2._main_result['scores'],pca_scores)
    view2.main_method_var.set('UMAP');view2._main_method_changed()
    np.testing.assert_array_equal(view2._main_result['scores'],umap_scores)
    assert not errors


def test_multiple_runs_and_layers_do_not_mix(gui,tmp_path):
    root,view,_,errors=gui
    first=tmp_path/'first';second=tmp_path/'second'
    a,_,_=bundle(view,first);view._load_main_results(first)
    b,_,_=bundle(view,second,offset=1);view._load_main_results(second)
    assert len(view._main_history_paths)==2
    view.main_history_combo.current(1);view._main_history_selected()
    np.testing.assert_array_equal(view._main_result['scores'],a)
    view.layer_var.set(view.data.layers[1]);view._layer_changed()
    assert view._main_result is None
    view.layer_var.set(view.data.layers[0]);view._layer_changed()
    np.testing.assert_array_equal(view._main_result['scores'],b)
    assert not errors


def test_cached_results_display_sticks_on_existing_roi_axis(gui,tmp_path):
    root,view,_,errors=gui
    scores,factors,_=bundle(view,tmp_path/'pca');view._load_main_results(tmp_path/'pca')
    view.view_main_results();settle(root)
    assert view._main_plot_windows==[]
    sticks=view._dp_spectrum_overlay_sticks[0]
    assert isinstance(sticks,LineCollection)
    segments=np.asarray(sticks.get_segments())
    np.testing.assert_array_equal(segments[:,0,0],view.data.mz)
    np.testing.assert_array_equal(segments[:,1,1],factors[0])
    np.testing.assert_array_equal(segments[:,0,1],0)
    view.main_method_var.set('UMAP');view._main_method_changed();settle(root)
    assert not view._main_display_active() and not view.ax_roi_results.get_visible()
    assert not errors



@pytest.mark.parametrize('k',[2,3,7,25])
def test_cluster_colour_boundaries_and_integer_ticks(k):
    cmap,norm,ticks=cluster_colours(k)
    assert cmap.N==k
    np.testing.assert_array_equal(ticks,np.arange(1,k+1))
    np.testing.assert_array_equal(norm(ticks),np.arange(k))


def test_kmeans_main_image_has_exact_k_colour_legend(gui,tmp_path):
    root,view,_,errors=gui
    bundle(view,tmp_path/'clusters','k-means',k=3)
    view.main_method_var.set('k-means');view._main_method_changed();view._load_main_results(tmp_path/'clusters')
    view.view_main_result_plot('map');settle(root)
    np.testing.assert_array_equal(view.colorbar.get_ticks(),[1,2,3])
    assert view._main_image_artist.get_cmap().N==3
    assert view._main_image_artist.norm.vmin==.5 and view._main_image_artist.norm.vmax==3.5
    assert len(view._dp_spectrum_overlay_sticks)==3 and not errors



def test_umap_explains_missing_loadings_and_displays_coordinate_map(gui,tmp_path):
    root,view,_,errors=gui
    bundle(view,tmp_path/'umap','UMAP')
    view.main_method_var.set('UMAP');view._main_method_changed();view._load_main_results(tmp_path/'umap')
    assert 'not a loading spectrum' in view.main_result_note.get()
    assert view._main_spectrum_items()==[]
    view.view_main_results();settle(root)
    assert view._main_plot_windows==[] and view._main_image_artist.get_visible()
    assert not view.ax_roi_results.get_visible() and not errors



def test_zip_results_can_be_loaded_without_analysis_and_ignore_archive_paths(gui,tmp_path,monkeypatch):
    root,view,_,errors=gui
    run=tmp_path/'pca';scores,_,_=bundle(view,run)
    archive=tmp_path/'saved.zip'
    with zipfile.ZipFile(archive,'w') as zipped:
        for name in ('metadata.json','request.json','results.npz'):zipped.write(run/name,name)
        zipped.writestr('../../escaped.txt','Should not be extracted.')
    from common_ims_viewer import analysis_ui
    monkeypatch.setattr(analysis_ui.filedialog,'askopenfilename',lambda **kw:str(archive))
    monkeypatch.setattr(view,'start_main_analysis',lambda:pytest.fail('No recomputation.'))
    view.load_saved_main_results()
    np.testing.assert_array_equal(view._main_result['scores'],scores)
    assert not (tmp_path/'escaped.txt').exists() and not errors


def test_history_rejects_missing_files_and_changed_source(gui,tmp_path):
    root,view,path,errors=gui
    run=tmp_path/'pca';bundle(view,run)
    key=view._main_context_key();record_result(tmp_path/'history',key,'PCA',run)
    assert read_history(tmp_path/'history',key)['PCA']==[str(run.resolve())]
    signature=source_signature(path)
    import os
    os.utime(path,ns=(signature['mtime_ns']+10000000,signature['mtime_ns']+10000000))
    assert view._main_context_key()!=key
    with pytest.raises(ValueError,match='changed'):view._load_main_results(run)
    (run/'results.npz').unlink()
    assert read_history(tmp_path/'history',key)=={}
    assert not errors
