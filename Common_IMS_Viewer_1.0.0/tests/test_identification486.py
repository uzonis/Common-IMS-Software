import threading
import time
import tkinter as tk
from tkinter import ttk
import os
from pathlib import Path

import pytest

from common_ims_viewer import database
from common_ims_viewer.responsive import OutlineTreeview
from test_viewer480_gui import gui,settle


def candidates(mz=101.):
    return [dict(query_mz=mz,database='Test library',name=name,formula='C10H20O2',
                 ion='M-H',database_id=f'TEST-{index}',matched_mz=mz,ppm_error=index)
            for index,name in enumerate(('Candidate A','Candidate B'))]


def identify_action(root,view):
    root.refresh_shortcut_actions()
    return next(action for action,info in root._shortcut_actions.items()
                if info['button'] is view.identify_button)


def wait_for_lookup(root,view):
    deadline=time.monotonic()+5
    while getattr(view,'_identification_lookup_running',False) and time.monotonic()<deadline:
        root.update();time.sleep(.01)
    settle(root)
    assert not getattr(view,'_identification_lookup_running',False)


def configure_lookup(view):
    view.mz_var.set('101')
    view.identify_lipidmaps_var.set(True);view.identify_pubchem_var.set(False)
    view.identify_local_var.set(False)


def test_peaks_use_outline_only_row_highlighting(gui):
    root,view,_,errors=gui
    view.side_notebook.select(view.side_pages['Peaks']);settle(root)
    assert isinstance(view.peak_tree,OutlineTreeview)
    item=view.peak_tree.get_children()[0];view.peak_tree.selection_set(item);settle(root)
    assert len(view.peak_tree._outlines)==4
    style=ttk.Style(root)
    assert style.lookup('Outline.Treeview','background',('selected',))==style.lookup('Outline.Treeview','background')
    assert style.lookup('Outline.Treeview','foreground',('selected',))==style.lookup('Outline.Treeview','foreground')
    assert not errors


def test_registered_shortcut_opens_owned_selectable_popup_and_reuses_cache(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    main_thread=threading.get_ident();calls=[]
    def lookup(mz,options,libraries):
        calls.append((mz,options,libraries,threading.get_ident()))
        return candidates(mz),[]
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    action=identify_action(root,view)
    settings_before=(view.identify_lipidmaps_var.get(),view.identify_pubchem_var.get(),view.identify_local_var.get(),
                     view.lipidmaps_adduct_var.get(),view.lipidmaps_ppm_var.get(),view.identify_name_filter_var.get())
    view.side_notebook.select(view.side_pages['ROIs']);settle(root)
    root._shortcut_mappings={action:'F8'};root._apply_shortcut_bindings()
    root.focus_force();root.update();root.event_generate('<F8>');wait_for_lookup(root,view)
    popup=view._identification_popup;tree=view._identification_popup_tree
    assert popup.winfo_exists() and str(popup.transient())==str(root)
    assert popup.winfo_width()>=min(800,popup.winfo_screenwidth()-48)
    assert popup.winfo_height()>=min(400,popup.winfo_screenheight()-100)
    assert len(tree.get_children())==2 and tree.cget('yscrollcommand') and tree.cget('xscrollcommand')
    assert calls[0][3]!=main_thread and calls[0][1]['lipidmaps'] is True
    assert view.side_notebook.select()==str(view.side_pages['ROIs'])
    qa=os.environ.get('IMS_VIEWER_QA_DIR')
    if qa and os.name=='nt':
        import ctypes
        from PIL import ImageGrab
        directory=Path(qa);directory.mkdir(parents=True,exist_ok=True)
        ctypes.windll.user32.GetParent.argtypes=[ctypes.c_void_p]
        ctypes.windll.user32.GetParent.restype=ctypes.c_void_p
        popup.update()
        ImageGrab.grab(window=ctypes.windll.user32.GetParent(popup.winfo_id())).save(directory/'identification_popup.png')
    assert not any(isinstance(child,ttk.LabelFrame) and child.cget('text')=='Databases'
                   for child in popup.winfo_children())
    tree.selection_set('1');view._apply_popup_identification();settle(root)
    key=view._peak_key(101.)
    assert view.peak_annotations[key]=='Candidate B'
    assert view.peak_metadata[key]['database_id']=='TEST-1'
    assert all(not str(info['button']).startswith(str(popup)) for info in root._workspace_actions().values())
    view._close_identification_popup();root._invoke_shortcut_action(action);settle(root)
    assert len(calls)==1 and 'Cached results' in view.identification_status_var.get()
    assert len(view._identification_popup_tree.get_children())==2 and not errors
    assert settings_before==(view.identify_lipidmaps_var.get(),view.identify_pubchem_var.get(),view.identify_local_var.get(),
                             view.lipidmaps_adduct_var.get(),view.lipidmaps_ppm_var.get(),view.identify_name_filter_var.get())


def test_shortcut_uses_panel_when_identification_tab_is_open(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    monkeypatch.setattr(view,'_identify_mz',lambda mz:(candidates(mz),[]))
    action=identify_action(root,view)
    view.side_notebook.select(view.side_pages['Identification']);settle(root)
    root._invoke_shortcut_action(action);settle(root)
    assert len(view.identification_tree.get_children())==2
    assert getattr(view,'_identification_popup',None) is None
    assert not errors


def test_popup_cache_respects_changed_filter_and_retries_source_errors(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view);calls=[]
    def lookup(mz,options,libraries):
        calls.append(options['name'])
        return ([],['Source unavailable']) if len(calls)==1 else (candidates(mz),[])
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    view.identify_current_peak_from_shortcut();wait_for_lookup(root,view)
    view.identify_current_peak_from_shortcut();wait_for_lookup(root,view)
    assert len(calls)==2
    view.identify_current_peak_from_shortcut();settle(root)
    assert len(calls)==2
    view.identify_name_filter_var.set('Candidate B')
    view.identify_current_peak_from_shortcut();wait_for_lookup(root,view)
    assert calls==['','','candidate b'] and not errors


def test_stale_layer_cannot_receive_or_apply_popup_results(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    entered=threading.Event();release=threading.Event()
    def lookup(mz,options,libraries):
        entered.set();release.wait(2);return candidates(mz),[]
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    view.identify_current_peak_from_shortcut()
    assert entered.wait(1)
    view.current_layer=1;release.set();wait_for_lookup(root,view)
    assert not view._identification_popup_tree.get_children()
    assert 'Source or layer changed' in view.identification_status_var.get()
    view._apply_popup_identification()
    assert not view.peak_annotations and not errors


def test_latest_shortcut_query_replaces_inflight_results_without_stale_rows(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    entered=threading.Event();release=threading.Event();calls=[]
    def lookup(mz,options,libraries):
        calls.append(mz)
        if len(calls)==1:entered.set();release.wait(2)
        return candidates(mz),[]
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    view.identify_current_peak_from_shortcut();assert entered.wait(1)
    view.mz_var.set('103');view.identify_current_peak_from_shortcut()
    release.set();wait_for_lookup(root,view)
    assert calls==[101.,103.]
    assert all(record['query_mz']==103. for record in view._identification_popup_records)
    assert '103.' in view._identification_popup.title() and not errors


def test_closing_experiment_closes_its_identification_popup(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lambda mz,*args:(candidates(mz),[]))
    view.identify_current_peak_from_shortcut();wait_for_lookup(root,view)
    popup=view._identification_popup
    root.close_current_experiment();settle(root)
    assert not popup.winfo_exists() and not errors


def test_closing_experiment_cancels_popup_polling_while_lookup_is_running(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    entered=threading.Event();release=threading.Event();finished=threading.Event()
    callbacks=[];root.report_callback_exception=lambda *error:callbacks.append(error)
    def lookup(mz,*args):
        entered.set();release.wait(2);finished.set();return candidates(mz),[]
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    view.identify_current_peak_from_shortcut();assert entered.wait(1)
    popup=view._identification_popup
    root.close_current_experiment();release.set();assert finished.wait(1)
    settle(root)
    assert not popup.winfo_exists() and view._identification_poll_after is None
    assert not callbacks and not errors


def test_repeated_inflight_shortcut_uses_one_lookup(gui,monkeypatch):
    root,view,_,errors=gui;configure_lookup(view)
    entered=threading.Event();release=threading.Event();calls=[]
    def lookup(mz,*args):
        calls.append(mz);entered.set();release.wait(2);return candidates(mz),[]
    monkeypatch.setattr(database,'_lookup_identification_snapshot',lookup)
    view.identify_current_peak_from_shortcut();assert entered.wait(1)
    view.identify_current_peak_from_shortcut();view.identify_current_peak_from_shortcut()
    release.set();wait_for_lookup(root,view)
    assert calls==[101.] and len(view._identification_popup_tree.get_children())==2 and not errors


def test_identification_shortcut_does_not_target_an_arbitrary_experiment_from_settings(gui,monkeypatch):
    root,view,_,errors=gui
    action=identify_action(root,view)
    monkeypatch.setattr(view,'identify_current_peak_from_shortcut',lambda:pytest.fail('No experiment is active.'))
    root.experiment_notebook.select(root.settings_tab);settle(root)
    assert root._invoke_shortcut_action(action) is None and not errors


def test_worker_snapshot_uses_providers_filters_and_local_library_without_tk(monkeypatch,tmp_path):
    path=tmp_path/'library.csv';path.write_text('dummy',encoding='utf-8')
    monkeypatch.setattr(database,'_fetch_lipidmaps_candidates',lambda *args:([{'unused':True}],[],1.))
    monkeypatch.setattr(database,'_normalize_lipidmaps_record',lambda *args:candidates()[0])
    monkeypatch.setattr(database,'_fetch_pubchem_candidates',lambda *args,**kwargs:([candidates()[1]],{}))
    monkeypatch.setattr(database,'match_library_entry',lambda *args:[dict(candidates()[1],database='Local')])
    options=dict(adduct='M-H',ppm=5.,lipidmaps=True,pubchem=True,local=True,name='candidate b',formula='c10',limit=2)
    records,errors=database._lookup_identification_snapshot(101.,options,[{'path':str(path),'enabled':True}])
    assert len(records)==2 and all(record['name']=='Candidate B' for record in records)
    assert {record['database'] for record in records}=={'Local','Test library'} and not errors
