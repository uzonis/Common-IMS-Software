import tkinter as tk
from tkinter import ttk
import numpy as np
import pytest
from test_viewer480_gui import gui,settle
from test_viewer481 import bundle






def test_preferred_size_is_clamped_and_centred_with_small_screen(gui,monkeypatch):
    root,view,_,errors=gui
    from common_ims_viewer.responsive import fit_dialog
    dialog=tk.Toplevel(root)
    try:
        dialog._preferred_initial_size=(1180,820);dialog._initial_window_owner=root
        monkeypatch.setattr(dialog,'winfo_screenwidth',lambda:1024)
        monkeypatch.setattr(dialog,'winfo_screenheight',lambda:768)
        fit_dialog(type('Event',(),{'widget':dialog})());settle(root)
        assert dialog.winfo_width()==976 and dialog.winfo_height()==668
        assert 0<=dialog.winfo_x()<=1024-976
        assert 0<=dialog.winfo_y()<=768-668
    finally:dialog.destroy()
    assert not errors






def test_loading_auto_y_follows_visible_mass_range_on_roi_result_axis(gui,tmp_path):
    root,view,_,errors=gui
    run=tmp_path/'pca';bundle(view,run)
    with np.load(run/'results.npz',allow_pickle=False) as source:data={key:source[key] for key in source.files}
    data['factors'][0]=[1000,-500,2,-1]
    np.savez_compressed(run/'results.npz',**data)
    view._load_main_results(run);view.view_main_results();settle(root)
    view.ax_total.set_xlim(102,106);settle(root)
    lo,hi=view.ax_roi_results.get_ylim();assert -2<lo<=-1 and 2<=hi<3
    view.ax_total.set_xlim(99,102);settle(root)
    lo,hi=view.ax_roi_results.get_ylim();assert lo<-500 and hi>1000
    assert not errors



def test_main_spectrum_left_padding_matches_473(gui):
    root,view,_,errors=gui
    assert view.spec_fig.subplotpars.left==pytest.approx(.09)
    assert not errors


def test_narrow_main_margin_keeps_intensity_labels_visible(gui):
    root,view,_,errors=gui
    for width,height in ((1280,760),(1024,700)):
        root.geometry(f'{width}x{height}');settle(root)
        view.ax_total.set_ylim(0,250000);view.spec_canvas.draw()
        renderer=view.spec_canvas.get_renderer()
        for axis in (view.ax_total,view.ax_roi):
            for text in [axis.yaxis.label,*axis.get_yticklabels()]:
                if text.get_visible():assert text.get_window_extent(renderer).xmin>=-1
    assert not errors
