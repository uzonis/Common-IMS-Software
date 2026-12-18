import csv
from io import StringIO
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from common_ims_viewer.spectrum_csv import spectra_csv,displayed_spectra
from common_ims_viewer import plot_clipboard as clipboard
from common_ims_viewer.peak_label_layout import place_full_peak_label
from test_viewer480_gui import gui,settle


def test_csv_aligns_different_axes_without_inventing_values():
    text=spectra_csv([('ROI, first',[100,101],[0,5]),('Loading',[101,102],[-2,3])])
    rows=list(csv.reader(StringIO(text)))
    assert rows==[['m/z','ROI, first','Loading'],['100.0','0.0',''],['101.0','5.0','-2.0'],['102.0','','3.0']]


def test_csv_duplicate_names_and_invalid_axis():
    rows=list(csv.reader(StringIO(spectra_csv([('ROI',[1],[2]),('ROI',[1],[3])]))))
    assert rows[0]==['m/z','ROI','ROI (2)']
    with pytest.raises(ValueError,match='duplicate'):spectra_csv([('ROI',[1,1],[2,3])])


@pytest.mark.parametrize('annotation',['','PC(16:0/18:1) [M+H]+'])
def test_labels_are_always_vertical_and_mass_is_never_split(annotation):
    figure=Figure(figsize=(5,4));FigureCanvasAgg(figure);axis=figure.add_subplot()
    axis.set_xlim(749,752);axis.set_ylim(0,100);figure.canvas.draw()
    artist=axis.text(0,0,'')
    assert place_full_peak_label(artist,750.1234,30,'750.1234',annotation,axis,figure.canvas.get_renderer())
    assert artist.get_rotation()==90 and artist.get_text().startswith('750.1234')
    assert '\n' not in artist.get_text() if not annotation else True


def test_tall_peak_keeps_short_identification_on_one_vertical_line():
    figure = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    label = axis.text(0, 0, '')
    for xmax, ymax in [(1000, 1.75e9), (910, 2.2e8)]:
        axis.set(xlim=(850, xmax), ylim=(0, ymax))
        figure.canvas.draw()
        assert place_full_peak_label(label, 885.5495, 2e8, '885.5495', 'PI 38:4',
                                     axis, figure.canvas.get_renderer())
        assert label.get_rotation() == 90
        assert label.get_text() == '885.5495  PI 38:4'


def test_ion_window_units_and_row_selection(gui):
    from common_ims_viewer.responsive import OutlineListbox, OutlineTreeview
    root, view, _, _ = gui
    assert view.unit_var.get() == 'm/z'
    center = view.data.mz[len(view.data.mz) // 2]
    width = float(np.ptp(view.data.mz))
    indices = view.data.mz_indices_for_window
    assert len(indices(center, width, 'm/z')) == len(view.data.mz)
    np.testing.assert_array_equal(indices(center, width, 'Da'), indices(center, width, 'm/z'))
    assert len(indices(center, 1, 'ppm')) < len(view.data.mz)
    assert isinstance(root.compare_list, OutlineListbox)
    assert isinstance(root.compare_tree, OutlineTreeview)
    assert isinstance(view.measurement_tree, type(view.peak_tree))


def test_scale_checkbox_redraws_current_image(gui):
    from tkinter import ttk
    root, view, _, _ = gui
    def descendants(parent):
        for child in parent.winfo_children():
            yield child
            yield from descendants(child)
    toggle = next(w for w in descendants(view) if isinstance(w, ttk.Checkbutton)
                  and w.cget('text') == 'Show scale bar on ion image')
    view.data.pixel_size_x_um = 5
    view.show_scale_bar_var.set(False)
    settle(root)
    draws = []
    view.img_canvas.mpl_connect('draw_event', lambda event: draws.append(view._scale_bar_artist))
    toggle.invoke()
    settle(root)
    assert draws and draws[-1] in view.ax_img.artists
    draws.clear()
    toggle.invoke()
    settle(root)
    assert draws and draws[-1] is None


@pytest.mark.parametrize('format',['svg','jpg','tiff'])
def test_selected_clipboard_encoding_has_no_png_and_keeps_file(format,tmp_path):
    image=clipboard.ClipboardImage(format,b'selected encoding',b'png fallback forbidden')
    path=tmp_path/f'plot.{format}';path.write_bytes(image.data)
    mapping=dict(clipboard.windows_payloads(image,path))
    assert not {'PNG','image/png',8}&set(mapping)
    header=mapping[15][:20]
    assert struct.unpack('<IiiII',header)==(20,0,0,0,1)
    assert mapping[15][20:].decode('utf-16-le')==str(path.resolve())+'\0\0'


def test_csv_copies_text_and_actual_csv_file(monkeypatch,tmp_path):
    text='m/z,ROI\r\n100,1\r\n';path=tmp_path/'spectrum.csv'
    monkeypatch.setattr(clipboard,'clipboard_file',lambda data,ext:(path.write_bytes(data),path)[1])
    monkeypatch.setattr(clipboard.sys,'platform','win32')
    calls=[];monkeypatch.setattr(clipboard,'_write_windows',lambda payload,owner:calls.append((dict(payload),owner)))
    assert clipboard.copy_csv(text,123)==path
    mapping,owner=calls[0]
    assert mapping[13].decode('utf-16-le')==text+'\0' and owner==123
    assert path.read_text(encoding='utf-8-sig').splitlines()==['m/z,ROI','100,1']


def test_results_default_to_software_folder(monkeypatch):
    from common_ims_viewer import external_processing as module
    monkeypatch.delenv('IMAGING_MS_EXTERNAL_RUNS',raising=False)
    assert module._external_run_root()==Path(module.__file__).resolve().parents[1]/'results'


def test_about_uses_release_license_and_displays_python_notices(gui):
    import tkinter as tk

    root, view, _, _ = gui
    release = Path(__file__).resolve().parents[1]
    assert root.title() == 'Common IMS Viewer 1.0.0'
    assert view.data.storage_layout_label == 'Common HDF5'
    assert 'Common HDF5' in view.info_var.get()
    about = root.about_tab
    panel = next(widget for widget in about.winfo_children() if isinstance(widget, tk.Frame) or
                 any(isinstance(child, tk.Text) for child in widget.winfo_children()))
    license_text = next(widget for widget in panel.winfo_children() if isinstance(widget, tk.Text))
    assert license_text.get('1.0', 'end-1c') == (release / 'LICENSE').read_text(encoding='utf-8')
    assert 'Copyright (c) 2026 Common IMS Viewer contributors' in license_text.get('1.0', 'end-1c')
    button = next(widget for widget in about.winfo_children()
                  if hasattr(widget, 'invoke') and widget.cget('text') == 'Third-party notices…')
    button.invoke()
    dialog = next(widget for widget in root.winfo_children()
                  if isinstance(widget, tk.Toplevel) and 'Third-party notices' in widget.title())
    text = next(widget for widget in dialog.winfo_children()[0].winfo_children() if isinstance(widget, tk.Text))
    assert text.get('1.0', 'end-1c') == (release / 'THIRD_PARTY_NOTICES.txt').read_text(encoding='utf-8')
    dialog.destroy()


def test_information_text_reflows_after_load_without_resizing(gui):
    root,view,_,errors=gui
    original=root.winfo_geometry()
    text='251121139_4048061879-1 H2O 20K 4pA NEG tile area 1 ii_Data.h5 | centroid | Common HDF5 | 384×640 px | 1 layer | 1,576 m/z | RAM 1.44 GiB'
    view.info_var.set(text);settle(root)
    label=view.info_label
    assert str(label.cget('textvariable'))==str(view.info_var)
    assert int(label.cget('wraplength'))>100
    assert label.winfo_width()>100 and label.winfo_height()>=label.winfo_reqheight()
    assert label.winfo_rootx()+label.winfo_width()<=root.winfo_rootx()+root.winfo_width()
    assert root.winfo_geometry()==original and not errors


def test_toolbar_tooltip_is_content_sized(gui):
    root,view,_,errors=gui
    tooltip=view.spec_canvas.toolbar._compact_tooltips[0]
    tooltip.show();settle(root)
    window=tooltip.window
    assert window.overrideredirect()
    assert window.winfo_height()<100 and window.winfo_width()<300
    tooltip.hide();settle(root)
    assert not errors


def test_pygubu_roundtrip_changes_actual_running_layout(tmp_path,monkeypatch):
    from pygubu.component.uidefinition import UIDefinition
    from common_ims_viewer import designer_ui
    from common_ims_viewer.app import ViewerApp
    from test_converter_compat import fixture
    ui=ET.parse(designer_ui.UI_FILE)
    ui.find(".//object[@id='save_session_button']/property[@name='text']").text='My session button'
    path=tmp_path/'custom.ui';ui.write(path,encoding='utf-8',xml_declaration=True)
    definition=UIDefinition();definition.load_file(path)
    saved=tmp_path/'designer_saved.ui';definition.save(saved)
    monkeypatch.setattr(designer_ui,'UI_FILE',saved)
    calls=[]
    from common_ims_viewer.app import ExperimentView
    monkeypatch.setattr(ExperimentView,'save_session',lambda self:calls.append('save'))
    root=ViewerApp()
    try:
        data=tmp_path/'data.h5';fixture(data);view=root.load_file(str(data));settle(root)
        button=view.ui_builder.get_object('save_session_button')
        assert button.cget('text')=='My session button'
        button.invoke();assert calls==['save']
        assert len(view.viewer_paned.panes())==3
    finally:root.destroy()


def test_csv_menu_uses_visible_spectra_not_markers(gui,monkeypatch):
    root,view,_,errors=gui
    text=[];monkeypatch.setattr(clipboard,'copy_csv',lambda value,owner:text.append(value) or Path('test.csv'))
    view.copy_spectrum_csv('total')
    rows=list(csv.reader(StringIO(text[0])))
    assert len(rows)==len(view.data.mz)+1
    np.testing.assert_allclose(np.asarray(rows[1:],dtype=float)[:,1],view._current_total_spectrum())
    assert not errors
