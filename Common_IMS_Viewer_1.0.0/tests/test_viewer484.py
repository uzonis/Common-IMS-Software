import hashlib
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk
import zipfile

import numpy as np
import pytest

from common_ims_viewer import analysis_ui
from common_ims_viewer.analysis_history import load_result
from common_ims_viewer.analysis_worker import main as worker_main
from test_viewer480_gui import gui, settle
from test_viewer481 import bundle
from test_converter_compat import fixture


def test_optional_normalization_control_precedes_preprocessing(gui):
    root, view, _, errors = gui
    assert view.main_normalization_var.get() == 'None'
    assert tuple(view.main_normalization_combo.cget('values')) == ('None', 'TIC', 'L2')
    assert str(view.main_normalization_combo.cget('state')) == 'readonly'
    frames = [child for child in view.processing_ui_builder.get_object('processing_form').winfo_children()
              if isinstance(child, ttk.LabelFrame)]
    captions = [frame.cget('text') for frame in frames]
    assert captions.index('Intensity normalization (before preprocessing)') < captions.index('Preprocessing')
    assert not errors


@pytest.mark.parametrize('normalization', ['TIC', 'L2'])
def test_worker_selected_range_metadata_zip_and_restore(gui, tmp_path, monkeypatch, normalization):
    root, view, path, errors = gui
    digest = hashlib.sha256(path.read_bytes()).digest()
    view.main_mass_min_var.set('101'); view.main_mass_max_var.set('103')
    view.main_normalization_var.set(normalization)
    view.main_preprocess_var.set('Mean-centering')
    view.main_parameter_vars['components'].set('2')
    view.start_main_analysis()
    deadline = time.monotonic()+90
    while view._main_process is not None and time.monotonic() < deadline:
        root.update(); time.sleep(.02)
    assert view._main_process is None and view._main_result is not None, errors
    data, metadata = view._main_result, view._main_metadata
    raw = np.arange(24.).reshape(6, 4)[:, 1:3]
    denominator = raw.sum(1) if normalization == 'TIC' else np.sqrt((raw*raw).sum(1))
    expected = raw/denominator[:, None]
    np.testing.assert_allclose(data['feature_mean'], expected.mean(0))
    np.testing.assert_allclose(data['scores'] @ data['factors'], expected-expected.mean(0), atol=1e-14)
    np.testing.assert_array_equal(data['mz'], [101, 103])
    assert metadata['intensity_normalization'] == normalization
    assert metadata['software'] == 'Common IMS Viewer 1.0.0'
    assert metadata['mass_range'] == [101, 103]
    assert f'Intensity: {normalization}' in view.main_result_note.get()
    assert any(f'Intensity: {normalization}' in str(value)
               for value in view.main_history_combo.cget('values'))
    view.view_main_results(); settle(root)
    assert f'Intensity: {normalization}' in view.main_result_note.get()
    assert view._main_plot_windows == [] and view._main_image_artist.get_visible()
    assert view.ax_roi_results.get_visible()
    archive = tmp_path/f'{normalization}.zip'
    monkeypatch.setattr(analysis_ui.filedialog, 'asksaveasfilename', lambda **kw: str(archive))
    view.save_main_results()
    with zipfile.ZipFile(archive) as saved:
        assert json.loads(saved.read('request.json'))['intensity_normalization'] == normalization
        assert json.loads(saved.read('metadata.json'))['intensity_normalization'] == normalization
    view.main_method_var.set('UMAP'); view._main_method_changed()
    view.main_normalization_var.set('None')
    monkeypatch.setattr(view, 'start_main_analysis', lambda: pytest.fail('Restoring must not rerun analysis.'))
    monkeypatch.setattr(analysis_ui.filedialog, 'askopenfilename', lambda **kw: str(archive))
    view.load_saved_main_results()
    assert view.main_normalization_var.get() == normalization
    np.testing.assert_array_equal(view._main_result['scores'], data['scores'])
    root.close_current_experiment(); reopened = root.load_file(str(path))
    assert reopened.main_normalization_var.get() == normalization
    np.testing.assert_array_equal(reopened._main_result['scores'], data['scores'])
    assert hashlib.sha256(path.read_bytes()).digest() == digest and not errors


def test_normalized_and_legacy_runs_remain_distinguishable(gui, tmp_path):
    root, view, _, errors = gui
    old = tmp_path/'old'; new = tmp_path/'new'
    bundle(view, old)
    _, _, metadata = bundle(view, new, offset=1)
    metadata['intensity_normalization'] = 'L2'
    (new/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    view._load_main_results(old); view._load_main_results(new)
    assert view.main_normalization_var.get() == 'L2'
    assert len(view._main_history_paths) == 2
    labels = tuple(view.main_history_combo.cget('values'))
    assert 'Intensity: L2' in labels[0] and 'Intensity: None' in labels[1]
    view.main_history_combo.current(1); view._main_history_selected()
    assert view.main_normalization_var.get() == 'None'
    assert 'Intensity: None' in view.main_result_note.get()
    assert not errors


def test_legacy_worker_request_defaults_to_none(tmp_path):
    source = tmp_path/'source.h5'; axis, matrix = fixture(source)
    request = {'source': str(source), 'representation': 'centroid', 'layer': 0,
               'mass_range': [100, 105], 'memory_mib': 64, 'region': 'Whole image',
               'method': 'PCA', 'preprocessing': 'Mean-centering', 'settings': {'components': 2}}
    request_path = tmp_path/'request.json'
    request_path.write_text(json.dumps(request), encoding='utf-8')
    np.save(tmp_path/'pixels.npy', np.arange(6))
    worker_main(request_path)
    data, metadata = load_result(tmp_path)
    assert metadata['intensity_normalization'] == 'None'
    np.testing.assert_allclose(data['scores'] @ data['factors'], matrix-matrix.mean(0), atol=1e-12)


def test_saved_results_reject_unknown_normalization(gui, tmp_path):
    _, view, _, _ = gui
    directory = tmp_path/'bad'
    _, _, metadata = bundle(view, directory)
    metadata['intensity_normalization'] = 'typo'
    (directory/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='normalization'):
        load_result(directory)
