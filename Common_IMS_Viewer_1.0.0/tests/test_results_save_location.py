"""Result exports start in the same local directory as automatic runs."""
from types import SimpleNamespace
import pytest
from common_ims_viewer import analysis_ui, external_processing


@pytest.mark.parametrize('external', [False, True])
def test_save_dialog_starts_in_results_folder_and_cancel_writes_nothing(tmp_path, monkeypatch, external):
    folder=tmp_path/'results'
    monkeypatch.setenv('IMAGING_MS_EXTERNAL_RUNS',str(folder))
    options=[]
    monkeypatch.setattr(analysis_ui.filedialog,'asksaveasfilename',lambda **kw: options.append(kw) or '')
    view=SimpleNamespace(_main_result={},_dp_result_manifest={},_dp_result_base_dir=tmp_path,current_file='input.h5')
    method=external_processing.ExternalProcessingMixin.save_external_results if external else analysis_ui.AnalysisMixin.save_main_results
    method(view)
    assert options[0]['initialdir']==str(folder)
    assert folder.is_dir() and not list(folder.iterdir())


@pytest.mark.parametrize('external', [False, True])
def test_unwritable_results_folder_reports_error_without_opening_dialog(tmp_path, monkeypatch, external):
    blocked=tmp_path/'file';blocked.write_text('occupied')
    monkeypatch.setenv('IMAGING_MS_EXTERNAL_RUNS',str(blocked/'results'))
    errors=[]
    monkeypatch.setattr(analysis_ui.messagebox,'showerror',lambda *a,**kw: errors.append(a))
    monkeypatch.setattr(analysis_ui.filedialog,'asksaveasfilename',lambda **kw:pytest.fail('No dialog for invalid results folder'))
    view=SimpleNamespace(_main_result={},_dp_result_manifest={},_dp_result_base_dir=tmp_path,current_file='input.h5')
    method=external_processing.ExternalProcessingMixin.save_external_results if external else analysis_ui.AnalysisMixin.save_main_results
    method(view)
    assert errors and 'results folder' in errors[0][1]
