import json
from types import SimpleNamespace
import numpy as np
import pytest

from converter.lockmass_matching import match_lock_peak, LockMatchError
from converter.alignment import canonicalize_alignment_operation, apply_alignment_operations
from converter.polynomial_lockmass import fit_polynomial_curve


def setup_spectra():
    x = np.linspace(100, 101, 2001)
    def peak(center, sigma=.004, height=1000):
        return height * np.exp(-.5 * ((x - center) / sigma) ** 2)
    return x, peak


def test_identical_asymmetric_spectra_have_no_artificial_shift():
    x, peak = setup_spectra()
    ref = peak(100.4003) + peak(100.406, .008, 300)
    target = x[np.argmax(ref)]
    match = match_lock_peak(x, ref, ref, target, .05)
    assert abs(match['observed_mz'] - target) < 1e-12
    assert match['shift_bins'] == 0


@pytest.mark.parametrize('scale,baseline', [(1, 0), (.001, 500), (1000, 200)])
def test_matching_is_independent_of_intensity_scale_and_constant_baseline(scale, baseline):
    x, peak = setup_spectra()
    ref = peak(100.4003) + peak(100.407, .008, 250)
    moving = scale * np.roll(ref, 41) + baseline
    index = int(np.argmax(ref))
    match = match_lock_peak(x, ref, moving, x[index], .1)
    assert abs(match['observed_mz'] - x[index + 41]) < 1e-11
    assert match['template_correlation'] > .999999


def test_shape_match_beats_nearer_and_more_intense_wrong_peak():
    x, peak = setup_spectra()
    ref = peak(100.4003) + peak(100.408, .007, 300)
    moving = .01 * np.roll(ref, 300) + peak(100.43, .001, 10000)
    index = int(np.argmax(ref))
    match = match_lock_peak(x, ref, moving, x[index], .2)
    assert abs(match['observed_mz'] - x[index + 300]) < 1e-10


def test_fractional_shift_uses_the_difference_between_refined_apices():
    x, peak = setup_spectra()
    ref = peak(100.40017)
    moving = peak(100.41354)
    target = x[np.argmax(ref)]
    match = match_lock_peak(x, ref, moving, target, .05)
    assert match['reference_peak_bin'] == np.argmax(ref)
    assert match['observed_peak_bin'] == np.argmax(moving)
    assert (match['observed_mz'] - target) == pytest.approx(.01337, abs=1e-6)
    assert match['shift_bins'] == pytest.approx(.01337 / .0005, abs=.002)
    assert match['position_method'] == 'reference_relative_quadratic_apex'


def test_reference_click_offset_and_nonuniform_axis_are_preserved():
    x, peak = setup_spectra()
    ref = peak(100.4003) + peak(100.406, .006, 200)
    moving = np.roll(ref, 31)
    x = x ** 2
    index = int(np.argmax(ref)) - 1
    match = match_lock_peak(x, ref, moving, x[index], 15)
    assert abs(match['observed_mz'] - x[index + 31]) < 1e-10


def test_two_indistinguishable_peaks_are_reported_as_ambiguous():
    x, peak = setup_spectra()
    with pytest.raises(LockMatchError, match='Ambiguous'):
        match_lock_peak(x, peak(100.4), peak(100.43) + peak(100.47), 100.4, .1)


def test_window_boundary_on_rising_tail_is_not_a_peak():
    x, peak = setup_spectra()
    with pytest.raises(LockMatchError, match='No complete moving peak'):
        match_lock_peak(x, peak(100.4), peak(100.47, .01), 100.4, .05)


@pytest.mark.parametrize('bad', ['constant', 'nan_gap', 'negative_correlation'])
def test_missing_or_unreliable_feature_does_not_become_a_lock(bad):
    x, peak = setup_spectra()
    ref = peak(100.4)
    moving = np.zeros_like(x)
    if bad == 'nan_gap':
        moving = peak(100.43)
        moving[abs(x - 100.43) < .002] = np.nan
    elif bad == 'negative_correlation':
        moving = -peak(100.43)
    with pytest.raises(LockMatchError):
        match_lock_peak(x, ref, moving, 100.4, .05)


def test_match_diagnostics_survive_recipe_canonicalization():
    op = fit_polynomial_curve([100, 200, 300], [101, 201, 301])
    op['peak_matches'] = [{'template_correlation': .99}]
    op['sampled_peak_checks'] = [{'target_mz': 101, 'residual_mz': .001}]
    restored = canonicalize_alignment_operation(json.loads(json.dumps(op)))
    assert restored['peak_matches'] == op['peak_matches']
    assert restored['sampled_peak_checks'] == op['sampled_peak_checks']


def make_window(monkeypatch, ref, moving, x, targets):
    import converter.gui.alignment_window as gui
    class Var:
        def __init__(self, value): self.value = value
        def get(self): return self.value
        def set(self, value): self.value = value
    app = gui.SumSpectraAlignerWindow.__new__(gui.SumSpectraAlignerWindow)
    app.mass = x
    app.data = np.column_stack([ref, moving])
    app.reference_spectrum_index = 0
    app.spectrum_names = ['reference', 'moving']
    app.operations_by_spec = [[], []]
    app.lock_reference_peaks = [dict(mz=t) for t in targets]
    app.lock_search_window_var = Var(.08)
    app.lock_calibration_var = Var('Polynomial (quadratic)')
    app.status_var = Var('')
    app.push_undo = lambda: None
    app.refresh_all = lambda **kwargs: None
    app.get_selected_target_specs = lambda: [1]
    messages = []
    monkeypatch.setattr(gui.messagebox, 'showinfo', lambda *args: messages.append(args))
    return app, messages


def test_gui_real_matching_and_preview_replay_include_sampled_checks(monkeypatch):
    x, peak = setup_spectra()
    centers = [100.2, 100.5, 100.8]
    ref = sum(peak(c, .004, h) for c, h in zip(centers, [1000, 80, 10000]))
    moving = np.roll(ref, 40)
    app, messages = make_window(monkeypatch, ref, moving, x, centers)
    app.apply_lock_mass_alignment()
    np.testing.assert_array_equal(app.data[:, 0], ref)
    saved = app.operations_by_spec[1][-1]
    assert len(saved['peak_matches']) == len(saved['sampled_peak_checks']) == 3
    assert saved['rejected_locks'] == []
    assert all(abs(p['residual_mz']) < 1e-8 for p in saved['sampled_peak_checks'])
    np.testing.assert_array_equal(app.data[:, 1], apply_alignment_operations(moving, x, [saved]))


def test_missing_selected_lock_is_visible_even_when_other_locks_fit(monkeypatch):
    x, peak = setup_spectra()
    centers = [100.2, 100.4, 100.6, 100.8]
    ref = sum(peak(c) for c in centers)
    moving = sum(peak(c + .02) for c in centers[:3])
    app, messages = make_window(monkeypatch, ref, moving, x, centers)
    app.apply_lock_mass_alignment()
    op = app.operations_by_spec[1][-1]
    assert len(op['rejected_locks']) == 1
    assert op['rejected_locks'][0]['target_mz'] == 100.8
    assert 'skipped lock' in messages[-1][1]


def test_insufficient_unambiguous_locks_rejects_fit_and_preserves_data(monkeypatch):
    x, peak = setup_spectra()
    centers = [100.2, 100.5, 100.8]
    ref = sum(peak(c) for c in centers)
    moving = peak(100.22) + peak(100.52)
    app, messages = make_window(monkeypatch, ref, moving, x, centers)
    app.apply_lock_mass_alignment()
    assert app.operations_by_spec[1] == []
    np.testing.assert_array_equal(app.data[:, 1], moving)
    assert 'Could not safely align' in messages[-1][1]
