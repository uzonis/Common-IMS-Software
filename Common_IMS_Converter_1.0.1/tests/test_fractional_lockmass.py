"""Fractional lock matching and recipe compatibility."""
import json
import numpy as np
import pytest

from converter.lockmass_matching import match_lock_peak
from converter.alignment import apply_alignment_operations, canonicalize_alignment_operation
from converter.polynomial_lockmass import fit_polynomial_curve, evaluate_polynomial_curve


@pytest.mark.parametrize("base", [0, 2**60])
def test_three_bin_formula_preserves_fractional_shift_at_full_count_width(base):
    axis = 100 + np.arange(101) * .001
    reference = np.full(101, base, dtype=np.uint64)
    moving = reference.copy()
    reference[49:52] += np.array([80, 100, 90], dtype=np.uint64)
    moving[49:52] += np.array([60, 100, 99], dtype=np.uint64)
    before = moving.copy()
    match = match_lock_peak(axis, reference, moving, axis[50], .02)
    assert match['template_correlation'] > .8
    reference_offset = 1 / 6
    moving_offset = 39 / 82
    expected_shift = moving_offset - reference_offset
    assert match['reference_apex_bin'] == pytest.approx(50 + reference_offset)
    assert match['observed_apex_bin'] == pytest.approx(50 + moving_offset)
    assert match['shift_bins'] == pytest.approx(expected_shift)
    assert match['observed_mz'] == pytest.approx(axis[50] + expected_shift * .001, abs=1e-12, rel=0)
    np.testing.assert_array_equal(moving, before)


def test_true_sub_bin_shift_is_recovered_when_maximum_bins_agree():
    from tests.test_lockmass_matching import setup_spectra
    axis, peak = setup_spectra()
    reference, moving = peak(100.40010), peak(100.40020)
    index = int(np.argmax(reference))
    assert np.argmax(moving) == index
    match = match_lock_peak(axis, reference, moving, axis[index], .03)
    expected_shift = .00010
    assert match['shift_bins'] == pytest.approx(expected_shift / .0005, abs=.002)
    assert match['observed_mz'] - axis[index] == pytest.approx(expected_shift, abs=1e-6)


@pytest.mark.parametrize('marker_offset', [-2, 0, 2])
def test_integer_shift_preserves_reference_marker_offset_on_nonuniform_axis(marker_offset):
    from tests.test_lockmass_matching import setup_spectra
    axis, peak = setup_spectra()
    reference = peak(100.4003) + peak(100.406, .006, 200)
    moving = np.roll(reference, 31)
    axis = axis ** 2
    index = int(np.argmax(reference)) + marker_offset
    match = match_lock_peak(axis, reference, moving, axis[index], 15)
    assert match['observed_mz'] == axis[index + 31]
    assert match['shift_bins'] == 31
    assert match['observed_peak_bin'] - match['reference_peak_bin'] == 31
    if marker_offset == 0:
        assert match['observed_mz'] == axis[match['observed_peak_bin']]


def test_new_recipe_diagnostics_record_fractional_bins_and_shape_scores():
    from tests.test_lockmass_matching import setup_spectra
    axis, peak = setup_spectra()
    reference, moving = peak(100.40017), peak(100.41354)
    match = match_lock_peak(axis, reference, moving, axis[np.argmax(reference)], .05)
    restored = json.loads(json.dumps(match, allow_nan=False))
    assert restored['position_method'] == 'reference_relative_quadratic_apex'
    for name in ('reference_apex_bin', 'observed_apex_bin', 'shift_bins'):
        assert isinstance(restored[name], float)
        assert not restored[name].is_integer()
    assert restored['template_correlation'] >= .8


@pytest.mark.parametrize('model', ['Linear', 'Polynomial (quadratic)'])
def test_alignment_fits_refined_bin_pairs_and_preview_matches_replay(monkeypatch, model):
    from tests.test_lockmass_matching import setup_spectra, make_window
    axis, peak = setup_spectra()
    locks = [100.2, 100.5, 100.8]
    reference = sum(peak(mz + .00010, .004, height)
                    for mz, height in zip(locks, [1000, 80, 10000]))
    moving = sum(peak(mz + .01735, .004, height)
                 for mz, height in zip(locks, [1000, 80, 10000]))
    original = moving.copy()
    app, messages = make_window(monkeypatch, reference, moving, axis, locks)
    app.lock_calibration_var.set(model)
    app.apply_lock_mass_alignment()
    saved = app.operations_by_spec[1][-1]
    assert saved['peak_matching_method'] == 'reference_shape_v1'
    assert saved['peak_position_method'] == 'reference_relative_quadratic_apex'
    for target, observed, match in zip(saved['target_masses'], saved['observed_masses'], saved['peak_matches']):
        assert target == axis[match['reference_peak_bin']]
        assert observed - target == pytest.approx(.01725, abs=1e-6)
        assert match['position_method'] == 'reference_relative_quadratic_apex'
        assert match['shift_bins'] == pytest.approx(34.5, abs=.002)
    np.testing.assert_array_equal(app.data[:, 0], reference)
    np.testing.assert_allclose(app.data[:, 1], apply_alignment_operations(original, axis, [saved]),
                               rtol=1e-11, atol=1e-9, equal_nan=True)
    assert np.nanmax(app.data[:, 1]) > 9000  # original intensity scale


@pytest.mark.parametrize('method, observed', [
    ('reference_relative_bin_maximum', [100.2135, 100.5135, 100.8135]),
    ('reference_relative_quadratic_apex', [100.21325, 100.51355, 100.81325]),
])
def test_previous_recipes_replay_saved_anchors(method, observed):
    targets = [100.2, 100.5, 100.8]
    operation = fit_polynomial_curve(observed, targets)
    operation['peak_position_method'] = method
    restored = canonicalize_alignment_operation(json.loads(json.dumps(operation)))
    assert restored['observed_masses'] == observed
    assert restored['peak_position_method'] == method
    axis = np.linspace(100, 101, 2001)
    counts = np.arange(2001, dtype=float)
    np.testing.assert_array_equal(apply_alignment_operations(counts, axis, [restored]),
                                  apply_alignment_operations(counts, axis, [operation]))


def test_integer_bin_anchors_still_allow_fractional_polynomial_interpolation():
    axis = np.arange(100., 201.)
    operation = fit_polynomial_curve([110., 151., 190.], [110., 150., 190.])
    corrected = evaluate_polynomial_curve(axis, operation)
    # An independent quadratic through the specified integer-bin landmarks.
    expected = axis + (axis - 110) * (axis - 190) / 1599
    np.testing.assert_allclose(corrected, expected, rtol=0, atol=1e-12)
    assert abs(corrected[30] - round(corrected[30])) > .1
    output = apply_alignment_operations(axis.copy(), axis, [operation])
    finite = output[np.isfinite(output)]
    assert np.any(abs(finite - np.rint(finite)) > .1)
