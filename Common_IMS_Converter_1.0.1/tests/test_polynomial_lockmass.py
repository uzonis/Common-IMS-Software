import json
from pathlib import Path
import numpy as np
import pytest
from converter.settings import SCRIPT_VERSION
import h5py

from converter.polynomial_lockmass import fit_polynomial_curve, evaluate_polynomial_curve
from converter.alignment import (apply_alignment_operations, canonicalize_alignment_operation,
                                   compile_alignment_operations, compose_alignment_operator, apply_tap_operator)


def curve(x):
    return x + .01 + .00003 * (x - 400) + 2e-8 * (x - 400) ** 2


def example():
    x = np.array([100., 200., 400., 600., 900.])
    y = curve(x) + np.array([.0002, -.0001, .0003, -.0002, .0001])
    return x, y, fit_polynomial_curve(x, y)


def test_overdetermined_fit_matches_independent_global_quadratic():
    x, y, op = example()
    query = np.linspace(50, 1050, 4001)
    independent = np.polyval(np.polyfit(x, y, 2), query)
    np.testing.assert_allclose(evaluate_polynomial_curve(query, op), independent, rtol=0, atol=2e-10)
    residual = evaluate_polynomial_curve(x, op) - y
    assert np.max(abs(residual)) > 1e-5  # Regression is not exact interpolation.
    assert np.sum(residual ** 2) < np.sum((np.polyval(np.polyfit(x, y, 1), x) - y) ** 2)


def test_three_locks_recover_known_quadratic_including_extrapolation():
    x = np.array([150., 500., 850.])
    op = fit_polynomial_curve(x, curve(x))
    query = np.linspace(50, 1000, 4001)
    np.testing.assert_allclose(evaluate_polynomial_curve(query, op), curve(query), rtol=0, atol=2e-12)


def test_pair_order_and_json_roundtrip_do_not_change_the_fit():
    x, y, op = example()
    order = [4, 1, 3, 0, 2]
    permuted = fit_polynomial_curve(x[order], y[order])
    restored = canonicalize_alignment_operation(json.loads(json.dumps(op)))
    query = np.linspace(60, 1027, 512)
    np.testing.assert_array_equal(evaluate_polynomial_curve(query, restored), evaluate_polynomial_curve(query, op))
    np.testing.assert_array_equal(evaluate_polynomial_curve(query, permuted), evaluate_polynomial_curve(query, op))
    assert 'coeffs' not in restored


@pytest.mark.parametrize('x,y', [([1, 2], [1, 2]), ([1, 1, 3], [1, 2, 3]),
    ([1, 2, 3], [1, 3, 2]), ([1, 2, 3], [1, 2, 2]),
    ([1, 2, np.nan], [1, 2, 3]), ([1, 2, 3], [1, 2, np.inf])])
def test_bad_landmarks_rejected(x, y):
    with pytest.raises(ValueError):
        fit_polynomial_curve(x, y)


@pytest.mark.parametrize('field,value', [('polynomial_degree', 3), ('normalization_scale', 0),
    ('normalization_scale', -1), ('normalization_center', float('nan')),
    ('polynomial_coefficients', [0, 1]), ('polynomial_coefficients', [0, float('inf'), 1]),
    ('extrapolation', 'linear_endpoint'), ('observed_masses', [100, float('nan'), 400])])
def test_malformed_recipe_parameters_are_not_silently_filtered(field, value):
    _, _, op = example()
    op[field] = value
    with pytest.raises(ValueError):
        canonicalize_alignment_operation(op)


def test_full_axis_guard_catches_turning_point_between_coarse_bins():
    observed = np.array([100., 110., 120.])
    op = fit_polynomial_curve(observed, observed - .02 * (observed - 100) ** 2)
    # The two endpoint values increase, but the derivative becomes negative at
    # x=125. Testing differences of sampled axis points alone would miss this.
    with pytest.raises(ValueError, match='positive slope'):
        compile_alignment_operations(np.array([100., 130.]), [op])


@pytest.mark.parametrize('backend', ['numpy', 'native'])
def test_compiled_pixel_operator_matches_independent_interpolation(backend):
    from converter.native_alignment import alignment_status
    if backend == 'native' and not alignment_status()['available']:
        pytest.skip('Native kernel unavailable')
    x, y, op = example()
    axis = np.linspace(50, 1050, 4001)
    counts = np.random.default_rng(15).random((4, len(axis))).astype('f4')
    independent_axis = np.polyval(np.polyfit(x, y, 2), axis)
    expected = np.stack([np.interp(axis, independent_axis, row, left=np.nan, right=np.nan) for row in counts])
    operator = compose_alignment_operator(axis, axis, compile_alignment_operations(axis, [op]))
    np.testing.assert_allclose(apply_tap_operator(counts, operator, backend=backend), expected,
                               rtol=3e-6, atol=3e-7, equal_nan=True)


@pytest.mark.parametrize('kind', ['v3', 'hdf5', 'imzml'])
def test_polynomial_recipe_cli_replays_on_pixels(tmp_path, kind):
    from tests.test_cli import call
    from converter.data_sources import open_data_source
    from converter.alignment_recipe import build_alignment_recipe_payload, match_alignment_recipe_to_meta_paths
    if kind == 'v3':
        from tests_staging_canonical_e2e import build_dataset, make_pixel_spectrum
        source = Path(build_dataset(str(tmp_path / 'acquisition')))
        counts = np.stack([make_pixel_spectrum(x, y) for y in range(8) for x in range(8)]).astype('f4')
    else:
        axis = np.linspace(100, 400, 512)
        counts = np.random.default_rng(12).integers(1, 100, size=(1, 512)).astype('f4')
        if kind == 'hdf5':
            from tests.test_bin_alignment import write_profile
            source = tmp_path / 'input.h5'
            write_profile(source, axis, counts[0])
            with h5py.File(source, 'a') as h:
                h.attrs['converter_script_version'] = '0.7.6 beta'
        else:
            from pyimzml.ImzMLWriter import ImzMLWriter
            source = tmp_path / 'input.imzML'
            with ImzMLWriter(str(source), mode='continuous', spec_type='profile') as writer:
                writer.addSpectrum(axis, counts[0], (1, 1, 1))
    with open_data_source(str(source)) as reader:
        axis = reader.info.mz_axis.astype('f8')
    observed = axis[[10, 130, 260, 390, 500]]
    target = curve(observed) + np.array([.0002, -.0001, .0001, -.0002, .0001])
    op = fit_polynomial_curve(observed, target)
    payload = build_alignment_recipe_payload([str(source)], ['input'], axis, [[op]], reference_input_path=str(source))
    assert payload['format'] == 'V3_SUMSPECTRA_ALIGNMENT_RECIPE_POLYNOMIAL'
    assert payload['format_version'] == 4 and payload['script_version'] == SCRIPT_VERSION
    restored, warnings = match_alignment_recipe_to_meta_paths(payload, [str(source)])
    assert restored[0][0]['polynomial_degree'] == 2
    recipe = tmp_path / 'quadratic.json';recipe.write_text(json.dumps(payload))
    result = call('convert', source, '-o', tmp_path / 'output', '--alignment', recipe,
                  '--continuous', '--no-peak-picking', '--precision', 'float64')
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(next((tmp_path / 'output').glob('*_continuous.h5'))) as h:
        mass = h['continuous/mass_range/mz'][:]
        assert mass.dtype == np.float32
        data = h['continuous/layer/1/intensity'][:]
        independent_axis = np.polyval(np.polyfit(observed, target, 2), axis.astype('f4').astype('f8'))
        expected = np.stack([np.interp(mass, independent_axis, row, left=np.nan, right=np.nan) for row in counts])
        np.testing.assert_array_equal(data, np.rint(expected).astype(np.uint64))
        assert data.dtype == np.uint64
        assert h.attrs['converter_script_version'] == SCRIPT_VERSION


def test_gui_option_and_preview_preserve_reference_and_match_recipe(monkeypatch):
    import tkinter as tk
    import converter.gui.alignment_window as gui
    x, y, _ = example()
    axis = np.linspace(50, 1050, 4001)
    signal = np.exp(-((axis - 200) / 2) ** 2) + .3 * np.exp(-((axis - 600) / 3) ** 2)
    spectrum = np.rint(100_000 * signal).astype(np.uint64)
    root = tk.Tk();root.withdraw()
    try:
        app = gui.SumSpectraAlignerWindow(root, axis, np.column_stack([spectrum, spectrum]), ['ref', 'other'], [[], []])
        assert 'Polynomial (quadratic)' in app.lock_calibration_box['values']
        assert app.lock_calibration_var.get() == 'Polynomial (quadratic)'
        app.lock_calibration_var.set('Polynomial (quadratic)')
        monkeypatch.setattr(app, 'get_lock_target_masses', lambda: list(y))
        monkeypatch.setattr(app, 'get_selected_target_specs', lambda: [1])
        monkeypatch.setattr(app, 'find_observed_peak_near_target', lambda spectrum, target, tol: float(x[np.argmin(abs(y - target))]))
        monkeypatch.setattr(gui.messagebox, 'showinfo', lambda *args: None)
        app.apply_lock_mass_alignment()
        assert app.mass.dtype == np.float32
        assert app.data.dtype == np.uint64
        np.testing.assert_array_equal(app.data[:, 0], spectrum)
        saved = app.operations_by_spec[1][-1]
        assert saved['calibration_model'] == 'polynomial' and saved['polynomial_degree'] == 2
        assert max(abs(np.array(saved['residuals']))) > 1e-5
        replayed = apply_alignment_operations(spectrum, app.mass, [saved])
        np.testing.assert_array_equal(app.data[:, 1].mask, replayed.mask)
        np.testing.assert_array_equal(app.data[:, 1].compressed(), replayed.compressed())
    finally:
        root.destroy()


@pytest.mark.parametrize('targets', [[100., 200.], [100., 200., 300.]])
def test_gui_rejects_insufficient_or_extreme_quadratic_fit(monkeypatch, targets):
    from tests.test_lockmass_matching import make_window
    axis = np.linspace(50, 350, 601)
    counts = np.ones_like(axis)
    app, messages = make_window(monkeypatch, counts, counts, axis, targets)
    app.lock_calibration_var.set('Polynomial (quadratic)')
    # A huge scale change must be rejected even when order is preserved.
    monkeypatch.setattr(app, 'find_observed_peak_near_target', lambda spectrum, target, tolerance: target / 2)
    app.apply_lock_mass_alignment()
    assert app.operations_by_spec[1] == []
    np.testing.assert_array_equal(app.data[:, 1], counts)


def test_existing_linear_recipe_identifier_is_retained(tmp_path):
    from converter.alignment_recipe import build_alignment_recipe_payload, match_alignment_recipe_to_meta_paths
    path = tmp_path / 'input.meta';path.write_bytes(b'test')
    axis = np.linspace(50, 400, 512)
    payload = build_alignment_recipe_payload([str(path)], ['input'], axis, [[{'type': 'lock_mass', 'coeffs': [1., .01]}]])
    assert payload['format'] == 'V3_SUMSPECTRA_ALIGNMENT_RECIPE'
    assert payload['format_version'] == 2
    operations, _ = match_alignment_recipe_to_meta_paths(payload, [str(path)])
    assert len(operations[0]) == 1
