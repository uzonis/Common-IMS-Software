"""Headless alignment-viewer LOD/interaction regressions (Tk display not needed)."""
from __future__ import annotations

from types import SimpleNamespace
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from converter.gui.spectrum_lod import SpectrumLOD
from converter.gui.alignment_window import SumSpectraAlignerWindow


def test_peak_preservation_and_full_resolution_zoom() -> None:
    mass = np.linspace(100.0, 1000.0, 1_000_000)
    y = np.sin(np.linspace(0, 200, mass.size))
    y[444_444] = 500.0  # one-bin peak, would vanish with every-Nth sample
    y[444_446] = -400.0
    y[444_445] = np.nan
    lod = SpectrumLOD(mass, y[:, None])
    ix = lod.indices(0, None, 950)
    assert ix.size <= 10000, ix.size
    assert 444_444 in ix, "Missing isolated peak from coarse full-range view"
    assert 444_446 in ix, "Missing a narrow valley from coarse full-range view"
    assert np.all(np.diff(ix) > 0)
    assert np.array_equal(mass[ix], mass[ix].copy()), "Original x values must not be modified"
    assert 444_445 not in ix

    # Narrow view: return every original finite point, not interpolated values.
    a, b = mass[444_430], mass[444_455]
    fine = lod.indices(0, (a, b), 950)
    raw = np.arange(444_430, 444_456)
    raw = raw[np.isfinite(y[raw])]
    assert np.array_equal(fine, raw)

    # Panning and zooming return the correct peak even across bucket edges.
    for i in range(10):
        left = 400_000 + 10_000 * i
        right = left + 55_000
        mid = lod.indices(0, (mass[left], mass[right]), 950)
        assert all(left <= p <= right for p in mid), (left, right, mid)
        segment = y[left:right + 1]
        assert np.max(y[mid]) == np.nanmax(segment)
        assert np.min(y[mid]) == np.nanmin(segment)


def test_fallback_and_replaced_data() -> None:
    mass = np.array([5., 4., 7., 6., 8.])
    data = np.array([[1.], [3.], [5.], [2.], [7.]])
    lod = SpectrumLOD(mass, data)
    assert not lod.sorted_mass
    assert np.array_equal(lod.indices(0, (4.5, 7.5), 100), [0, 2, 3])
    lod.reset(np.arange(3000, dtype=float), np.ones((3000, 1)))
    assert lod.sorted_mass
    assert lod.indices(0, (30., 40.), 100).size == 11


def test_reuses_matplotlib_line_and_exact_picking() -> None:
    mass = np.linspace(100.0, 200.0, 100_000)
    y = np.zeros(mass.size)
    y[52_501] = 1e4
    window = SumSpectraAlignerWindow.__new__(SumSpectraAlignerWindow)
    window.mass = mass
    window.mass_col_name = 'm/z'
    window.data = y[:, None]
    window.display_lod = SpectrumLOD(mass, window.data)
    window.spec_colors = ['blue']
    window.spec_lines = {}
    window.spec_selection_artists = {}
    window.spec_default_limits = {}
    window.individual_auto_y = SimpleNamespace(get=lambda: True)
    window.selected_bin_indices = set()
    window.spec_axes = {}
    window.point_pick_tolerance_px = 10
    fig = Figure(figsize=(9, 4), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    window.spec_axes[0] = ax

    window.draw_single_spectrum(ax, 0, full_reset=True)
    line = window.spec_lines[0]
    assert y[52_501] in line.get_ydata(), 'Peak missing at overview zoom'
    for i in range(15):
        left = mass[52_501] - (5.0 / (1+i))
        right = mass[52_501] + (5.0 / (1+i))
        window.draw_single_spectrum(ax, 0, xlim=(left, right))
        assert window.spec_lines[0] is line
        assert len(ax.lines) == 1, 'Extra lines created during zoom/pan'
    window.draw_single_spectrum(ax, 0, xlim=(mass[52_490], mass[52_510]))
    ix = window.display_lod.indices(0, ax.get_xlim(), window._plot_width(ax))
    assert len(line.get_xdata()) == len(ix)
    assert len(ix) == 21, 'Tight zoom should show every original point'
    window.draw_single_spectrum(ax, 0, xlim=(mass[10], mass[20]), ylim=(-5000, 15000))
    assert ax.get_ylim() == (-0.5, 0.5)
    window.individual_auto_y.get = lambda: False
    window.draw_single_spectrum(ax, 0, xlim=(mass[10], mass[20]), ylim=(-10, 10))
    assert ax.get_ylim() == (-10, 10)

    # Picking uses the original data and original index, even if draw LOD is active.
    fig.canvas.draw()
    window.draw_single_spectrum(ax, 0, full_reset=True)
    fig.canvas.draw()
    px, py = ax.transData.transform((mass[52_501], y[52_501]))
    event = SimpleNamespace(x=px, y=py)
    assert window.find_nearest_point_index(0, event) == 52_501


def test_overlay_preserves_artists_and_reset_full_view() -> None:
    mass = np.linspace(50., 500., 250_000)
    first = np.sin(mass)
    second = np.cos(mass)
    first[95_000] = 900.0
    second[195_000] = -800.0
    window = SumSpectraAlignerWindow.__new__(SumSpectraAlignerWindow)
    window.mass = mass
    window.mass_col_name = "m/z"
    window.data = np.stack((first, second), axis=1)
    window.display_lod = SpectrumLOD(mass, window.data)
    window.spec_colors = ["red", "blue"]
    window.overlay_collection = None
    window.selected_bin_indices = set()
    window.get_visible_spec_indices = lambda: [0, 1]
    window.draw_lock_peak_markers = lambda: None
    fig = Figure(figsize=(8, 3), dpi=100)
    FigureCanvasAgg(fig)
    window.overlay_ax = fig.add_subplot(111)
    window.overlay_canvas = SimpleNamespace(draw_idle=lambda: None)
    window.refresh_overlay_plot(full_reset=True)
    collection = window.overlay_collection
    assert len(window.overlay_ax.collections) == 1
    assert 900.0 in collection.get_segments()[0][:, 1]
    assert -800.0 in collection.get_segments()[1][:, 1]
    full_x = window.overlay_default_xlim
    full_y = window.overlay_default_ylim
    for _ in range(5):
        window.update_overlay_view((230., 250.))
    assert window.overlay_collection is collection
    assert len(window.overlay_ax.collections) == 1
    window.reset_overlay_zoom()
    assert np.allclose(window.overlay_ax.get_xlim(), full_x)
    assert np.allclose(window.overlay_ax.get_ylim(), full_y)
    assert 900.0 in collection.get_segments()[0][:, 1]


def test_large_trace_interaction_speed() -> None:
    count = 1_000_000
    mass = np.arange(count, dtype=np.float64)
    y = np.cos(mass * .002)
    lod = SpectrumLOD(mass, y[:, None])
    start = perf_counter()
    for i in range(20):
        lo = i * 25_000
        hi = lo + 250_000
        result = lod.indices(0, (float(lo), float(hi)), 1000)
        assert result.size < 6000
    seconds = perf_counter() - start
    # Generous bound: catches accidental O(N) scans per frame on slow CI.
    assert seconds < 8, seconds
    print(f"LOD: 20 zoom/pan updates over 1M bins in {seconds:.3f}s")


def main() -> None:
    test_peak_preservation_and_full_resolution_zoom()
    test_fallback_and_replaced_data()
    test_reuses_matplotlib_line_and_exact_picking()
    test_overlay_preserves_artists_and_reset_full_view()
    test_large_trace_interaction_speed()
    print('Alignment viewer adaptive-resolution tests passed')


if __name__ == '__main__':
    main()
