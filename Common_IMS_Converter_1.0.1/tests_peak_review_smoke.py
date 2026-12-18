"""Headless smoke test for the master peak-review window colour invariant.

Drives gui/peak_review_window.py exactly the way review_mixin.py:411 does —
construct once, then update_data refreshes — behind a withdrawn Tk root (the
pattern of tests_spectrum_graph_smoke.py / tests_peak_stop_gui.py, no app,
no mainloop). Proves the 0.7.0 fixed-colour invariant: the peak scatter/vlines,
the persistent selection markers and the master preview (the reused tuning-window
SpectrumGraphPanel) never take a property-cycle colour, the refresh teardown
leaves exactly one set of trace artists (no accumulation, no legend-label
duplication), and the master peak-table metadata preview path (_master_peak_metadata_rows
→ cluster_rows → table + preview heights) is exercised end to end.
"""
from __future__ import annotations
import matplotlib
import numpy as np
import tkinter as tk

from converter.gui.peak_review_window import PeakReviewWindow


def _snap(values) -> tuple:
    """Normalised full-colour snapshot (unique rows, 6dp) for equality checks."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return ()
    arr = arr.reshape(-1, arr.shape[-1])
    return tuple(tuple(float(v) for v in np.round(row, 6)) for row in np.unique(arr, axis=0))


def _pin3(name: str) -> tuple:
    """Unique RGB (no alpha) of an explicit named colour, as pinned in the code."""
    rgba = np.asarray([matplotlib.colors.to_rgba(name)], dtype=float)
    return _snap(rgba[:, :3])


def _line_rgb(artist) -> tuple:
    return _snap([np.asarray(matplotlib.colors.to_rgba(artist.get_color()), dtype=float)[:3]])


def _snapshot(win) -> dict:
    scatter, vlines = win._peak_trace_artists
    panel = win.graph
    return {
        "scatter_face": _snap(scatter.get_facecolors()[:, :3]),
        "scatter_edge": _snap(scatter.get_edgecolors()[:, :3]),
        "vlines_edge": _snap(vlines.get_edgecolors()[:, :3]),
        "vlines_face": _snap(vlines.get_facecolors()[:, :3]),
        "panel_line": _line_rgb(panel.spectrum_line),
        "panel_sticks": _snap(panel.spectrum_sticks.get_edgecolors()[:, :3]),
        "panel_hover": _line_rgb(panel.hover_peak_marker),
        "sel": _line_rgb(win.selected_marker),
        "sel_begin": _line_rgb(win.selected_begin_marker),
        "sel_end": _line_rgb(win.selected_end_marker),
    }


RED, BLUE, PURPLE, ORANGE = (_pin3(n) for n in ("tab:red", "tab:blue", "tab:purple", "tab:orange"))

mass = np.linspace(100.0, 500.0, 4000)
rng = np.random.default_rng(7)
tic = (90.0 * np.exp(-0.5 * ((mass - 180.0) / 0.8) ** 2)
       + 55.0 * np.exp(-0.5 * ((mass - 320.0) / 1.1) ** 2)
       + rng.normal(0, 0.5, mass.size))

two_peaks_table = np.array([[1550, 1570, 1560.0, 1560, 90.0], [2190, 2210, 2200.0, 2200, 55.0]])
two_peaks_mzs = np.array([mass[1560], mass[2200]])
areas2 = [88.0, 51.0]
clusters2 = [
    {"median_local_area": a, "median_snr": 12.0, "region_support": 2, "image_support": 2,
     "candidate_count": 3, "mz_std": 0.2, "source_evidence": "combined spectra"}
    for a in areas2
]
meta2 = {"source_mode": "combined", "clusters": clusters2}

three_table = np.array([
    [1550, 1570, 1560.0, 1560, 90.0],
    [2190, 2210, 2200.0, 2200, 55.0],
    [2590, 2610, 2600.0, 2600, 30.0],
])
three_mzs = np.array([mass[1560], mass[2200], mass[2600]])
areas3 = [88.0, 51.0, 30.0]
clusters3 = [dict(clusters2[0]), dict(clusters2[1]),
             {"median_local_area": 30.0, "median_snr": 5.0, "region_support": 1,
              "image_support": 1, "candidate_count": 1, "mz_std": 0.1}]
meta3 = {"source_mode": "combined", "review_filter": {"input_peak_count": 4, "output_peak_count": 3},
         "clusters": clusters3}

root = tk.Tk()
root.withdraw()
prw = PeakReviewWindow(root, mass, two_peaks_table, two_peaks_mzs,
                       source_metadata=meta2, source_spectrum=tic, title="smoke review")

assert prw.graph.ax_overview is None
assert not prw.graph._overview_enabled
base = _snapshot(prw)

# Every artist this window creates pins an explicit colour — nothing is left
# on the axes property cycle (the 0.6.0 flicker bug's failure mode).
assert base["scatter_face"] == RED and base["scatter_edge"] == RED and base["vlines_edge"] == RED
assert base["panel_line"] == BLUE and base["panel_sticks"] == BLUE and base["panel_hover"] == RED
assert base["sel"] == PURPLE and base["sel_begin"] == ORANGE and base["sel_end"] == ORANGE

# Refresh cycle mirrors review_mixin.update_data: same-window refresh, three
# times — r1 identical data, r2 no source spectrum (heights must fall back to
# the master-table cluster rows), r3 a third peak (accumulation guard).
refreshes = [
    (mass, two_peaks_table, two_peaks_mzs, meta2, tic, None),
    (mass, two_peaks_table, two_peaks_mzs, meta2, None, None),
    (mass, three_table, three_mzs, meta3, tic, "Master peaks — 3 peaks"),
]

prev_trace = list(prw._peak_trace_artists)
ids_stable = [id(prw.graph.spectrum_line), id(prw.selected_marker),
              id(prw.selected_begin_marker), id(prw.selected_end_marker)]

for refresh_no, (ax_, table_, mzs_, meta_, spec_, title_) in enumerate(refreshes, start=1):
    prw.update_data(ax_, table_, mzs_, source_metadata=meta_, source_spectrum=spec_,
                    **({"title": title_} if title_ else {}))
    prw.canvas.draw()

    # Colours identical after every refresh (compare property values).
    snap = _snapshot(prw)
    assert snap == base, f"refresh {refresh_no}: colour drift { {k: (base[k], snap[k]) for k in base if base[k] != snap[k]} }"
    assert (snap["scatter_face"], snap["vlines_edge"], snap["sel"], snap["sel_begin"], snap["sel_end"]) \
        == (RED, RED, PURPLE, ORANGE, ORANGE)
    assert (snap["panel_line"], snap["panel_sticks"], snap["panel_hover"]) == (BLUE, BLUE, RED)

    # Teardown removed the previous artists: no accumulation, no label duplication.
    assert len(prw._peak_trace_artists) == 2
    assert len(prw.ax.collections) == 3  # panel sticks + scatter + vlines only
    for old in prev_trace:
        assert old not in prw.ax.collections  # previous refresh's artists are gone
    prev_trace = list(prw._peak_trace_artists)
    legend_labels = [label for _, label in prw.ax.get_legend_handles_labels()]
    assert legend_labels.count("Detected peak centroids") == 1
    line_labels = [ln.get_label() for ln in prw.ax.get_lines()]
    assert line_labels.count("Selected centroid") == 1
    assert len(prw.ax.get_lines()) == 5
    assert [id(a) for a in (prw.graph.spectrum_line, prw.selected_marker,
                             prw.selected_begin_marker, prw.selected_end_marker)] == ids_stable
    assert prw.graph.spectrum_line.axes is prw.ax  # preview survived the teardown

    # Master-table preview path: cluster rows -> table rows -> preview heights.
    n = len(mzs_)
    assert len(prw.cluster_rows) == n == len(prw.tree.get_children())
    peak_col = [str(prw.tree.set(iid, "peak")) for iid in prw.tree.get_children()]
    assert peak_col == [str(i + 1) for i in range(n)]
    assert list(prw.table_df["area"]) == areas3 if n == 3 else list(prw.table_df["area"]) == areas2
    offsets = np.asarray(prw._peak_trace_artists[0].get_offsets(), dtype=float)
    assert offsets.shape == (n, 2)
    assert np.allclose(offsets[:, 0], mzs_)
    if spec_ is None:
        assert list(offsets[:, 1]) == areas2  # heights fell back to cluster_rows stats
    else:
        expected = np.nan_to_num(spec_[np.clip(np.rint(table_[:, 3]).astype(int), 0, spec_.size - 1)],
                                 nan=0.0, posinf=0.0, neginf=0.0)
        assert np.allclose(offsets[:, 1], expected)

assert "3 detected peaks | source: combined" in prw.summary_label.cget("text")
assert "4 → 3" in prw.summary_label.cget("text")  # review-filter preview summary refreshed

prw.window.destroy()
root.destroy()
print("Peak review window smoke tests passed")
