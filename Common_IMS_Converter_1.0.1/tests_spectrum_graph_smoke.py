"""Live Tk smoke test for the ported viewer TIC spectrum graph."""
from __future__ import annotations
import numpy as np
import tkinter as tk
from types import SimpleNamespace

from converter.gui.spectrum_graph import SpectrumGraphPanel, stick_segments
from converter.gui.peak_review_window import PeakReviewWindow
from converter.gui.spectrum_preparation_window import SpectrumPreparationWindow

# --- stick_segments sanity (ported helper) ---
seg = stick_segments([1.0, 2.0, np.nan], [5.0, 7.0, 9.0])
assert seg.shape == (2, 2, 2) and np.all(seg[:, 0, 1] == 0.0) and np.all(seg[1, 1] == [2.0, 7.0])

mass = np.linspace(100.0, 500.0, 20000)
tic = 100.0 * np.exp(-0.5 * ((mass - 200.0) / 0.4) ** 2) + 60.0 * np.exp(-0.5 * ((mass - 350.0) / 0.6) ** 2) + np.random.default_rng(1).normal(0, 1, mass.size)

root = tk.Tk(); root.withdraw()

# --- 1. Standalone panel: centroid stick mode + overview + navigation ---
panel = SpectrumGraphPanel(root, centroid=True, status_var=tk.StringVar())
panel.set_spectrum(mass, tic, title="TIC test")
panel.canvas.draw()
assert panel.spectrum_sticks.get_visible() and not panel.spectrum_line.get_visible()
assert panel.ax.get_xlim() == (mass[0], mass[-1])
assert panel.overview_viewport.get_width() > 0
# wheel zoom around cursor
ev = SimpleNamespace(inaxes=panel.ax, button="up", key="", xdata=300.0, ydata=50.0)
panel.navigation.zoom(ev)
assert panel.ax.get_xlim()[1] - panel.ax.get_xlim()[0] < mass[-1] - mass[0]
# Ctrl+wheel Y zoom disables auto-Y
panel.navigation.zoom(SimpleNamespace(inaxes=panel.ax, button="down", key="control", xdata=300.0, ydata=50.0))
assert not panel.auto_y_var.get()
# history back
panel.navigation.restore_history(-1)
# keyboard zoom + Home reset
panel.navigation.key_press(SimpleNamespace(key="+"))
panel.navigation.key_press(SimpleNamespace(key="home"))
assert abs(panel.ax.get_xlim()[0] - mass[0]) < 1e-9
# overview viewport drag
panel._press(SimpleNamespace(inaxes=panel.ax_overview, button=1, xdata=250.0, x=panel.ax_overview.transData.transform((250.0, 0))[0], y=0, dblclick=False))
panel._motion(SimpleNamespace(inaxes=panel.ax_overview, xdata=260.0, x=0, y=0))
panel._release(SimpleNamespace(inaxes=panel.ax_overview))
assert panel.ax.get_xlim() != (float(mass[0]), float(mass[-1]))
panel.reset_view()
assert abs(panel.ax.get_xlim()[0] - mass[0]) < 1e-9
# hover readout
hx = float(mass[10000])
panel._hover(SimpleNamespace(inaxes=panel.ax, xdata=hx, x=100, y=100))
assert panel.hover_annotation.get_visible()
panel.frame.destroy()

# --- 2. PeakReviewWindow with the ported graph ---
peaktable = np.array([[10, 12, 11.0, 11, 123.0], [14000, 14002, 14001.0, 14001, 60.0]])
mzs = np.array([mass[11], mass[14001]])
meta = {"source_mode": "combined", "review_filter": {}}
prw = PeakReviewWindow(root, mass, peaktable, mzs, source_metadata=meta, source_spectrum=tic, title="review test")
prw.window.update_idletasks(); prw.canvas.draw()
assert prw.graph.spectrum_line.get_visible()
assert len(prw.ax.collections) >= 2  # stick collection + scatter
# click selection through the panel's on_click wiring
px, py = prw.ax.transData.transform((float(mzs[0]), float(tic[11])))
prw._on_plot_click(SimpleNamespace(inaxes=prw.ax, xdata=float(mzs[0]), x=px, y=py, button=1))
assert prw._last_selected_index == 0
# update_data refresh keeps artists alive
prw.update_data(mass, peaktable, mzs, source_metadata=meta, source_spectrum=tic)
prw.canvas.draw()
assert prw.graph.spectrum_line.axes is prw.ax
prw.window.destroy()

# --- 3. SpectrumPreparationWindow with the ported graph ---
spw = SpectrumPreparationWindow(
    root, mass, tic,
    {"mass_min": 150.0, "mass_max": 400.0, "gwindow": 31, "gsigma": 5.0, "d2window": 21, "num_peaks_limit": 50},
    range_number=1,
)
spw.window.update_idletasks()
spw.update_preview()
spw.canvas.draw()
assert "Detected" in spw.status.get(), spw.status.get()
assert spw.graph.spectrum_line.axes is spw.ax
labels = [t.get_label() for t in spw.ax.get_lines()]
assert any("Gaussian-smoothed" in l for l in labels)
# zoom preserves horizontal view across a preview refresh
spw.ax.set_xlim(195.0, 205.0)
spw.update_preview()
assert spw.ax.get_xlim() == (195.0, 205.0)
spw.window.destroy()

root.destroy()
print("Spectrum graph smoke tests passed")
