import os
import numpy as np
import pytest


def test_review_has_no_minimap_and_preserves_manual_limits():
    if os.name!='nt' and not os.environ.get('DISPLAY'):
        pytest.skip('Tk test requires a display.')
    import tkinter as tk
    from converter.gui.peak_review_window import PeakReviewWindow
    root=tk.Tk();root.withdraw()
    axis=np.linspace(100.,200.,101)
    table=np.array([[40,60,50,50,10.,50.]])
    window=None
    try:
        window=PeakReviewWindow(root,axis,table,np.array([150.]),source_spectrum=np.ones(101))
        assert window.graph.ax_overview is None and len(window.figure.axes)==1
        window.graph.auto_y_var.set(False)
        window.ax.set_xlim(140,160);window.ax.set_ylim(0,3)
        window.update_data(axis,table,np.array([150.]),source_spectrum=np.ones(101)*50)
        np.testing.assert_allclose(window.ax.get_xlim(),[140,160])
        np.testing.assert_allclose(window.ax.get_ylim(),[0,3])
        window.graph.auto_y_var.set(True)
        window.update_data(axis,table,np.array([150.]),source_spectrum=np.ones(101)*50)
        assert window.ax.get_ylim()[1]>50
        window.update_data(axis+200,table,np.array([350.]),source_spectrum=np.ones(101))
        assert window.ax.get_xlim()[0]>=300
    finally:
        if window is not None:window.window.destroy()
        root.destroy()
