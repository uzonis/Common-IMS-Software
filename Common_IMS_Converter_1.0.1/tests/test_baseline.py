"""The restored integration is raw and cannot silently subtract a baseline."""
import numpy as np
import pytest
from converter.conversion import integrate_master_peaks

def test_raw_baseline_is_included_and_source_unchanged():
    x=np.arange(101,dtype=float)
    raw=np.vstack([20+.1*x,200+.5*x]);raw[:,40:61]+=10
    original=raw.copy()
    np.testing.assert_array_equal(integrate_master_peaks(raw,[[40,60]]),raw[:,40:61].sum(1)[:,None].astype('f4'))
    np.testing.assert_array_equal(raw,original)

def test_explicit_baseline_mask_is_rejected():
    with pytest.raises(ValueError,match='not part of Henderson'):
        integrate_master_peaks(np.ones((2,10)),[[2,5]],[True])

def test_gui_offers_only_henderson_and_even_kernel_is_retained():
    import os
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk needs display')
    import tkinter as tk
    from converter.gui.main_window import MassSpecConverterGUI
    from converter.peak_boundary_shared import BOUNDARY_MODE_LABELS,DETECTION_MODE_LABELS
    root=tk.Tk();root.withdraw()
    try:
        gui=MassSpecConverterGUI(root)
        assert len(BOUNDARY_MODE_LABELS)==len(DETECTION_MODE_LABELS)==1
        gui.range_min_var.set('100');gui.range_max_var.set('200')
        gui.range_gwindow_var.set('30');gui.range_d2_var.set('21')
        cfg=gui._range_config_from_controls()
        assert cfg['gwindow']==30
        assert cfg['boundary_mode']=='d2_zone' and cfg['detection_mode']=='d2_zones'
    finally:root.destroy()
