"""Only original inflection boundaries are offered or applied."""
import numpy as np
from converter.peak_boundary_shared import BOUNDARY_MODES, BOUNDARY_MODE_DEFAULT, normalize_boundary_mode_shared
from converter.peak_detection import peakdetect_python
from converter.peak_config import normalize_peak_range_settings

def main():
    assert BOUNDARY_MODE_DEFAULT=="d2_zone" and BOUNDARY_MODES==("d2_zone",)
    x=np.arange(400.)
    y=100+1000*np.exp(-.5*((x-200)/12)**2)
    expected=peakdetect_python(y,x,numpeaks=1)
    for previous in ("d2_zone","d2_constrained_half_apex","d2_hybrid_local_baseline"):
        assert normalize_boundary_mode_shared(previous)=="d2_zone"
        np.testing.assert_array_equal(peakdetect_python(y,x,numpeaks=1,boundary_mode=previous),expected)
    cfg=normalize_peak_range_settings([(1,399,21)],[{"gwindow":30}])[0]
    assert cfg['gwindow']==30
    print("Henderson-only boundaries, even kernel and legacy migration passed.")

if __name__=="__main__":main()
