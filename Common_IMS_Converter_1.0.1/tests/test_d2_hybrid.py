"""Historical hybrid settings must now produce the original Henderson result."""
import numpy as np
import pytest
from converter.peak_detection import peakdetect_python
from converter.peak_config import normalize_peak_range_settings

@pytest.mark.parametrize('previous',['d2_constrained_half_apex','d2_hybrid_local_baseline'])
def test_old_settings_cannot_reactivate_retired_methods(previous):
    cfg={'boundary_mode':previous} if previous.startswith('d2_') else {'detection_mode':previous}
    settings=normalize_peak_range_settings([(1,399,21)],[cfg])[0]
    assert settings['boundary_mode']=='d2_zone' and settings['detection_mode']=='d2_zones'
    x=np.arange(400.)
    y=200+1000*np.exp(-.5*((x-200)/15)**2)
    options=dict(numpeaks=1,gwindow=30)
    np.testing.assert_array_equal(peakdetect_python(y,x,**options),peakdetect_python(y,x,
        boundary_mode=settings['boundary_mode'],detection_mode=settings['detection_mode'],**options))
