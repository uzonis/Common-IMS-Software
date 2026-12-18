import numpy as np
from converter.alignment import source_window_for_reference

def test_float32_reference_keeps_both_source_endpoints():
    source=np.array([0.0025,1.1025,4.2025,9.3025,16.4025,25.5025,36.6025])
    reference=source[1:6].astype(np.float32).astype(np.float64)
    i0,i1=source_window_for_reference(source,reference)
    np.testing.assert_array_equal(source[i0:i1],source[1:6])
