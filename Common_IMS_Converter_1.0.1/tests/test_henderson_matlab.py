"""Independent golden outputs produced by unmodified source in MATLAB R2026a."""
from pathlib import Path
import numpy as np
import pytest
from scipy.io import loadmat
from converter.henderson import gaussian_kernel,gaussian_smoothed_spectrum,second_derivative,detect
from converter.peak_detection import peakdetect_python
from converter.conversion import integrate_master_peaks

FOLDER=Path(__file__).parent/'matlab_reference'
CASES=loadmat(FOLDER/'inputs.mat',simplify_cells=True)['cases']
EXPECTED=loadmat(FOLDER/'expected.mat',simplify_cells=True)['results']


@pytest.mark.parametrize('index',range(len(CASES)),ids=[c['name'] for c in CASES])
def test_original_matlab_detection_and_integration(index):
    c,r=CASES[index],EXPECTED[index]
    pixels=np.atleast_2d(c['data'])
    signal=pixels.mean(0)
    smooth=gaussian_smoothed_spectrum(signal,gwindow=c['gwindow'],gsigma=c['gsigma'])
    np.testing.assert_allclose(gaussian_kernel(c['gwindow'],c['gsigma']),np.atleast_1d(r['kernel']),rtol=2e-14,atol=1e-16)
    np.testing.assert_allclose(smooth,r['smoothed'],rtol=2e-13,atol=max(1.,np.max(np.abs(signal)))*1e-14)
    derivative=second_derivative(c['axis'],smooth,c['d2window'])
    np.testing.assert_allclose(derivative,r['derivative'],rtol=2e-10,atol=max(1.,np.max(np.abs(derivative)))*2e-13)
    actual=peakdetect_python(signal,c['axis'],gwindow=c['gwindow'],gsigma=c['gsigma'],
                             d2window=c['d2window'],numpeaks=c['numpeaks'])
    reference=np.asarray(r['table'],dtype=float).reshape(-1,5).copy()
    reference[:,:4]-=1 # MATLAB is one-based; converter indices are zero-based.
    np.testing.assert_array_equal(actual[:,:4],reference[:,:4])
    np.testing.assert_allclose(actual[:,4],reference[:,4],rtol=2e-13,atol=1e-12)
    # Original five columns remain MATLAB-identical. Accurate positions are an
    # explicit extension in column six; the untouched core still returns bins.
    original=detect(signal,c['axis'],gwindow=c['gwindow'],gsigma=c['gsigma'],
                    d2window=c['d2window'],numpeaks=c['numpeaks'])
    np.testing.assert_array_equal(original[:,:5],actual[:,:5])
    np.testing.assert_array_equal(original[:,5],original[:,3])
    from converter.peak_preprocessing import fractional_index_to_mz_validated
    for row in actual:
        if row[4]<=0:continue
        begin,end=int(row[0]),int(row[1])
        weights=np.maximum(signal[begin:end+1],0.)
        expected_mz=np.average(c['axis'][begin:end+1],weights=weights)
        calculated=fractional_index_to_mz_validated(c['axis'],row[5])
        np.testing.assert_allclose(calculated,expected_mz,rtol=2e-15,atol=2e-13)
    np.testing.assert_array_equal(np.asarray(c['axis'])[actual[:,3].astype(int)],np.atleast_1d(r['mz']))
    if len(actual):
        integrated=integrate_master_peaks(pixels,actual)
        expected=np.asarray(r['integrated']).reshape(pixels.shape[0],len(actual))
        # Compare directly with MATLAB doubles before final count quantization.
        np.testing.assert_allclose(integrated,expected,rtol=2e-13,atol=1e-12)


def test_supplied_overlapping_windows_are_integrated_literally():
    pixels=np.array([[2.,3.,-1.,7.,11.],[.25,.5,1.,2.,4.]])
    table=np.array([[0,3,2,1,0,1],[2,4,3,3,0,3]],dtype=float)
    original=table.copy()
    np.testing.assert_array_equal(integrate_master_peaks(pixels,table),[[11,17],[3.75,7]])
    np.testing.assert_array_equal(table,original)


def test_half_area_tie_and_matlab_midpoint_rounding():
    from converter.henderson import centroid_index
    assert centroid_index(np.array([1.,1.]),0,1)==1
    # The upstream zero-area fallback has a historical subtraction sign.
    assert centroid_index(np.zeros(10),4,7)==2


@pytest.mark.parametrize('width',[1,3,4,6,20])
def test_invalid_matlab_derivative_window_is_not_silently_changed(width):
    with pytest.raises(ValueError,match='odd and at least 5'):
        second_derivative(np.arange(30.),np.ones(30),width)


def test_local_centroid_and_area_do_not_lose_weak_peak_after_huge_peak():
    # A global prefix sum loses this zone after accumulating a huge earlier peak.
    from converter.henderson import centroid_index
    y=np.array([1e30,0,1.,2.,1.])
    assert centroid_index(y,2,4)==3
    np.testing.assert_array_equal(integrate_master_peaks(y[None,:],[[2,4]]),[[4.]])
