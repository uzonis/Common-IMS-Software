from pathlib import Path
import h5py
import numpy as np
import pytest
from converter import canonical_hdf5 as ch

def writer(path,precision='float32',axis=None,**overrides):
    if axis is None:axis=np.array([100.,101.,102.])
    options=dict(xpixels=2,ypixels=1,layers=1,sumspectrum_mz=axis,
        sumspectrum_intensity=np.array([1.,2.,3.]),continuous_mz=axis,centroid_mz=None,
        peak_records=None,peak_ranges=[],layout=ch.CanonicalHDF5Layout(True,False),
        precision=precision,compression=None)
    options.update(overrides)
    return ch.CanonicalHDF5Writer(str(path),**options)

@pytest.mark.parametrize('precision',['float16','float32','float64'])
def test_selected_precision_and_metadata_roundtrip(tmp_path,precision):
    path=tmp_path/'precision.h5'
    with writer(path,precision) as export:export.write_continuous_block(1,0,2,np.ones((2,3)))
    ch.validate_canonical_hdf5(str(path))
    with h5py.File(path) as h5:
        assert h5['continuous/mass_range/mz'].dtype==np.dtype(precision)
        assert h5.attrs['mz_dtype']==precision
        assert h5.attrs['intensity_dtype']=='uint32'
        assert h5['continuous/layer/1/tic_image'].dtype==np.dtype('uint32')

def test_float64_is_not_downcast_before_export(tmp_path):
    axis=np.array([100.,100.0000001,100.0000002])
    values=np.array([[16777217.,2.,3.],[16777219.,5.,6.]])
    path=tmp_path/'precise.h5'
    with writer(path,'float64',axis) as export:export.write_continuous_block(1,0,2,values)
    with h5py.File(path) as h5:
        np.testing.assert_array_equal(h5['continuous/mass_range/mz'][:],axis)
        np.testing.assert_array_equal(h5['continuous/layer/1/intensity'][:],values)
    from converter.data_sources.hdf5_reader import CanonicalHDF5Reader
    source=CanonicalHDF5Reader(str(path))
    np.testing.assert_array_equal(source.info.mz_axis,axis)
    np.testing.assert_array_equal(source.read_layer_matrix(0),values)

@pytest.mark.parametrize('axis',[[100.,70000.,80000.],[100.,100.001,101.],[100.,np.nan,101.]])
def test_float16_impossible_axis_rejected_before_creating_file(tmp_path,axis):
    with pytest.raises(ValueError):writer(tmp_path/'bad.h5','float16',axis=np.array(axis))
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize('close_failure',[False,True])
def test_failure_diagnostic_has_message_and_no_success_marker(tmp_path,monkeypatch,close_failure):
    if close_failure:
        def fail(_):raise ValueError('injected validator failure')
        monkeypatch.setattr(ch,'_validate_open_canonical_hdf5',fail)
    messages=[]
    with pytest.raises(ValueError,match='injected'):
        with writer(tmp_path/'bad.h5',log_callback=messages.append) as export:
            export.write_continuous_block(1,0,1,np.ones((1,3)))
            if not close_failure:raise ValueError('injected write failure')
    assert not list(tmp_path.glob('*.partial.h5'))
    failures=list((tmp_path/'_failed_exports').glob('*.partial.h5'))
    assert len(failures)==1 and 'parked at' in messages[-1]
    with h5py.File(failures[0]) as h5:
        assert 'failure_message' in h5.attrs
        assert 'export_complete' not in h5.attrs

def test_count_storage_is_independent_of_mass_axis_precision(tmp_path):
    path=tmp_path/'large_counts.h5'
    with writer(path,'float16') as export:
        export.write_continuous_block(1,0,1,np.array([[1.,70000.,3.]]))
    with h5py.File(path) as h:
        assert h['continuous/layer/1/intensity'][0,1]==70000
        assert h['continuous/layer/1/intensity'].dtype==np.dtype('uint32')

def test_close_validator_detects_wrong_matrix_dtype(tmp_path):
    with pytest.raises(ValueError,match='uint32'):
        with writer(tmp_path/'bad.h5') as export:
            del export.h5['continuous/layer/1/intensity']
            export.h5.create_dataset('continuous/layer/1/intensity',data=np.full((2,3),np.nan))

def test_hdf5_float64_passthrough_conversion(tmp_path):
    from converter.data_sources.hdf5_reader import CanonicalHDF5Reader
    from converter.generic_conversion import convert_reader_to_canonical_hdf5
    axis=np.array([100.,100.0000001,100.0000002]);values=np.array([[16777217.,2.,3.],[16777219.,5.,6.]])
    path=tmp_path/'source.h5'
    with writer(path,'float64',axis) as export:export.write_continuous_block(1,0,2,values)
    result=convert_reader_to_canonical_hdf5(CanonicalHDF5Reader(str(path)),str(tmp_path/'copy.h5'),
        save_continuous=True,do_peak_picking=False,precision='float64')
    with h5py.File(result[0]) as h5:
        np.testing.assert_array_equal(h5['continuous/mass_range/mz'][:],axis)
        np.testing.assert_array_equal(h5['continuous/layer/1/intensity'][:],values)
