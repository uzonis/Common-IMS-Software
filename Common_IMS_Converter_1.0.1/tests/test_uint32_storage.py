import numpy as np
import h5py
import pytest
from converter.settings import SCRIPT_VERSION
from converter.count_storage import uint32_counts
from converter.canonical_hdf5 import CanonicalHDF5Writer,CanonicalHDF5Layout,validate_canonical_hdf5


def settings():
    axis=np.array([100.125,100.25,100.375])
    return dict(xpixels=2,ypixels=1,layers=1,continuous_mz=axis,centroid_mz=None,
                sumspectrum_mz=axis,sumspectrum_intensity=np.array([5,7,9]),
                peak_records=None,peak_ranges=[],precision='float64',
                layout=CanonicalHDF5Layout(continuous=True,centroid=False))


def test_rounding_and_full_unsigned_range_are_explicit():
    np.testing.assert_array_equal(uint32_counts([0.,.49,.5,1.5,2.5,3.5,16777217.,4294967295.]),
                                  np.array([0,0,0,2,2,4,16777217,4294967295],dtype='u4'))
    np.testing.assert_array_equal(uint32_counts(np.array([4294967295],dtype='u8')),
                                  np.array([4294967295],dtype='u4'))


@pytest.mark.parametrize('values',[[np.nan],[np.inf],[-.1],[-1],[4294967296.],np.array([2**63],dtype='u8')])
def test_invalid_counts_cannot_wrap_or_saturate(values):
    with pytest.raises(ValueError):uint32_counts(values)


def test_rounding_precedes_exact_tic_folds_and_overwrite(tmp_path):
    path=tmp_path/'data.h5'
    with CanonicalHDF5Writer(path,**settings()) as writer:
        writer.write_continuous_block(1,0,2,np.array([[.6,.6,.6],[1.5,2.5,3.5]]))
        writer.write_continuous_block(1,0,1,np.array([[3.5,4.5,5.5]]))
    validate_canonical_hdf5(path)
    with h5py.File(path) as h:
        assert h.attrs['Common_HDF5_version']=='1.3.2'
        assert h.attrs['converter_script_version']==SCRIPT_VERSION
        for name in ['sumspectra/intensity','continuous/layer/1/intensity',
                     'continuous/layer/1/tic_image','continuous/layer/1/tic_spectra']:
            assert h[name].dtype==np.dtype('uint32')
        assert h['sumspectra/mz'].dtype==np.dtype('float64')
        np.testing.assert_array_equal(h['continuous/layer/1/intensity'][:],[[4,4,6],[2,2,4]])
        np.testing.assert_array_equal(h['continuous/layer/1/tic_image'][:],[14,8])
        np.testing.assert_array_equal(h['continuous/layer/1/tic_spectra'][:],[6,6,10])
        assert h.attrs['count_rounding']=='nearest_ties_to_even'


@pytest.mark.parametrize('which',['pixel_tic','layer_spectrum','sum_spectrum'])
def test_aggregates_overflow_cleanly_without_publishing_final_file(tmp_path,which):
    path=tmp_path/'overflow.h5';options=settings()
    if which=='sum_spectrum':options['sumspectrum_intensity']=np.array([4294967296.,0.,0.])
    with pytest.raises(ValueError,match='uint32 maximum'):
        with CanonicalHDF5Writer(path,**options) as writer:
            if which=='pixel_tic':writer.write_continuous_block(1,0,1,[[4294967295.,1.,0.]])
            elif which=='layer_spectrum':writer.write_continuous_block(1,0,2,[[4294967295.,0.,0.],[1.,0.,0.]])
    assert not path.exists()


@pytest.mark.parametrize('backend',['numpy','native'])
def test_alignment_does_not_lose_count_bits_before_uint32_rounding(backend):
    from converter.alignment import apply_tap_operator
    from converter.native_alignment import alignment_status
    if backend=='native':assert alignment_status()['available']
    operator=dict(idx=np.array([[0,1]],dtype='i8'),wgt=np.array([[.76,.24]],dtype='f8'),valid=np.array([True]))
    aligned=apply_tap_operator(np.array([[16777217.,16777219.]]),operator,backend=backend)
    assert aligned.dtype==np.dtype('float64')
    np.testing.assert_array_equal(uint32_counts(aligned),[[16777217]])


def test_integrate_fractional_counts_before_quantization():
    from converter.conversion import integrate_master_peaks
    integrated=integrate_master_peaks(np.array([[.6,.6],[16777217.,1.]]),np.array([[0,1]]))
    np.testing.assert_array_equal(uint32_counts(integrated),[[1],[16777218]])


@pytest.mark.parametrize('backend',['numpy','native'])
@pytest.mark.parametrize('mode',['source_grid','lock_map'])
def test_compiled_weights_preserve_constant_uint32_maximum(backend,mode):
    from converter.alignment import compile_alignment_operations,compose_alignment_operator,apply_tap_operator
    target=np.array([100.,101.])
    if mode=='source_grid':
        source=target+.24;operations=[]
    else:
        source=target
        operations=compile_alignment_operations(target,[dict(type='lock_mass',coeffs=[1.,.24])])
    operator=compose_alignment_operator(source,target,operations)
    assert operator['wgt'].dtype==np.dtype('float64')
    actual=apply_tap_operator(np.full((1,2),4294967295.,dtype='f8'),operator,backend=backend)
    np.testing.assert_array_equal(uint32_counts(actual[:,operator['valid']]),[[4294967295]])


@pytest.mark.parametrize('kind',['hdf5','imzml'])
def test_cli_preserves_large_input_counts_in_both_export_modes(tmp_path,kind):
    from tests.test_cli import call
    axis=np.array([100.,101.,102.])
    counts=np.array([16777217,16777219,16777221],dtype='u4')
    if kind=='hdf5':
        from tests.test_bin_alignment import write_profile
        source=tmp_path/'source.h5';write_profile(source,axis,counts)
    else:
        from pyimzml.ImzMLWriter import ImzMLWriter
        source=tmp_path/'source.imzML'
        with ImzMLWriter(str(source),mode='continuous',spec_type='profile',intensity_dtype=np.float64) as writer:
            writer.addSpectrum(axis,counts,(1,1,1))
    result=call('convert',source,'-o',tmp_path/'output','--continuous','--no-peak-picking','--precision','float64')
    assert result.returncode==0,result.stdout+result.stderr
    with h5py.File(next((tmp_path/'output').glob('*_continuous.h5'))) as h:
        np.testing.assert_array_equal(h['continuous/layer/1/intensity'][0],counts)
        np.testing.assert_array_equal(h['continuous/layer/1/tic_image'][:],[50331657])


def test_reject_incompatible_dtype_metadata(tmp_path):
    path=tmp_path/'bad.h5'
    with CanonicalHDF5Writer(path,**settings()):pass
    with h5py.File(path,'a') as h:h.attrs['intensity_dtype']='float32'
    with pytest.raises(ValueError,match='matching intensity/TIC storage'):validate_canonical_hdf5(path)


def test_v3_fused_export_preserves_large_odd_integer_counts(tmp_path,monkeypatch):
    from tests.test_cli import call
    import tests_staging_canonical_e2e as fixture
    from converter.data_sources import open_data_source
    from converter.alignment_recipe import build_alignment_recipe_payload
    import json
    original=fixture.make_pixel_spectrum
    def spectrum(x,y):
        result=original(x,y)
        if (x,y)==(0,0):result[12]=16777217
        return result
    monkeypatch.setattr(fixture,'make_pixel_spectrum',spectrum)
    source=fixture.build_dataset(str(tmp_path/'v3'))
    with open_data_source(source) as reader:axis=reader.info.mz_axis.astype('f8')
    recipe=build_alignment_recipe_payload([source],['input'],axis,
        [[dict(type='insert_bins',bins=[11],fill='zero')]])
    path=tmp_path/'recipe.json';path.write_text(json.dumps(recipe))
    result=call('convert',source,'-o',tmp_path/'output','--continuous','--no-peak-picking',
                '--alignment',path,'--workers','1','--precision','float64')
    assert result.returncode==0,result.stdout+result.stderr
    with h5py.File(next((tmp_path/'output').glob('*_continuous.h5'))) as h:
        expected=np.insert(spectrum(0,0),11,0)[:len(axis)].astype('uint32')
        np.testing.assert_array_equal(h['continuous/layer/1/intensity'][0],expected)
        assert h['continuous/layer/1/intensity'][0,13]==16777217


def test_legacy_float_file_is_read_and_rounded_on_export(tmp_path):
    from converter.data_sources import open_data_source
    from converter.generic_conversion import convert_reader_to_canonical_hdf5
    source=tmp_path/'legacy.h5';options=settings()
    with CanonicalHDF5Writer(source,**options):pass
    raw=np.array([[.6,1.5,2.5],[3.4,4.5,5.5]])
    with h5py.File(source,'a') as h:
        del h.attrs['Common_HDF5_version']
        del h.attrs['HDF5_name']
        h.attrs['schema_name']='imaging-ms-hdf5'
        h.attrs['schema_version']='1.3.1' 
        for name,data,dtype in [('sumspectra/intensity',raw.sum(0),'f8'),
                ('continuous/layer/1/intensity',raw,'f8'),
                ('continuous/layer/1/tic_image',raw.sum(1),'f4'),
                ('continuous/layer/1/tic_spectra',raw.sum(0),'f8')]:
            del h[name];h.create_dataset(name,data=data,dtype=dtype)
    validate_canonical_hdf5(source)
    with open_data_source(str(source)) as reader:
        outputs=convert_reader_to_canonical_hdf5(reader,str(tmp_path/'copy.h5'),
            save_continuous=True,do_peak_picking=False,precision='float64')
    with h5py.File(outputs[0]) as h:
        np.testing.assert_array_equal(h['continuous/layer/1/intensity'][:],[[1,2,2],[3,4,6]])
