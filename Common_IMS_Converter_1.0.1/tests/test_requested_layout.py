from pathlib import Path
import h5py
import numpy as np
import pytest
from converter import canonical_hdf5 as ch
from converter.hdf5_layout_tables import LAYOUT_ID,PEAK_COLUMNS,INFO_COLUMNS,axis_path,intensity_path
from converter.data_sources.hdf5_reader import CanonicalHDF5Reader


def options(kind,split,precision):
    axis=np.arange(100.,107.)
    mz=np.array([101.,105.])
    table=np.array([[0,2,1,1,10,1.1],[4,6,5,5,20,5.1]],dtype=float)
    ranges=[{'mass_min':100.,'mass_max':102.},{'mass_min':104.,'mass_max':106.},{'mass_min':200.,'mass_max':201.}]
    details=[[{'image_index':5,'name':'A.meta','path':'/A.meta'}],
             [{'image_index':9,'name':'B.meta','path':'/B.meta'},{'image_index':5,'name':'A.meta','path':'/A.meta'}]]
    centroid=kind=='centroid'
    result=dict(xpixels=3,ypixels=2,layers=2,sumspectrum_mz=axis,sumspectrum_intensity=np.ones(7),
                continuous_mz=None if centroid else axis,centroid_mz=mz if centroid else None,
                peak_records=ch.build_peak_records(table,mz,axis,peak_ranges=ranges) if centroid else None,
                master_peaktable=table if centroid else None,peak_source_details=details if centroid else None,
                peak_ranges=ranges,precision=precision,compression='gzip',
                layout=ch.CanonicalHDF5Layout(not centroid,centroid,
                    centroid_storage='individual_ranges' if split else 'combined',
                    continuous_storage='individual_ranges' if split else 'combined'))
    return result


@pytest.mark.parametrize('kind',['continuous','centroid'])
@pytest.mark.parametrize('split',[False,True])
@pytest.mark.parametrize('precision',['float16','float32','float64'])
def test_exact_layout_tics_tables_and_overwrites(tmp_path,kind,split,precision):
    path=tmp_path/'data.h5';settings=options(kind,split,precision)
    width=7 if kind=='continuous' else 2
    expected={}
    with ch.CanonicalHDF5Writer(path,**settings) as writer:
        for layer in (1,2):
            data=(np.arange(6*width).reshape(6,width)+layer*100).astype(precision)
            method=writer.write_continuous_block if kind=='continuous' else writer.write_centroid_block
            method(layer,0,3,data[:3]);method(layer,3,6,data[3:])
            data[1]+=20;method(layer,1,2,data[1:2])
            expected[layer]=data[:,[0,1,2,4,5,6]] if split and kind=='continuous' else data
    assert ch.validate_canonical_hdf5(path)['layout_id']==LAYOUT_ID
    with h5py.File(path) as h:
        assert h.attrs['Common_HDF5_version']=='1.3.2'
        assert h['sumspectra/intensity'].dtype==np.dtype('uint32')
        assert h['sumspectra/mz'].dtype==np.dtype(precision)
        if split and kind=='continuous':
            for number in (1,2,3):
                assert isinstance(h[axis_path(kind,number)],h5py.Dataset)
                assert isinstance(h[intensity_path(kind,1,number)],h5py.Dataset)
                for layer in (1,2):
                    assert h[intensity_path(kind,layer,number)].dtype==np.dtype('uint32')
            assert len(h[axis_path(kind,3)])==0
            assert f'{kind}/layer/1/range1' not in h
        else:
            assert isinstance(h[axis_path(kind)],h5py.Dataset)
            for layer in (1,2):
                assert h[intensity_path(kind,layer)].dtype==np.dtype('uint32')
        for layer in (1,2):
            assert h[f'{kind}/layer/{layer}/tic_image'].dtype==np.dtype('uint32')
            assert h[f'{kind}/layer/{layer}/tic_spectra'].dtype==np.dtype('uint32')
            np.testing.assert_array_equal(h[f'{kind}/layer/{layer}/tic_image'][:],expected[layer].sum(1))
            np.testing.assert_array_equal(h[f'{kind}/layer/{layer}/tic_spectra'][:],expected[layer].sum(0))
        if kind=='centroid':
            picking=h['centroid/peakpicking']
            assert set(picking)=={'peaktable','peakinfo','source_image'}
            np.testing.assert_array_equal(picking['peaktable'][:],settings['master_peaktable'][:,:5])
            assert list(picking['peaktable'].attrs['columns'])==list(PEAK_COLUMNS)
            assert list(picking['peakinfo'].attrs['columns'])==list(INFO_COLUMNS)
            assert picking['peakinfo'].shape==(2,len(INFO_COLUMNS))
            np.testing.assert_array_equal(picking['peakinfo'][:,-1],[0,0])
            np.testing.assert_array_equal(picking['peakinfo'][:,2:4],[[3,2],[3,2]])
            assert picking['source_image/image_index']['image_index'].tolist()==[5,9]
            assert picking['source_image/peaks'].shape==(3,3)
    source=CanonicalHDF5Reader(str(path))
    for layer in (0,1):np.testing.assert_array_equal(source.read_layer_matrix(layer),expected[layer+1])


def test_conflicting_source_identity_parks_failure(tmp_path):
    path=tmp_path/'conflict.h5';settings=options('centroid',False,'float32')
    settings['peak_source_details']=[[{'image_index':0,'name':'A'}],[{'image_index':0,'name':'B'}]]
    with pytest.raises(ValueError,match='Conflicting'):
        with ch.CanonicalHDF5Writer(path,**settings):pass
    assert not path.exists()
    assert list((tmp_path/'_failed_exports').glob('*.h5'))


@pytest.mark.parametrize('dataset,value',[('peakinfo',-999.),('peaktable',-1.)])
def test_validator_rejects_bad_indices_and_peak_metadata(tmp_path,dataset,value):
    path=tmp_path/'bad.h5'
    with ch.CanonicalHDF5Writer(path,**options('centroid',False,'float32')):pass
    with h5py.File(path,'a') as h:h[f'centroid/peakpicking/{dataset}'][0,0]=value
    with pytest.raises(ValueError):ch.validate_canonical_hdf5(path)


def test_unknown_layout_marker_is_rejected(tmp_path):
    path=tmp_path/'unknown.h5'
    with ch.CanonicalHDF5Writer(path,**options('continuous',False,'float32')):pass
    with h5py.File(path,'a') as h:h.attrs['layout_id']='unknown'
    with pytest.raises(ValueError,match='Unsupported'):ch.validate_canonical_hdf5(path)


def test_source_registry_includes_inputs_without_supporting_peaks(tmp_path):
    path=tmp_path/'sources.h5';settings=options('centroid',False,'float32')
    settings['source_image_index']=[{'image_index':5,'name':'A.meta','path':'/A.meta'},
                                    {'image_index':9,'name':'B.meta','path':'/B.meta'},
                                    {'image_index':10,'name':'C.meta','path':'/C.meta'}]
    with ch.CanonicalHDF5Writer(path,**settings):pass
    with h5py.File(path) as h:
        source=h['centroid/peakpicking/source_image']
        assert source['image_index']['image_index'].tolist()==[5,9,10]
        assert set(source['peaks'][:,2])=={5,9}


def test_mz_width_uses_stored_bounds_without_float32_subtraction(tmp_path):
    settings=options('centroid',False,'float32')
    settings['sumspectrum_mz']=np.array([.0025,1.1025,4.2025,9.3025,16.4025,25.5025,36.6025])
    path=tmp_path/'widths.h5'
    with ch.CanonicalHDF5Writer(path,**settings):pass
    with h5py.File(path) as h:
        info=h['centroid/peakpicking/peakinfo'][:]
        np.testing.assert_array_equal(info[:,3],info[:,5]-info[:,4])


@pytest.mark.parametrize('storage, historical_version', [
    ('uint32', '1.4.0'), ('uint64', '1.5.0'), ('float64', '1.5.0'),
])
def test_schema_132_and_historical_count_storage(tmp_path, storage, historical_version):
    path = tmp_path / 'counts.h5'
    settings = options('continuous', False, 'float32')
    values = np.arange(42, dtype=storage).reshape(6, 7)
    with ch.CanonicalHDF5Writer(path, intensity_dtype=storage, **settings) as writer:
        writer.write_continuous_block(1, 0, 6, values)
        writer.write_continuous_block(2, 0, 6, values)

    assert ch.validate_canonical_hdf5(path)['Common_HDF5_version'] == '1.3.2'
    with h5py.File(path, 'r+') as h5:
        assert h5.attrs['intensity_dtype'] == h5.attrs['tic_dtype'] == storage
        assert h5['continuous/layer/1/intensity'].dtype == np.dtype(storage)
        h5.attrs['Common_HDF5_version'] = historical_version

    assert ch.validate_canonical_hdf5(path)['Common_HDF5_version'] == historical_version
    with CanonicalHDF5Reader(str(path)) as reader:
        np.testing.assert_array_equal(reader.read_layer_matrix(0), values)


@pytest.mark.parametrize('marked', [False, True])
def test_legacy_131_still_validates_and_reads(tmp_path, marked):
    path=tmp_path/'legacy_131.h5'
    axis=np.array([100.,101.,102.]);data=np.array([[1.,2.,3.],[4.,5.,6.]])
    with h5py.File(path,'w') as h:
        h.attrs.update(schema_name='imaging-ms-hdf5',schema_version='1.3.1',numeric_precision='float64',
            xpixels=2,ypixels=1,layers=1,biasvoltage=0.,cropped_massrange_start=100.,cropped_massrange_end=102.,
            fov=100.,ionbeam='H2O',polarity='negative',pulselength=1.,shotsperpixel=1,
            ionoptikav3_version='3.1',peak_pick_method='none',export_complete=1)
        h.create_dataset('sumspectra/mz',data=axis)
        h.create_dataset('sumspectra/intensity',data=data.sum(0))
        h.create_dataset('continuous/mass_range/mz',data=axis)
        h.create_dataset('continuous/layer/1/intensity',data=data)
        h.create_dataset('continuous/layer/1/tic_image',data=data.sum(1).astype('float32'))
        if marked:
            h.attrs['layout_id'] = LAYOUT_ID
            h.create_dataset('continuous/layer/1/tic_spectra', data=data.sum(0))
    summary = ch.validate_canonical_hdf5(path)
    assert summary.get('layout_id') == (LAYOUT_ID if marked else None)
    np.testing.assert_array_equal(CanonicalHDF5Reader(str(path)).read_layer_matrix(0),data)


def test_cli_split_profiles_without_peak_picking_native_and_generic(synthetic_meta,tmp_path):
    import subprocess,sys
    source=synthetic_meta
    root=Path(__file__).resolve().parents[1]
    for kind in ('native','generic'):
        output=tmp_path/kind
        result=subprocess.run([sys.executable,'-B','-m','converter','convert',str(source),'-o',str(output),
            '--continuous','--no-peak-picking','--continuous-storage','individual_ranges',
            '--peak-range','0','50000','--peak-range','100000','200000','--workers','1'],
            cwd=root,capture_output=True,text=True,timeout=90)
        assert result.returncode==0,result.stdout+result.stderr
        paths=list(output.glob('*.h5'));assert len(paths)==1
        source=paths[0]
        with h5py.File(source) as h:
            assert 'centroid' not in h
            assert set(h['continuous/mass_range/range'])=={'1','2'}
            left=h['continuous/layer/1/range/1'][:];right=h['continuous/layer/1/range/2'][:]
            data=np.concatenate([left,right],axis=1)
            np.testing.assert_allclose(h['continuous/layer/1/tic_spectra'][:],data.sum(0,dtype=np.float64))
            np.testing.assert_allclose(h['continuous/layer/1/tic_image'][:],data.sum(1,dtype=np.float64),rtol=1e-6)
        ch.validate_canonical_hdf5(source)


def test_gui_continuous_storage_setting_is_available_and_collected(monkeypatch):
    import os,copy
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk requires a display.')
    import tkinter as tk
    from converter.gui import main_window
    from converter.user_settings import FACTORY_DEFAULTS
    monkeypatch.setattr(main_window,'load_user_settings',lambda:copy.deepcopy(FACTORY_DEFAULTS))
    root=tk.Tk();root.withdraw()
    try:
        app=main_window.MassSpecConverterGUI(root)
        assert app.continuous_storage.get()=='combined'
        app.continuous_storage.set('individual_ranges')
        assert app._collect_default_settings()['continuous_storage']=='individual_ranges'
    finally:root.destroy()
