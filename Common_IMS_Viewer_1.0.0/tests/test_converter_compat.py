from pathlib import Path
import os,sys
import h5py
import numpy as np
import pytest
from common_ims_viewer.hdf5_data import CanonicalHDF5


def fixture(path,kind='centroid',layout='combined',precision='float32'):
    axis=np.array([100.,101.,103.,105.],dtype=precision)
    matrix=np.arange(24,dtype=precision).reshape(6,4)
    with h5py.File(path,'w') as f:
        f.attrs.update(xpixels=3,ypixels=2,layers=2,schema_version='1.3.1',export_complete=1,
                       image_width=90.,image_height=40.,centroid_baseline_processing='none')
        root=f.create_group(kind);ranges=root.create_group('mass_range');layers=root.create_group('layer')
        if layout=='combined':ranges['mz']=axis
        else:
            for key,sl in [('range10',slice(2,4)),('range2',slice(2,2)),('range1',slice(0,2))]:
                if layout=='flat':ranges[key]=axis[sl]
                else:ranges.create_group(key)['mz']=axis[sl]
        for number in (1,2):
            layer=layers.create_group(str(number));values=matrix*number
            layer['tic_image']=values.sum(axis=1).astype('f4')
            if layout=='combined':layer['intensity']=values
            else:
                for key,sl in [('range10',slice(2,4)),('range2',slice(2,2)),('range1',slice(0,2))]:
                    if layout=='flat':layer[key]=values[:,sl]
                    else:layer.create_group(key)['intensity']=values[:,sl]
        if kind=='centroid':
            table=np.column_stack([np.arange(4),np.arange(4),axis,axis,axis,np.ones(4)])
            ds=root.create_group('peakpicking').create_dataset('peaktable',data=table)
            ds.attrs['columns']=np.array(['begin_index','end_index','begin_mz','end_mz','mz','peakwidth'],dtype=h5py.string_dtype())
    return axis,matrix


@pytest.mark.parametrize('kind',['centroid','continuous'])
@pytest.mark.parametrize('layout',['combined','groups','flat'])
@pytest.mark.parametrize('precision',['float16','float32','float64'])
def test_read_converter_layouts(tmp_path,kind,layout,precision):
    path=tmp_path/'input.h5';axis,matrix=fixture(path,kind,layout,precision)
    assert CanonicalHDF5.detect_representations(path)==[kind]
    source=CanonicalHDF5(path)
    np.testing.assert_array_equal(source.mz,axis)
    assert source.pixel_size_x_um==30 and source.pixel_size_y_um==20
    for layer in (0,1):
        expected=matrix*(layer+1)
        np.testing.assert_array_equal(source._read_pixel_rows(layer,np.arange(6)),expected)
        np.testing.assert_array_equal(source.total_spectrum(layer),expected.sum(0))
        np.testing.assert_array_equal(source.tic_image(layer),expected.sum(1).reshape(2,3))
        np.testing.assert_array_equal(source.ion_image(layer,[1]),expected[:,1].reshape(2,3))
    if kind=='centroid':np.testing.assert_array_equal(source.peak_table_mz,axis)
    else:assert source.centroid_ram_bytes==0
    output=tmp_path/'crop.h5';source.export_cropped_hdf5(output,101,103)
    cropped=CanonicalHDF5(output)
    np.testing.assert_array_equal(cropped.mz,axis[1:3])
    np.testing.assert_array_equal(cropped._read_pixel_rows(0,np.arange(6)),matrix[:,1:3])
    with h5py.File(output) as f:assert f.attrs['schema_version']=='viewer_crop_1'


def test_old_combined_centroid_without_mass_range(tmp_path):
    path=tmp_path/'old.h5';axis,matrix=fixture(path)
    with h5py.File(path,'a') as f:
        f.move('centroid/mass_range/mz','centroid/mz');del f['centroid/mass_range']
    np.testing.assert_array_equal(CanonicalHDF5(path).mz,axis)


def test_stored_current_tic_is_read_without_scanning(tmp_path):
    path=tmp_path/'tic.h5';fixture(path,'continuous')
    with h5py.File(path,'a') as f:f['continuous/layer/1/tic_image'][:]=777
    np.testing.assert_array_equal(CanonicalHDF5(path).tic_vector(0),np.full(6,777))


def test_float64_crop_retains_close_masses_and_intensity(tmp_path):
    path=tmp_path/'exact.h5';fixture(path,precision='float64')
    axis=np.array([100.,100.0000001,100.0000002,101.])
    with h5py.File(path,'a') as f:
        f['centroid/mass_range/mz'][:]=axis
        f['centroid/layer/1/intensity'][:]=1.00000001
    source=CanonicalHDF5(path);out=tmp_path/'crop.h5'
    source.export_cropped_hdf5(out,axis[0],axis[2])
    result=CanonicalHDF5(out)
    np.testing.assert_array_equal(result.mz,axis[:3])
    np.testing.assert_array_equal(result._read_pixel_rows(0,np.arange(6)),np.full((6,3),1.00000001))
    with pytest.raises(ValueError,match='overwritten'):source.export_cropped_hdf5(path,100,101)


def test_incomplete_export_and_missing_range_are_rejected(tmp_path):
    path=tmp_path/'bad.h5';fixture(path,layout='groups')
    with h5py.File(path,'a') as f:del f['centroid/layer/2/range10/intensity']
    with pytest.raises(ValueError,match='Missing intensity'):CanonicalHDF5(path)
    with h5py.File(path,'a') as f:f.attrs['export_complete']=0
    with pytest.raises(ValueError,match='incomplete'):CanonicalHDF5(path)


@pytest.mark.parametrize('kind',['continuous','centroid'])
@pytest.mark.parametrize('split',[False,True])
def test_actual_converter_writer_roundtrip(tmp_path,kind,split,monkeypatch):
    converter=os.environ.get('IMS_CONVERTER_SOURCE')
    if not converter:pytest.skip('Set IMS_CONVERTER_SOURCE for integration with the converter writer.')
    sys.path.insert(0,converter)
    from v3_converter import canonical_hdf5 as ch
    axis=np.array([100.,101.,102.]);values=np.arange(18,dtype=float).reshape(6,3)
    centroid=kind=='centroid'
    table=np.array([[0,0,0,0,1,0],[1,1,1,1,1,1],[2,2,2,2,1,2]],dtype=float)
    ranges=[{'mass_min':99.,'mass_max':101.1,'range_index':0},{'mass_min':101.5,'mass_max':103.,'range_index':1}]
    records=ch.build_peak_records(table,axis,axis,peak_ranges=ranges) if centroid else None
    path=tmp_path/'from_converter.h5'
    with ch.CanonicalHDF5Writer(str(path),xpixels=3,ypixels=2,layers=1,
            sumspectrum_mz=axis,sumspectrum_intensity=values.sum(0),
            continuous_mz=None if centroid else axis,centroid_mz=axis if centroid else None,
            peak_records=records,peak_ranges=ranges,master_peaktable=table if centroid else None,
            layout=ch.CanonicalHDF5Layout(not centroid,centroid,
                centroid_storage='individual_ranges' if split else 'combined',
                continuous_storage='individual_ranges' if split else 'combined'),precision='float64',compression=None) as writer:
        if centroid:writer.write_centroid_block(1,0,6,values)
        else:writer.write_continuous_block(1,0,6,values)
    ch.validate_canonical_hdf5(path)
    source=CanonicalHDF5(path)
    np.testing.assert_array_equal(source._read_pixel_rows(0,np.arange(6)),values)
    original=h5py.Dataset.__getitem__
    def spy(dataset,key):
        if dataset.name.endswith('/intensity') or '/layer/' in dataset.name and '/range/' in dataset.name:
            raise AssertionError('Stored layer spectrum should avoid scanning intensity payload.')
        return original(dataset,key)
    monkeypatch.setattr(h5py.Dataset,'__getitem__',spy)
    np.testing.assert_array_equal(source.total_spectrum(0),values.sum(0))


def test_plugin_compressed_profile(tmp_path):
    plugin=pytest.importorskip('hdf5plugin')
    path=tmp_path/'plugin.h5';axis,matrix=fixture(path,'continuous')
    with h5py.File(path,'a') as f:
        del f['continuous/layer/1/intensity']
        f['continuous/layer/1'].create_dataset('intensity',data=matrix,**plugin.Blosc(cname='lz4',clevel=1))
    source=CanonicalHDF5(path)
    np.testing.assert_array_equal(source._read_pixel_rows(0,np.arange(6)),matrix)


def test_mixed_file_representation_selection(tmp_path):
    path=tmp_path/'mixed.h5';fixture(path,'centroid')
    profile=tmp_path/'profile.h5';fixture(profile,'continuous','groups')
    with h5py.File(path,'a') as target,h5py.File(profile) as source:source.copy('continuous',target)
    assert CanonicalHDF5.detect_representations(path)==['centroid','continuous']
    assert CanonicalHDF5(path).kind=='centroid'
    assert CanonicalHDF5(path,representation='profile').kind=='continuous'


@pytest.mark.parametrize('kind,layout',[('centroid','combined'),('continuous','groups')])
def test_gui_opens_new_schema(tmp_path,kind,layout,monkeypatch):
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk requires a display.')
    monkeypatch.setenv('IMAGING_MS_VIEWER_CONFIG',str(tmp_path/'gui.json'))
    monkeypatch.setenv('IMAGING_MS_VIEWER_DISABLE_RECOVERY','1')
    from common_ims_viewer.app import ViewerApp
    path=tmp_path/'gui.h5';axis,matrix=fixture(path,kind,layout)
    app=ViewerApp();app.withdraw()
    try:
        view=app.load_file(str(path));app.update_idletasks()
        assert view is not None and view.data.kind==kind
        np.testing.assert_array_equal(view.data.mz,axis)
        np.testing.assert_array_equal(view.data.ion_image(0,[1]),matrix[:,1].reshape(2,3))
    finally:app.destroy()


@pytest.mark.parametrize('example',['centroid_combined','centroid_split','continuous_combined','continuous_split'])
def test_gui_opens_requested_format_examples(tmp_path,example,monkeypatch):
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk requires a display.')
    path=Path(__file__).resolve().parents[1]/'FORMAT_EXAMPLES'/(example+'.h5')
    if not path.exists():pytest.skip('Format example files unavailable.')
    monkeypatch.setenv('IMAGING_MS_VIEWER_CONFIG',str(tmp_path/'requested_gui.json'))
    monkeypatch.setenv('IMAGING_MS_VIEWER_DISABLE_RECOVERY','1')
    from common_ims_viewer.app import ViewerApp
    app=ViewerApp();app.withdraw()
    try:
        view=app.load_file(str(path));app.update_idletasks()
        assert view is not None
        assert view.data.metadata['layout_id']=='imaging-ms-layer-tic-column-tables'
        assert view.data.total_spectrum(0).shape==view.data.mz.shape
        assert view.data.ion_image(0,[0]).shape==(2,3)
        if example.startswith('centroid'):
            np.testing.assert_array_equal(view.data.peak_table_mz,[101.,105.])
    finally:app.destroy()
