from pathlib import Path
import hashlib
import os
import subprocess
import sys
import threading
import time
import h5py
import numpy as np
import pytest
from common_ims_viewer import CanonicalHDF5
from common_ims_viewer.spatial_crop import SpatialCropCancelled
from test_converter_compat import fixture


@pytest.mark.parametrize('kind',['centroid','continuous'])
@pytest.mark.parametrize('layout',['combined','groups','flat'])
@pytest.mark.parametrize('precision',['float16','float32','float64'])
def test_spatial_crop_all_masses_layers_and_layout(tmp_path,kind,layout,precision):
    path=tmp_path/'source.h5';axis,matrix=fixture(path,kind,layout,precision)
    digest=hashlib.sha256(path.read_bytes()).digest()
    source=CanonicalHDF5(path);out=tmp_path/'crop.h5'
    source.export_spatial_crop(out,1,1,3,2)
    crop=CanonicalHDF5(out)
    assert (crop.xpixels,crop.ypixels)==(2,1)
    assert crop.layers==source.layers
    np.testing.assert_array_equal(crop.mz,axis)
    for layer in (0,1):
        expected=matrix[[4,5]]*(layer+1)
        np.testing.assert_array_equal(crop._read_pixel_rows(layer,np.arange(2)),expected)
        np.testing.assert_array_equal(crop.total_spectrum(layer),expected.sum(0))
        np.testing.assert_array_equal(crop.tic_vector(layer),expected.sum(1))
    assert crop.pixel_size_x_um==source.pixel_size_x_um
    assert crop.image_width_um==60 and crop.image_height_um==20
    with h5py.File(out) as f,h5py.File(path) as original:
        assert f.attrs['schema_version']==original.attrs['schema_version']
        assert f.attrs['export_complete']==1
        np.testing.assert_array_equal(f[f'spatial_crop_history/1/{kind}/intensity'][:],matrix[[4,5]].sum(0)*3)
        assert f[crop.parts_by_layer['1'][0].path].dtype==np.dtype(precision)
        if kind=='centroid':np.testing.assert_array_equal(f['centroid/peakpicking/peaktable'][:],original['centroid/peakpicking/peaktable'][:])
    assert hashlib.sha256(path.read_bytes()).digest()==digest


@pytest.mark.parametrize('name',['centroid_combined','centroid_split','continuous_combined','continuous_split'])
def test_latest_converter_layout_and_validator(tmp_path,name):
    root=Path(__file__).resolve().parents[1]
    path=root/'FORMAT_EXAMPLES'/(name+'.h5')
    source=CanonicalHDF5(path);out=tmp_path/'crop.h5'
    source.export_spatial_crop(out,1,0,3,1)
    crop=CanonicalHDF5(out)
    np.testing.assert_array_equal(crop._read_pixel_rows(0,np.arange(2)),source._read_pixel_rows(0,np.array([1,2])))
    assert crop.metadata['layout_id']=='imaging-ms-layer-tic-column-tables'
    converter=os.environ.get('IMS_CONVERTER_NEW_SOURCE')
    if not converter:pytest.skip('Set IMS_CONVERTER_NEW_SOURCE for the revised format validator.')
    script='import sys; sys.path.insert(0,sys.argv[1]); from v3_converter.canonical_hdf5 import validate_canonical_hdf5; validate_canonical_hdf5(sys.argv[2])'
    result=subprocess.run([sys.executable,'-B','-c',script,converter,str(out)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr


def test_both_representations_and_hard_links_are_cropped(tmp_path):
    path=tmp_path/'both.h5';fixture(path,'centroid');profile=tmp_path/'profile.h5';fixture(profile,'continuous')
    with h5py.File(path,'a') as f,h5py.File(profile) as raw:
        raw.copy('continuous',f);f['profile_alias']=f['continuous/layer/1/intensity']
        f['continuous/layer/notes']=np.bytes_('Layer metadata')
    source=CanonicalHDF5(path);out=tmp_path/'crop.h5';source.export_spatial_crop(out,0,0,2,2)
    assert CanonicalHDF5.detect_representations(out)==['centroid','continuous']
    with h5py.File(out) as f:assert f['profile_alias'].id==f['continuous/layer/1/intensity'].id and f['profile_alias'].shape==(4,4)
    assert CanonicalHDF5(out,representation='profile').n_pixels==4


def test_cancel_and_failure_preserve_existing_destination(tmp_path):
    path=tmp_path/'source.h5';fixture(path);source=CanonicalHDF5(path)
    destination=tmp_path/'existing.h5';destination.write_bytes(b'existing output')
    event=threading.Event()
    with pytest.raises(SpatialCropCancelled):
        source.export_spatial_crop(destination,0,0,2,2,overwrite=True,cancel_event=event,progress=lambda *args:event.set())
    assert destination.read_bytes()==b'existing output'
    def fail(*args):raise RuntimeError('injected write failure')
    with pytest.raises(RuntimeError,match='injected'):
        source.export_spatial_crop(destination,0,0,2,2,overwrite=True,progress=fail)
    assert destination.read_bytes()==b'existing output'
    assert not list(tmp_path.glob('.*partial.h5'))
    with pytest.raises(FileExistsError):source.export_spatial_crop(destination,0,0,1,1)
    with pytest.raises(ValueError,match='source file'):source.export_spatial_crop(path,0,0,1,1,overwrite=True)


@pytest.mark.parametrize('bounds',[(-1,0,1,1),(0,0,4,1),(0,0,0,1),(1,1,0,2),(.5,0,1,1),(True,0,1,1)])
def test_invalid_rectangle_never_creates_output(tmp_path,bounds):
    path=tmp_path/'source.h5';fixture(path);out=tmp_path/'invalid.h5'
    with pytest.raises(ValueError):CanonicalHDF5(path).export_spatial_crop(out,*bounds)
    assert not out.exists()


def test_nested_crop_tracks_origin(tmp_path):
    path=tmp_path/'source.h5';fixture(path)
    a=tmp_path/'a.h5';b=tmp_path/'b.h5'
    CanonicalHDF5(path).export_spatial_crop(a,1,0,3,2)
    CanonicalHDF5(a).export_spatial_crop(b,0,1,1,2)
    with h5py.File(b) as f:
        np.testing.assert_array_equal(f.attrs['spatial_crop_origin_source_pixel_xy'],[1,1])
        assert len(f['spatial_crop_history'])==2


def test_large_tiles_and_float64_bits_are_preserved(tmp_path):
    path=tmp_path/'wide.h5';out=tmp_path/'crop.h5'
    axis=np.linspace(100,1000,5001,dtype=np.float64)
    data=np.arange(17*9*len(axis),dtype=np.float64).reshape(17*9,-1)+1e-7
    with h5py.File(path,'w') as f:
        f.attrs.update(xpixels=17,ypixels=9,layers=2,export_complete=1,image_width=340.,image_height=90.)
        f['continuous/mass_range/mz']=axis
        for layer in (1,2):f.create_dataset(f'continuous/layer/{layer}/intensity',data=data*layer,chunks=(16,1024),compression='gzip',shuffle=True)
    source=CanonicalHDF5(path);source.export_spatial_crop(out,2,1,16,8)
    crop=CanonicalHDF5(out);indices=(np.arange(1,8)[:,None]*17+np.arange(2,16)).ravel()
    assert (crop.xpixels,crop.ypixels)==(14,7)
    for layer in (0,1):
        expected=data[indices]*(layer+1)
        np.testing.assert_array_equal(crop._read_pixel_rows(layer,np.arange(98)),expected)
        np.testing.assert_allclose(crop.total_spectrum(layer),expected.sum(0),rtol=1e-12)


def test_legacy_v3_both_representations(tmp_path):
    path=tmp_path/'old.h5';values=np.arange(30,dtype='f4').reshape(6,5)
    with h5py.File(path,'w') as f:
        f.attrs.update(xpixels=3,ypixels=2,export_complete=1,FoV=300.)
        f['mass']=np.arange(5.)+100;f['spectra']=values;f['SumSpectra']=values.sum(0)
        f['exported_tic_image']=values.sum(1);f['master/mzs']=np.arange(2.)+101;f['peaks/intensities']=values[:,:2]
    out=tmp_path/'crop.h5';CanonicalHDF5(path).export_spatial_crop(out,1,1,3,2)
    crop=CanonicalHDF5(out,representation='profile')
    np.testing.assert_array_equal(crop._read_pixel_rows(0,np.arange(2)),values[[4,5]])
    np.testing.assert_array_equal(crop.tic_vector(0),values[[4,5]].sum(1))
    with h5py.File(out) as f:np.testing.assert_array_equal(f['SumSpectra'][:],values[[4,5]].sum(0))


def test_gui_preview_and_background_export(tmp_path,monkeypatch):
    if os.name!='nt' and not os.environ.get('DISPLAY'):pytest.skip('Tk requires display.')
    from common_ims_viewer.app import ViewerApp
    from common_ims_viewer import spatial_crop_ui
    path=tmp_path/'source.h5';axis,matrix=fixture(path);out=tmp_path/'gui_crop.h5'
    monkeypatch.setenv('IMAGING_MS_VIEWER_CONFIG',str(tmp_path/'settings.json'))
    monkeypatch.setenv('IMAGING_MS_VIEWER_DISABLE_RECOVERY','1')
    messages=[]
    monkeypatch.setattr(spatial_crop_ui.filedialog,'asksaveasfilename',lambda **kwargs:str(out))
    monkeypatch.setattr(spatial_crop_ui.messagebox,'showinfo',lambda *args:messages.append(args))
    monkeypatch.setattr(spatial_crop_ui.messagebox,'showerror',lambda *args:pytest.fail(str(args)))
    app=ViewerApp();app.withdraw()
    try:
        view=app.load_file(str(path));app.update_idletasks();view.open_spatial_crop_dialog()
        view.ax_img.set_xlim(.5,2.5);view.ax_img.set_ylim(1.5,.5);view.spatial_crop_from_view()
        assert [v.get() for v in view.spatial_crop_vars]==['1','2','1','1']
        assert view._spatial_crop_artist.get_width()==2
        view.export_spatial_cropped_hdf5();deadline=time.monotonic()+15
        while view._spatial_crop_running and time.monotonic()<deadline:app.update();time.sleep(.01)
        assert not view._spatial_crop_running and out.exists() and messages
        status=view.status_var.get();view.cancel_spatial_crop()
        assert view.status_var.get()==status
        cropped=CanonicalHDF5(out)
        with h5py.File(out) as handle:assert handle['spatial_crop_history/1'].attrs['software'].endswith('1.0.0')
        np.testing.assert_array_equal(cropped._read_pixel_rows(0,np.arange(2)),matrix[[4,5]])
        # The older mass-range export error handler must never delete an input
        # after the backend correctly rejects using it as the destination.
        before=hashlib.sha256(path.read_bytes()).digest();errors=[]
        monkeypatch.setattr(spatial_crop_ui.filedialog,'asksaveasfilename',lambda **kwargs:str(path))
        monkeypatch.setattr(spatial_crop_ui.messagebox,'showerror',lambda *args:errors.append(args))
        view.export_cropped_hdf5()
        assert errors and hashlib.sha256(path.read_bytes()).digest()==before
    finally:app.destroy()
