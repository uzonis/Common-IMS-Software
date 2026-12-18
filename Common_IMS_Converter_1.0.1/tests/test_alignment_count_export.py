import csv
from types import SimpleNamespace
from threading import Lock
import numpy as np
import h5py
import pytest


def exporter(monkeypatch,path,data):
    import converter.gui.alignment_window as gui
    app=gui.SumSpectraAlignerWindow.__new__(gui.SumSpectraAlignerWindow)
    app.mass=100.125+np.arange(len(data))*.125
    app.mass_col_name='m/z';app.spectrum_names=['reference','moving']
    app.data=np.asarray(data,dtype='f8')
    app.status_var=SimpleNamespace(set=lambda value:None)
    messages=[]
    monkeypatch.setattr(gui.filedialog,'asksaveasfilename',lambda **kwargs:str(path))
    monkeypatch.setattr(gui.messagebox,'showinfo',lambda *args:messages.append(('info',args)))
    monkeypatch.setattr(gui.messagebox,'showerror',lambda *args:messages.append(('error',args)))
    return app,messages


def test_alignment_csv_rounds_unsigned_count_text_without_changing_calculation_data(tmp_path,monkeypatch):
    path=tmp_path/'sum.csv'
    data=np.array([[.49,.5],[1.5,2.5],[16777217.,4294967295.],[3.5,4.5]])
    app,messages=exporter(monkeypatch,path,data)
    before=app.data.copy();app.export_aligned_sumspectra_csv()
    with path.open(newline='',encoding='utf-8') as handle:rows=list(csv.reader(handle))
    assert rows[0]==['m/z','reference','moving']
    assert [row[1:] for row in rows[1:]]==[['0','0'],['2','2'],['16777217','4294967295'],['4','4']]
    np.testing.assert_array_equal([float(row[0]) for row in rows[1:]],app.mass)
    np.testing.assert_array_equal(app.data,before)
    assert app.data.dtype==np.dtype('float64')
    assert not any(kind=='error' for kind,_ in messages)


@pytest.mark.parametrize('value',[-.1, float(2**64)])
def test_alignment_invalid_counts_do_not_overwrite_destination(tmp_path,monkeypatch,value):
    path=tmp_path/'existing.csv';path.write_text('previous export')
    app,messages=exporter(monkeypatch,path,[[1.,value],[2.,3.]])
    app.export_aligned_sumspectra_csv()
    assert path.read_text()=='previous export'
    assert any(kind=='error' for kind,_ in messages)
    assert not any(kind=='info' and 'Exported' in args[0] for kind,args in messages)


def test_alignment_count_export_keeps_common_valid_crop(tmp_path,monkeypatch):
    path=tmp_path/'crop.csv'
    app,messages=exporter(monkeypatch,path,[[np.nan,0],[.6,1.5],[2.5,3.5],[np.nan,np.nan]])
    app.export_aligned_sumspectra_csv()
    with path.open(newline='') as handle:rows=list(csv.reader(handle))
    assert rows[1:]==[['100.25','1','2'],['100.375','2','4']]
    assert not any(kind=='error' for kind,_ in messages)


def test_alignment_csv_and_hdf5_sums_use_identical_count_policy(tmp_path,monkeypatch):
    from converter.canonical_hdf5 import CanonicalHDF5Writer,CanonicalHDF5Layout
    path=tmp_path/'sums.csv'
    app,_=exporter(monkeypatch,path,[[.6,1.5],[2.5,3.5],[16777217.,4294967295.]])
    app.export_aligned_sumspectra_csv()
    with path.open(newline='') as handle:rows=list(csv.reader(handle))[1:]
    for col in range(2):
        output=tmp_path/f'{col}.h5'
        with CanonicalHDF5Writer(output,xpixels=1,ypixels=1,layers=1,
            continuous_mz=app.mass,centroid_mz=None,sumspectrum_mz=app.mass,
            sumspectrum_intensity=app.data[:,col],peak_records=None,peak_ranges=[],
            layout=CanonicalHDF5Layout(True,False),precision='float32',intensity_dtype='uint64'):pass
        with h5py.File(output) as h:
            assert h['sumspectra/intensity'].dtype == np.uint64
            assert h['sumspectra/mz'].dtype == np.float32
            np.testing.assert_array_equal(h['sumspectra/intensity'][:],[int(row[col+1]) for row in rows])


@pytest.mark.parametrize('mode',['row','rectangle'])
@pytest.mark.parametrize('bad_tic',[False,True])
def test_private_staging_workers_use_checked_counts(tmp_path,monkeypatch,mode,bad_tic):
    import converter.conversion as engine
    path=tmp_path/'stage.h5'
    profile=engine.continuous_intensity_path(engine.STAGING_LAYER)
    centroid=engine.centroid_intensity_path(engine.STAGING_LAYER)
    tic=f'{engine.ENGINE_GROUP}/vendor_tic_image'
    with h5py.File(path,'w') as h:
        h.create_dataset(profile,shape=(2,3),dtype='u4')
        h.create_dataset(centroid,shape=(2,1),dtype='u4')
        h.create_dataset(tic,shape=(2,),dtype='u4')
        for name in ['failed_pixel_mask','empty_pixel_mask']:
            h.create_dataset(f'{engine.ENGINE_GROUP}/quality/{name}',shape=(2,),dtype='u1')
    for name,value in dict(_WORKER_CONFIG=SimpleNamespace(xpixels=2,ypixels=1),
        _WORKER_H5_PATH=str(path),_WORKER_LOCK=Lock(),_WORKER_MASTER_PEAKS=np.array([[0.,2.]]),
        _WORKER_DO_PEAKS=True,_WORKER_SAVE_RAW=True,_WORKER_SAVE_PEAKS=True,
        _WORKER_BASELINE_MASK=None,_WORKER_CANCEL_EVENT=None,_WORKER_FINAL_I0=0,_WORKER_FINAL_I1=3).items():
        monkeypatch.setattr(engine,name,value)
    data=np.array([[.6,.6,.6],[16777217.,0.,0.]])
    tics=np.array([4294967296. if bad_tic else .6,2.5])
    monkeypatch.setattr(engine,'_collect_pixel_block',lambda *args:(data,tics,np.zeros(2,'u1'),np.zeros(2,'u1')))
    work=(lambda:engine.worker_process_row_block((0,1))) if mode=='row' else (lambda:engine.worker_process_rect_block((0,1,0,2)))
    if bad_tic:
        with pytest.raises(ValueError,match='uint32 maximum'):work()
    else:work()
    with h5py.File(path) as h:
        if bad_tic:
            assert np.all(h[profile][:]==0)
        else:
            np.testing.assert_array_equal(h[profile][:],[[1,1,1],[16777217,0,0]])
            np.testing.assert_array_equal(h[centroid][:],[[2],[16777217]])
            np.testing.assert_array_equal(h[tic][:],[1,2])
