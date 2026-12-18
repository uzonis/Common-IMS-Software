from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from converter.reader_settings import normalize_reader_mode,positive_chunk_size,pixel_chunks


@pytest.mark.parametrize('value,expected',[('Single reader','single'),('single','single'),('safe','single'),
    ('Multi reader','multi'),('multi','multi'),('experimental_parallel','multi'),('native','multi')])
def test_mode_migration(value,expected): assert normalize_reader_mode(value)==expected


@pytest.mark.parametrize('value',[0,-1,1.5,'1.5','abc',True,None])
def test_invalid_chunk_size(value):
    with pytest.raises(ValueError,match='positive whole'):positive_chunk_size(value)


def test_defaults_and_old_settings(tmp_path,monkeypatch):
    from converter import user_settings as settings
    p=tmp_path/'settings.json';monkeypatch.setattr(settings,'SETTINGS_PATH',p)
    defaults=settings.load_user_settings()
    assert defaults['v3_reader_mode']=='single' and defaults['image_chunk_size']==100
    p.write_text(json.dumps(dict(v3_region_reader_mode='experimental_parallel',image_chunk_size=0)))
    migrated=settings.load_user_settings()
    assert migrated['v3_reader_mode']=='multi' and migrated['image_chunk_size']==100


def test_wide_image_never_requires_whole_row_chunks():
    spans=list(pixel_chunks(512*512,100))
    assert spans[5]==(500,600)
    assert max(b-a for a,b in spans)==100
    assert sum(b-a for a,b in spans)==512*512
    assert spans[-1][1]-spans[-1][0]==44


def test_collect_pixels_crosses_row_boundary(monkeypatch):
    from converter import v3_streaming as stream
    calls=[]
    def collect(x0,x1,y0,y1,bins):
        calls.append((x0,x1,y0,y1))
        values=np.arange(y0*512+x0,y0*512+x1,dtype=np.float32)[:,None]
        return np.repeat(values,bins,axis=1),np.zeros(x1-x0),np.zeros(x1-x0),np.zeros(x1-x0)
    monkeypatch.setattr(stream.engine,'_WORKER_CONFIG',SimpleNamespace(xpixels=512))
    monkeypatch.setattr(stream.engine,'_WORKER_FINAL_I0',0)
    monkeypatch.setattr(stream.engine,'_WORKER_FINAL_I1',3)
    monkeypatch.setattr(stream.engine,'_WORKER_DO_PEAKS',False)
    monkeypatch.setattr(stream.engine,'_WORKER_SAVE_RAW',True)
    monkeypatch.setattr(stream.engine,'_collect_pixel_block',collect)
    start,end,data,peaks,failed,empty=stream.collect_rows((500,600))
    np.testing.assert_array_equal(data[:,0],np.arange(500,600))
    assert calls==[(500,512,0,1),(0,88,1,2)]
    assert peaks is None and failed==empty==0 and (start,end)==(500,600)


@pytest.mark.parametrize('mode,count',[('single',1),('multi',2)])
def test_actual_v3_readers_and_exact_chunks(synthetic_meta,monkeypatch,mode,count):
    from converter import v3_streaming as stream
    from converter.vendor import load_experiment_config
    from tests_staging_canonical_e2e import make_pixel_spectrum
    cfg=load_experiment_config(str(synthetic_meta))
    context=stream.mp.get_context('spawn');counts=[]
    class Context:
        def Pool(self,workers,**kwargs):
            counts.append(workers);return context.Pool(workers,**kwargs)
    monkeypatch.setattr(stream.mp,'get_context',lambda *a:Context())
    with stream.StreamingV3Reader(str(synthetic_meta),cfg.mass_axis,cfg.sumspectra,[],0,len(cfg.mass_axis),
            2,64,reader_mode=mode,image_chunk_size=13) as reader:
        chunks=list(reader.iter_layer_blocks(0))
    assert counts==[count]
    assert [(a,b) for a,b,_ in chunks]==list(pixel_chunks(64,13))
    expected=np.stack([make_pixel_spectrum(x,y) for y in range(8) for x in range(8)])
    np.testing.assert_array_equal(np.concatenate([data for a,b,data in chunks]),expected)


def test_settings_gui_has_only_new_modes(tmp_path,monkeypatch):
    import tkinter as tk
    from converter import user_settings
    from converter.gui.main_window import MassSpecConverterGUI
    monkeypatch.setattr(user_settings,'SETTINGS_PATH',tmp_path/'settings.json')
    root=tk.Tk();root.withdraw()
    try:
        app=MassSpecConverterGUI(root);root.update_idletasks()
        assert app.v3_reader_mode.get()=='Single reader'
        assert app.image_chunk_size.get()=='100'
        assert tuple(app.v3_reader_mode_box['values'])==('Single reader','Multi reader')
        assert app.v3_reader_mode_box.master.master==app.pages['settings']
        saved=app._collect_default_settings()
        assert saved['v3_reader_mode']=='single' and saved['image_chunk_size']==100
        app.v3_reader_mode.set('Multi reader');app.image_chunk_size.set('17')
        user_settings.save_user_settings(app._collect_default_settings())
        loaded=user_settings.load_user_settings()
        assert loaded['v3_reader_mode']=='multi' and loaded['image_chunk_size']==17
    finally:root.destroy()


@pytest.mark.parametrize('mode,count',[('single',1),('multi',2)])
def test_regional_modes_use_same_reader_counts(synthetic_meta,monkeypatch,mode,count):
    from converter.vendor import load_experiment_config
    from converter.region_workers import extract_spatial_peak_candidates
    cfg=load_experiment_config(str(synthetic_meta))
    # Single reader must remain single even with the old safe-mode override.
    monkeypatch.setenv('IMS_CONVERTER_SAFE_MODE_CHUNKS','1')
    _,metadata=extract_spatial_peak_candidates([str(synthetic_meta)],cfg.mass_axis,0,len(cfg.mass_axis),[[]],
        0,True,'spatial_consensus_grid',[(float(cfg.mass_axis[0]),float(cfg.mass_axis[-1]),7)],20,
        grid_size_pixels=4,workers=2,v3_region_reader_mode=mode)
    assert metadata['files'][0]['region_workers']==count
