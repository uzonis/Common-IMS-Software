import os, tempfile, importlib.util
import numpy as np, h5py
spec=importlib.util.spec_from_file_location('viewer',str(__import__('pathlib').Path(__file__).with_name('run_viewer.py')))
v=importlib.util.module_from_spec(spec); import sys; sys.modules['viewer']=v; spec.loader.exec_module(v)

def make_cont(path):
    with h5py.File(path,'w') as f:
        f.attrs['xpixels']=3; f.attrs['ypixels']=2; f.attrs['layers']=1; f.attrs['export_complete']=1; f.attrs['polarity']='positive'; f.attrs['provenance']='{"a":1}'
        g=f.create_group('continuous'); mz=np.linspace(100,104,5,dtype='f4'); g['mz']=mz
        l=g.create_group('layer').create_group('1'); a=np.arange(30,dtype='f4').reshape(6,5); l['intensity']=a
        tg=g.create_group('tic_image').create_group('layer'); tg['1']=a.sum(1)

def make_cent(path, split=False):
    with h5py.File(path,'w') as f:
        f.attrs['xpixels']=2; f.attrs['ypixels']=2; f.attrs['layers']=1; f.attrs['export_complete']=1
        g=f.create_group('centroid'); lr=g.create_group('layer'); L=lr.create_group('1')
        a=np.arange(16,dtype='f4').reshape(4,4)
        if not split:
            g['mz']=np.array([100,101,103,105],dtype='f4');L['intensity']=a
        else:
            mr=g.create_group('mass_range');
            mr.create_group('1')['mz']=np.array([100,101],dtype='f4');mr.create_group('2')['mz']=np.array([103,105],dtype='f4')
            lm=L.create_group('mass_range');lm.create_group('1')['intensity']=a[:,:2];lm.create_group('2')['intensity']=a[:,2:]
        tg=g.create_group('tic_image').create_group('layer');tg['1']=a.sum(1)

with tempfile.TemporaryDirectory() as d:
    for name, maker in [('c.h5',make_cont),('x.h5',lambda p:make_cent(p,False)),('s.h5',lambda p:make_cent(p,True))]:
        p=os.path.join(d,name); maker(p); r=v.CanonicalHDF5(p)
        if r.kind == 'centroid':
            assert '1' in r._centroid_ram
            assert r._centroid_ram['1'].shape == (r.n_pixels, r.mz.size)
            assert np.array_equal(r._centroid_ram['1'], np.arange(16,dtype='f4').reshape(4,4))
            assert r.centroid_ram_bytes == r._centroid_ram['1'].nbytes
        else:
            assert not r._centroid_ram
            assert r.centroid_ram_bytes == 0
        assert r.total_spectrum(0).size==r.mz.size
        assert r.ion_image(0,[0]).shape==(r.ypixels,r.xpixels)
        assert r.spectrum_for_pixels(0,[0,1]).size==r.mz.size
        assert r.normalization_vector(0,'TIC').size==r.n_pixels
        nts=r.normalized_total_spectrum(0,'TIC')
        assert nts.size==r.mz.size and np.all(np.isfinite(nts))
        rows=r._read_pixel_rows(0,np.arange(r.n_pixels))
        dnom=r.normalization_vector(0,'TIC')
        expected=np.divide(rows,dnom[:,None],out=np.zeros_like(rows),where=dnom[:,None]>0).sum(axis=0)
        assert np.allclose(nts,expected)
        assert r.peak_indices(0).ndim==1
        out=os.path.join(d,name+'.crop.h5');r.export_cropped_hdf5(out,float(r.mz[1]),float(r.mz[-2]))
        rr=v.CanonicalHDF5(out); assert rr.mz[0]>=r.mz[1] and rr.mz[-1]<=r.mz[-2]
        print(name,r.kind,r.mz.size,'->',rr.mz.size)
print('OK')
