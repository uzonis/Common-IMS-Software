from pathlib import Path
import threading
import numpy as np
import h5py
import pytest
from converter.canonical_hdf5 import CanonicalHDF5Writer,CanonicalHDF5Layout,build_peak_records
from converter.generic_conversion import convert_reader_to_canonical_hdf5
from converter.data_sources.factory import open_data_source
from converter.models import ConversionCancelled


@pytest.mark.parametrize('kind',['hdf5','imzml'])
@pytest.mark.parametrize('representation',['profile','centroid'])
@pytest.mark.parametrize('storage',['combined','individual_ranges'])
def test_actual_readers_stream_without_full_layer(kind,representation,storage,tmp_path,monkeypatch):
    axis=np.arange(100.,121.)
    matrix=np.arange(15*21,dtype=np.float32).reshape(15,21)+1
    if kind=='hdf5':
        source=tmp_path/'input.h5'
        profile=representation=='profile'
        indices=np.arange(len(axis),dtype=float)
        master=np.column_stack([indices,indices,indices,indices,matrix.sum(axis=0),indices])
        ranges=[dict(mass_min=float(axis[0]),mass_max=float(axis[-1]))]
        with CanonicalHDF5Writer(str(source),xpixels=3,ypixels=5,layers=1,
             continuous_mz=axis if profile else None,centroid_mz=axis if not profile else None,
             sumspectrum_mz=axis,sumspectrum_intensity=matrix.sum(axis=0),
             master_peaktable=None if profile else master,
             peak_records=None if profile else build_peak_records(master,axis,axis,[],ranges),peak_ranges=ranges,
             metadata={'source_spectrum_representation':representation},
             layout=CanonicalHDF5Layout(continuous=profile,centroid=not profile,
                 continuous_storage=storage,centroid_storage=storage),compression='gzip') as writer:
            (writer.write_continuous_block if profile else writer.write_centroid_block)(1,0,15,matrix)
    else:
        from pyimzml.ImzMLWriter import ImzMLWriter
        source=tmp_path/'input.imzML'
        with ImzMLWriter(str(source),mode='continuous',spec_type=representation) as writer:
            for i,row in enumerate(matrix): writer.addSpectrum(axis,row,(i%3+1,i//3+1,1))
    with open_data_source(str(source)) as reader:
        info=reader.info
        monkeypatch.setattr(reader,'read_layer_matrix',lambda *a,**k:pytest.fail('Full layer allocation attempted'))
        original=CanonicalHDF5Writer.write_continuous_block
        seen=[]
        def write(self,layer,start,end,block):
            assert end-start<=6
            seen.append((start,end,self.h5['continuous/layer/1/intensity'].compression)) if storage=='combined' else seen.append((start,end,'gzip'))
            original(self,layer,start,end,block)
        monkeypatch.setattr(CanonicalHDF5Writer,'write_continuous_block',write)
        table=np.array([[5,10,7,7,1,7]],dtype=float)
        outputs=convert_reader_to_canonical_hdf5(reader,str(tmp_path/'out.h5'),rows_per_block=2,image_chunk_size=6,
            peaktable=table,peak_mzs=np.array([107.]),peak_stats=[{}],
            compression='gzip',precision='float64',centroid_storage=storage,continuous_storage=storage)
    assert not list(tmp_path.glob('.hdf5_parts_*'))
    assert not list(tmp_path.glob('.v3_stage_*'))
    for output in outputs:
        with h5py.File(output) as h:
            assert h.attrs['export_complete']==1
            branch='continuous' if 'continuous' in h else 'centroid'
            layer=h[f'{branch}/layer/1']
            data=layer['range/1'] if branch=='continuous' and storage=='individual_ranges' else layer['intensity']
            assert data.compression=='gzip'
            expected=matrix if branch=='continuous' or representation=='centroid' else matrix[:,5:11].sum(axis=1)[:,None]
            np.testing.assert_array_equal(data[:],expected)
            np.testing.assert_array_equal(layer['tic_image'][:].reshape(-1),expected.sum(axis=1))
    if representation=='profile': assert len(seen)==3


def test_cancel_streaming_never_publishes_success(tmp_path):
    from converter.data_sources.base import ImagingMSReader,ImagingMSInfo
    event=threading.Event()
    class Reader(ImagingMSReader):
        def _load_info(self):
            return ImagingMSInfo(self.path,'test','profile','continuous',2,2,1,np.arange(100.,110.),np.ones(10))
        def read_layer_matrix(self,*args,**kwargs): pytest.fail('full matrix')
        def iter_layer_blocks(self,*args,**kwargs):
            yield 0,2,np.ones((2,10))
            event.set()
            yield 2,4,np.ones((2,10))
    output=tmp_path/'cancel.h5'
    with pytest.raises(ConversionCancelled):
        convert_reader_to_canonical_hdf5(Reader('test'),str(output),do_peak_picking=False,cancel_event=event)
    assert not output.exists()
    assert not (tmp_path/'cancel_continuous.h5').exists()
    failed=list(tmp_path.rglob('*.h5'));assert failed
    for path in failed:
        with h5py.File(path) as h: assert not h.attrs.get('export_complete',False)


def test_v3_workers_compress_both_branches(synthetic_meta,tmp_path):
    from tests.test_cli import call
    result=call('convert',synthetic_meta,'-o',tmp_path/'out','--continuous','--peak-picking',
                '--compress','--compression','gzip',
                '--workers','2','--v3-reader-mode','multi','--image-chunk-size','13','--gwindow','7','--d2window','7')
    assert result.returncode==0,result.stdout+result.stderr
    files=list((tmp_path/'out').glob('*.h5')); assert len(files)==2
    for path in files:
        with h5py.File(path) as h:
            assert h.attrs['export_complete']==1
            branch = h.attrs['output_content']
            assert h.attrs[f'{branch}_buffering'] == 'worker-compressed HDF5 chunks'
            assert h.attrs['v3_worker_processes'] == 2
            layer = h[f'{branch}/layer/1']
            values = layer['intensity'][:]
            np.testing.assert_array_equal(layer['tic_image'][:], values.sum(axis=1, dtype=np.uint64))
            np.testing.assert_array_equal(layer['tic_spectra'][:], values.sum(axis=0, dtype=np.uint64))
    assert not list((tmp_path/'out').glob('.v3_stage_*'))
