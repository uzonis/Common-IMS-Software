import numpy as np
from converter import conversion

def test_full_source_size_bounds_batches_and_preserves_raster_order(monkeypatch):
    calls=[]
    class Source:
        bins=1_000_000
        def pixel_index(self,x,y,z):return 39-x
        def read_spectra_batch(self,xs,ys,z):
            calls.append(list(xs))
            return [np.full(3,x,dtype=np.uint64) for x in xs]
        def GetIntensity(self,*args):return 1.
    monkeypatch.setattr(conversion,'_WORKER_EXP',Source())
    monkeypatch.setattr(conversion,'_WORKER_CONFIG',conversion.WorkerConfig(layer_index=0, layer_int32=0, i0=0, i1=3, xpixels=40, ypixels=1, chunk_h=1, chunk_w=40, Int32=int))
    monkeypatch.setattr(conversion,'_WORKER_CANCEL_EVENT',None)
    monkeypatch.setattr(conversion,'_WORKER_FUSED_OP',None)
    monkeypatch.setattr(conversion,'_align_source_window',lambda source:source)
    result=conversion._collect_pixel_block(0,40,0,1,3)
    assert max(map(len,calls))<=8 and len(calls)==5
    assert calls[0][0]==39 and calls[-1][-1]==0
    np.testing.assert_array_equal(result[0],np.repeat(np.arange(40)[:,None],3,axis=1))
    assert result[2].sum()==0
