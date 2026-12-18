from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from converter import native_alignment as native
from converter.alignment import apply_tap_operator


def example(dtype=np.float32,weight_dtype=np.float64):
    rng=np.random.default_rng(12)
    values=rng.random((5,101)).astype(dtype)
    values[0,17]=np.nan
    idx=rng.integers(0,101,(80,7),dtype=np.int64)
    weights=rng.random(idx.shape).astype(weight_dtype)
    weights[0]=0;idx[0,0]=17
    valid=np.ones(80,dtype=bool);valid[-2:]=False
    return values,dict(idx=idx,wgt=weights,valid=valid)


def require_native():
    if native._ALIGN is None:pytest.skip('Native alignment kernel unavailable.')


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('weight_dtype',[np.float32,np.float64])
def test_native_matches_numpy_product_and_accumulator_precision(dtype,weight_dtype):
    require_native()
    values,op=example(dtype,weight_dtype)
    np.testing.assert_array_equal(apply_tap_operator(values,op,backend='native'),
                                  apply_tap_operator(values,op,backend='numpy'))


def test_native_handles_strided_and_misaligned_input():
    require_native()
    values,op=example()
    buffer=bytearray(values.nbytes+1)
    unaligned=np.ndarray(values.shape,dtype=values.dtype,buffer=buffer,offset=1)
    unaligned[:]=values
    for data in (unaligned,values[::-1],np.asfortranarray(values)):
        np.testing.assert_array_equal(apply_tap_operator(data,op,backend='native'),apply_tap_operator(data,op,backend='numpy'))


def test_native_is_thread_safe():
    require_native()
    values,op=example()
    expected=apply_tap_operator(values,op,backend='numpy')
    with ThreadPoolExecutor(8) as pool:
        for result in pool.map(lambda _:apply_tap_operator(values,op,backend='native'),range(32)):
            np.testing.assert_array_equal(result,expected)


def test_missing_library_falls_back_and_forced_native_reports_error(monkeypatch):
    values,op=example()
    expected=apply_tap_operator(values,op,backend='numpy')
    monkeypatch.setattr(native,'_ALIGN',None)
    np.testing.assert_array_equal(apply_tap_operator(values,op,backend='auto'),expected)
    with pytest.raises(RuntimeError,match='unavailable'):apply_tap_operator(values,op,backend='native')


def test_environment_can_force_numpy(monkeypatch):
    from types import SimpleNamespace
    values,op=example()
    monkeypatch.setenv('IMS_CONVERTER_ALIGNMENT_BACKEND','numpy')
    def forbidden(*args):raise AssertionError('Native function must not run.')
    monkeypatch.setattr(native,'_ALIGN',forbidden)
    monkeypatch.setattr(native,'_NATIVE',SimpleNamespace(_name='test-library'))
    np.testing.assert_array_equal(apply_tap_operator(values,op),apply_tap_operator(values,op,backend='numpy'))
    assert native.alignment_status()['backend']=='NumPy'


@pytest.mark.parametrize('index',[-1,101,2**62])
def test_bad_indices_are_rejected(index):
    require_native()
    values,op=example();op['idx'][0,0]=index
    with pytest.raises(ValueError,match='rejected'):apply_tap_operator(values,op,backend='native')


def test_bad_shapes_are_rejected():
    require_native()
    values,op=example();op['valid']=np.ones(2,dtype=bool)
    with pytest.raises(ValueError,match='shapes'):apply_tap_operator(values,op,backend='native')


def test_empty_blocks_and_empty_output():
    require_native()
    values,op=example()
    assert apply_tap_operator(values[:0],op,backend='native').shape==(0,80)
    op={key:array[:0] for key,array in op.items()}
    assert apply_tap_operator(values,op,backend='native').shape==(5,0)


def test_abi_checks_arguments_and_size_before_dereferencing():
    require_native()
    assert native._ALIGN(None,1,10,None,None,None,1,2,32,64,None)==-1
    assert native._ALIGN(None,2**62,10,None,None,None,1,2,32,64,None)==-3


def test_unsupported_dtype_keeps_numpy_fallback():
    values,op=example();values=np.nan_to_num(values).astype(np.int32)
    np.testing.assert_array_equal(apply_tap_operator(values,op,backend='auto'),apply_tap_operator(values,op,backend='numpy'))
