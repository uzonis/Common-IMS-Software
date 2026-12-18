import numpy as np
import pytest
from converter.alignment import (
    _compact_alignment_taps, compose_alignment_operator, apply_tap_operator,
    compile_alignment_operations, apply_compiled_alignment, prepare_linear_resampler,
    apply_prepared_resampler,
)


def test_duplicate_taps_preserve_zero_weight_nan_support():
    idx=np.array([[0,1,0,1],[1,1,1,1]])
    weights=np.array([[.5,0,.5,0],[.1,.2,.3,.4]])
    compact,wgt=_compact_alignment_taps(idx,weights)
    assert compact.shape==(2,2)
    operator={'idx':compact,'wgt':wgt,'valid':np.array([True,True])}
    result=apply_tap_operator(np.array([[7.,np.nan],[7.,8.]]),operator)
    assert np.isnan(result[0]).all()
    np.testing.assert_allclose(result[1],[7.,8.])


@pytest.mark.parametrize('count',[1,2,4,6,10])
def test_repeated_lock_mass_matches_sequential(count):
    source=np.linspace(60,3000,2001)
    target=source+.03
    data=np.random.default_rng(4).random((5,len(source)),dtype=np.float32)*1000
    ops=[{'type':'lock_mass','coeffs':[1.000012046,-.00030848]},
         {'type':'lock_mass','coeffs':[1.000001185,.00101559]}]*((count+1)//2)
    compiled=compile_alignment_operations(target,ops[:count])
    operator=compose_alignment_operator(source,target,compiled,30,1900)
    assert operator is not None
    assert operator['idx'].shape[1]<=count+3
    actual=apply_tap_operator(data,operator)
    mapping=prepare_linear_resampler(source,target)
    expected=np.stack([apply_compiled_alignment(apply_prepared_resampler(row,mapping),compiled)[30:1900] for row in data])
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-4,equal_nan=True)


@pytest.mark.parametrize('fill',['zero','copy_previous'])
def test_insert_delete_crop_with_lock_mass(fill):
    axis=np.linspace(60,1000,1001)
    data=np.random.default_rng(8).random((3,len(axis)),dtype=np.float32)
    data[0,200]=np.nan
    ops=[{'type':'lock_mass','coeffs':[1.0001,.01]},
         {'type':'insert_bins','bins':[400,401],'fill':fill},
         {'type':'delete_bins','bins':[600]},
         {'type':'lock_mass','coeffs':[.9999,-.005]}]
    compiled=compile_alignment_operations(axis,ops)
    operator=compose_alignment_operator(axis,axis,compiled,20,980)
    actual=apply_tap_operator(data,operator)
    expected=np.stack([apply_compiled_alignment(row,compiled)[20:980] for row in data])
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-7,equal_nan=True)


def test_no_op_stays_slice_fast_path():
    axis=np.arange(20.)
    assert compose_alignment_operator(axis,axis,[],2,18) is None
    axis=np.arange(1.,2049.)
    compiled=compile_alignment_operations(axis,[{'type':'lock_mass','coeffs':[.5,0.]}]*8)
    assert compose_alignment_operator(axis,axis,compiled) is None
