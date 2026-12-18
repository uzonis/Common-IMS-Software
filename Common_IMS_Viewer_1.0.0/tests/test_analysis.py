import json
import numpy as np
import pytest
from common_ims_viewer.analysis import preprocess, run_analysis, read_matrix
from common_ims_viewer import CanonicalHDF5
from test_converter_compat import fixture


@pytest.mark.parametrize('method',['Mean-centering','Standardization','Log1p + standardization','Log1p + mean-centering + L2 normalization'])
def test_preprocessing_axes_constants_and_input_unchanged(method):
    x=np.array([[1,3,0,5],[3,5,0,5],[5,9,0,5]],dtype=float);before=x.copy()
    y,transform=preprocess(x,method)
    np.testing.assert_array_equal(x,before)
    np.testing.assert_array_equal(y[:,2:],0)
    if method.endswith('L2 normalization'):np.testing.assert_allclose(np.linalg.norm(y,axis=1),1)
    else:
        np.testing.assert_allclose(y.mean(axis=0),0,atol=2e-15)
        if 'standardization' in method.lower():np.testing.assert_allclose(y[:,:2].std(axis=0),1)
    assert np.isfinite(y).all()


def test_log_pipeline_exact_order_and_zero_vectors():
    x=np.array([[0,2],[4,1],[2,9]],float)
    logged=np.log1p(x);centered=logged-logged.mean(0)
    y,_=preprocess(x,'Log1p + mean-centering + L2 normalization')
    np.testing.assert_allclose(y,centered/np.linalg.norm(centered,axis=1)[:,None])
    np.testing.assert_array_equal(preprocess(np.ones((3,4)),'Log1p + mean-centering + L2 normalization')[0],0)


@pytest.mark.parametrize('data,method',[(np.array([[np.nan]]),'None'),(np.array([[np.inf]]),'Mean-centering'),
    (np.array([[-.5]]),'Log1p'),(np.zeros((0,3)),'None'),(np.zeros(2),'None'),(np.ones((2,2)),'typo')])
def test_invalid_preprocessing(data,method):
    with pytest.raises(ValueError):preprocess(data,method)


def test_pca_finds_known_rank_two_subspace_and_variance():
    rng=np.random.default_rng(9)
    latent=rng.normal(size=(30,2));basis=np.linalg.qr(rng.normal(size=(7,2)))[0]
    x=latent@basis.T+np.arange(7)
    result=run_analysis(x,'PCA','Mean-centering',{'components':2,'seed':7})
    np.testing.assert_allclose(result['scores']@result['factors'],x-x.mean(0),atol=1e-12)
    np.testing.assert_allclose(sum(result['metadata']['explained_variance_ratio']),1)
    assert result['scores'].shape==(30,2)


def test_kmeans_separates_known_groups_and_has_centres():
    x=np.r_[np.zeros((6,3)),np.ones((6,3))*20]
    result=run_analysis(x,'k-means','None',{'clusters':2})
    assert len(set(result['labels'][:6]))==len(set(result['labels'][6:]))==1
    assert result['labels'][0]!=result['labels'][-1]
    np.testing.assert_allclose(result['metadata']['inertia'],0,atol=1e-10)
    assert result['factors'].shape==(2,3)


def test_nmf_nonnegative_factors_and_reconstruction():
    rng=np.random.default_rng(1)
    x=rng.uniform(1,3,size=(20,2))@rng.uniform(1,3,size=(2,6))
    result=run_analysis(x,'NMF','None',{'components':2,'max_iter':5000,'tol':1e-7})
    assert (result['scores']>=0).all() and (result['factors']>=0).all()
    assert np.linalg.norm(x-result['scores']@result['factors'])/np.linalg.norm(x)<1e-3


@pytest.mark.parametrize('method,pre,settings',[('NMF','Mean-centering',{}),('PCA','None',{'components':100}),
    ('k-means','None',{'clusters':30}),('PCA','None',{'components':1.5}),('PCA','None',{'seed':-1}),
    ('UMAP','None',{'neighbors':30}),('UMAP','None',{'min_dist':1.1}),('UMAP','None',{'components':20})])
def test_invalid_method_options(method,pre,settings):
    with pytest.raises(ValueError):run_analysis(np.arange(40.).reshape(10,4),method,pre,settings)


def test_real_umap_is_finite_and_preserves_row_count():
    rng=np.random.default_rng(1)
    x=rng.uniform(0,3,size=(24,5))
    result=run_analysis(x,'UMAP','Standardization',{'components':2,'neighbors':5,'seed':8})
    assert result['scores'].shape==(24,2) and np.isfinite(result['scores']).all()
    assert result['factors'].shape==(0,5)


@pytest.mark.parametrize('kind',['centroid','continuous'])
@pytest.mark.parametrize('layout',['combined','groups','flat'])
def test_read_selected_masses_pixels_across_parts(tmp_path,kind,layout):
    path=tmp_path/'source.h5';axis,matrix=fixture(path,kind,layout,'float64')
    reader=CanonicalHDF5(path,eager_centroid=False)
    assert reader.centroid_ram_bytes==0
    rows=np.array([0,2,3,5]);cols=np.array([0,2,len(axis)-1])
    values=read_matrix(reader,1,rows,cols)
    np.testing.assert_array_equal(values,(matrix*2)[np.ix_(rows,cols)])
    with pytest.raises(ValueError,match='memory'):read_matrix(reader,0,rows,cols,memory_mib=.00001)
    with pytest.raises(ValueError):read_matrix(reader,0,np.array([2,0]),cols)
