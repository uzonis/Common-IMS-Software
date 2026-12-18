import numpy as np
import pytest

from common_ims_viewer.analysis import normalize_intensities, preprocess, run_analysis


@pytest.mark.parametrize('method', ['None', 'TIC', 'L2'])
def test_normalization_per_spectrum_and_input_preserved(method):
    x = np.array([[3, 4, 0], [30, 40, 0], [0, 0, 0]], dtype=np.int64)
    before = x.copy()
    actual, details = normalize_intensities(x, method)
    expected = {'None': x, 'TIC': [[3/7, 4/7, 0], [3/7, 4/7, 0], [0, 0, 0]],
                'L2': [[.6, .8, 0], [.6, .8, 0], [0, 0, 0]]}[method]
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(x, before)
    assert not np.shares_memory(actual, x) and actual.dtype == np.float64
    assert details['method'] == method and details['zero_spectra'] == 1


@pytest.mark.parametrize('method', ['TIC', 'L2'])
def test_extreme_finite_counts_do_not_overflow_or_underflow(method):
    tiny = np.nextafter(0., 1.)
    x = np.array([[1e308, 1e308], [tiny, tiny], [0, 0]])
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        actual, _ = normalize_intensities(x, method)
    value = .5 if method == 'TIC' else 1/np.sqrt(2)
    np.testing.assert_allclose(actual, [[value, value], [value, value], [0, 0]])


@pytest.mark.parametrize('method', ['None', 'TIC', 'L2'])
@pytest.mark.parametrize('matrix', [np.array([1, 2]), np.empty((0, 2)),
                                 np.array([[np.nan]]), np.array([[np.inf]])])
def test_invalid_intensity_matrix(matrix, method):
    with pytest.raises(ValueError, match='finite'):
        normalize_intensities(matrix, method)


@pytest.mark.parametrize('method', ['TIC', 'L2'])
def test_signed_data_requires_no_intensity_normalization(method):
    x = np.array([[-1., 2.], [2., -1.]])
    with pytest.raises(ValueError, match='non-negative'):
        normalize_intensities(x, method)
    np.testing.assert_array_equal(normalize_intensities(x, 'None')[0], x)


def test_unknown_normalization_is_rejected():
    with pytest.raises(ValueError, match='Unknown intensity normalization'):
        normalize_intensities([[1, 2]], 'typo')


@pytest.mark.parametrize('normalization', ['TIC', 'L2'])
@pytest.mark.parametrize('preprocessing', [
    'None', 'Mean-centering', 'Standardization', 'Log1p + standardization',
    'Log1p + mean-centering + L2 normalization', 'Log1p'])
def test_normalization_precedes_every_existing_preprocessing(normalization, preprocessing):
    x = np.array([[1, 3, 8], [12, 6, 1], [8, 1, 2], [3, 2, 15]], float)
    denominator = (x.sum(1) if normalization == 'TIC' else np.sqrt((x*x).sum(1)))
    expected, _ = preprocess(x/denominator[:, None], preprocessing)
    result = run_analysis(x, 'PCA', preprocessing, {'components': 3},
                          intensity_normalization=normalization)
    # Full PCA reconstruction independently exposes the matrix reaching the solver.
    np.testing.assert_allclose(result['scores'] @ result['factors'] +
                               result['metadata']['model_mean'], expected, atol=1e-14)
    assert result['metadata']['processing_order'] == [
        'intensity_normalization', 'preprocessing', 'analysis']


def test_none_retains_previous_signed_pca_behavior():
    x = np.array([[-5., 2.], [3., -1.], [4., 8.]])
    original = run_analysis(x, 'PCA', 'Mean-centering', {'components': 2})
    explicit = run_analysis(x, 'PCA', 'Mean-centering', {'components': 2},
                            intensity_normalization='None')
    np.testing.assert_array_equal(original['scores'], explicit['scores'])
    np.testing.assert_allclose(original['scores'] @ original['factors'], x-x.mean(0), atol=1e-14)


@pytest.mark.parametrize('normalization', ['TIC', 'L2'])
def test_kmeans_groups_composition_despite_pixel_brightness(normalization):
    x = np.array([[3, 0], [300, 0], [0, 4], [0, 400]], float)
    result = run_analysis(x, 'k-means', 'None', {'clusters': 2},
                          intensity_normalization=normalization)
    labels = result['labels']
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]


@pytest.mark.parametrize('normalization', ['TIC', 'L2'])
def test_nmf_supports_intensity_normalization_without_signed_preprocessing(normalization):
    x = np.array([[3, 4, 0], [6, 8, 0], [9, 12, 0]], float)
    result = run_analysis(x, 'NMF', 'None', {'components': 1, 'max_iter': 1000},
                          intensity_normalization=normalization)
    expected = np.tile([3/7, 4/7, 0] if normalization == 'TIC' else [.6, .8, 0], (3, 1))
    np.testing.assert_allclose(result['scores'] @ result['factors'], expected, atol=1e-8)
    assert result['metadata']['intensity_normalization'] == normalization


def test_umap_accepts_normalization_before_standardization():
    x = np.random.default_rng(47).uniform(.1, 10, (16, 4))
    result = run_analysis(x, 'UMAP', 'Standardization', {'neighbors': 3, 'components': 2},
                          intensity_normalization='TIC')
    assert result['scores'].shape == (16, 2) and np.isfinite(result['scores']).all()
    assert result['metadata']['intensity_normalization'] == 'TIC'


@pytest.mark.parametrize('normalization', ['TIC', 'L2'])
def test_zero_spectra_are_retained_and_reported(normalization):
    x = np.array([[0, 0], [3, 4], [30, 40]], float)
    result = run_analysis(x, 'k-means', 'None', {'clusters': 2},
                          intensity_normalization=normalization)
    assert len(result['labels']) == len(x)
    assert result['metadata']['intensity_normalization_details']['zero_spectra'] == 1
    assert any('1 zero spectra' in warning for warning in result['metadata']['warnings'])
