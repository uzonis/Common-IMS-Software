"""Testable pixel-wise analysis. No GUI imports or changes to source spectra."""
from __future__ import annotations

import warnings
import h5py
import numpy as np

PREPROCESSING = (
    'None', 'Mean-centering', 'Standardization', 'Log1p + standardization',
    'Log1p + mean-centering + L2 normalization', 'Log1p',
)
METHODS = ('PCA', 'k-means', 'UMAP', 'NMF')
INTENSITY_NORMALIZATIONS = ('None', 'TIC', 'L2')
DEFAULT_RANDOM_SEED = 42


def normalize_intensities(matrix, method='None'):
    """Normalize each non-negative spectrum over the supplied mass columns.

    Scaling by each row's maximum first avoids overflow/underflow when summing
    or squaring extreme finite intensities. Zero spectra are retained as zero.
    None preserves signed inputs for existing preprocessing/analysis workflows.
    """
    if method not in INTENSITY_NORMALIZATIONS:
        raise ValueError(f'Unknown intensity normalization: {method}')
    x = np.array(matrix, dtype=np.float64, copy=True, order='C')
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError('Analysis needs a non-empty, finite pixels × masses matrix.')
    zero_spectra = int(np.count_nonzero(~np.any(x, axis=1)))
    if method != 'None':
        if np.any(x < 0):
            raise ValueError('Intensity normalization requires non-negative intensities. '
                             'Choose None for signed data.')
        maxima = x.max(axis=1)
        x /= np.where(maxima > 0, maxima, 1)[:, None]
        divisors = (x.sum(axis=1) if method == 'TIC'
                    else np.sqrt(np.einsum('ij,ij->i', x, x)))
        x /= np.where(divisors > 0, divisors, 1)[:, None]
    return x, {'method': method, 'zero_spectra': zero_spectra,
               'scope': 'Each selected pixel; selected m/z features only',
               'target': {'None': 'unchanged', 'TIC': 'unit sum', 'L2': 'unit Euclidean norm'}[method]}


def processing_description(metadata):
    """Describe new and legacy result pipelines consistently in the GUI."""
    return (f"Intensity: {metadata.get('intensity_normalization', 'None')} → "
            f"Preprocessing: {metadata.get('preprocessing', 'None')}")


def preprocess(matrix, method):
    """Centre/scale each m/z column across pixels; L2-normalize each pixel last."""
    if method not in PREPROCESSING:
        raise ValueError(f'Unknown preprocessing method: {method}')
    x = np.array(matrix, dtype=np.float64, copy=True, order='C')
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError('Analysis needs a non-empty, finite pixels × masses matrix.')
    if method.startswith('Log1p'):
        if np.any(x < 0):
            raise ValueError('Log1p preprocessing requires non-negative intensities.')
        np.log1p(x, out=x)
    mean = np.zeros(x.shape[1]); scale = np.ones(x.shape[1])
    if method in ('Mean-centering', 'Standardization', 'Log1p + standardization',
                  'Log1p + mean-centering + L2 normalization'):
        constant = np.ptp(x, axis=0) == 0
        mean = x.mean(axis=0)
        x -= mean
        # Floating-point summation can leave a tiny residual in an exactly
        # constant column. Dividing by its tiny SD would turn it into ±1.
        x[:,constant] = 0
    if 'standardization' in method.lower():
        scale = np.sqrt(np.mean(x*x, axis=0))  # Population SD (ddof=0).
        scale[scale == 0] = 1
        x /= scale
    if method.endswith('L2 normalization'):
        norms = np.linalg.norm(x, axis=1)
        x /= np.where(norms > 0, norms, 1)[:, None]
    if not np.isfinite(x).all():
        raise ValueError('Preprocessing overflowed; check the intensity range.')
    return x, {'feature_mean': mean, 'feature_scale': scale}


def read_matrix(reader, layer, pixels, columns, *, memory_mib=1024, progress=None):
    """Read only selected columns/rows, in bounded blocks for lazy profile files."""
    pixels = np.asarray(pixels, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    if (pixels.ndim != 1 or columns.ndim != 1 or not len(pixels) or not len(columns)
            or np.any(np.diff(pixels) <= 0) or np.any(np.diff(columns) <= 0)
            or pixels[0] < 0 or pixels[-1] >= reader.n_pixels
            or columns[0] < 0 or columns[-1] >= reader.mz.size):
        raise ValueError('Pixel and mass indices must be non-empty, sorted, unique and in bounds.')
    # Conservative dense-array allowance, not a process memory quota. Solver
    # workspaces and UMAP graphs can require more; expose the estimate in the UI.
    estimated = len(pixels)*len(columns)*8*8
    if not np.isfinite(memory_mib) or memory_mib <= 0:
        raise ValueError('Working memory allowance must be positive.')
    if estimated > memory_mib*1024**2:
        raise ValueError(f'Estimated dense working memory {estimated/1024**2:.0f} MiB exceeds '
                         f'{memory_mib:g} MiB. Narrow the m/z range, use an ROI, or increase the allowance.')
    out = np.empty((len(pixels), len(columns)), dtype=np.float64)
    ram = reader._ram_matrix(layer)
    block = max(1, min(256, (8*1024**2)//max(8, len(columns)*8)))
    with h5py.File(reader.path, 'r') as handle:
        for start in range(0, len(pixels), block):
            rows = pixels[start:start+block]
            if ram is not None:
                out[start:start+len(rows)] = ram[np.ix_(rows, columns)]
            else:
                for part in reader.parts_by_layer[reader.layer_label(layer)]:
                    dest = np.flatnonzero((columns >= part.start_col) & (columns < part.stop_col))
                    if not len(dest):
                        continue
                    local = columns[dest]-part.start_col
                    ds = handle[part.path]
                    # Read contiguous row/column runs; even sparse column lists
                    # must not load the potentially huge gaps between masses.
                    col_edges=np.r_[0,np.flatnonzero(np.diff(local)!=1)+1,len(local)]
                    for a, b in zip(np.r_[0, np.flatnonzero(np.diff(rows) != 1)+1],
                                    np.r_[np.flatnonzero(np.diff(rows) != 1)+1, len(rows)]):
                        for c,d in zip(col_edges[:-1],col_edges[1:]):
                            values=ds[int(rows[a]):int(rows[b-1])+1,int(local[c]):int(local[d-1])+1]
                            out[start+a:start+b,dest[c:d]]=values
            if progress:
                progress(start+len(rows), len(pixels))
    return out


def _integer(settings, name, default, minimum, maximum):
    raw = settings.get(name, default)
    if isinstance(raw, bool) or int(raw) != float(raw):
        raise ValueError(f'{name} must be a whole number.')
    value = int(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f'{name} must be between {minimum} and {maximum}.')
    return value


def run_analysis(matrix, method, preprocessing='Mean-centering', settings=None, *,
                 intensity_normalization='None'):
    """Return scores, feature factors, and reproducibility/convergence metadata."""
    if method not in METHODS:
        raise ValueError(f'Unknown analysis method: {method}')
    settings = dict(settings or {})
    if method == 'NMF' and preprocessing not in ('None', 'Log1p'):
        raise ValueError('NMF requires non-negative data. Choose None or Log1p preprocessing; '
                         'centering/standardization creates signed values.')
    normalized, normalization_details = normalize_intensities(matrix, intensity_normalization)
    x, transform = preprocess(normalized, preprocessing)
    del normalized
    n, p = x.shape
    if n < 2:
        raise ValueError('Select at least two pixels for analysis.')
    seed = _integer(settings, 'seed', DEFAULT_RANDOM_SEED, 0, 2**32-1)
    try:
        from sklearn.decomposition import PCA, NMF
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise RuntimeError('Install analysis dependencies with: python -m pip install -r requirements-analysis.txt') from exc
    metadata = {'method': method, 'preprocessing': preprocessing, 'settings': settings,
                'intensity_normalization': intensity_normalization,
                'intensity_normalization_details': normalization_details,
                'processing_order': ['intensity_normalization', 'preprocessing', 'analysis'],
                'seed': seed, 'n_pixels': n, 'n_features': p}
    factors = np.empty((0, p)); labels = np.empty(0, dtype=np.int64)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=4):
        warnings.simplefilter('always')
        if method == 'PCA':
            k = _integer(settings, 'components', 3, 1, min(n-1, p))
            if not np.any(np.var(x, axis=0) > 0):
                raise ValueError('PCA needs variation between pixels.')
            model = PCA(n_components=k, svd_solver='randomized', random_state=seed)
            scores = model.fit_transform(x)
            factors = model.components_
            metadata['explained_variance_ratio'] = model.explained_variance_ratio_.tolist()
            metadata['model_mean'] = model.mean_.tolist()
        elif method == 'k-means':
            k = _integer(settings, 'clusters', 3, 2, n)
            iterations = _integer(settings, 'max_iter', 300, 1, 100000)
            model = KMeans(n_clusters=k, n_init=_integer(settings, 'n_init', 10, 1, 1000),
                           max_iter=iterations, random_state=seed)
            labels = model.fit_predict(x)
            # Distances are meaningful continuous maps, not ordinal labels.
            scores = model.transform(x)
            factors = model.cluster_centers_
            metadata.update(inertia=float(model.inertia_), iterations=int(model.n_iter_),n_clusters=k)
        elif method == 'NMF':
            if np.any(x < 0):
                raise ValueError('NMF requires non-negative intensities.')
            if not np.any(x > 0):
                raise ValueError('NMF needs at least one positive intensity.')
            k = _integer(settings, 'components', 3, 1, min(n, p))
            model = NMF(n_components=k, init='nndsvda', random_state=seed,
                        max_iter=_integer(settings, 'max_iter', 400, 1, 100000),
                        tol=float(settings.get('tol', 1e-4)))
            if not np.isfinite(model.tol) or model.tol <= 0:
                raise ValueError('NMF tolerance must be positive.')
            scores = model.fit_transform(x)
            factors = model.components_
            metadata.update(reconstruction_error=float(model.reconstruction_err_), iterations=int(model.n_iter_))
        else:
            if n < 4:
                raise ValueError('UMAP needs at least four selected pixels.')
            try:
                import umap
            except ImportError as exc:
                raise RuntimeError('UMAP needs umap-learn. Install requirements-analysis.txt with this Python interpreter.') from exc
            k = _integer(settings, 'components', 2, 1, min(10, n-2))
            neighbors = _integer(settings, 'neighbors', 15, 2, n-1)
            min_dist = float(settings.get('min_dist', .1))
            if not np.isfinite(min_dist) or not 0 <= min_dist <= 1:
                raise ValueError('UMAP minimum distance must be between 0 and 1.')
            metric = settings.get('metric', 'euclidean')
            if metric not in ('euclidean', 'cosine', 'manhattan'):
                raise ValueError('Unsupported UMAP metric.')
            if metric == 'cosine' and np.any(np.linalg.norm(x, axis=1) == 0):
                raise ValueError('Cosine distance is undefined for zero spectra; choose Euclidean or another preprocessing.')
            model = umap.UMAP(n_components=k, n_neighbors=neighbors, min_dist=min_dist,
                              metric=metric, random_state=seed, n_jobs=1)
            scores = model.fit_transform(x)
        metadata['warnings'] = [str(w.message) for w in caught]
    if intensity_normalization != 'None' and normalization_details['zero_spectra']:
        metadata['warnings'].append(
            f"{normalization_details['zero_spectra']} zero spectra were retained as zero "
            'during intensity normalization, before preprocessing; no pixels were excluded.')
    if not np.isfinite(scores).all() or not np.isfinite(factors).all():
        raise ValueError('The analysis produced non-finite results.')
    return {'scores': scores, 'factors': factors, 'labels': labels,
            **transform, 'metadata': metadata}
