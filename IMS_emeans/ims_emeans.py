"""Viewer-independent IMS segmentation using Meta FAIR's Faiss e-means.
Reference: https://e-means.github.io/ ; arXiv:2611.09501.
Input cube axes are (y, x, mass). No spatial smoothing is performed.
"""
import numpy as np

from ims_preprocessing import (
    DEFAULT_NORMALIZATION, LEGACY_TRANSFORMS, processing_options, training_matrix,
)


def _train(x, k, epochs, seed, device):
    try:
        import torch
        from faiss.contrib.e_means import Emeans
    except ImportError as exc:
        raise ImportError('Install PyTorch and a Faiss build exposing faiss.contrib.e_means (e.g. 1.16.1).') from exc
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.startswith('cuda') else []):
        torch.manual_seed(seed)
        model = Emeans(x.shape[1], k, nepochs=epochs)
        centers, _ = model.train(torch.as_tensor(x, device=device))
    return centers.detach().cpu().numpy() if torch.is_tensor(centers) else np.asarray(centers)


def segment(cube, mass, *, n_clusters=6, epochs=5, normalization=DEFAULT_NORMALIZATION,
            preprocessing=None, transform=None, roi=None, seed=42, device='auto', block_size=2048):
    """Return 1-based cluster labels (0 excluded), mean raw spectra and diagnostics.
    TIC is the sum of supplied features, not necessarily full-spectrum TIC.
    Clustering uses transformed intensities; reported spectra remain raw.
    """
    cube = np.asarray(cube)
    mass = np.asarray(mass, dtype=np.float64)
    if cube.ndim != 3 or mass.ndim != 1 or cube.shape[-1] != mass.size or not mass.size:
        raise ValueError('Expected cube (y,x,mass) and matching 1D mass axis')
    if not np.isfinite(mass).all():
        raise ValueError('Mass axis must be finite')
    if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (n_clusters, epochs, block_size)):
        raise ValueError('Clusters, epochs and block_size must be positive integers')
    normalization, preprocessing = processing_options(normalization, preprocessing, transform)
    nonnegative = normalization != 'None' or preprocessing == 'Square root' or preprocessing.startswith('Log1p')
    h, w, d = cube.shape
    raw = cube.reshape(-1, d)
    valid = np.ones(h*w, dtype=bool)
    if roi is not None:
        roi = np.asarray(roi, dtype=bool)
        if roi.shape != (h,w):
            raise ValueError('ROI shape must match image')
        valid &= roi.ravel()
    for i in range(0, len(raw), block_size):
        b = raw[i:i+block_size]
        usable = np.isfinite(b).all(axis=1) & np.any(b != 0, axis=1)
        if nonnegative:
            usable &= (b >= 0).all(axis=1)
        valid[i:i+len(b)] &= usable
    idx = np.flatnonzero(valid)
    if len(idx) < n_clusters:
        raise ValueError('Fewer valid pixels than clusters')
    x = training_matrix(raw, idx, normalization, preprocessing, block_size)
    centers = np.asarray(_train(x, n_clusters, epochs, seed, device), dtype=np.float32)
    if centers.shape != (n_clusters,d) or not np.isfinite(centers).all():
        raise RuntimeError('Invalid centroids returned by Faiss')
    labels = np.zeros(h*w, dtype=np.int32)
    counts = np.zeros(n_clusters, dtype=np.int64)
    sums = np.zeros((n_clusters,d), dtype=np.float64)
    sse = 0.0
    # Reassign to final centroids, not the assignments made during training.
    c = centers.astype(np.float64)
    c2 = np.einsum('ij,ij->i', c,c)
    for i in range(0,len(idx),block_size):
        j = idx[i:i+block_size]
        b = x[i:i+len(j)].astype(np.float64)
        dist = np.einsum('ij,ij->i',b,b)[:,None] + c2 - 2*(b@c.T)
        a = dist.argmin(axis=1)
        labels[j] = a+1
        counts += np.bincount(a,minlength=n_clusters)
        np.add.at(sums,a,raw[j].astype(np.float64))
        sse += np.maximum(dist[np.arange(len(j)),a],0).sum()
    means = np.full_like(sums,np.nan)
    np.divide(sums,counts[:,None],out=means,where=counts[:,None]>0)
    legacy_transform = next((name for name, value in LEGACY_TRANSFORMS.items()
                             if value == preprocessing), None)
    return dict(labels=labels.reshape(h,w), mass=mass.copy(), mean_spectra=means,
                centroids=centers, counts=counts, mse=float(sse/len(idx)),
                valid_mask=valid.reshape(h,w), settings=dict(n_clusters=n_clusters,
                epochs=epochs, normalization=normalization.lower(), transform=legacy_transform,
                intensity_normalization=normalization, preprocessing=preprocessing,
                seed=seed, device=device))
