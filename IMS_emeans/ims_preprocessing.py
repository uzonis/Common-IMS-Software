"""Intensity normalization and preprocessing for the e-means processor."""

INTENSITY_NORMALIZATIONS = ("None", "TIC", "L2")
PREPROCESSING = (
    "None", "Mean-centering", "Standardization", "Log1p + standardization",
    "Log1p + mean-centering + L2 normalization", "Log1p", "Square root",
)
DEFAULT_NORMALIZATION = "TIC"
DEFAULT_PREPROCESSING = "Square root"
LEGACY_TRANSFORMS = {"none": "None", "sqrt": "Square root", "log1p": "Log1p"}


def processing_options(normalization, preprocessing=None, transform=None):
    normalizations = {name.lower(): name for name in INTENSITY_NORMALIZATIONS}
    if not isinstance(normalization, str) or normalization.lower() not in normalizations:
        raise ValueError(f"Unknown intensity normalization: {normalization}")
    if transform is not None:
        if not isinstance(transform, str) or transform not in LEGACY_TRANSFORMS:
            raise ValueError(f"Unknown intensity transformation: {transform}")
        legacy = LEGACY_TRANSFORMS[transform]
        if preprocessing is not None and preprocessing != legacy:
            raise ValueError("Preprocessing and legacy intensity transformation disagree.")
        preprocessing = legacy
    if preprocessing is None:
        preprocessing = DEFAULT_PREPROCESSING
    if preprocessing not in PREPROCESSING:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    return normalizations[normalization.lower()], preprocessing


def training_matrix(raw, pixels, normalization, preprocessing, block_size):
    """Apply the viewer's pipeline over the selected pixels with bounded working memory."""
    import numpy as np

    def blocks():
        for start in range(0, len(pixels), block_size):
            block = raw[pixels[start:start + block_size]].astype(np.float64)
            if normalization != "None":
                # Scale first so large intensities do not overflow the row norm.
                maxima = block.max(axis=1)
                block /= np.where(maxima > 0, maxima, 1)[:, None]
                norms = (block.sum(axis=1) if normalization == "TIC"
                         else np.sqrt(np.einsum("ij,ij->i", block, block)))
                block /= np.where(norms > 0, norms, 1)[:, None]
            if preprocessing.startswith("Log1p"):
                np.log1p(block, out=block)
            elif preprocessing == "Square root":
                np.sqrt(block, out=block)
            yield start, block

    standardize = preprocessing in ("Standardization", "Log1p + standardization")
    normalize_rows = preprocessing.endswith("L2 normalization")
    center = standardize or normalize_rows or preprocessing == "Mean-centering"
    if center:
        n_features = raw.shape[1]
        mean = np.zeros(n_features)
        low = np.full(n_features, np.inf)
        high = np.full(n_features, -np.inf)
        for _, block in blocks():
            mean += block.sum(axis=0)
            np.minimum(low, block.min(axis=0), out=low)
            np.maximum(high, block.max(axis=0), out=high)
        mean /= len(pixels)
        constant = low == high
        if standardize:
            scale = np.zeros(n_features)
            for _, block in blocks():
                block -= mean
                scale += np.einsum("ij,ij->j", block, block)
            np.sqrt(scale / len(pixels), out=scale)
            scale[constant | (scale == 0)] = 1

    matrix = np.empty((len(pixels), raw.shape[1]), dtype=np.float32)
    for start, block in blocks():
        if center:
            block -= mean
            block[:, constant] = 0
        if standardize:
            block /= scale
        if normalize_rows:
            norms = np.linalg.norm(block, axis=1)
            block /= np.where(norms > 0, norms, 1)[:, None]
        target = matrix[start:start + len(block)]
        target[:] = block
        if not np.isfinite(target).all():
            raise ValueError("Preprocessing produced nonfinite values.")
    return matrix
