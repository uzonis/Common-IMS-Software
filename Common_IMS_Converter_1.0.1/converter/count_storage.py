"""Checked storage and arithmetic for spectral counts."""
import numpy as np

COUNT_DTYPE = np.dtype('uint32')
COUNT_MAX = int(np.iinfo(COUNT_DTYPE).max)


def uint32_counts(values, label='counts'):
    """Round nearest, ties to even; never wrap, saturate or hide invalid counts."""
    array = np.asarray(values)
    if array.dtype.kind not in 'uif':
        raise ValueError(f'{label}: counts must be real numeric values')
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{label}: counts contain non-finite values')
    if np.any(array < 0):
        raise ValueError(f'{label}: uint32 counts cannot be negative')
    rounded = np.rint(array) if array.dtype.kind == 'f' else array
    if rounded.size and rounded.max().item() > COUNT_MAX:
        raise ValueError(f'{label}: counts exceed uint32 maximum {COUNT_MAX}')
    return rounded.astype(COUNT_DTYPE, copy=False)


def require_uint32(dataset, path):
    if dataset.dtype != COUNT_DTYPE:
        raise ValueError(f'{path} must use uint32, found {dataset.dtype}')


UINT64_MAX = int(np.iinfo(np.uint64).max)


def storage_counts(values, dtype, label):
    """Validate and convert a count array for the declared HDF5 storage."""
    if dtype == np.dtype("uint32"):
        return uint32_counts(values, label)
    array = np.asarray(values)
    if array.dtype.kind not in "uif" or not np.isfinite(array).all():
        raise ValueError(f"{label}: intensities must be finite real values")
    if dtype == np.dtype("float64"):
        return array.astype(dtype, copy=False)
    if np.any(array < 0):
        raise ValueError(f"{label}: uint64 counts cannot be negative")
    if array.dtype.kind == "f":
        array = np.rint(array)
        if np.any(array >= float(1 << 64)):
            raise ValueError(f"{label}: counts exceed uint64 maximum {UINT64_MAX}")
    return array.astype(dtype, copy=False)


def sum_uint64(values, axis):
    """Sum counts exactly, checking for overflow even for very large inputs."""
    if not values.size or int(values.max()) <= UINT64_MAX // values.shape[axis]:
        return np.sum(values, axis=axis, dtype=np.uint64)
    exact = np.sum(values, axis=axis, dtype=object)
    if np.any(exact > UINT64_MAX):
        raise ValueError(f"Summed counts exceed uint64 maximum {UINT64_MAX}")
    return np.asarray(exact, dtype=np.uint64)


def sum_storage_counts(values, axis, storage_dtype):
    """Reduce written values in the canonical layer accumulator type."""
    if storage_dtype.name == "uint64":
        return sum_uint64(values, axis)
    return np.sum(values, axis=axis, dtype=np.float64 if storage_dtype.kind == "f" else np.uint64)


def add_uint64_counts(total, values):
    """Accumulate exact counts and reject overflow before changing the total."""
    if np.any(values > UINT64_MAX - total):
        raise OverflowError(f"Summed counts exceed uint64 maximum {UINT64_MAX}")
    np.add(total, values, out=total)
