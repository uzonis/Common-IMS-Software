"""General helpers used by data access and plotting."""
import math
import h5py
import numpy as np
from typing import List

def _numeric_keys(group: h5py.Group) -> List[str]:
    return sorted((str(k) for k in group.keys() if str(k).isdigit()), key=int)

def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value

def _meta(h5: h5py.File, name: str, default=None):
    if name in h5.attrs:
        return _decode(h5.attrs[name])
    legacy = h5.get("attributes")
    if legacy is not None and name in legacy:
        return _decode(legacy[name][()])
    return default

def _jsonable(value):
    value = _decode(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)

def _safe_float(text: str, name: str) -> float:
    try:
        value = float(text)
    except Exception as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value

def _stick_segments(x, y):
    """Return vertical baseline-to-intensity segments for centroid stick spectra."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n == 0:
        return np.empty((0, 2, 2), dtype=float)
    x = x[:n]; y = y[:n]
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]; y = y[keep]
    seg = np.empty((x.size, 2, 2), dtype=float)
    seg[:, 0, 0] = x; seg[:, 0, 1] = 0.0
    seg[:, 1, 0] = x; seg[:, 1, 1] = y
    return seg

