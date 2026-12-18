"""Validation of paired mass landmarks."""
import numpy as np


def lock_pairs(observed,target):
    try:
        x=np.asarray(observed,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
    except (TypeError,ValueError):raise ValueError('Lock masses must be finite numeric arrays') from None
    if x.ndim!=1 or y.ndim!=1 or x.shape!=y.shape or len(x)<3:
        raise ValueError('Polynomial lock-mass calibration requires at least three matched lock masses')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Lock masses must be finite')
    order=np.argsort(x,kind='stable');x=x[order];y=y[order]
    if np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0):
        raise ValueError('Lock masses must be distinct and preserve increasing mass order')
    return x,y

