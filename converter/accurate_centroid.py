"""Sub-bin feature positions from intensity-weighted physical m/z values.

Henderson's boundaries, integer half-area centroid and raw integrated area are
retained. The application table's sixth column encodes the refined m/z as a
fractional coordinate on its actual, potentially nonuniform, mass axis.
"""
import numpy as np
from .alignment import validate_mass_axis

METHOD = 'intensity_weighted_mz_v1'


def intensity_weighted_mz(mass_axis, intensity):
    """Mean physical mass using nonnegative signal weights, in float64.

    Counts are normally nonnegative. Negative values, if present in an external
    spectrum, contribute zero positional weight; detection/integration retain
    their original values. Scaling weights and centering masses avoid overflow
    and loss of low-order mass digits in a sum of large products.
    """
    axis=np.asarray(mass_axis,dtype=np.float64)
    values=np.asarray(intensity,dtype=np.float64)
    if (axis.ndim!=1 or not axis.size or values.shape!=axis.shape or
        not np.all(np.isfinite(axis)) or not np.all(np.isfinite(values)) or
        np.any(np.diff(axis)<=0)):
        raise ValueError('Weighted centroid needs matching finite intensities and an increasing mass axis.')
    weights=np.maximum(values,0.)
    scale=float(np.max(weights))
    if scale<=0:raise ValueError('Weighted centroid requires positive signal.')
    weights=weights/scale
    origin=axis[0]
    mz=float(origin+np.dot(weights,axis-origin)/weights.sum())
    return float(np.clip(mz,axis[0],axis[-1]))


def refine_peak_centroids(table,spectrum,mass_axis):
    """Return a copy with accurate fractional indices in column six only."""
    axis=validate_mass_axis(mass_axis,name='accurate centroid mass axis',min_points=2)
    values=np.asarray(spectrum,dtype=np.float64)
    output=np.asarray(table,dtype=np.float64).copy()
    if values.shape!=axis.shape or not np.all(np.isfinite(values)):
        raise ValueError('Accurate centroid spectrum and mass axis must match and be finite.')
    if output.ndim!=2 or output.shape[1]<6:
        raise ValueError('Accurate centroid table must have six columns.')
    for row in output:
        if row[4]<=0:continue # Raw MATLAB's empty/nonpositive zones are retained.
        begin,end=int(row[0]),int(row[1])
        mz=intensity_weighted_mz(axis[begin:end+1],values[begin:end+1])
        upper=int(np.searchsorted(axis,mz,side='left'))
        if upper<=0:index=0.
        elif upper>=len(axis):index=float(len(axis)-1)
        else:
            lower=upper-1
            index=lower+(mz-axis[lower])/(axis[upper]-axis[lower])
        row[5]=float(np.clip(index,begin,end))
    return output
