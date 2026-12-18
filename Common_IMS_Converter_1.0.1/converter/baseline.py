"""Optional local straight-line background for profile peak integration."""
import numpy as np
from scipy.ndimage import median_filter

BASELINE_MODE = 'd2_hybrid_local_baseline'
BASELINE_DESCRIPTION = ('Optional local linear baseline: lowest three-bin median on each '
                        'flank, bounded by neighbouring integration windows; negative residuals '
                        'clipped to zero. Centroid positions and continuous profiles remain raw.')


def peak_supports(begins, ends, n_bins):
    """Outside-window flank limits in input row order; never enter a neighbour."""
    begins, ends = np.asarray(begins, dtype=int), np.asarray(ends, dtype=int)
    left = np.zeros(len(begins), dtype=int)
    right = np.full(len(begins), n_bins-1, dtype=int)
    order = np.argsort(begins, kind='stable')
    for a,b in zip(order[:-1],order[1:]):
        right[a] = max(ends[a], begins[b]-1)
        left[b] = min(begins[b], ends[a]+1)
    return left,right


def baseline_line(spectra, begin, end, left, right):
    """Return per-row intercept and slope in bin coordinates.

    The flanks include each window edge as a fallback when no outside bins are
    available. Median filtering is confined to each flank, not adjacent peaks.
    """
    matrix=np.atleast_2d(np.asarray(spectra))
    def anchor(lo,hi):
        flank=median_filter(matrix[:,lo:hi+1],size=(1,3),mode='nearest')
        offsets=np.argmin(flank,axis=1)
        values=flank[np.arange(len(matrix)),offsets].astype(np.float64)
        return lo+offsets,values
    lx,ly=anchor(left,begin-1 if left<begin else begin)
    rx,ry=anchor(end+1 if right>end else end,right)
    slope=np.divide(ry-ly,rx-lx,out=np.zeros(len(matrix)),where=rx>lx)
    return ly-slope*lx,slope


def corrected_peak(spectra, begin, end, left, right):
    matrix=np.atleast_2d(np.asarray(spectra))
    intercept,slope=baseline_line(matrix,begin,end,left,right)
    baseline=intercept[:,None]+slope[:,None]*np.arange(begin,end+1)
    return np.maximum(matrix[:,begin:end+1]-baseline,0.0)


def baseline_peak_mask(table, axis, ranges):
    table=np.asarray(table)
    mask=np.zeros(len(table),dtype=bool)
    if not len(table):return mask
    mz=np.interp(table[:,5],np.arange(len(axis)),axis)
    for config in ranges or []:
        if config.get('boundary_mode')==BASELINE_MODE:
            mask |= (mz>=float(config['mass_min'])) & (mz<=float(config['mass_max']))
    return mask
