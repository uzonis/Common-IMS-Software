"""Safe spectrum navigation in linear or logarithmic display coordinates."""
import math
import numpy as np


def intensity_tick(value,position=None):
    """Actual intensity in compact notation; no separate exponent multiplier."""
    if not np.isfinite(value):return ''
    if abs(value)>=10000 or 0<abs(value)<.001:
        mantissa,exponent=format(value,'.5e').split('e')
        return mantissa.rstrip('0').rstrip('.')+'e'+str(int(exponent))
    return format(value,'.6g')


def positive_limits(lo,hi):
    low,high=sorted((float(lo),float(hi)))
    if not math.isfinite(high) or high<=0:return .1,1.
    high=min(high,np.finfo(float).max/10)
    if not math.isfinite(low) or low<=0:low=high/1000
    low=max(np.finfo(float).tiny,min(low,high))
    if low>=high:
        low=max(np.finfo(float).tiny,high/10)
        high=max(high,low*10)
    return low,high


def set_y_limits(ax,lo,hi):
    if ax.get_yscale()=='log':lo,hi=positive_limits(lo,hi)
    ax.set_ylim(lo,hi)


def _inverse_log_limits(low,high):
    # Bound the view, not the source values. Avoid overflow after repeated keys.
    low,high=sorted(np.clip([low,high],-307.,307.))
    if high-low<1e-10:
        low=max(-307.,low-.05);high=min(307.,high+.05)
    return 10.**low,10.**high


def zoom_y(ax,factor,center=None):
    lo,hi=ax.get_ylim()
    if ax.get_yscale()=='log':
        lo,hi=map(math.log10,positive_limits(lo,hi))
        c=math.log10(center) if center is not None and np.isfinite(center) and center>0 else (lo+hi)/2
        # A stale pointer coordinate must not push the entire view off-scale.
        c=min(hi,max(lo,c))
        set_y_limits(ax,*_inverse_log_limits(c+(lo-c)*factor,c+(hi-c)*factor))
    else:
        c=(lo+hi)/2 if center is None else center
        set_y_limits(ax,c+(lo-c)*factor,c+(hi-c)*factor)


def pan_y(ax,fraction):
    lo,hi=ax.get_ylim()
    if ax.get_yscale()=='log':
        lo,hi=map(math.log10,positive_limits(lo,hi))
        delta=(hi-lo)*fraction
        set_y_limits(ax,*_inverse_log_limits(lo+delta,hi+delta))
    else:
        delta=(hi-lo)*fraction
        set_y_limits(ax,lo+delta,hi+delta)
