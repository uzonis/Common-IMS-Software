"""Profile alignment pairs acquisition bins; calibration labels come from reference."""
import numpy as np


def require_equal_bins(source_count,reference_count):
    if int(source_count)!=int(reference_count):
        raise ValueError(f'Profile alignment requires equal spectral bin counts: input has {source_count}, reference has {reference_count}. Automatic mass-axis resampling is disabled.')


def bin_window(reference_full,target):
    full=np.asarray(reference_full,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    if target.ndim!=1 or not len(target):raise ValueError('Empty profile alignment axis')
    if len(full)==len(target):return 0,len(full)
    start=int(np.searchsorted(full,target[0]))
    candidates={max(0,min(len(full)-1,start)),max(0,min(len(full)-1,start-1))}
    start=min(candidates,key=lambda index:abs(full[index]-target[0]))
    stop=start+len(target)
    if stop>len(full) or not np.allclose(full[start:stop],target,rtol=2*np.finfo(np.float32).eps,atol=0):
        raise ValueError('Alignment mass axis must be a contiguous bin window of the reference calibration.')
    return start,stop


def source_sum_by_bins(source_axis,values,reference_full,start,stop):
    require_equal_bins(len(source_axis),len(reference_full))
    values=np.asanyarray(values)
    if values.ndim!=1 or len(values)!=len(source_axis):raise ValueError('SUMSPECTRA bin count does not match calibration')
    return values[start:stop].copy()


def bind_profile_reader(reader,reference_full):
    if reader.info.spectrum_representation=='profile':
        require_equal_bins(len(reader.info.mz_axis),len(reference_full))
        reader.alignment_bin_axis=np.asarray(reference_full,dtype=np.float64)


def reader_bin_slice(reader,target):
    axis=getattr(reader,'alignment_bin_axis',None)
    if axis is None:return None
    start,stop=bin_window(axis,axis if target is None else target)
    return slice(start,stop)


def plan_reference_axis(plan):
    from .data_sources import open_data_source
    with open_data_source(plan.reference_input_path) as reader:
        return np.asarray(reader.info.mz_axis,dtype=np.float64).copy()
