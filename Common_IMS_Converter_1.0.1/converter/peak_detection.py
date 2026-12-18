from __future__ import annotations
"""Henderson MATLAB detector with converter range selection and optional QC.

Detection and integration follow Henderson's MATLAB reference.
accurate_centroid.py refines feature m/z by intensity-weighted physical mass.
Source selection/consensus/QC remain converter extensions.
"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .alignment import validate_mass_axis
from .peak_boundary_shared import (BOUNDARY_MODES, DETECTION_MODES,
    normalize_boundary_mode_shared as normalize_boundary_mode,
    normalize_detection_mode_shared as normalize_detection_mode)
from .peak_config import normalize_peak_range_settings, clip_peak_ranges_to_axis
from .peak_preprocessing import (estimate_noise_sigma_first_difference,
    fractional_index_to_mz_validated, mz_decimal_fraction, decimal_fraction_is_in_bounds)
from .utils import make_json_safe
from functools import lru_cache
from scipy.signal import convolve
from .accurate_centroid import METHOD, refine_peak_centroids

# Henderson peakdetect.m and ChiToolbox helpers. See tests/matlab_reference.
def _positive_integer(value,name):
    if isinstance(value,(bool,np.bool_)) or not np.isfinite(value) or int(value)!=value or value<1:
        raise ValueError(f'{name} must be a positive integer.')
    return int(value)


def gaussian_kernel(gwindow,gsigma):
    size=_positive_integer(gwindow,'Gaussian window')
    sigma=float(gsigma)
    if not np.isfinite(sigma) or sigma<=0:raise ValueError('Gaussian sigma must be finite and positive.')
    # Henderson uses endpoints +/-window/2, not scipy.windows.gaussian spacing.
    x=np.linspace(-size/2.,size/2.,size)
    kernel=np.exp(-x*x/(2.*sigma*sigma))
    return kernel/kernel.sum()


def matlab_same(values,kernel):
    """MATLAB conv(a,b,'same'): length(a), starting at floor(length(b)/2)."""
    full=convolve(values,kernel,mode='full',method='direct')
    start=len(kernel)//2
    return full[start:start+len(values)]


def gaussian_smoothed_spectrum(spectrum,*,gwindow=30,gsigma=5.):
    values=np.asarray(spectrum,dtype=np.float64)
    if values.ndim!=1 or not np.all(np.isfinite(values)):
        raise ValueError('Henderson detection requires a finite one-dimensional spectrum.')
    if not len(values):return values.copy()
    return matlab_same(values,gaussian_kernel(gwindow,gsigma))


@lru_cache(maxsize=64)
def _second_kernel(window):
    # Literal Horchler construction: S/R/R', from the thin QR of powers 0..4.
    coordinates=np.arange(-(window-1)/2.,(window-1)/2.+1.)
    design=np.vander(coordinates,5,increasing=True)
    _,r=np.linalg.qr(design,mode='reduced')
    filters=np.linalg.solve(r,np.linalg.solve(r.T,design.T)).T
    kernel=2.*filters[:,2]
    kernel.setflags(write=False)
    return kernel


def second_derivative(x_axis,y,d2window):
    x=validate_mass_axis(x_axis,name='peak-detection mass axis',min_points=2)
    values=np.asarray(y,dtype=np.float64)
    if values.shape!=x.shape or not np.all(np.isfinite(values)):
        raise ValueError('Peak spectrum and mass axis must have equal lengths and finite values.')
    window=_positive_integer(d2window,'Second-derivative window')
    if window<5 or window%2!=1:
        raise ValueError('Henderson second-derivative window must be odd and at least 5.')
    dx=(x[-1]-x[0])/(len(x)-1)
    return matlab_same(values,_second_kernel(window))/(dx*dx)


def centroid_index(intensity,start_idx,end_idx):
    """Literal utilities.centroid: first local sum > half area, including ties."""
    begin,end=int(start_idx),int(end_idx)
    segment=np.asarray(intensity[begin:end+1],dtype=np.float64)
    half=segment.sum()/2.
    # Preserve upstream's fallback, including its historical subtraction sign.
    result=begin-int(np.floor((end-begin)/2.+.5))
    running=0.
    for channel,value in enumerate(segment,begin):
        running+=float(value)
        if running>half:return channel
    return result


def detect(spectrum,mass_axis,*,gsigma=5.,gwindow=30,d2window=21,numpeaks=500):
    axis=validate_mass_axis(mass_axis,name='peak-detection mass axis',min_points=2)
    values=np.asarray(spectrum,dtype=np.float64)
    if values.shape!=axis.shape or not np.all(np.isfinite(values)):
        raise ValueError('Henderson detection requires equal-length finite spectrum and mass axis.')
    smooth=gaussian_smoothed_spectrum(values,gwindow=gwindow,gsigma=gsigma)
    zones=second_derivative(axis,smooth,d2window)<0.
    i=0
    while i<len(zones) and zones[i]:zones[i]=False;i+=1
    i=len(zones)-1
    while i>=0 and zones[i]:zones[i]=False;i-=1
    transitions=np.diff(zones.astype(np.int8))
    begins=np.flatnonzero(transitions==1)+1
    ends=np.flatnonzero(transitions==-1)
    table=np.empty((len(begins),6),dtype=np.float64)
    for i,(begin,end) in enumerate(zip(begins,ends)):
        center=centroid_index(values,begin,end)
        table[i]=[begin,end,begin+np.floor((end-begin)/2.+.5),center,
                  values[begin:end+1].sum(),center]
    # Converter convention: 0 (as well as negative) means unlimited. MATLAB's
    # negative numpeaks means unlimited, but its literal zero means no peaks.
    if numpeaks is not None:
        limit=int(numpeaks)
        if limit!=numpeaks:raise ValueError('Peak limit must be an integer.')
        if 0<limit<len(table):
            selected=np.argsort(-table[:,4],kind='stable')[:limit]
            table=table[np.sort(selected)]
    return table


def peakdetect_python(sum_spectrum,mass_axis,gsigma=5.,gwindow=30,d2window=21,
                      numpeaks=500,boundary_mode="d2_zone",detection_mode="d2_zones",
                      detector_diagnostics=None,**legacy_options):
    normalize_boundary_mode(boundary_mode)
    normalize_detection_mode(detection_mode)
    table=detect(sum_spectrum,mass_axis,gsigma=gsigma,gwindow=gwindow,
                 d2window=d2window,numpeaks=numpeaks)
    return refine_peak_centroids(table,sum_spectrum,mass_axis)

def detector_preview_for_range(
    spectrum: np.ndarray,
    mass_axis: np.ndarray,
    range_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Return raw/smoothed arrays and candidate peaks for one configured range."""
    range_config = dict(range_config)
    range_config["boundary_mode"] = normalize_boundary_mode(range_config.get("boundary_mode"))
    range_config["detection_mode"] = normalize_detection_mode(range_config.get("detection_mode"))
    axis = validate_mass_axis(mass_axis, name="detector preview mass axis", min_points=2)
    values = np.nan_to_num(np.asarray(spectrum, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lower = float(range_config.get("mass_min", axis[0]))
    upper = float(range_config.get("mass_max", axis[-1]))
    i0 = int(np.searchsorted(axis, lower, side="left"))
    i1 = int(np.searchsorted(axis, upper, side="right"))
    i0 = max(0, min(i0, axis.size))
    i1 = max(i0, min(i1, axis.size))
    if i1 - i0 < 5:
        raise ValueError("The selected peak-detection range contains fewer than five mass bins.")
    local = values[i0:i1]
    gwindow = int(range_config.get("gwindow", range_config.get("g2window", 30)))
    gsigma = float(range_config.get("gsigma", 5.0))
    d2window = int(range_config.get("d2window", 21))
    smoothed = gaussian_smoothed_spectrum(local, gwindow=gwindow, gsigma=gsigma)
    diagnostics: Dict[str, Any] = {}
    table = peakdetect_python(
        local,
        axis[i0:i1],
        gsigma=gsigma,
        gwindow=gwindow,
        d2window=d2window,
        numpeaks=0,
        boundary_mode=str(range_config.get("boundary_mode", "d2_zone")),
        detection_mode=str(range_config.get("detection_mode", "d2_zones")),
        detector_diagnostics=diagnostics,
    )
    if table.size:
        table = table.copy()
        for column in (0, 1, 2, 3, 5):
            table[:, column] += i0
    extras: Dict[str, Any] = {
        "detection_mode": str(range_config.get("detection_mode", "d2_zones")),
        "diagnostics": diagnostics,
    }
    return {
        "i0": i0,
        "i1": i1,
        "mass": axis[i0:i1],
        "raw": local,
        "smoothed": smoothed,
        "peaktable": table,
        **extras,
    }


def detect_peaks_with_qc(
    sum_spectrum: np.ndarray,
    mass_axis: np.ndarray,
    peak_ranges: Optional[List[Tuple[float, float, int]]] = None,
    numpeaks_per_range: int = 0,
    *,
    snr_filter_enabled: bool = False,
    minimum_snr: float = 0.0,
    decimal_filter_enabled: bool = False,
    decimal_lower_bound: float = 0.0,
    decimal_upper_bound: float = 1.0,
    peak_range_settings: Optional[List[Dict[str, Any]]] = None,
    detector_diagnostics: Optional[Dict[str, Any]] = None,
    **_ignored_legacy_preprocessing,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float, int]], List[Dict[str, Any]], np.ndarray, Dict[str, Any]]:
    """Peak-pick a spectrum using detector-internal Gaussian smoothing.

    The Gaussian window/sigma, D2 window, peak limit, SNR filter and decimal
    filter are selected independently for every configured mass range.
    """
    axis = validate_mass_axis(mass_axis, name="master peak mass axis", min_points=2)
    spectrum = np.nan_to_num(np.asarray(sum_spectrum, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if spectrum.ndim != 1:
        raise ValueError("Master peak source spectrum must be one-dimensional.")
    n_bins = min(axis.size, spectrum.size)
    axis = axis[:n_bins]
    spectrum = spectrum[:n_bins]
    if n_bins < 2:
        return np.zeros((0, 6)), np.zeros(0), [], [], spectrum.copy(), {}

    clipped_ranges = clip_peak_ranges_to_axis(peak_ranges, axis)
    range_configs = normalize_peak_range_settings(
        clipped_ranges,
        peak_range_settings,
        default_decimal_enabled=decimal_filter_enabled,
        default_decimal_lower=decimal_lower_bound,
        default_decimal_upper=decimal_upper_bound,
        default_num_peaks_limit=max(0, int(numpeaks_per_range)),
        default_snr_filter_enabled=snr_filter_enabled,
        default_minimum_snr=minimum_snr,
    )
    smoothed_preview = spectrum.copy()
    candidates: List[Tuple[np.ndarray, Dict[str, Any]]] = []
    rejection = {"snr": 0, "decimal": 0, "nonpositive_area": 0}

    for range_index, config in enumerate(range_configs):
        rmin = float(config["mass_min"])
        rmax = float(config["mass_max"])
        i0 = int(np.searchsorted(axis, rmin, side="left"))
        i1 = int(np.searchsorted(axis, rmax, side="right"))
        if i1 - i0 < 5:
            if detector_diagnostics is not None:
                detector_diagnostics["input_too_short"] = True
            continue
        local_raw = spectrum[i0:i1]
        local_smoothed = gaussian_smoothed_spectrum(
            local_raw,
            gwindow=int(config["gwindow"]),
            gsigma=float(config["gsigma"]),
        )
        smoothed_preview[i0:i1] = local_smoothed
        noise_sigma = estimate_noise_sigma_first_difference(local_raw)
        local_table = peakdetect_python(
            local_raw,
            axis[i0:i1],
            gsigma=float(config["gsigma"]),
            gwindow=int(config["gwindow"]),
            d2window=int(config["d2window"]),
            numpeaks=0,
            boundary_mode=str(config.get("boundary_mode", "d2_zone")),
            detection_mode=str(config.get("detection_mode", "d2_zones")),
            detector_diagnostics=detector_diagnostics,  # single-range callers (tuning preview)
        )
        accepted: List[Tuple[np.ndarray, Dict[str, Any]]] = []
        for row_index, row in enumerate(local_table):
            # MATLAB can emit empty derivative zones. Preserve them in the raw
            # port; exclude nonpositive-area features from application exports.
            if row[4] <= 0:
                rejection["nonpositive_area"] += 1
                continue
            local_begin = max(0, min(int(round(row[0])), local_smoothed.size - 1))
            local_end = max(0, min(int(round(row[1])), local_smoothed.size - 1))
            if local_end < local_begin:
                continue
            height = float(np.max(local_smoothed[local_begin:local_end + 1]))
            if noise_sigma > 0:
                snr = height / noise_sigma
            else:
                snr = float("inf") if height > 0 else 0.0
            if bool(config["snr_filter_enabled"]) and np.isfinite(snr) and snr < float(config["minimum_snr"]):
                rejection["snr"] += 1
                continue
            global_row = row.copy()
            for column in (0, 1, 2, 3, 5):
                global_row[column] += i0
            peak_mz = fractional_index_to_mz_validated(axis, float(global_row[5]))
            decimal = mz_decimal_fraction(peak_mz)
            if bool(config["decimal_filter_enabled"]) and not decimal_fraction_is_in_bounds(
                peak_mz,
                float(config["decimal_lower_bound"]),
                float(config["decimal_upper_bound"]),
            ):
                rejection["decimal"] += 1
                continue
            stat = {
                "range_index": range_index,
                "range_number": range_index + 1,
                "range_min_mz": rmin,
                "range_max_mz": rmax,
                "peak_height": height,
                "noise_sigma": float(noise_sigma),
                "snr": float(snr),
                "snr_infinite": bool(np.isinf(snr)),
                "mz": float(peak_mz),
                "centroid_mz_method": METHOD,
                "decimal_fraction": float(decimal),
                "area": float(global_row[4]),
                "raw_area": float(local_raw[local_begin:local_end+1].sum()),
                "area_processing": "raw",
                "baseline_intercept": None,
                "baseline_slope": None,
                "d2window": int(config["d2window"]),
                "gwindow": int(config["gwindow"]),
                "gsigma": float(config["gsigma"]),
                "boundary_mode": str(config.get("boundary_mode", "d2_zone")),
                "detection_mode": str(config.get("detection_mode", "d2_zones")),
                "num_peaks_limit": int(config["num_peaks_limit"]),
                "snr_filter_enabled": bool(config["snr_filter_enabled"]),
                "minimum_snr": float(config["minimum_snr"]),
                "decimal_filter_enabled": bool(config["decimal_filter_enabled"]),
                "decimal_lower_bound": float(config["decimal_lower_bound"]),
                "decimal_upper_bound": float(config["decimal_upper_bound"]),
            }
            accepted.append((global_row, stat))
        limit = int(config["num_peaks_limit"])
        if limit > 0 and len(accepted) > limit:
            accepted.sort(key=lambda item: float(item[0][4]), reverse=True)
            accepted = accepted[:limit]
        candidates.extend(accepted)

    if not candidates:
        meta = {
            "processing_order": "detector_internal_gaussian_smoothing_then_second_derivative_peak_detection",
            "peak_range_settings": make_json_safe(range_configs),
            "accepted_peak_count": 0,
            "rejected": rejection,
        }
        return np.zeros((0, 6)), np.zeros(0), clipped_ranges, [], smoothed_preview, meta

    # Exact duplicate centroid bins from overlapping mass ranges are reconciled by
    # keeping the larger integrated-area candidate.
    best: Dict[int, Tuple[np.ndarray, Dict[str, Any]]] = {}
    for row, stat in candidates:
        centroid = int(round(float(row[3])))
        previous = best.get(centroid)
        if previous is None or float(row[4]) > float(previous[0][4]):
            best[centroid] = (row, stat)
    ordered = sorted(best.values(), key=lambda item: float(item[0][3]))
    table = np.vstack([item[0] for item in ordered]).astype(np.float64)
    stats = [dict(item[1]) for item in ordered]
    mzs = np.asarray([fractional_index_to_mz_validated(axis, float(row[5])) for row in table], dtype=np.float64)
    for index, (row, stat) in enumerate(zip(table, stats)):
        stat.update({
            "peak_index": index,
            "begin_index": int(round(row[0])),
            "end_index": int(round(row[1])),
            "peakwidth": int(round(row[1] - row[0] + 1)),
            "centroid_index": int(round(row[3])),
            "accurate_centroid_index": float(row[5]),
            "mz": float(mzs[index]),
        })
    meta = {
        "processing_order": "detector_internal_gaussian_smoothing_then_second_derivative_peak_detection",
        "peak_range_settings": make_json_safe(range_configs),
        "accepted_peak_count": len(mzs),
        "rejected": rejection,
    }
    return table, mzs, clipped_ranges, stats, smoothed_preview, meta
