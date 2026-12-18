"""Lossless wide CSV for spectra with shared or different mass axes."""
import csv
from io import StringIO
import numpy as np


def spectra_csv(series):
    """Union m/z axes without interpolation; blank cells mean absent samples."""
    columns=[];used=set()
    for name,x,y in series:
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if x.ndim!=1 or y.shape!=x.shape:raise ValueError('Spectrum mass and intensity lengths differ.')
        valid=np.isfinite(x);x=x[valid];y=y[valid]
        if not len(x):continue
        if len(np.unique(x))!=len(x):raise ValueError('A spectrum has duplicate m/z values; cannot align unambiguously.')
        original=str(name);name=original;i=2
        while name in used:name=f'{original} ({i})';i+=1
        used.add(name);columns.append((name,dict(zip(x,y))))
    if not columns:raise ValueError('There are no spectra to copy.')
    masses=sorted(set().union(*(values for _,values in columns)))
    output=StringIO(newline='');writer=csv.writer(output)
    writer.writerow(['m/z']+[name for name,_ in columns])
    for mass in masses:
        writer.writerow([repr(float(mass))]+[repr(float(values[mass])) if mass in values else '' for _,values in columns])
    return output.getvalue()


def displayed_spectra(view,target):
    if target in ('total','overview'):
        line=view.total_line if target=='total' else view.overview_line
        return [(f'Total spectrum ({view.normalization_var.get()})',*line.get_data())]
    if target!='roi':raise ValueError('Unknown spectrum panel.')
    series=[(name,view.data.mz,y) for name,y in view._roi_spectra_by_name.items()]
    if view._roi_difference_spectrum is not None:
        series.append(('ROI difference',view.data.mz,view._roi_difference_spectrum))
    if view.ax_roi_results.get_visible():
        series.extend((item['label'],item['x'],item['y']) for item in view._dp_plotted_spectra)
    return series
