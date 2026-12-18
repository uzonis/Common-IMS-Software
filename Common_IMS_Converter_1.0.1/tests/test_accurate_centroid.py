from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import h5py
import pytest

from converter.accurate_centroid import intensity_weighted_mz,refine_peak_centroids
from converter.henderson import detect
from converter.peak_detection import peakdetect_python,detect_peaks_with_qc
from converter.peak_preprocessing import fractional_index_to_mz_validated


def test_physical_mz_mean_on_nonlinear_axis_not_mean_bin_number():
    axis=np.array([100.,101.,105.]);values=np.array([1.,1.,2.])
    assert intensity_weighted_mz(axis,values)==102.75
    table=np.array([[0,2,1,1,4.,1.]])
    refined=refine_peak_centroids(table,values,axis)
    assert refined[0,5]==1.4375
    assert fractional_index_to_mz_validated(axis,refined[0,5])==102.75
    np.testing.assert_array_equal(refined[:,:5],table[:,:5])
    assert table[0,5]==1


def test_stable_with_huge_counts_and_close_masses():
    axis=1000.+np.arange(3)*1e-7
    counts=np.array([1.,2.,1.])*1e300
    assert intensity_weighted_mz(axis,counts)==axis[1]


def test_single_bin_and_negative_position_weights():
    assert intensity_weighted_mz([100.123456789],[10])==100.123456789
    assert intensity_weighted_mz([100,101,102],[-20,2,2])==101.5
    with pytest.raises(ValueError,match='positive signal'):
        intensity_weighted_mz([100,101],[0,0])


def test_refinement_uses_raw_counts_and_preserves_matlab_fields_and_qc():
    bins=np.arange(401,dtype=float)
    axis=100.+.03*bins+.00001*bins**2
    raw=1000*np.exp(-.5*((bins-201.37)/8)**2)
    options=dict(gwindow=30,gsigma=5,d2window=21,numpeaks=1)
    original=detect(raw,axis,**options)
    refined=peakdetect_python(raw,axis,**options)
    np.testing.assert_array_equal(original[:,:5],refined[:,:5])
    b,e=int(refined[0,0]),int(refined[0,1])
    expected=np.average(axis[b:e+1],weights=raw[b:e+1])
    actual=fractional_index_to_mz_validated(axis,refined[0,5])
    np.testing.assert_allclose(actual,expected,rtol=0,atol=2*np.spacing(expected))
    assert not float(refined[0,5]).is_integer()
    table,mzs,_,stats,_,_=detect_peaks_with_qc(raw,axis,[(axis[0],axis[-1],21)],
        peak_range_settings=[dict(gwindow=30,gsigma=5,num_peaks_limit=1)])
    np.testing.assert_array_equal(table,refined)
    assert mzs[0]==stats[0]['mz']
    assert stats[0]['accurate_centroid_index']==refined[0,5]
    np.testing.assert_allclose(mzs[0],expected,rtol=0,atol=2*np.spacing(expected))


def test_consensus_averages_physical_masses_with_equal_region_votes():
    from converter.peak_tables import build_spatial_consensus_master_peak_table
    axis=np.array([100.,101.,105.,110.])
    candidates=[]
    for index,position in enumerate([.5,2.5]):
        candidates.append(dict(image_index=0,region_name=f'r{index}',region_uid=f'r{index}',
            begin_index=0,end_index=3,centroid_index=index+1,accurate_centroid_index=position,
            accurate_centroid_mz=fractional_index_to_mz_validated(axis,position),area=10*(index+1)))
    table,mzs,metadata=build_spatial_consensus_master_peak_table(candidates,axis,
        tolerance_mz=10,min_region_support=1,min_image_support=1)
    assert len(table)==1 and mzs[0]==104.
    assert table[0,5]==1.75


@pytest.mark.parametrize("per_range", [False, True])
def test_spatial_consensus_splits_overlapping_windows(tmp_path, per_range):
    from converter.conversion import integrate_master_peaks
    from converter.peak_tables import (
        build_spatial_consensus_master_peak_table,
        export_master_peak_table_to_file,
        import_master_peak_table_from_file,
    )

    axis = 100.0 + np.arange(16)
    candidates = [
        dict(region_name="left", range_index=0, begin_index=1, end_index=6,
             centroid_index=4, accurate_centroid_index=4.25, area=10),
        dict(region_name="right", range_index=int(per_range), begin_index=3, end_index=10,
             centroid_index=6, accurate_centroid_index=5.75, area=20),
        dict(region_name="isolated", range_index=int(per_range), begin_index=12, end_index=15,
             centroid_index=13, accurate_centroid_index=13, area=30),
    ]
    table, mzs, meta = build_spatial_consensus_master_peak_table(
        list(reversed(candidates)), axis, tolerance_mz=0.1, min_region_support=1,
        peak_range_settings=[{}, {}] if per_range else None,
    )

    np.testing.assert_array_equal(table[:, :4], [[1, 4, 2, 4], [5, 10, 8, 6], [12, 15, 14, 13]])
    np.testing.assert_array_equal(mzs, [104.25, 105.75, 113.0])
    assert [(item["begin_mz"], item["end_mz"]) for item in meta["clusters"]] == [
        (101.0, 104.0), (105.0, 110.0), (112.0, 115.0),
    ]
    spectrum = np.zeros((1, len(axis)), dtype=np.uint64)
    spectrum[0, 4:6] = [9, 20]
    np.testing.assert_array_equal(integrate_master_peaks(spectrum, table), [[9, 20, 0]])
    path = str(tmp_path / "master.csv")
    export_master_peak_table_to_file(path, table, mzs, axis, meta)
    restored, restored_mzs, _ = import_master_peak_table_from_file(path, axis)
    np.testing.assert_array_equal(restored, table)
    np.testing.assert_array_equal(restored_mzs, mzs)


@pytest.mark.parametrize(("windows", "expected"), [
    ([(90, 115, 100), (113, 175, 150)], [[90, 114], [115, 175]]),
    ([(90, 117, 116), (108, 150, 125)], [[90, 116], [117, 150]]),
    ([(0, 20, 4), (5, 23, 15), (6, 27, 22)], [[0, 12], [13, 15], [16, 27]]),
])
def test_spatial_consensus_uses_the_original_overlap(windows, expected):
    from converter.conversion import integrate_master_peaks
    from converter.peak_tables import build_spatial_consensus_master_peak_table

    axis = 100.0 + np.arange(180)
    candidates = [
        dict(region_name=f"region {center}", begin_index=begin, end_index=end,
             centroid_index=center, accurate_centroid_index=center, area=10)
        for begin, end, center in windows
    ]
    table, _, _ = build_spatial_consensus_master_peak_table(
        candidates, axis, tolerance_mz=0.1, min_region_support=1,
    )

    np.testing.assert_array_equal(table[:, :2], expected)
    assert np.all(table[:-1, 1] < table[1:, 0])
    assert np.all((table[:, 0] <= table[:, 3]) & (table[:, 3] <= table[:, 1]))
    spectrum = np.ones((1, len(axis)), dtype=np.uint64)
    assert integrate_master_peaks(spectrum, table).sum() == windows[-1][1] - windows[0][0] + 1


def test_spatial_consensus_keeps_the_stronger_detection_at_a_shared_centroid_bin():
    from converter.peak_tables import build_spatial_consensus_master_peak_table

    axis = 100.0 + np.arange(10)
    candidates = [
        dict(region_name=name, begin_index=2, end_index=6, centroid_index=4,
             accurate_centroid_index=position, area=area)
        for name, position, area in [("A", 3.8, 100), ("B", 4.2, 20), ("C", 4.2, 20)]
    ]
    table, mzs, meta = build_spatial_consensus_master_peak_table(
        candidates, axis, tolerance_mz=0.1, min_region_support=1,
    )

    np.testing.assert_array_equal(table[:, :2], [[2, 6]])
    np.testing.assert_allclose(mzs, [104.2])
    assert meta["clusters"][0]["region_support"] == 2
    assert meta["rejected_cluster_count"] == 1
    assert meta["rejected_clusters"][0]["region_support"] == 1


def test_review_marker_height_uses_refined_mass_position():
    from types import SimpleNamespace
    from converter.gui.peak_review_window import PeakReviewWindow
    window=SimpleNamespace(source_spectrum=np.array([0.,10.,0.]),mass_axis=np.array([100.,101.,105.]),
                           mzs=np.array([102.75]),peaktable=np.array([[0,2,1,1,10,1.4375]]))
    np.testing.assert_array_equal(PeakReviewWindow._plot_peak_heights(window),[5.625])


@pytest.mark.parametrize('source_kind',['native','generic'])
def test_real_cli_refined_mz_and_float64_survive_all_export_paths(synthetic_meta,tmp_path,source_kind):
    root=Path(__file__).resolve().parents[1]
    def convert(source,out,*options):
        result=subprocess.run([sys.executable,'-B','-m','converter','convert',str(source),'-o',str(out),
            '--workers','1','--no-compress','--precision','float64',*options],
            cwd=root,capture_output=True,text=True,timeout=90)
        assert result.returncode==0,result.stdout+result.stderr
    source=synthetic_meta
    if source_kind=='generic':
        convert(source,tmp_path/'profile','--continuous','--no-peak-picking')
        source=next((tmp_path/'profile').glob('*_continuous.h5'))
    destination=tmp_path/'result'
    convert(source,destination,'--continuous','--peak-picking','--master-source','per_file',
            '--gwindow','30','--gsigma','5','--d2window','21')
    path=next(p for p in destination.glob('*.h5') if not p.name.endswith('_continuous.h5'))
    from converter.canonical_hdf5 import validate_canonical_hdf5
    validate_canonical_hdf5(path)
    with h5py.File(path) as h:
        table=h['centroid/peakpicking/peaktable'][:]
        peakinfo=h['centroid/peakpicking/peakinfo'][:]
        axis=h['sumspectra/mz'][:];signal=h['sumspectra/intensity'][:]
        assert len(table)>0
        features=h['centroid/mass_range/mz'][:]
        assert features.dtype==np.dtype('f8')
        np.testing.assert_array_equal(features,peakinfo[:,1])
        assert np.any(features!=features.astype('f4').astype('f8'))
        for row,mz in zip(table,features):
            b,e=int(row[0]),int(row[1]);weights=np.maximum(signal[b:e+1],0.)
            expected=np.average(axis[b:e+1],weights=weights)
            np.testing.assert_allclose(mz,expected,rtol=0,atol=8*np.spacing(expected))
