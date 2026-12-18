from pathlib import Path
import csv
import numpy as np
import h5py
import pytest
from converter.bin_alignment import source_sum_by_bins,require_equal_bins


def write_profile(path,axis,counts):
    from converter.canonical_hdf5 import CanonicalHDF5Writer,CanonicalHDF5Layout
    with CanonicalHDF5Writer(str(path),xpixels=1,ypixels=1,layers=1,continuous_mz=axis,
        centroid_mz=None,sumspectrum_mz=axis,sumspectrum_intensity=counts,peak_records=None,peak_ranges=[],
        layout=CanonicalHDF5Layout(continuous=True,centroid=False),precision='float64') as w:
        w.write_continuous_block(1,0,1,counts[None,:])


@pytest.fixture
def pair(tmp_path):
    axis=np.arange(100.,356.)
    counts=np.arange(256,dtype=np.float64)+1
    counts[::32]+=16777217
    paths=[tmp_path/'reference.h5',tmp_path/'other.h5']
    write_profile(paths[0],axis,counts);write_profile(paths[1],axis*1.03+0.2,counts)
    return paths,axis,counts


@pytest.mark.parametrize('bounds',[(None,None),(110.,120.)])
def test_headless_load_preserves_counts(pair,bounds):
    from converter.cli import _load_inputs_for_alignment
    paths,axis,counts=pair
    loaded=_load_inputs_for_alignment(list(map(str,paths)),*bounds,0.001)
    expected=counts if bounds[0] is None else counts[10:21]
    np.testing.assert_array_equal(loaded['original_sum_data'],np.column_stack([expected,expected]))
    assert loaded['original_sum_data'].dtype == np.uint64
    assert loaded['reference_mass'].dtype == np.float32


def test_unequal_bins_rejected(pair,tmp_path):
    from converter.cli import _load_inputs_for_alignment
    paths,axis,counts=pair
    other=tmp_path/'short.h5';write_profile(other,axis[:-1],counts[:-1])
    with pytest.raises(ValueError,match='equal spectral bin counts'):
        _load_inputs_for_alignment([str(paths[0]),str(other)],None,None,0.001)


def test_gui_and_csv_preserve_native_sum_counts(pair,tmp_path,monkeypatch):
    import tkinter as tk
    from converter import user_settings
    from converter.gui.main_window import MassSpecConverterGUI
    from converter.gui.alignment_window import SumSpectraAlignerWindow
    import converter.gui.alignment_window as aw
    paths,axis,counts=pair
    monkeypatch.setattr(user_settings,'SETTINGS_PATH',tmp_path/'preferences.json')
    root=tk.Tk();root.withdraw();window=None
    try:
        app=MassSpecConverterGUI(root);app.meta_paths=list(map(str,paths));app.reference_input_path.set(str(paths[0]))
        app.load_sumspectra_for_alignment(force=True)
        np.testing.assert_array_equal(app.original_sum_data,np.column_stack([counts,counts]))
        window=tk.Toplevel(root);window.withdraw()
        aligner=SumSpectraAlignerWindow(window,app.reference_mass,app.aligned_sum_data,app.spectrum_names,[[],[]])
        output=tmp_path/'sums.csv'
        monkeypatch.setattr(aw.filedialog,'asksaveasfilename',lambda **kw:str(output))
        monkeypatch.setattr(aw.messagebox,'showinfo',lambda *a,**k:None)
        aligner.export_aligned_sumspectra_csv()
        exported=np.loadtxt(output,delimiter=',',skiprows=1)
        np.testing.assert_array_equal(exported[:,1:],np.column_stack([counts,counts]))
    finally:
        if window is not None:window.destroy()
        root.destroy()


@pytest.mark.parametrize('crop',[False,True])
def test_hdf5_export_pairs_bins(pair,tmp_path,crop):
    from tests.test_cli import call
    paths,axis,counts=pair
    args=['convert',*paths,'-o',tmp_path/'export','--continuous','--no-peak-picking','--precision','float64']
    if crop:args+=['--mass-min','110','--mass-max','120']
    result=call(*args);assert result.returncode==0,result.stdout+result.stderr
    for path in (tmp_path/'export').glob('*_continuous.h5'):
        with h5py.File(path) as h:
            np.testing.assert_array_equal(h['continuous/layer/1/intensity'][0],counts[10:21] if crop else counts)
            np.testing.assert_array_equal(h['sumspectra/intensity'][:],counts[10:21] if crop else counts)


@pytest.mark.parametrize('crop',[False,True])
def test_v3_changed_calibration_exports_same_bins(tmp_path,crop):
    from tests_staging_canonical_e2e import build_dataset,make_pixel_spectrum
    from tests.test_cli import call
    first=Path(build_dataset(str(tmp_path/'first')));second=Path(build_dataset(str(tmp_path/'second')))
    cal=second.with_suffix('.cal');text=cal.read_text().replace('<AMU>100</AMU>','<AMU>121</AMU>').replace('<AMU>10000</AMU>','<AMU>12100</AMU>');cal.write_text(text)
    args=['convert',first,second,'-o',tmp_path/'export','--continuous','--no-peak-picking','--workers','1']
    if crop:args+=['--mass-min','100','--mass-max','400']
    result=call(*args);assert result.returncode==0,result.stdout+result.stderr
    files=list((tmp_path/'export').glob('*_continuous.h5'));assert len(files)==2
    with h5py.File(files[0]) as a,h5py.File(files[1]) as b:
        np.testing.assert_array_equal(a['continuous/layer/1/intensity'][:],b['continuous/layer/1/intensity'][:])
        np.testing.assert_array_equal(a['sumspectra/intensity'][:],b['sumspectra/intensity'][:])


def test_imzml_different_calibration_keeps_bin_values(tmp_path):
    from pyimzml.ImzMLWriter import ImzMLWriter
    from tests.test_cli import call
    axis=np.arange(100.,356.);counts=np.arange(256,dtype=np.float32)+10
    sources=[tmp_path/'a.imzML',tmp_path/'b.imzML']
    for path,offset in zip(sources,[0.,50.]):
        with ImzMLWriter(str(path),mode='continuous',spec_type='profile') as writer:
            writer.addSpectrum(axis+offset,counts,(1,1,1))
    result=call('convert',*sources,'-o',tmp_path/'export','--continuous','--no-peak-picking')
    assert result.returncode==0,result.stdout+result.stderr
    for path in (tmp_path/'export').glob('*_continuous.h5'):
        with h5py.File(path) as h:np.testing.assert_array_equal(h['continuous/layer/1/intensity'][0],counts)


def test_v3_regional_bins_ignore_calibration(tmp_path):
    from tests_staging_canonical_e2e import build_dataset
    from converter.vendor import load_experiment_config
    from converter.data_sources import open_data_source
    from converter.region_workers import extract_spatial_peak_candidates
    first=Path(build_dataset(str(tmp_path/'a')));second=Path(build_dataset(str(tmp_path/'b')))
    cal=second.with_suffix('.cal');cal.write_text(cal.read_text().replace('<AMU>100</AMU>','<AMU>121</AMU>').replace('<AMU>10000</AMU>','<AMU>12100</AMU>'))
    with open_data_source(str(first)) as reader:full=reader.info.mz_axis.astype(np.float64)
    candidates=[]
    for source in [first,second]:
        result,_=extract_spatial_peak_candidates([str(source)],full[5:-5],0,len(full)-10,[[]],
            0,True,'spatial_consensus_grid',[(float(full[5]),float(full[-6]),7)],20,
            grid_size_pixels=8,workers=1,v3_region_reader_mode='single',alignment_reference_axis=full)
        candidates.append([(c['begin_index'],c['end_index'],c['accurate_centroid_mz']) for c in result])
    assert candidates[0] and candidates[0]==candidates[1]
