"""Peak source filename traceability, export round-trip, and HDF5 persistence."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np
import h5py

from tests_peak_source_fixtures import make_plan, fake_open
from converter import consensus_readers, orchestration
from converter.peak_provenance import peak_source_details
from converter.peak_tables import export_master_peak_table_to_file, import_master_peak_table_from_file
from converter.review_logic import filter_master_result_for_review, _master_peak_metadata_rows
from converter.canonical_hdf5 import CanonicalHDF5Writer, CanonicalHDF5Layout, build_peak_records


def assert_source(result, index, filename):
    row = _master_peak_metadata_rows(result['source_metadata'], len(result['mzs']))[index]
    names = [item['name'] for item in peak_source_details(row)]
    assert names == [filename], (result['mzs'][index], names)
    assert len(row['source_image_paths']) == 1


def test_global_and_perfile_sources():
    plan = make_plan('spatial_consensus_grid')
    plan.peak.consensus_min_image_support = 1
    plan.peak.peak_range_settings[0]['consensus_min_image_support'] = 1
    with patch.object(consensus_readers, 'open_data_source', side_effect=fake_open), \
         patch('converter.data_sources.open_data_source', side_effect=fake_open), \
         patch('converter.resource_scheduler.jobs_for_plan', wraps=__import__('converter.resource_scheduler', fromlist=['jobs_for_plan']).jobs_for_plan):
        result = orchestration.generate_global_master_table_for_plan(plan)
    expected = []
    for path in plan.meta_paths:
        with fake_open(path) as reader:
            matrix = reader.read_layer_matrix(0).astype(float)
            expected.append((matrix[0] / matrix[0].sum()).astype(np.float32).astype(float))
    np.testing.assert_allclose(result["review_spectrum"], np.mean(expected, axis=0))
    i0 = int(np.argmin(abs(result['mzs'] - 120)))
    i1 = int(np.argmin(abs(result['mzs'] - 170)))
    assert_source(result, i0, 'first.imzML')
    assert_source(result, i1, 'second.imzML')

    with patch.object(consensus_readers, 'open_data_source', side_effect=fake_open), \
         patch('converter.data_sources.open_data_source', side_effect=fake_open), \
         patch('converter.resource_scheduler.jobs_for_plan', wraps=__import__('converter.resource_scheduler', fromlist=['jobs_for_plan']).jobs_for_plan):
        per_file = orchestration.generate_per_file_master_tables_for_plan(
            replace(plan, peak=replace(plan.peak, master_table_mode='per_file_spatial_consensus_grid')))
    for entry, spectrum in zip(per_file, expected, strict=True):
        np.testing.assert_allclose(entry["review_spectrum"], spectrum)
    assert_source(per_file[0], 0, 'first.imzML')
    assert_source(per_file[1], 0, 'second.imzML')
    return plan, result


def test_all_sumspectra_evidence():
    plan = make_plan('all_sumspectra')
    result = orchestration.generate_global_master_table_for_plan(plan)
    np.testing.assert_allclose(result["review_spectrum"], plan.aligned_sum_data.mean(axis=1))
    assert result['mzs'].size, 'Synthetic summed spectra should generate peaks'
    for index, mz in enumerate(result['mzs']):
        row = result['source_metadata']['peak_stats'][index]
        names = row['source_image_names']
        if abs(mz - 120) < 2:
            assert names == ['first.imzML'], (mz, names)
        if abs(mz - 170) < 2:
            assert names == ['second.imzML'], (mz, names)
        assert row['source_evidence'] == 'independently_detected_in_aligned_image_sumspectrum'


def test_export_import_and_hdf5():
    plan, result = test_global_and_perfile_sources()
    with TemporaryDirectory() as temp:
        out = Path(temp)
        for ext in ('csv', 'xlsx'):
            peak_path = out / f'peak_sources.{ext}'
            export_master_peak_table_to_file(str(peak_path), result['peaktable'], result['mzs'],
                                             plan.reference_mass, result['source_metadata'])
            import pandas as pd
            df = pd.read_csv(peak_path) if ext == 'csv' else pd.read_excel(peak_path)
            assert 'source_image_names' in df.columns
            assert 'source_image_paths' in df.columns
            assert 'source_image_details' in df.columns
            assert json.loads(df.iloc[0]['source_image_details'])
            table, mzs, meta = import_master_peak_table_from_file(str(peak_path), plan.reference_mass)
            assert len(mzs) == len(result['mzs'])
            for i, stat in enumerate(meta['peak_stats']):
                assert peak_source_details(stat)

        review = filter_master_result_for_review(result, plan.reference_mass, [
            {'mass_min': 100, 'mass_max': 140, 'min_area': 0, 'min_snr': 0,
             'min_regions': 0, 'decimal_filter_enabled': False}])
        assert review['mzs'].size
        assert len(_master_peak_metadata_rows(review['source_metadata'], len(review['mzs']))) == len(review['mzs'])
        for stat in _master_peak_metadata_rows(review['source_metadata'], len(review['mzs'])):
            assert stat['source_image_names']

        stats = _master_peak_metadata_rows(result['source_metadata'], len(result['mzs']))
        records = build_peak_records(result['peaktable'], result['mzs'], plan.reference_mass, stats)
        h5path = out / 'source_names.h5'
        with CanonicalHDF5Writer(str(h5path), xpixels=2, ypixels=2, layers=1,
               sumspectrum_mz=plan.reference_mass, sumspectrum_intensity=np.zeros_like(plan.reference_mass),
               continuous_mz=None, centroid_mz=result['mzs'], peak_records=records,
               peak_ranges=[{'mass_min': 100, 'mass_max': 199}],
               master_peaktable=result['peaktable'],
               peak_source_details=[peak_source_details(stat) for stat in stats],
               layout=CanonicalHDF5Layout(continuous=False, centroid=True)) as writer:
            writer.write_centroid_block(1, 0, 4, np.ones((4, len(result['mzs']))))
        with h5py.File(h5path, 'r') as handle:
            source=handle['centroid/peakpicking/source_image']
            names=source['image_index']['source_file']
            links=source['peaks'][:]
            assert len(names) and all(names)
            assert set(links[:,0].astype(int))==set(range(len(result['mzs'])))



if __name__ == '__main__':
    test_all_sumspectra_evidence()
    test_export_import_and_hdf5()
    print('Peak source provenance tests passed')
