import os
import tempfile
import numpy as np
import h5py

from common_ims_viewer import CanonicalHDF5


def make_legacy(path, include_profile=True, include_centroid=True):
    xp, yp = 3, 2
    n = xp * yp
    mass = np.array([100.0, 100.5, 101.0, 101.5, 102.0], dtype=np.float64)
    spectra = (np.arange(n * mass.size, dtype=np.float32).reshape(n, mass.size) + 1)
    peak_mz = np.array([100.5, 101.5, 102.0], dtype=np.float32)
    peak_int = np.array([
        [1, 3, 2], [2, 5, 4], [3, 7, 6],
        [4, 9, 8], [5, 11, 10], [6, 13, 12],
    ], dtype=np.float32)
    with h5py.File(path, 'w') as f:
        f.attrs['hdf5_schema_version'] = 'legacy-test'
        f.attrs['export_complete'] = 1
        f.attrs['xpixels'] = xp
        f.attrs['ypixels'] = yp
        f.attrs['layer_index'] = 2
        f.attrs['FoV'] = 300.0
        f.attrs['Shots'] = 12
        f.attrs['Polarity'] = 'positive'
        if include_profile:
            f['mass'] = mass
            f['spectra'] = spectra
            f['SumSpectra'] = spectra.sum(axis=0)
            f['exported_tic_image'] = spectra.sum(axis=1)
            f['tic_image'] = spectra.sum(axis=1) + 999  # should not be preferred
        if include_centroid:
            f['master/mzs'] = peak_mz
            f['master/peaktable'] = np.zeros((peak_mz.size, 6), dtype=np.float64)
            f['master/metadata_json'] = np.bytes_('{"source": "legacy synthetic"}')
            f['peaks/intensities'] = peak_int
    return spectra, peak_mz, peak_int


with tempfile.TemporaryDirectory() as d:
    mixed = os.path.join(d, 'legacy_mixed.h5')
    spectra, peak_mz, peak_int = make_legacy(mixed, True, True)
    assert CanonicalHDF5.detect_representations(mixed) == ['centroid', 'continuous']

    c = CanonicalHDF5(mixed, representation='centroid')
    assert c.storage_layout == 'legacy_v3_worker'
    assert c.layers == ['3']
    assert c.metadata['source_layer_number'] == 3
    assert c.pixel_size_x_um == 100.0
    assert c.pixel_size_y_um == 150.0
    assert np.allclose(c.mz, peak_mz)
    assert np.allclose(c._centroid_ram['3'], peak_int)
    assert np.allclose(c.total_spectrum(0), peak_int.sum(axis=0))
    assert np.allclose(c.tic_vector(0), peak_int.sum(axis=1))
    assert c.peak_indices(0).size == peak_mz.size

    p = CanonicalHDF5(mixed, representation='continuous')
    assert p.storage_layout == 'legacy_v3_worker'
    assert np.allclose(p.mz, np.array([100, 100.5, 101, 101.5, 102]))
    assert np.allclose(p.total_spectrum(0), spectra.sum(axis=0))
    # exported_tic_image must be preferred over the vendor pre-processing TIC.
    assert np.allclose(p.tic_vector(0), spectra.sum(axis=1))
    assert np.allclose(p.peak_table_mz, peak_mz)
    assert p.peak_indices(0).size == peak_mz.size

    crop = os.path.join(d, 'legacy_crop.h5')
    c.export_cropped_hdf5(crop, 100.5, 101.5)
    cc = CanonicalHDF5(crop)
    assert cc.storage_layout == 'canonical'
    assert cc.kind == 'centroid'
    assert np.allclose(cc.mz, [100.5, 101.5])

    profile_only = os.path.join(d, 'legacy_profile.h5')
    make_legacy(profile_only, True, False)
    assert CanonicalHDF5.detect_representations(profile_only) == ['continuous']
    assert CanonicalHDF5(profile_only).kind == 'continuous'

    centroid_only = os.path.join(d, 'legacy_centroid.h5')
    make_legacy(centroid_only, False, True)
    assert CanonicalHDF5.detect_representations(centroid_only) == ['centroid']
    assert CanonicalHDF5(centroid_only).kind == 'centroid'

print('legacy V3 compatibility OK')
