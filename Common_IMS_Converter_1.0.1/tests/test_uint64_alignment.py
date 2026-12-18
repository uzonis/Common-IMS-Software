import csv
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.test_cli import call
from converter.alignment import (
    alignment_counts,
    apply_alignment_operations,
    apply_prepared_resampler,
    determine_common_valid_slice,
)
from converter.alignment_recipe import build_alignment_recipe_payload
from converter.data_sources import open_data_source
from converter.gui import alignment_window
from converter.gui.spectrum_lod import SpectrumLOD
from converter.lockmass_matching import match_lock_peak


def test_uint64_resampler_matches_exact_reference_and_respects_masks(monkeypatch):
    from converter.native_alignment import _RESAMPLE_U64

    if _RESAMPLE_U64 is None:
        pytest.skip("Native uint64 alignment kernel unavailable")
    rng = np.random.default_rng(128)
    values = rng.bit_generator.random_raw(80)
    values[:6] = [0, 3, 2**64 - 1, 2**64 - 3, 2**53 + 1, 2**53 + 3]
    left = np.concatenate(([0, 1, 2, 4, 5, 2, 4, 2], rng.integers(80, size=2000)))
    right = np.concatenate(([1, 0, 3, 5, 4, 0, 2, 0], rng.integers(80, size=2000)))
    weights = np.concatenate(([0.5] * 5 + [0, 1, np.nextafter(0.0, 1.0)], rng.random(2000)))
    valid = np.ones(len(weights), dtype=bool)
    values = np.ma.array(values, mask=np.arange(len(values)) == 79)
    mapping = dict(left=left, right=right, weight=weights, valid=valid)
    monkeypatch.setenv("IMS_CONVERTER_ALIGNMENT_BACKEND", "native")
    actual = apply_prepared_resampler(values, mapping)
    monkeypatch.setenv("IMS_CONVERTER_ALIGNMENT_BACKEND", "numpy")
    expected = apply_prepared_resampler(values, mapping)
    assert actual.dtype == np.uint64
    assert actual[:8].tolist() == [
        2, 2, 2**64 - 2, 2**53 + 2, 2**53 + 2,
        2**64 - 1, 2**64 - 1, 2**64 - 1,
    ]
    np.testing.assert_array_equal(actual.mask, expected.mask)
    np.testing.assert_array_equal(actual.compressed(), expected.compressed())


def test_uint64_edits_and_overlay_keep_one_count_differences():
    base = 2**63 + 1
    axis = np.arange(8000, dtype=np.float32)
    counts = np.full(axis.size, base, dtype=np.uint64)
    counts[500] += np.uint64(1)
    assert any(SpectrumLOD(axis, counts[:, None]).indices(0, None, 500) == 500)
    operations = [{"type": "delete_bins", "bins": [12]}, {"type": "insert_bins", "bins": [10]}]
    moved = apply_alignment_operations(counts, axis, operations)
    assert moved[500] == base + 1
    assert determine_common_valid_slice(np.ma.column_stack([moved, counts])) == (0, len(axis))


def test_lock_matching_preserves_measured_maxima_above_float64_precision():
    base = 2**60
    mass = np.arange(40, dtype=np.float32)
    reference = np.full(40, base, dtype=np.uint64)
    moving = reference.copy()
    shape = np.array([1, 2, 3, 4, 3, 1, 0], dtype=np.uint64)
    reference[16:23] += shape
    moving[17:24] += shape
    match = match_lock_peak(mass, reference, moving, mass[19], 6)
    assert match["reference_peak_bin"] == 19
    assert match["observed_peak_bin"] == 20


def test_aligned_csv_preserves_uint64_and_float32_mass(tmp_path, monkeypatch):
    path = tmp_path / "aligned.csv"
    app = alignment_window.SumSpectraAlignerWindow.__new__(alignment_window.SumSpectraAlignerWindow)
    app.mass = np.array([100.12345678, 100.543210987], dtype=np.float32)
    app.mass_col_name = "m/z"
    app.spectrum_names = ["spectrum"]
    app.data = alignment_counts(np.array([[2**53 + 1], [2**64 - 1]], dtype=np.uint64))
    app.status_var = SimpleNamespace(set=lambda value: None)
    monkeypatch.setattr(alignment_window.filedialog, "asksaveasfilename", lambda **kwargs: str(path))
    monkeypatch.setattr(alignment_window.messagebox, "showinfo", lambda *args, **kwargs: None)
    app.export_aligned_sumspectra_csv()
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    assert [int(row[1]) for row in rows] == [2**53 + 1, 2**64 - 1]
    np.testing.assert_array_equal(np.array([row[0] for row in rows], dtype=np.float32), app.mass)


def test_cli_aligned_v3_hdf5_uses_uint64_intensities_and_float32_mass(tmp_path, monkeypatch):
    import tests_staging_canonical_e2e as fixture

    odd = 2**53 + 1
    original = fixture.make_pixel_spectrum

    def spectrum(x, y):
        values = original(x, y)
        if (x, y) == (0, 0):
            values[12] = odd
        return values

    monkeypatch.setattr(fixture, "make_pixel_spectrum", spectrum)
    source = fixture.build_dataset(str(tmp_path / "acquisition"))
    with open_data_source(source) as reader:
        mass = reader.info.mz_axis
        total = reader.info.sumspectrum[12].item()
    recipe = build_alignment_recipe_payload(
        [source], ["input"], mass, [[{"type": "insert_bins", "bins": [5], "fill": "zero"}]],
    )
    recipe_path = tmp_path / "alignment.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    output = tmp_path / "output"
    result = call("convert", source, "-o", output, "--alignment", recipe_path,
                  "--no-peak-picking", "--continuous", "--precision", "float64")
    assert result.returncode == 0, result.stdout + result.stderr
    path, = output.glob("*_continuous.h5")
    with h5py.File(path) as h5:
        assert h5.attrs["Common_HDF5_version"] == "1.3.2"
        assert h5["sumspectra/mz"].dtype == np.float32
        assert h5["continuous/mass_range/mz"].dtype == np.float32
        for name in ("intensity", "tic_image", "tic_spectra"):
            assert h5[f"continuous/layer/1/{name}"].dtype == np.uint64
        assert h5["continuous/layer/1/intensity"][0, 13].item() == odd
        assert h5["sumspectra/intensity"][13].item() == total


def test_cli_fractional_alignment_of_large_profile_counts(tmp_path):
    from converter.canonical_hdf5 import CanonicalHDF5Layout, CanonicalHDF5Writer

    axis = np.arange(100, 110, dtype=np.float32)
    odd = 2**53 + 1
    counts = np.zeros(axis.size, dtype=np.uint64)
    counts[2:4] = [odd, odd + 4]
    source = tmp_path / "profile.h5"
    with CanonicalHDF5Writer(
        source, xpixels=1, ypixels=1, layers=1, continuous_mz=axis, centroid_mz=None,
        sumspectrum_mz=axis, sumspectrum_intensity=counts, peak_records=None, peak_ranges=[],
        layout=CanonicalHDF5Layout(True, False), intensity_dtype="uint64", precision="float32",
    ) as writer:
        writer.write_continuous_block(1, 0, 1, counts[None, :])
    operations = [[{"type": "lock_mass", "coeffs": [1, 0.5]}]]
    recipe = build_alignment_recipe_payload([str(source)], ["input"], axis, operations)
    recipe_path = tmp_path / "alignment.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    output = tmp_path / "output"
    result = call("convert", source, "-o", output, "--alignment", recipe_path,
                  "--no-peak-picking", "--continuous")
    assert result.returncode == 0, result.stdout + result.stderr
    path, = output.glob("*_continuous.h5")
    with h5py.File(path) as h5:
        index, = np.flatnonzero(h5["sumspectra/mz"][:] == np.float32(103))
        assert h5["sumspectra/intensity"][index].item() == odd + 2
        assert h5["continuous/layer/1/intensity"][0, index].item() == odd + 2
