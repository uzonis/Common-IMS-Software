import os
import struct

import h5py
import numpy as np
import pytest

from tests.test_cli import call
from converter.canonical_hdf5 import centroid_intensity_path, validate_canonical_hdf5
from converter.data_sources import open_data_source


@pytest.mark.parametrize("workers,compression", [
    (1, "gzip"),
    (2, "gzip"),
    (2, "none"),
])
def test_bif6_cli_preserves_raster_and_sorts_compact_channels(tmp_path, workers, compression):
    source = tmp_path / "compact.BIF6"
    first = np.arange(15, dtype="<u4")
    second = first + 20
    second[-1] = 2**32 - 1
    source.write_bytes(
        b"\x00\x00BIF6" + struct.pack("<3H", 2, 3, 5)
        + struct.pack("<Ifff", 1, 200, 199, 201) + second.tobytes()
        + struct.pack("<Ifff", 2, 100, 99, 101) + first.tobytes()
    )
    output = tmp_path / "output"
    filter_args = ["--no-compress"] if compression == "none" else ["--compress", "--compression", compression]
    result = call("convert", source, "-o", output, "--no-peak-picking", "--no-export-peak-table",
                  "--workers", str(workers), "--layers", "all", "--image-chunk-size", "4",
                  *filter_args)
    assert result.returncode == 0, result.stdout + result.stderr
    path, = output.glob("*.h5")
    assert validate_canonical_hdf5(path)["Common_HDF5_version"] == "1.3.2"
    with h5py.File(path) as h5:
        assert h5.attrs["bif6_worker_processes"] == min(workers, os.cpu_count() or 1)
        intensity_path = centroid_intensity_path(1)
        output_layer = h5["centroid/layer/1"]
        expected = np.column_stack((first, second))
        assert h5[intensity_path].chunks[0] == 4
        np.testing.assert_array_equal(h5[intensity_path][:], expected)
        np.testing.assert_array_equal(output_layer["tic_image"][:], expected.sum(axis=1))
        np.testing.assert_array_equal(output_layer["tic_spectra"][:], expected.sum(axis=0))
        np.testing.assert_array_equal(h5["sumspectra/intensity"][:], expected.sum(axis=0))


def test_bif6_rejects_extended_layout(tmp_path):
    path = tmp_path / "Collection (1) - 100.BIF6"
    header = bytearray(640)
    header[:6] = b"\x00\x00BIF6"
    struct.pack_into("<I", header, 8, 0x00100000)
    struct.pack_into("<5i", header, 32, 3, 2, 1, 0, 584)
    struct.pack_into("<3d", header, 616, 99.0, 100.0, 101.0)
    path.write_bytes(header + np.arange(6, dtype="<f8").tobytes())
    with pytest.raises(ValueError, match="reads compact BIF6"):
        open_data_source(path)


def test_bif6_compact_block_reads_one_channel_and_reuses_source_sum(tmp_path, monkeypatch):
    from converter.data_sources.compact_bif6 import BIF6Reader

    calls = []
    original = BIF6Reader.sum_spectrum

    def track_sum(reader):
        calls.append(reader.file_signature)
        return original(reader)

    monkeypatch.setattr(BIF6Reader, "sum_spectrum", track_sum)
    path = tmp_path / "compact.BIF6"
    counts = np.array([1, 2, 3, 2**32 - 1], dtype="<u4")
    path.write_bytes(b"\x00\x00BIF6" + struct.pack("<HHHIfff", 1, 2, 2, 7, 123.0, 122.0, 124.0)
                     + counts.tobytes())
    with open_data_source(path) as reader:
        assert reader.info.format_name == "iontof_bif6"
        blocks = list(reader.iter_layer_blocks(0, pixels_per_block=3))
        assert [(start, stop) for start, stop, _ in blocks] == [(0, 3), (3, 4)]
        np.testing.assert_array_equal(np.concatenate([block[:, 0] for _, _, block in blocks]), counts)
    with open_data_source(path) as reader:
        assert reader.info.sumspectrum.tolist() == [int(counts.sum())]
    assert len(calls) == 1

    payload = path.read_bytes()
    path.write_bytes(payload[:-4] + struct.pack("<I", 7))
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    with open_data_source(path) as reader:
        assert reader.info.sumspectrum.tolist() == [13]
    assert len(calls) == 2
    output = tmp_path / "output"
    run = call("convert", path, "-o", output, "--no-peak-picking", "--no-export-peak-table",
               "--workers", "2", "--image-chunk-size", "2")
    assert run.returncode == 0, run.stdout + run.stderr
    result, = output.glob("*.h5")
    with h5py.File(result) as h5:
        assert h5["centroid/layer/1/intensity"][:, 0].tolist() == [1, 2, 3, 7]
        assert h5["centroid/layer/1/tic_spectra"][:].tolist() == [13]


def test_v3_cli_preserves_uint64_counts_through_hdf5(tmp_path, monkeypatch):
    import tests_staging_canonical_e2e as fixture

    exact_count = (1 << 53) + 1
    original = fixture.make_pixel_spectrum

    def spectrum(x, y):
        values = original(x, y)
        if (x, y) == (0, 0):
            values[12] = exact_count
        return values

    monkeypatch.setattr(fixture, "make_pixel_spectrum", spectrum)
    source = fixture.build_dataset(str(tmp_path / "acquisition"))
    output = tmp_path / "output"
    result = call("convert", source, "-o", output, "--no-peak-picking", "--continuous", "--workers", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    path, = output.glob("*_continuous.h5")
    assert validate_canonical_hdf5(path)["Common_HDF5_version"] == "1.3.2"
    with h5py.File(path) as h5:
        assert h5["continuous/layer/1/intensity"].dtype == np.uint64
        assert int(h5["continuous/layer/1/intensity"][0, 12]) == exact_count
        expected_sum = sum(int(spectrum(x, y)[12]) for y in range(8) for x in range(8))
        assert int(h5["sumspectra/intensity"][12]) == expected_sum
        assert int(h5["continuous/layer/1/tic_spectra"][12]) == expected_sum
    with open_data_source(path) as reader:
        assert int(reader.read_layer_matrix(0)[0, 12]) == exact_count

