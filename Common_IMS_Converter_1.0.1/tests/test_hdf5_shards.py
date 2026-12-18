import h5py
import numpy as np
import pytest

from converter.canonical_hdf5 import CanonicalHDF5Layout, CanonicalHDF5Writer
from converter.filters import ALL_ALGORITHMS, plugin_available, plugin_algorithm
from converter.hdf5_shards import compress_block


@pytest.mark.parametrize("compression", ALL_ALGORITHMS)
@pytest.mark.parametrize("layout", ["combined", "individual_ranges"])
def test_direct_chunks_match_regular_writes_for_two_layers(tmp_path, compression, layout):
    if plugin_algorithm(compression) and not plugin_available():
        pytest.skip("hdf5plugin unavailable")
    rows = 19
    axis = np.arange(100, 4205, dtype=np.float32)
    spectra = np.arange(rows * axis.size, dtype=np.uint64).reshape(rows, axis.size) % 17
    spectra[0, 3] = 2**53 + 1
    ranges = [
        {"mass_min": 100, "mass_max": 695},
        {"mass_min": 690, "mass_max": 700},
        {"mass_min": 6000, "mass_max": 6010},
    ]
    options = dict(
        xpixels=rows, ypixels=1, layers=2, source_layer_numbers=[3, 5],
        continuous_mz=axis, centroid_mz=None, peak_records=None, sumspectrum_mz=axis,
        sumspectrum_intensity=spectra.sum(axis=0, dtype=np.uint64),
        intensity_dtype="uint64", layout=CanonicalHDF5Layout(
            continuous=True, centroid=False, continuous_storage=layout,
        ), peak_ranges=ranges, compression=compression, row_chunk=13,
    )
    usual_path, merged_path = tmp_path / "usual.h5", tmp_path / "merged.h5"
    with CanonicalHDF5Writer(str(usual_path), **options) as usual, CanonicalHDF5Writer(
        str(merged_path), **options,
    ) as merged:
        spec = merged.compressed_block_spec("continuous")
        for layer in (1, 2):
            matrix = spectra + (layer - 1)
            for start, end in ((13, 19), (0, 13)):
                usual.write_continuous_block(layer, start, end, matrix[start:end])
                with h5py.File.in_memory() as shard:
                    packed = compress_block(shard, "continuous", matrix[start:end], spec,
                                            merged.comp, merged.comp_opts)
                merged.write_compressed_block("continuous", layer, start, end, packed)
                with pytest.raises(ValueError, match="overlap"):
                    merged.write_compressed_block("continuous", layer, start, end, packed)

    def compare(name, expected):
        if isinstance(expected, h5py.Dataset):
            actual = merged[name]
            np.testing.assert_array_equal(actual[:], expected[:], err_msg=name)
            assert actual.dtype == expected.dtype
            assert actual.chunks == expected.chunks
            if expected.ndim == 2 and expected.chunks:
                for selection in expected.iter_chunks():
                    offset = tuple(axis_slice.start for axis_slice in selection)
                    assert actual.id.read_direct_chunk(offset) == expected.id.read_direct_chunk(offset), name

    with h5py.File(usual_path, "r") as usual, h5py.File(merged_path, "r") as merged:
        assert merged.attrs["export_complete"] == 1
        usual.visititems(compare)
