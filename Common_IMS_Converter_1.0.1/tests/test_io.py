from pathlib import Path
import gzip, json, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

from converter import native_reader as reader
from converter import spectrum_decode as codec

def test_actual_decoder_is_reported():
    status=reader.decoder_status()
    assert status['acquisition_reader']=='Python NativeExperiment'
    assert not status['vendor_dotnet_used']
    if status['library_path']:
        assert status['library_version'].startswith('ims_native 0.8.0 ABI3 ')

def test_acquisition_stage_positions_are_preserved(synthetic_meta):
    from converter.native_reader import load_native_experiment_config
    config=load_native_experiment_config(synthetic_meta)
    assert (config.x_position,config.y_position,config.z_position)==(0.,0.,0.)

def test_worker_threads_respect_process_allocation(monkeypatch):
    import multiprocessing as mp
    from types import SimpleNamespace
    monkeypatch.delenv('IMS_CONVERTER_DECODE_THREADS',raising=False)
    monkeypatch.setattr(reader,'_get_combined',lambda:object())
    monkeypatch.setattr(mp,'current_process',lambda:SimpleNamespace(name='SpawnPoolWorker-1'))
    assert reader.decode_threads_default()==1
    monkeypatch.setenv('IMS_CONVERTER_DECODE_THREADS','3')
    assert reader.decode_threads_default()==3

@pytest.mark.parametrize('bad',[
    {'Data':{'BinsPerPixel':512},'SumSpectra':[0]*512},
    {'Data':{},'SumSpectra':[]},
])
def test_incomplete_metadata_has_actionable_error(tmp_path,bad):
    path=tmp_path/'bad.meta';path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='required V3 metadata fields'):reader.NativeExperiment(path)

def test_uint64_limits_and_thread_safety():
    from tests_staging_canonical_e2e import fib_encode
    values = np.array([0, 1, 2, 65535, 2**31, 2**32 + 1, 2**53 + 1, 2**64 - 1], dtype=np.uint64)
    block = gzip.compress(fib_encode(values))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: codec.decode_spectrum(block, len(values)), range(16)))
    for result in results:
        assert result.dtype == np.uint64
        np.testing.assert_array_equal(result, values)


@pytest.mark.parametrize('block',[b'garbage',gzip.compress(b'\x00'*8),gzip.compress(b'\xaa'*20),gzip.compress(b'\xff'*1000)])
def test_bad_spectra_fail_explicitly(block):
    with pytest.raises(ValueError):
        codec.decode_spectrum(block, 2)


def test_missing_library_has_no_python_fallback(monkeypatch, synthetic_meta):
    from tests_staging_canonical_e2e import fib_encode
    monkeypatch.setattr(codec, '_NATIVE', None)
    with pytest.raises(RuntimeError, match="native V3 library"):
        codec.decode_spectrum(gzip.compress(fib_encode([1, 7])), 2)
    with pytest.raises(RuntimeError, match="native V3 library"):
        reader.NativeExperiment(synthetic_meta)


def test_batch_validation_and_merged_read_order(synthetic_meta):
    exp=reader.NativeExperiment(synthetic_meta)
    try:
        calls=[];original=exp._read_block
        def spy(start,end):
            calls.append((start,end));return original(start,end)
        exp._read_block=spy
        indices=list(reversed(range(64)))+[0,63]
        spectra=exp.read_pixels(indices,threads=2)
        assert len(calls)==1 and calls[0]==(0,exp._spectra_size)
        from tests_staging_canonical_e2e import make_pixel_spectrum
        for p,got in zip(indices,spectra):np.testing.assert_array_equal(got,make_pixel_spectrum(p%8,p//8))
        with pytest.raises(ValueError,match='counts differ'):exp.read_spectra_batch([0,1],[0])
        with pytest.raises(IndexError):exp.ReadSpectra(-1,0)
        assert exp.read_pixels([-1])[0] is None
    finally:exp.Dispose()

def test_reader_facade_uses_batched_physical_reads(synthetic_meta):
    from converter.data_sources.v3_reader import V3DataReader
    from tests_staging_canonical_e2e import make_pixel_spectrum
    source=V3DataReader(str(synthetic_meta))
    try:
        exp=source._open_experiment();calls=[];original=exp._read_block
        def spy(start,end):calls.append((start,end));return original(start,end)
        exp._read_block=spy
        actual=source.read_layer_matrix(0)
        expected=np.stack([make_pixel_spectrum(x,y) for y in range(8) for x in range(8)])
        np.testing.assert_array_equal(actual,expected)
        assert len(calls)==1
    finally:source.close()

def _make_tiled_acquisition(folder, has_chunk_coordinates):
    from tests_staging_canonical_e2e import build_dataset, fib_encode, make_pixel_spectrum

    path = Path(build_dataset(str(folder)))
    doc = json.loads(gzip.decompress(path.read_bytes()))
    doc["Data"].update(TilePixelWidth=4, TilePixelHeight=4, ChunkWidth=2, ChunkHeight=2,
                       ChunksPerTileX=2, ChunksPerTileY=2)
    doc["Method"].update(Xtiles=2, Ytiles=2)
    image = np.array([[make_pixel_spectrum(x, y) for x in range(8)] for y in range(8)])
    if has_chunk_coordinates:
        doc["Version"] = 3.1
        doc["Data"]["Layers"][0]["Chunks"] = [
            [
                {
                    "X": cx, "Y": cy,
                    "Intensities": image[cy*2:cy*2+2, cx*2:cx*2+2].sum(axis=2).tolist(),
                }
                for cx in range(4)
            ]
            for cy in range(4)
        ]

    # Store whole tiles in raster order, then the chunks and pixels within each tile.
    blocks = [
        gzip.compress(fib_encode(image[y, x]))
        for tile_y in range(0, 8, 4)
        for tile_x in range(0, 8, 4)
        for chunk_y in range(tile_y, tile_y + 4, 2)
        for chunk_x in range(tile_x, tile_x + 4, 2)
        for y in range(chunk_y, chunk_y + 2)
        for x in range(chunk_x, chunk_x + 2)
    ]
    path.with_suffix(".spectra").write_bytes(b"".join(blocks))
    np.array([0] + list(np.cumsum([len(block) for block in blocks])), dtype="<i8").tofile(
        path.with_suffix(".spectraIdx"),
    )
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    return path, image


@pytest.mark.parametrize("has_chunk_coordinates", [False, True])
def test_multiple_tiles_and_chunks_keep_raster_results(tmp_path, has_chunk_coordinates):
    path, image = _make_tiled_acquisition(tmp_path / "multi", has_chunk_coordinates)
    exp = reader.NativeExperiment(path)
    try:
        ys, xs = np.indices(image.shape[:2])
        spectra = exp.read_spectra_batch(xs.ravel(), ys.ravel(), threads=4)
        np.testing.assert_array_equal(np.array(spectra).reshape(image.shape), image)
        if has_chunk_coordinates:
            np.testing.assert_array_equal(exp._intensity_layer(0), image.sum(axis=2))
    finally:
        exp.Dispose()


@pytest.mark.parametrize("mode, workers", [("single", 1), ("multi", 2)])
def test_v31_tiled_profile_centroid_and_tic_export_in_raster_order(tmp_path, mode, workers):
    import h5py
    from tests.test_cli import call

    path, image = _make_tiled_acquisition(tmp_path / "multi", has_chunk_coordinates=True)
    output = tmp_path / "out"
    result = call("convert", path, "-o", output, "--workers", str(workers),
                  "--v3-reader-mode", mode, "--image-chunk-size", "7",
                  "--compression", "gzip", "--peak-picking", "--continuous",
                  "--master-source", "per_file")
    assert result.returncode == 0, result.stdout + result.stderr
    profile_path, = output.glob("*_continuous.h5")
    centroid_path, = [name for name in output.glob("*.h5") if name != profile_path]
    raster = image.reshape((-1, image.shape[-1]))
    with h5py.File(profile_path) as h5:
        np.testing.assert_array_equal(h5["continuous/layer/1/intensity"][:], raster)
        np.testing.assert_array_equal(h5["continuous/layer/1/tic_image"][:], raster.sum(axis=1))
    with h5py.File(centroid_path) as h5:
        table = h5["centroid/peakpicking/peaktable"][:]
        assert len(table)
        expected = np.stack([raster[:, int(first):int(last)+1].sum(axis=1)
                             for first, last in table[:, :2]], axis=1)
        np.testing.assert_array_equal(h5["centroid/layer/1/intensity"][:], expected)
        np.testing.assert_array_equal(h5["centroid/layer/1/tic_image"][:], expected.sum(axis=1))

def test_real_image_all_pixels_and_file_order():
    path=Path(__file__).resolve().parents[2]/'230302033_DOPE Control NEG 2'/'230302033_DOPE Control NEG 2.meta'
    path=Path(os.environ.get('IMS_TEST_META',path))
    if not path.is_file():pytest.skip('External acquisition absent; set IMS_TEST_META.')
    exp=reader.NativeExperiment(path)
    try:
        total=np.zeros(exp.bins,dtype=np.uint64)
        calls=[];original=exp._read_block
        def spy(start,end):calls.append((start,end));return original(start,end)
        exp._read_block=spy
        # Read 64 physical, adjacent spectra per batch. Output mapping is
        # tested separately by the independent multi-tile fixture above.
        count=exp.layer_w*exp.layer_h*exp.layers
        for start in range(0,count,64):
            batch=exp.read_pixels(range(start,min(count,start+64)),threads=4)
            assert all(value is not None for value in batch)
            for value in batch:total+=value
        np.testing.assert_array_equal(total,exp.sum_spectra)
        assert len(calls)==(count+63)//64
        assert all(left[1]<=right[0] for left,right in zip(calls,calls[1:]))
        assert int(exp.ReadSpectra(127,127).sum())==446854
    finally:exp.Dispose()
