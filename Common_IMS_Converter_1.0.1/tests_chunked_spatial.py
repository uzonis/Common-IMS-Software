"""Chunked spatial-consensus tests; run without the Ionoptika DLL or Windows.

Verifies that intra-region pixel chunking produces the SAME merged regional
spectra and peak candidates as the legacy whole-region path, using a fake
vendor reader injected through the module's test hooks.
"""
import multiprocessing as mp
import os
import threading
import numpy as np

from converter import region_workers as rwc
from converter.models import ExperimentConfig

ORIGINAL_GENERATE_GRID_REGIONS = rwc.generate_grid_regions


def make_cfg(xpixels=8, ypixels=8, layers=1, n_bins=80):
    # Source axis WIDER than the reference axis -> forces the resampler.
    return ExperimentConfig(
        xpixels=xpixels, ypixels=ypixels, layers=layers, chunk_h=4, chunk_w=4,
        time_axis=np.zeros(1), mass_axis=np.linspace(90.0, 210.0, n_bins),
        shots=1, FoV=1, sumspectra=np.zeros((layers, n_bins)), gun="test",
        dutycycle=1, biasvoltage=1, polarity="+", startmass=90.0, endmass=210.0,
        xtiles=1, ytiles=1, quadstart=0, quadend=0, version="test",
    )


LOCK_MASS_OPS = [{"type": "lock_mass", "coeffs": [1.0002, -0.05]}]


def fake_spectrum(x, y, mass_axis):
    """Deterministic profile spectrum with two Gaussian peaks."""
    axis = mass_axis
    gauss = lambda c, w, a: a * np.exp(-0.5 * ((axis - c) / w) ** 2)
    base = 0.02 + 0.001 * ((x * 31 + y * 7) % 13)
    profile = base + gauss(120.0, 1.5, 1.0 + 0.01 * x) + gauss(160.0, 2.0, 0.6 + 0.01 * y)
    return np.rint(100_000 * profile).astype(np.uint64)


class FakeExperiment:
    """Returns a spectrum padded to size src_i1 with zeros before src_i0,
    like the vendor reader returning the full source spectrum."""
    def __init__(self, mass_axis, src_i0):
        self._axis = mass_axis
        self._pad = int(src_i0)

    def ReadSpectra(self, x, y, layer):  # noqa: N802 (vendor signature)
        core = fake_spectrum(int(x), int(y), self._axis)
        if self._pad > 0:
            core = np.concatenate([np.zeros(self._pad, dtype=np.uint64), core])
        return core


def fake_worker_init(meta_path, layer_index, src_i0, src_i1, xpixels, ypixels,
                     source_mass, reference_mass, final_i0, final_i1,
                     alignment_ops, use_alignment, cancel_event,
                     peak_ranges, numpeaks, peak_processing, activity_queue=None):
    from converter import region_workers as rw
    from converter.alignment import (arrays_close, prepare_linear_resampler,
                                        compile_alignment_operations)
    source = np.asarray(source_mass, dtype=np.float64)
    reference = np.asarray(reference_mass, dtype=np.float64)
    match = arrays_close(source, reference)
    rw._REGION_WORKER_EXP = FakeExperiment(source, int(src_i0))
    rw._REGION_WORKER_CFG = {"xpixels": int(xpixels), "ypixels": int(ypixels)}
    rw._REGION_WORKER_LAYER_INT32 = int(layer_index)
    rw._REGION_WORKER_SRC_I0 = int(src_i0)
    rw._REGION_WORKER_SRC_I1 = int(src_i1)
    rw._REGION_WORKER_SOURCE_MASS = source
    rw._REGION_WORKER_REFERENCE_MASS = reference
    rw._REGION_WORKER_AXES_MATCH = bool(match)
    rw._REGION_WORKER_SOURCE_RESAMPLER = None if match else prepare_linear_resampler(source, reference)
    rw._REGION_WORKER_FINAL_I0 = int(final_i0)
    rw._REGION_WORKER_FINAL_I1 = int(final_i1)
    rw._REGION_WORKER_COMPILED_ALIGNMENT = (
        compile_alignment_operations(reference, alignment_ops) if use_alignment else [])
    rw._REGION_WORKER_USE_ALIGNMENT = bool(use_alignment)
    rw._REGION_WORKER_INT32 = int
    rw._REGION_WORKER_CANCEL_EVENT = cancel_event
    rw._REGION_WORKER_PEAK_RANGES = peak_ranges
    rw._REGION_WORKER_NUMPEAKS = numpeaks
    rw._REGION_WORKER_PEAK_PROCESSING = dict(peak_processing or {})
    rw._REGION_WORKER_ACTIVITY_QUEUE = None


def chunk_worker_or_dropper(chunk):
    """Module-level picklable worker; drops part 0 when env switch is on."""
    if os.environ.get("IMS_TEST_DROP_CHUNK") == "1" and int(chunk.get("_part_index", -1)) == 0:
        raise RuntimeError("simulated lost chunk")
    return rwc.region_chunk_worker_process_chunk(chunk)


def run_extraction(mode, regions_builder, workers, monkeypatch_regions=True, _worker=None,
                   operations=None, use_alignment=False):
    """Run the chunked extractor end-to-end with the fake reader."""
    os.environ.setdefault("IMS_CONVERTER_CHUNK_MIN_PIXELS", "8")
    cfg = make_cfg()
    # Reference axis on a DIFFERENT grid than the source window -> forces the
    # per-pixel resampler on every spectrum.
    reference = np.linspace(100.0, 200.0, 73)
    calls = {"regions": None}

    def patched_generate_grid_regions(xpixels, ypixels, tile):
        regions = regions_builder(cfg)
        calls["regions"] = regions
        return regions

    if monkeypatch_regions and mode == "spatial_consensus_grid":
        rwc.generate_grid_regions = patched_generate_grid_regions
    try:
        candidates, metadata = rwc.extract_spatial_peak_candidates(
            ["fake.meta"], reference, 0, reference.size, [operations or []],
            layer_index=0, export_all_layers=False, mode=mode,
            peak_ranges=[(100.0, 200.0, 21)], numpeaks_per_range=50,
            grid_size_pixels=8, use_alignment=use_alignment, workers=workers,
            v3_region_reader_mode="experimental_parallel",
            _config_loader=lambda path: cfg,
            _worker_init=fake_worker_init,
            _worker_func=_worker or rwc.region_chunk_worker_process_chunk,
        )
    finally:
        if monkeypatch_regions and mode == "spatial_consensus_grid":
            rwc.generate_grid_regions = ORIGINAL_GENERATE_GRID_REGIONS
    return candidates, metadata


def one_big_region(cfg):
    # A single grid tile covering the whole 8x8 image -> forces chunking.
    return [{"name": "grid_y1_x1", "bounds": [0, 0, cfg.xpixels, cfg.ypixels],
             "coordinate_count": cfg.xpixels * cfg.ypixels}]


def many_regions(cfg):
    # 24 small tiles (like the failing 24-region image) -> no chunking needed.
    return [{"name": f"tile{i}", "bounds": [0, 0, 2, 2], "coordinate_count": 4}
            for i in range(24)]


def test_split_preserves_all_pixels_and_counts():
    regions = [{"name": "A", "bounds": [0, 0, 8, 8], "coordinate_count": 64},
               {"name": "B", "coords": [(i, 0, 0) for i in range(40)], "coordinate_count": 40}]
    tasks, enabled = rwc.split_regions_for_chunking(regions, workers=8, min_chunk_pixels=4)
    assert enabled
    from converter.roi import _iter_region_coordinates, _region_coordinate_count
    for parent in range(len(regions)):
        parent_tasks = [t for t in tasks if t["_parent_index"] == parent]
        original_coords = list(_iter_region_coordinates(regions[parent]))
        chunk_coords = [c for t in parent_tasks for c in _iter_region_coordinates(t)]
        assert sorted(chunk_coords) == sorted(original_coords), f"pixel set changed for region {parent}"
        assert sum(_region_coordinate_count(t) for t in parent_tasks) == _region_coordinate_count(regions[parent])
        assert len({t["_part_index"] for t in parent_tasks}) == len(parent_tasks)


def test_no_chunking_when_regions_already_fill_workers():
    regions = [{"name": f"r{i}", "bounds": [0, 0, 4, 4], "coordinate_count": 16} for i in range(8)]
    tasks, enabled = rwc.split_regions_for_chunking(regions, workers=4)
    assert not enabled and tasks == regions


def test_native_readers_no_vendor_cap():
    """0.7.0: no Ionoptika DLL remains, so there is no concurrent-decoder cap."""
    # 24 regions + workers=30 request -> native pool scales to the worker count.
    _, meta = run_extraction("spatial_consensus_grid", many_regions, workers=30)
    assert meta["files"][0]["region_workers"] >= 8


def test_chunked_matches_single_worker_candidates():
    candidates_multi, meta_multi = run_extraction("spatial_consensus_grid", one_big_region, workers=4)
    candidates_single, meta_single = run_extraction("spatial_consensus_grid", one_big_region, workers=1)
    assert meta_multi["files"][0]["chunking_enabled"] is True
    assert meta_single["files"][0]["chunking_enabled"] is False
    assert meta_multi["valid_regions"] == meta_single["valid_regions"] == 1
    assert meta_multi["pixels_read"] == meta_single["pixels_read"] == 64
    key = lambda c: (c["region_uid"], round(c["accurate_centroid_mz"], 3))
    assert sorted(map(key, candidates_multi)) == sorted(map(key, candidates_single))
    for a, b in zip(sorted(candidates_multi, key=key), sorted(candidates_single, key=key)):
        assert abs(a["area"] - b["area"]) <= 1e-3 * max(1.0, abs(b["area"]))


def test_merge_guard_rejects_lost_chunks():
    # A worker that drops one chunk must raise, not silently emit a partial region.
    os.environ["IMS_TEST_DROP_CHUNK"] = "1"
    try:
        run_extraction("spatial_consensus_grid", one_big_region, workers=4,
                       _worker=chunk_worker_or_dropper)
        raised = False
    except Exception:
        raised = True
    finally:
        os.environ.pop("IMS_TEST_DROP_CHUNK", None)
    assert raised


def test_fractional_alignment_matches_across_worker_counts():
    multi, meta_multi = run_extraction(
        "spatial_consensus_grid", one_big_region, workers=4,
        operations=LOCK_MASS_OPS, use_alignment=True,
    )
    single, meta_single = run_extraction(
        "spatial_consensus_grid", one_big_region, workers=1,
        operations=LOCK_MASS_OPS, use_alignment=True,
    )
    assert meta_multi["files"][0]["chunking_enabled"] is True
    assert meta_multi["files"][0]["deferred_alignment"] is False
    assert meta_multi["valid_regions"] == meta_single["valid_regions"] == 1
    key = lambda c: (c["region_uid"], round(c["accurate_centroid_mz"], 6))
    assert sorted(map(key, multi)) == sorted(map(key, single))
    assert len(multi) > 0, "no candidates produced"
    for a, b in zip(sorted(multi, key=key), sorted(single, key=key)):
        assert a["area"] == b["area"]


def main():
    test_split_preserves_all_pixels_and_counts()
    print("PASS split preserves pixels")
    test_no_chunking_when_regions_already_fill_workers()
    print("PASS no chunking when regions fill workers")
    test_native_readers_no_vendor_cap()
    print("PASS vendor reader cap")
    test_chunked_matches_single_worker_candidates()
    print("PASS chunked == single-worker candidates")
    test_merge_guard_rejects_lost_chunks()
    print("PASS merge guard")
    test_fractional_alignment_matches_across_worker_counts()
    print("PASS fractional alignment matches across worker counts")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
