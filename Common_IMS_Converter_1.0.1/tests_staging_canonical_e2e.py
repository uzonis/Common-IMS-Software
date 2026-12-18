#!/usr/bin/env python3
"""End-to-end check of the canonical-path V3 staging replacement.

Builds a synthetic V3 dataset (gzip+Fibonacci .spectra, .spectraIdx, .cal,
.meta), runs convert_one_aligned_v3_to_h5 through the native reader with real
spawned workers, asserts the staging file carries ONLY canonical payload paths
plus private _engine bookkeeping, then drives convert_v3_plan_item_to_canonical
_hdf5 against prebuilt staging files to verify the assembly side reads them.
"""
import gzip
import json
import os
import shutil
import sys
import uuid

PROJECT = str(__import__("pathlib").Path(__file__).resolve().parent)
sys.path.insert(0, PROJECT)
os.environ["IMS_CONVERTER_NATIVE_READER"] = "1"
os.environ.setdefault("IMS_CONVERTER_DIAGNOSTICS", "0")

import numpy as np  # noqa: E402

W = H = 8
NPIX = W * H
NBINS = 512
LAYERS = 1

# ---------------------------------------------------------------- encoder --
FIB = [1, 2]
while FIB[-1] < 2 ** 64:
    FIB.append(FIB[-1] + FIB[-2])


def zeckendorf(n: int):
    idx = []
    for k in range(len(FIB) - 1, -1, -1):
        if FIB[k] <= n:
            idx.append(k)
            n -= FIB[k]
            if n == 0:
                break
    assert n == 0
    return idx


def fib_encode(values) -> bytes:
    bits = []
    for v in values:
        digits = set(zeckendorf(int(v) + 1))
        hi = max(digits)
        # Decoder adds fib[k] for the bit at codeword position k (ascending),
        # and emits on the first "11" pair: terminator sits right after the
        # highest digit.
        for k in range(hi + 1):
            bits.append(1 if k in digits else 0)
        bits.append(1)  # terminator adjacent to highest digit
    while len(bits) % 8:
        bits.append(0)
    out = bytearray()
    for i in range(0, len(bits), 8):
        b = 0
        for j in range(8):
            b = (b << 1) | bits[i + j]
        out.append(b)
    out.extend(b"\x00" * 8)
    return bytes(out)


def make_pixel_spectrum(x: int, y: int) -> np.ndarray:
    bins = np.arange(NBINS, dtype=np.float64)
    amp = 10000.0 * (1.0 + 0.1 * (x + y))
    spec = np.zeros(NBINS, dtype=np.int64)
    for center, width in ((100, 4), (250, 6), (400, 3)):
        spec += (amp * np.exp(-0.5 * ((bins - center) / width) ** 2)).astype(np.int64)
    spec += ((x * 512 + y * 7 + np.arange(NBINS)) % 13).astype(np.int64)
    return spec


def build_dataset(folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    spectra = {}
    for y in range(H):
        for x in range(W):
            spectra[(x, y)] = make_pixel_spectrum(x, y)
    sumspectra = np.zeros(NBINS, dtype=np.int64)
    for spec in spectra.values():
        sumspectra += spec

    payload = bytearray()
    offsets = []
    for y in range(H):
        for x in range(W):
            offsets.append(len(payload))
            payload += gzip.compress(fib_encode(spectra[(x, y)]))
    offsets.append(len(payload))
    base = os.path.join(folder, "synth")
    with open(base + ".spectra", "wb") as fh:
        fh.write(bytes(payload))
    np.asarray(offsets, dtype="<i8").tofile(base + ".spectraIdx")

    intensity_grid = [[float(x + y + 1) for x in range(W)] for y in range(H)]
    meta = {
        "Version": "synthetic-e2e",
        "DataFileName": "synth",
        "SumSpectra": [int(v) for v in sumspectra],
        "Data": {
            "BinsPerPixel": NBINS,
            "LayerPixelWidth": W,
            "LayerPixelHeight": H,
            "SecondsPerBin": 1e-5,
            "TilePixelWidth": W,
            "TilePixelHeight": H,
            "ChunkWidth": W,
            "ChunkHeight": H,
            "ChunksPerTileX": 1,
            "ChunksPerTileY": 1,
            "Layers": [{"Chunks": [[{"Intensities": intensity_grid}]]}],
        },
        "Method": {
            "Layers": LAYERS,
            "DelayT0": 0.5,
            "Shots": 100,
            "TileSize": 100,
            "Gun": "Bi",
            "AnodeVoltage": 25000,
            "ChargeState": 2,
            "IonSpecies": "Bi",
            "SourcePath": "private-vendor-location",
            "DutyCycle": 10,
            "BiasVoltage": 2000,
            "Polarity": "negative",
            "StartMass": 50.0,
            "EndMass": 1000.0,
            "Xtiles": 1,
            "Ytiles": 1,
            "MassRange": "1",
            "QuadStart": 0,
            "QuadEnd": 0,
        },
        "Location": {"X": 0, "Y": 0, "Z": 0},
    }
    with gzip.open(os.path.join(folder, "synth.meta"), "wb") as fh:
        fh.write(json.dumps(meta).encode("utf-8"))
    with open(base + ".cal", "w", encoding="utf-8") as fh:
        fh.write(
            '<?xml version="1.0"?>\n<MassCalibration><CalibrationTables><CalibrationTable>'
            "<CalibrationPoints>"
            "<CalibrationPoint><AMU>100</AMU><ArrivalTime>100</ArrivalTime><Label>a</Label></CalibrationPoint>"
            "<CalibrationPoint><AMU>10000</AMU><ArrivalTime>1000</ArrivalTime><Label>b</Label></CalibrationPoint>"
            "</CalibrationPoints></CalibrationTable></CalibrationTables></MassCalibration>\n"
        )
    return os.path.join(folder, "synth.meta")


def main() -> None:
    import h5py

    from converter.canonical_hdf5 import ENGINE_GROUP, centroid_intensity_path, continuous_intensity_path
    from converter.conversion import (
        STAGING_LAYER,
        convert_one_aligned_v3_to_h5,
        integrate_master_peaks,
    )
    from converter.models import BatchExportPlan, ExportSettings, PeakPickingSettings
    from converter.native_reader import NativeExperiment, load_native_experiment_config
    from converter.spectrum_decode import decode_spectrum

    workdir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"staging_e2e_{uuid.uuid4().hex[:8]}")
    os.makedirs(workdir, exist_ok=True)
    try:
        # ---- encoder round-trip through the repo's own decoder ----
        probe = make_pixel_spectrum(3, 4)
        decoded = decode_spectrum(gzip.compress(fib_encode(probe)), NBINS)
        assert np.array_equal(decoded, probe.astype(np.uint64)), "Fibonacci encoder does not round-trip"
        print("encoder round-trip: OK")

        # ---- dataset + native reader sanity ----
        meta_path = build_dataset(workdir)
        exp = NativeExperiment(meta_path)
        assert np.array_equal(exp.ReadSpectra(2, 5), make_pixel_spectrum(2, 5).astype(np.int32))
        assert exp.GetIntensity(0, 0, 0, 5, 2) == 8.0  # x=2,y=5 -> 2+5+1+... grid value
        exp.Dispose()
        cfg = load_native_experiment_config(meta_path)
        print("synthetic dataset + native reader: OK")

        # ---- Part B: real staging conversion with spawned workers ----
        stage_path = os.path.join(workdir, "layer_1.h5")
        convert_one_aligned_v3_to_h5(
            meta_path=meta_path,
            out_h5_path=stage_path,
            reference_mass_axis=cfg.mass_axis,
            aligned_sum_spectrum=cfg.sumspectra,
            alignment_ops=[],
            final_i0=0,
            final_i1=NBINS,
            layer_index=0,
            compression=None,
            workers=2,
            do_peak_picking=True,
            save_raw=True,
            peak_ranges=[(float(cfg.mass_axis[1]), float(cfg.mass_axis[-2]), 21)],
            numpeaks_per_range=30,
            peak_processing=None,
            row_block_target_mib=8,
            log_callback=lambda m: print("   [conv]", m),
        )

        expected = np.zeros((NPIX, NBINS), dtype=np.float32)
        for y in range(H):
            for x in range(W):
                expected[y * W + x] = make_pixel_spectrum(x, y).astype(np.float32)

        with h5py.File(stage_path, "r") as h5:
            top = set(h5.keys())
            assert top == {"continuous", "centroid", ENGINE_GROUP}, f"unexpected staging roots: {top}"
            cont = np.asarray(h5[continuous_intensity_path(STAGING_LAYER)])
            assert cont.dtype == np.dtype('uint32')
            assert cont.shape == (NPIX, NBINS)
            assert np.array_equal(cont, expected), "continuous payload mismatch"
            assert np.array_equal(np.asarray(h5["continuous/mz"]), cfg.mass_axis.astype(np.float32))
            tic = np.asarray(h5[f"{ENGINE_GROUP}/vendor_tic_image"])
            assert tic.dtype == np.dtype('uint32')
            expected_tic = np.array([float(x + y + 1) for y in range(H) for x in range(W)], dtype=np.float32)
            assert np.array_equal(tic, expected_tic), f"vendor TIC mismatch: {tic[:8]} vs {expected_tic[:8]}"
            table = np.asarray(h5[f"{ENGINE_GROUP}/peaktable"])
            mzs = np.asarray(h5["centroid/mz"])
            cent = np.asarray(h5[centroid_intensity_path(STAGING_LAYER)])
            assert cent.dtype == np.dtype('uint32')
            assert table.shape[0] == mzs.size == cent.shape[1] and table.shape[0] > 0, "no peaks detected"
            assert np.array_equal(cent, integrate_master_peaks(expected, table)), "centroid payload mismatch"
            assert float(h5.attrs["export_complete"]) == 1.0
            assert int(h5.attrs["failed_pixel_count"]) == 0
            assert h5[f"{ENGINE_GROUP}/quality/failed_pixel_mask"].shape == (NPIX,)
            meta_json = h5[f"{ENGINE_GROUP}/metadata_json"][()]
            assert b"peak_ranges" in (meta_json if isinstance(meta_json, bytes) else str(meta_json).encode())
        print(f"staging layout: OK (continuous+centroid payload, _engine bookkeeping, {table.shape[0]} peaks)")

        # ---- Part C: canonical assembly reading the staging file ----
        import converter.v3_canonical_conversion as vcc

        def fake_convert(*, out_h5_path: str, **_kw):
            shutil.copyfile(stage_path, out_h5_path)
            return out_h5_path

        vcc.convert_one_aligned_v3_to_h5 = fake_convert
        plan = BatchExportPlan(
            input_paths=[meta_path],
            spectrum_names=["synth"],
            reference_input_path=meta_path,
            reference_polarity="negative",
            output_dir=workdir,
            reference_mass=cfg.mass_axis,
            reference_time=cfg.time_axis,
            aligned_sum_data=cfg.sumspectra.reshape(-1, 1).astype(np.float32),
            operations_by_spec=[[]],
            export=ExportSettings(
                layer_selection_expression="all",
                compression=None,
                workers=1,
                save_continuous=True,
                row_block_target_mib=8,
            ),
            peak=PeakPickingSettings(
                enabled=True,
                master_table_mode="per_file",
                peak_ranges=[(float(cfg.mass_axis[1]), float(cfg.mass_axis[-2]), 21)],
                peak_range_settings=[{
                    "mass_min": float(cfg.mass_axis[1]),
                    "mass_max": float(cfg.mass_axis[-2]),
                    "num_peaks_limit": 30,
                }],
                numpeaks_per_range=30,
                centroid_storage="combined",
            ),
            final_i0=0,
            final_i1=NBINS,
            final_n_bins=NBINS,
            created_utc="test",
        )
        out_centroid = os.path.join(workdir, "out.h5")
        outputs = vcc.convert_v3_plan_item_to_canonical_hdf5(
            plan, 0, out_centroid, master_result=None, log_callback=lambda m: print("   [asm]", m)
        )
        assert len(outputs) == 2, outputs
        with h5py.File(out_centroid, "r") as h5:
            assert np.array_equal(np.asarray(h5[centroid_intensity_path(1)]), cent)
            # Staging now retains float64 masses. The final writer applies its
            # selected storage precision exactly once (float32 in this plan).
            exported_axis=np.asarray(h5["centroid/mass_range/mz"])
            assert mzs.dtype==np.dtype('float64')
            assert np.array_equal(exported_axis,mzs.astype(exported_axis.dtype))
            assert "peaktable" not in h5 and "peakpicking" not in h5, "root-level peak branches returned"
            picking = h5["centroid/peakpicking"]
            np.testing.assert_array_equal(picking["peaktable"][:],table[:,:5])
            assert list(picking["peaktable"].attrs["columns"]) == ["begins","ends","midpoint","centroid","areas"]
            assert str(picking["peaktable"].attrs["index_axis"]) == "/sumspectra/mz"
            assert picking["peakinfo"].shape == (len(table),12)
            assert h5["centroid/layer/1/tic_spectra"].shape == (len(mzs),)
            np.testing.assert_allclose(h5["centroid/layer/1/tic_spectra"][:],cent.sum(0,dtype=np.float64))
        continuous_out = [p for p in outputs if os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(out_centroid))][0]
        with h5py.File(continuous_out, "r") as h5:
            assert np.array_equal(np.asarray(h5[continuous_intensity_path(1)]), expected)
            assert ENGINE_GROUP not in h5, "private engine group leaked into public output"
            assert "peakpicking" not in h5 and "peaktable" not in h5, "peak branches leaked into continuous file"
        print("canonical assembly: OK (centroid + continuous outputs match staging payload)")
        print("ALL E2E CHECKS PASSED")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
