from __future__ import annotations
"""Ionoptika V3 acquisition reader backed by the C shared library.

The native library maps the acquisition files, reads index offsets, validates
duplicated records, and decodes gzip/Fibonacci counts as uint64. Python handles
metadata structure, pixel coordinates, calibration and converter scheduling.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree

import numpy as np

from .models import ExperimentConfig
from .cpu_affinity import allowed_cpu_count
from .diagnostics import diagnostic_event


from . import spectrum_decode as _safe_decode


def native_reader_enabled() -> bool:
    """V3 acquisitions always use the native reader."""
    return True


def _get_combined():
    return _safe_decode._NATIVE


def decoder_status():
    library = _get_combined()
    return {
        "acquisition_reader": "Python NativeExperiment",
        "decoder": "native shared library" if library else "native shared library unavailable",
        "library_path": str(library._name) if library else None,
        "library_version": library.ims_version().decode() if library else None,
        "vendor_dotnet_used": False,
    }


def decode_threads_default() -> int:
    """Threads for in-worker parallel decode (0.3.1). Override: IMS_CONVERTER_DECODE_THREADS."""
    env = os.environ.get("IMS_CONVERTER_DECODE_THREADS", "").strip()
    if env:
        try:
            return min(allowed_cpu_count(), max(0, int(env)))
        except ValueError:
            pass
    combined = _get_combined()
    if combined is None:
        return 0  # without the combined library there is no GIL-free path; stay serial
    import multiprocessing as mp
    if mp.current_process().name != "MainProcess":
        return 1  # process pools already consume the configured CPU allocation
    try:
        return max(1, min(8, allowed_cpu_count() // 2))
    except Exception:
        return 4


# --------------------------------------------------------------------------
# Calibration (.cal) — matches MassCalibration.Update(): Fit.Line(time, sqrt(AMU))
# --------------------------------------------------------------------------

def load_cal(cal_path: Path):
    try:
        with _safe_decode.NativeFile(cal_path) as calibration:
            root = ElementTree.fromstring(calibration.metadata_bytes())
    except ElementTree.ParseError as exc:
        raise ValueError(f"{cal_path.name}: invalid calibration XML: {exc}") from exc
    pts = [(float(p.findtext("ArrivalTime")), float(p.findtext("AMU")))
           for p in root.iter("CalibrationPoint")]
    if any(not np.isfinite(t) or not np.isfinite(m) or m <= 0 for t, m in pts):
        raise ValueError(f"{cal_path.name}: calibration needs finite times and positive masses.")
    if len(pts) < 2:
        raise ValueError(
            f"{cal_path.name}: fewer than 2 calibration points "
            f"(the vendor DLL would silently produce an all-NaN mass axis)"
        )
    n = len(pts)
    sx = sum(t for t, _ in pts)
    sy = sum(m ** 0.5 for _, m in pts)
    sxx = sum(t * t for t, _ in pts)
    sxy = sum(t * m ** 0.5 for t, m in pts)
    denom = n * sxx - sx * sx
    if denom == 0:
        raise ValueError(f"{cal_path.name}: degenerate calibration (all arrival times equal)")
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope <= 0:
        raise ValueError(f"{cal_path.name}: invalid calibration coefficients.")
    return slope, intercept, pts


# --------------------------------------------------------------------------
# Native Experiment: drop-in for MassDataLibrary.Experiment
# --------------------------------------------------------------------------

def _flatten(prefix: str, obj, target: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}_{k}" if prefix else k
            if k.casefold() in {"sourcepath", "source_path", "massrange", "mass_range"}:
                continue
            if isinstance(v, dict):
                _flatten(key, v, target)
            else:
                target[key] = v


class NativeExperiment:
    """Experiment.Open/ReadSpectra/GetIntensity replacement without .NET."""

    DLL_VERSION = "ims_native 0.8.0"

    def __init__(self, meta_path: str | Path):
        open_start = time.monotonic()
        self.meta_path = Path(meta_path)
        with _safe_decode.NativeFile(self.meta_path) as metadata:
            self.doc = json.loads(metadata.metadata_bytes())
        if not isinstance(self.doc, dict):
            raise ValueError("V3 metadata must be a JSON object.")
        self.Data: Dict[str, Any] = {}
        _flatten("", self.doc, self.Data)
        if "SumSpectra" not in self.Data:
            raise ValueError(
                f"{self.meta_path.name}: .meta has no SumSpectra — "
                f"the vendor DLL would crash here with KeyNotFoundException"
            )
        self.folder = self.meta_path.parent
        required = ("Data_BinsPerPixel", "Data_LayerPixelWidth", "Data_LayerPixelHeight",
                    "Data_ChunkWidth", "Data_ChunkHeight", "Data_SecondsPerBin", "Method_DelayT0")
        missing = [name for name in required if name not in self.Data]
        if missing:
            raise ValueError(f"Missing required V3 metadata fields: {', '.join(missing)}")
        self.bins = int(self.Data["Data_BinsPerPixel"])
        self.layer_w = int(self.Data["Data_LayerPixelWidth"])
        self.layer_h = int(self.Data["Data_LayerPixelHeight"])
        layers = self.Data.get("Data_Layers") or self.Data.get("Layers")
        self.layers = int(self.Data.get("Method_Layers", len(layers) if layers else 1))
        cw, ch = int(self.Data["Data_ChunkWidth"]), int(self.Data["Data_ChunkHeight"])
        if (min(self.layer_w, self.layer_h, self.layers, self.bins, cw, ch) <= 0
                or self.bins > _safe_decode.MAX_BINS):
            raise ValueError("Invalid V3 dimensions or bin count.")
        if self.layer_w % cw or self.layer_h % ch:
            raise ValueError("Unsupported V3 geometry; full rectangular chunks are required.")
        tw = int(self.Data.get("Data_TilePixelWidth", self.layer_w))
        th = int(self.Data.get("Data_TilePixelHeight", self.layer_h))
        if (min(tw, th) <= 0 or tw % cw or th % ch or self.layer_w % tw or self.layer_h % th
                or int(self.Data.get("Data_ChunksPerTileX", tw // cw)) != tw // cw
                or int(self.Data.get("Data_ChunksPerTileY", th // ch)) != th // ch
                or int(self.Data.get("Method_Xtiles", self.layer_w // tw)) != self.layer_w // tw
                or int(self.Data.get("Method_Ytiles", self.layer_h // th)) != self.layer_h // th):
            raise ValueError("Unsupported V3 tile/chunk geometry; full rectangular chunks are required.")
        self._tile_shape = tw, th

        self._metadata_chunk_order = {}
        if self.layers == 1 and self.doc.get("Version") == 3.1 and layers:
            chunks = [chunk for row in layers[0].get("Chunks", []) for chunk in row]
            if chunks and all("X" in chunk and "Y" in chunk for chunk in chunks):
                self._metadata_chunk_order = {(chunk["X"], chunk["Y"]): i for i, chunk in enumerate(chunks)}
                expected = {(x, y) for y in range(self.layer_h // ch) for x in range(self.layer_w // cw)}
                if len(chunks) != len(expected) or self._metadata_chunk_order.keys() != expected:
                    raise ValueError("Inconsistent V3 chunk coordinates.")

        # In tiled files the metadata lists image chunks in raster order.
        # Binary records store all chunks of one tile before the next tile.
        self._single_tile_chunk_order = (
            self._metadata_chunk_order if self._tile_shape == (self.layer_w, self.layer_h) else {}
        )
        summed = self.Data["SumSpectra"]
        if isinstance(summed, list) and all(type(value) is int and value >= 0 for value in summed):
            self.sum_spectra = np.asarray(summed, dtype=np.uint64)
        else:
            self.sum_spectra = np.asarray(summed, dtype=np.float64)
        if self.sum_spectra.shape != (self.bins,) or not np.all(np.isfinite(self.sum_spectra)):
            raise ValueError("SumSpectra must be finite and match BinsPerPixel.")

        t0 = float(self.Data["Method_DelayT0"])
        dt = float(self.Data["Data_SecondsPerBin"]) * 1e6
        if not np.isfinite(t0) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("V3 time origin must be finite and bin duration positive.")
        # Vendor builds Time[] by repeated addition (num3 += num4), which
        # differs from t0 + dt*i at the 1e-15 relative level over 362k bins.
        # np.cumsum is sequential addition, so it reproduces it bit-for-bit.
        acc = np.full(self.bins, dt)
        acc[0] = t0
        self.Time = np.cumsum(acc)

        self._base = self.meta_path.with_suffix("")
        if not self._companion(".cal").is_file():
            declared = self.Data.get("DataFileName")
            if declared and Path(str(declared)).name == str(declared):
                self._base = self.folder / str(declared)
        self.slope, self.intercept, self.cal_points = load_cal(self._companion(".cal"))
        self.Mass = (self.slope * self.Time + self.intercept) ** 2
        if not np.all(np.isfinite(self.Mass)) or not np.all(np.diff(self.Mass) > 0):
            raise ValueError("Calibration must produce a finite, increasing mass axis.")

        n_pix = self.layer_w * self.layer_h * self.layers
        self._pixel_count = n_pix
        self._spectra = _safe_decode.NativeFile(self._companion(".spectra"))
        try:
            self._idx, self._last_has_tail = self._spectra.offsets(
                self._companion(".spectraIdx"), n_pix, spectrum=True)
        except BaseException:
            self._spectra.close()
            raise
        self._spectra_size = self._spectra.size
        self._closed = False
        # Prevent disposal while a worker is decoding from the shared mapping.
        self._read_lock = threading.Lock()
        self._intensity_cache: Dict[int, np.ndarray] = {}
        diagnostic_event("native_reader_open", "Native V3 reader opened",
                         meta_path=str(self.meta_path), bins=self.bins,
                         pixels=n_pix, elapsed_s=round(time.monotonic() - open_start, 3))

    # -- vendor-compatible helpers -----------------------------------------

    def __getattr__(self, name: str):
        # Mirrors Experiment.LookupAsType: Method_*/Data_*/Location_* live in Data.
        data = self.__dict__.get("Data") or {}
        if name in data:
            return data[name]
        if name in {"X", "Y", "Z"} and f"Location_{name}" in data:
            return data[f"Location_{name}"]
        raise AttributeError(name)

    def ConvertTimeToMass(self, t: float) -> float:
        return (self.slope * float(t) + self.intercept) ** 2

    def ConvertMassToTime(self, m: float) -> float:
        return (float(m) ** 0.5 - self.intercept) / self.slope

    def pixel_index(self, x: int, y: int, z: int = 0) -> int:
        x, y, z = int(x), int(y), int(z)
        if not (0 <= x < self.layer_w and 0 <= y < self.layer_h and 0 <= z < self.layers):
            raise IndexError(f"V3 pixel ({x}, {y}, {z}) is outside the acquisition.")
        cw, ch = int(self.Data["Data_ChunkWidth"]), int(self.Data["Data_ChunkHeight"])
        ppc = cw * ch
        within_chunk = (y % ch) * cw + x % cw
        if self._single_tile_chunk_order:
            return self._single_tile_chunk_order[x // cw, y // ch] * ppc + within_chunk
        tile_w, tile_h = self._tile_shape
        ppt = tile_w * tile_h
        tx, ty = x // tile_w, y // tile_h
        cx, cy = (x % tile_w) // cw, (y % tile_h) // ch
        return (self.layer_w * self.layer_h * z + (ty * (self.layer_w // tile_w) + tx) * ppt
                + (cy * (tile_w // cw) + cx) * ppc + within_chunk)

    def _companion(self, suffix: str) -> Path:
        return Path(str(self._base) + suffix)

    def _read_block(self, start: int, end: int) -> int:
        """Get an exact span of the native mapping, without copying the data."""
        return self._spectra.span(start, end)

    def _decode_record(self, pixel, pointer, length):
        return _safe_decode.decode_span(
            pointer, length, self.bins,
            allow_tail=self._last_has_tail and pixel == self._pixel_count - 1,
        )

    def _decode_pixel(self, p: int, allow_substitute: bool = True) -> np.ndarray:
        if not 0 <= p < self._pixel_count:
            raise IndexError(f"Pixel index {p} is outside the acquisition.")
        start = int(self._idx[p])
        end = int(self._idx[p + 1]) if p + 1 < len(self._idx) else self._spectra_size
        if end <= start:
            # Acquisition-software bug: this pixel's next-offset entry is
            # corrupt (real datasets carry trailing extra table entries that
            # make the block length negative; the vendor DLL throws and the
            # pixel is lost). Policy: substitute the previous pixel once.
            if allow_substitute and p > 0:
                diagnostic_event("native_reader_corrupt_index",
                                 "spectraIdx block corrupt; substituting previous pixel",
                                 meta_path=str(self.meta_path), pixel_index=int(p),
                                 start=start, next=int(end))
                return self._decode_pixel(p - 1, allow_substitute=False)
            raise ValueError(
                f"pixel index {p}: corrupt spectraIdx block ({start} -> {end}) "
                f"and no previous pixel available to substitute"
            )
        return self._decode_record(p, self._read_block(start, end), end - start)

    def _block_span(self, p: int):
        """Byte span (start, end) of pixel p's block, or None when corrupt."""
        if p < 0 or p >= self._pixel_count:
            return None
        start = int(self._idx[p])
        end = int(self._idx[p + 1]) if p + 1 < len(self._idx) else self._spectra_size
        if end <= start:
            return None
        return start, end

    # Upper bound for one merged span of consecutive pixels (chunk rows are
    # byte-adjacent in .spectra; cap keeps a pathological run from ballooning).
    MERGE_SPAN_CAP = 64 * 1024 * 1024

    def read_pixels(self, pixel_indices, threads: Optional[int] = None):
        """Decode unique records in file order and return them in caller order."""
        with self._read_lock:
            if self._closed:
                raise ValueError("V3 acquisition is closed.")
            return self._read_pixels(pixel_indices, threads)

    def _read_pixels(self, pixel_indices, threads):
        # None represents a failed pixel. Contiguous spans share one native
        # mapping lookup, and independent decodes can run on several threads.

        idxs = [int(p) for p in pixel_indices]
        results: List[Optional[np.ndarray]] = [None] * len(idxs)
        if not idxs:
            return results
        if threads is None:
            threads = decode_threads_default()

        # Plan: unique indices ascending; split into byte-adjacent runs.
        # Corrupt or non-adjacent pixels become single-pixel runs that fall
        # back to _decode_pixel (previous-pixel substitution policy).
        uniq = sorted(set(idxs))
        runs: List[List[int]] = []
        run: List[int] = []
        for p in uniq:
            span = self._block_span(p)
            if span is None:
                if run:
                    runs.append(run)
                    run = []
                runs.append([p])
                continue
            if run:
                prev = self._block_span(run[-1])
                if (prev is not None and span[0] == prev[1]
                        and span[1] - int(self._idx[run[0]]) <= self.MERGE_SPAN_CAP):
                    run.append(p)
                    continue
                runs.append(run)
            run = [p]
        if run:
            runs.append(run)

        # Obtain native pointers to the requested spans in ascending file order.
        items: List[Tuple[int, Optional[int], int, int]] = []
        for run in runs:
            first = self._block_span(run[0])
            last = self._block_span(run[-1])
            buf = None
            if first is not None and last is not None and len(run) > 0:
                try:
                    buf = self._read_block(first[0], last[1])
                except Exception:
                    buf = None
            if buf is None:
                items.extend((p, None, 0, 0) for p in run)
                continue
            base = first[0]
            for p in run:
                span = self._block_span(p)
                if span is None:
                    items.append((p, None, 0, 0))
                else:
                    items.append((p, buf, span[0] - base, span[1] - base))

        def decode(item):
            p, buf, s, e = item
            if buf is None:
                try:
                    return p, self._decode_pixel(p)
                except Exception:
                    return p, None
            try:
                vals = self._decode_record(p, buf + s, e - s)
            except Exception:
                return p, None
            if vals.size != self.bins:
                return p, None
            return p, vals

        decoded: Dict[int, Optional[np.ndarray]] = {}
        if threads <= 1 or len(items) == 1:
            for item in items:
                p, vals = decode(item)
                decoded[p] = vals
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(min(threads, len(items))) as ex:
                for p, vals in ex.map(decode, items):
                    decoded[p] = vals
        for i, p in enumerate(idxs):
            results[i] = decoded.get(p)
        return results

    def read_spectra_batch(self, xs, ys, z=0, threads: Optional[int] = None):
        """Batched ReadSpectra: list of spectra (None where failed), in order."""
        zs = int(z)
        xs, ys = list(xs), list(ys)
        if len(xs) != len(ys):
            raise ValueError("Batch x/y coordinate counts differ.")
        idxs = [self.pixel_index(int(x), int(y), zs) for x, y in zip(xs, ys)]
        return self.read_pixels(idxs, threads=threads)

    def ReadSpectra(self, x, y, z=0) -> np.ndarray:
        p = self.pixel_index(int(x), int(y), int(z))
        with self._read_lock:
            if self._closed:
                raise ValueError("V3 acquisition is closed.")
            return self._decode_pixel(p)

    def read_mass_image(self, first_bin, stop_bin=None):
        """Return uint64 image[y, x] from the V3 3.1 mass store for a bin interval."""
        if self.layers != 1:
            raise ValueError("The V3 mass-store layout is supported for one layer.")
        stop_bin = first_bin + 1 if stop_bin is None else stop_bin
        if not 0 <= first_bin < stop_bin <= self.bins:
            raise IndexError((first_bin, stop_bin))
        cw, ch = int(self.Data["Data_ChunkWidth"]), int(self.Data["Data_ChunkHeight"])
        image = np.zeros((self.layer_h, self.layer_w), dtype=np.uint64)
        with _safe_decode.NativeFile(self._companion(".mass")) as mass:
            offsets, _ = mass.offsets(self._companion(".massIdx"), image.size // (cw * ch) * self.bins,
                                      spectrum=False)
            for y in range(0, self.layer_h, ch):
                for x in range(0, self.layer_w, cw):
                    chunk = self.pixel_index(x, y) // (cw * ch)
                    dest = image[y:y + ch, x:x + cw]
                    for record in range(chunk * self.bins + first_bin, chunk * self.bins + stop_bin):
                        start, end = map(int, offsets[record:record + 2])
                        values = _safe_decode.decode_span(mass.span(start, end), end - start, cw * ch)
                        values = values.reshape(ch, cw)
                        if np.any(values > np.iinfo(np.uint64).max - dest):
                            raise OverflowError("V3 mass image total exceeds uint64.")
                        dest += values
        return image

    def _intensity_layer(self, layer: int) -> np.ndarray:
        layer = int(layer)
        cached = self._intensity_cache.get(layer)
        if cached is not None:
            return cached
        cw, ch = int(self.Data["Data_ChunkWidth"]), int(self.Data["Data_ChunkHeight"])
        arr = np.zeros((self.layer_h, self.layer_w), dtype=np.float64)
        try:
            chunks_per_row = self.layer_w // cw
            layers = self.doc.get("Data", {}).get("Layers") or self.doc.get("Layers")
            intens = layers[layer]["Chunks"]
            for cy, row in enumerate(intens):
                for cx, chunk in enumerate(row):
                    grid = np.asarray(chunk["Intensities"], dtype=np.float64)
                    if self._metadata_chunk_order:
                        cx, cy = chunk["X"], chunk["Y"]
                    if grid.shape != (ch, cw):
                        raise ValueError("Invalid V3 chunk intensity dimensions.")
                    arr[cy * ch:(cy + 1) * ch, cx * cw:(cx + 1) * cw] = grid
        except Exception as exc:
            diagnostic_event("native_reader_intensity_fallback",
                             "meta Intensities unavailable; TIC falls back to spectrum sums",
                             error=str(exc), layer=layer)
            arr = None
        if arr is not None:
            self._intensity_cache[layer] = arr
        return arr

    def GetIntensity(self, layer, chunk_y, chunk_x, pixel_y, pixel_x) -> float:
        cw, ch = int(self.Data["Data_ChunkWidth"]), int(self.Data["Data_ChunkHeight"])
        x = int(chunk_x) * cw + int(pixel_x)
        y = int(chunk_y) * ch + int(pixel_y)
        arr = self._intensity_layer(int(layer))
        if arr is not None:
            return float(arr[y, x])
        return float(self.ReadSpectra(x, y, int(layer)).sum(dtype=np.float64))

    def Dispose(self):
        with self._read_lock:
            if not self._closed:
                self._closed = True
                self._spectra.close()

    Close = Dispose


# --------------------------------------------------------------------------
# ExperimentConfig replacement (vendor.load_experiment_config equivalent)
# --------------------------------------------------------------------------

def load_native_experiment_config(meta_path: str | Path) -> ExperimentConfig:
    from .vendor import _probe_optional_v3_metadata

    exp = NativeExperiment(meta_path)
    try:
        optional = _probe_optional_v3_metadata(exp)
        cfg = ExperimentConfig(
            xpixels=exp.layer_w,
            ypixels=exp.layer_h,
            layers=exp.layers,
            chunk_h=int(exp.Data["Data_ChunkHeight"]),
            chunk_w=int(exp.Data["Data_ChunkWidth"]),
            time_axis=np.asarray(exp.Time, dtype=np.float64),
            mass_axis=np.asarray(exp.Mass, dtype=np.float64),
            shots=int(float(exp.Data.get("Method_Shots", 0))),
            FoV=int(float(exp.Data.get("Method_TileSize", 0))),
            sumspectra=exp.sum_spectra,
            gun=str(exp.Data.get("Method_Gun", exp.Data.get("Gun", ""))),
            dutycycle=int(float(exp.Data.get("Method_DutyCycle", 0))),
            biasvoltage=int(float(exp.Data.get("Method_BiasVoltage", 0))),
            polarity=str(exp.Data.get("Method_Polarity", "")),
            startmass=float(exp.Data.get("Method_StartMass", exp.Data.get("StartMass", np.nan))),
            endmass=float(exp.Data.get("Method_EndMass", exp.Data.get("EndMass", np.nan))),
            xtiles=int(exp.Data.get("Method_Xtiles", 1)),
            ytiles=int(exp.Data.get("Method_Ytiles", 1)),
            quadstart=int(float(exp.Data.get("Method_QuadStart", 0))),
            quadend=int(float(exp.Data.get("Method_QuadEnd", 0))),
            version=f"{exp.Data.get('Version', '?')} (native uint64 reader)",
            ion_dose_density_ions_cm2=optional.get("ion_dose_density_ions_cm2"),
            ion_beam_current_pA=optional.get("ion_beam_current_pA"),
            anode_voltage_v=optional.get("anode_voltage_v"),
            beam_gas_molecule=str(optional.get("beam_gas_molecule") or ""),
            beam_metal=str(optional.get("beam_metal") or ""),
            beam_species=str(optional.get("beam_species") or ""),
            beam_cluster_size=optional.get("beam_cluster_size"),
            instrument_manufacturer=str(optional.get("instrument_manufacturer") or ""),
            instrument_model=str(optional.get("instrument_model") or ""),
            x_position=optional.get("x_position"),
            y_position=optional.get("y_position"),
            z_position=optional.get("z_position"),
            optional_vendor_metadata=optional,
        )
        return cfg
    finally:
        exp.Dispose()
