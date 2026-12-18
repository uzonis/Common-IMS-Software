"""Adapt the supplied compact BIF6 reader to the converter's pixel-block API."""

from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np

from .base import ImagingMSInfo, ImagingMSReader, validate_layer
from .compact_bif6 import BIF6FormatError, BIF6Reader


_SUM_CACHE = OrderedDict()
_SUM_CACHE_LOCK = Lock()
_SUM_CACHE_SIZE = 8


class BIF6DataReader(ImagingMSReader):
    intensity_dtype = "float64"

    def __init__(self, path):
        super().__init__(path)
        try:
            self._source = BIF6Reader(self.path)
        except BIF6FormatError as exc:
            raise ValueError(f"This build reads compact BIF6 files. {Path(self.path).name}: {exc}") from exc
        channels = self._source.channels
        self._order = np.argsort(channels["mz"])
        self._axis = channels["mz"][self._order].astype(np.float64)
        if (not all(np.isfinite(channels[field]).all() for field in ("mz", "lower_mz", "upper_mz"))
                or np.any(self._axis <= 0)):
            raise ValueError(f"Invalid compact BIF6 mass values: {Path(self.path).name}")
        if np.any((channels["lower_mz"] > channels["mz"]) | (channels["upper_mz"] < channels["mz"])):
            raise ValueError(f"Invalid compact BIF6 mass interval: {Path(self.path).name}")
        if np.any(np.diff(self._axis) <= 0):
            raise ValueError("BIF6 file has duplicate center masses.")
        self._width, self._height = self._source.width, self._source.height
        self._n_pixels = self._width * self._height

    def _source_sums(self):
        # Each cache entry is a small per-channel vector. It owns no file mapping.
        key = self.path, self._source.file_signature
        with _SUM_CACHE_LOCK:
            sums = _SUM_CACHE.get(key)
            if sums is None:
                sums = _SUM_CACHE[key] = self._source.sum_spectrum()
                if len(_SUM_CACHE) > _SUM_CACHE_SIZE:
                    _SUM_CACHE.popitem(last=False)
            _SUM_CACHE.move_to_end(key)
            return sums[self._order]

    def _load_info(self):
        channels = []
        for record in self._source.channels[self._order]:
            channels.append(dict(
                file=self.path, layout="compact BIF6", image_index=int(record["channel_id"]),
                width=self._width, height=self._height, layers=1, center_mass=float(record["mz"]),
                lower_mass=float(record["lower_mz"]), upper_mass=float(record["upper_mz"]),
                source_dtype="uint32", pixel_order="X fastest (older Python reader)",
            ))
        return ImagingMSInfo(
            self.path, "iontof_bif6", "centroid", "mass_images", self._width, self._height,
            1, self._axis, self._source_sums(),
            metadata={"source_format": "IONTOF BIF6", "instrument_manufacturer": "IONTOF",
                      "bif6_collection": Path(self.path).stem, "bif6_layout": "compact BIF6",
                      "bif6_channels": channels},
        )

    def inspection_summary(self):
        return {
            "format_name": "iontof_bif6", "spectrum_representation": "centroid",
            "storage_mode": "mass_images", "xpixels": self._width, "ypixels": self._height,
            "layers": 1, "n_mz": len(self._axis), "mz_min": self._axis[0],
            "mz_max": self._axis[-1], "mz_note": "", "polarity": "",
            "fov_x_um": None, "fov_y_um": None,
        }

    def _channel_mapping(self, target_mz, tolerance):
        if target_mz is None:
            return len(self._axis), [(int(source), dest) for dest, source in enumerate(self._order)]
        target = np.asarray(target_mz, dtype=np.float64)
        if (target.ndim != 1 or not np.isfinite(target).all() or np.any(np.diff(target) <= 0)):
            raise ValueError("Target BIF6 mass axis must be finite and increasing.")
        if not target.size:
            return 0, []
        selected = np.searchsorted(self._axis, target)
        if np.all(selected < len(self._axis)) and np.array_equal(self._axis[selected], target):
            return len(target), [(int(source), dest) for dest, source in enumerate(self._order[selected])]
        insertion = np.searchsorted(target, self._axis)
        right = insertion.clip(0, target.size - 1)
        left = (insertion - 1).clip(0, target.size - 1)
        nearest = np.where(abs(target[right] - self._axis) <= abs(target[left] - self._axis), right, left)
        return len(target), [(int(self._order[i]), int(j)) for i, j in enumerate(nearest)
                             if abs(target[j] - self._axis[i]) <= tolerance or tolerance == 0]

    def _read_pixels(self, pixels, rows, size, mapping):
        planes = self._source.flat_counts
        out = np.zeros((rows, size), dtype=np.float64)
        for source, dest in mapping:
            out[:, dest] += planes[source, pixels]
        return out

    def _read_span(self, layer, start, end, size, mapping):
        if layer != 0:
            raise ValueError("Compact BIF6 has one image layer.")
        span = slice(start, end)
        if size and len(mapping) == size:
            sources, destinations = zip(*mapping)
            if destinations == tuple(range(size)):
                planes = self._source.flat_counts[:, span]
                first = sources[0]
                channels = slice(first, first + size) if sources == tuple(range(first, first + size)) else list(sources)
                return np.array(planes[channels].T, dtype=np.float64, order="C")
        return self._read_pixels(span, end - start, size, mapping)

    def read_layer_matrix(self, layer_index, *, target_mz=None, centroid_tolerance_mz=0.001):
        layer = validate_layer(self.info, layer_index)
        return self._read_span(layer, 0, self._n_pixels, *self._channel_mapping(target_mz, centroid_tolerance_mz))

    def iter_layer_blocks(self, layer_index, *, rows_per_block=8, pixels_per_block=None,
                          target_mz=None, centroid_tolerance_mz=0.001):
        layer = validate_layer(self.info, layer_index)
        size, mapping = self._channel_mapping(target_mz, centroid_tolerance_mz)
        step = max(1, int(pixels_per_block) if pixels_per_block is not None else int(rows_per_block) * self._width)
        for start in range(0, self._n_pixels, step):
            end = min(start + step, self._n_pixels)
            yield start, end, self._read_span(layer, start, end, size, mapping)

    def read_region_spectrum(self, layer_index, bounds, *, target_mz=None, centroid_tolerance_mz=0.001):
        validate_layer(self.info, layer_index)
        x0, y0, x1, y1 = map(int, bounds)
        rows = np.arange(max(0, y0), min(self._height, y1))
        columns = np.arange(max(0, x0), min(self._width, x1))
        pixels = (rows[:, None] * self._width + columns).ravel()
        size, mapping = self._channel_mapping(target_mz, centroid_tolerance_mz)
        summed = np.zeros(size, dtype=np.float64)
        for start in range(0, pixels.size, 8192):
            selection = pixels[start:start + 8192]
            summed += self._read_pixels(selection, len(selection), size, mapping).sum(axis=0)
        return summed

    def close(self):
        self._source.close()
