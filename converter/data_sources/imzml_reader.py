from __future__ import annotations
from ..bin_alignment import reader_bin_slice, require_equal_bins

"""imzML reader backed by the public pyimzML library."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from .base import ImagingMSInfo, ImagingMSReader, validate_layer
from .common import cluster_centroid_axis, map_centroid_spectrum, resample_profile


def _cv_params(path: str) -> Dict[str, Dict[str, str]]:
    """Read global imzML CV parameters without scanning the whole spectrum list.

    The per-spectrum XML can be very large.  Representation and storage-mode
    terms occur in the file-level metadata before ``spectrumList``, so stop when
    that element begins.  pyimzML remains the authoritative binary-array reader.
    """
    params: Dict[str, Dict[str, str]] = {}
    for _event, elem in ET.iterparse(path, events=("start",)):
        local_name = elem.tag.rsplit("}", 1)[-1]
        if local_name == "spectrumList":
            break
        if local_name == "cvParam":
            accession = elem.attrib.get("accession")
            if accession and accession not in params:
                params[accession] = dict(elem.attrib)
    return params


def _detect_representation(params: Dict[str, Dict[str, str]]) -> str:
    if "MS:1000127" in params:
        return "centroid"
    if "MS:1000128" in params:
        return "profile"
    return "profile"


def _detect_storage_mode(params: Dict[str, Dict[str, str]]) -> str:
    if "IMS:1000030" in params:
        return "continuous"
    if "IMS:1000031" in params:
        return "processed"
    return "unknown"


def _detect_polarity(params: Dict[str, Dict[str, str]]) -> str:
    if "MS:1000130" in params:
        return "positive"
    if "MS:1000129" in params:
        return "negative"
    return ""


class ImzMLDataReader(ImagingMSReader):
    def __init__(self, path: str, *, centroid_tolerance_mz: float = 0.001):
        super().__init__(path)
        self.centroid_tolerance_mz = float(centroid_tolerance_mz)
        self._parser = None
        self._params: Optional[Dict[str, Dict[str, str]]] = None
        self._coord_map = None

    def _get_parser(self):
        if self._parser is None:
            try:
                from pyimzml.ImzMLParser import ImzMLParser
            except ImportError as exc:
                raise ImportError(
                    "Reading imzML requires pyimzML. Install with: pip install pyimzml"
                ) from exc
            self._parser = ImzMLParser(self.path)
        return self._parser

    def _get_params(self):
        if self._params is None:
            self._params = _cv_params(self.path)
        return self._params

    def _coordinates(self):
        """Map imzML coordinates while preserving gaps in the acquisition grid.

        imzML coordinates need not contain every position.  Compressing only the
        observed values would move pixels together and change the image geometry.
        We therefore subtract each axis origin and retain ``max - min + 1``.
        Missing positions remain zero-filled in flattened output matrices.
        """
        if self._coord_map is not None:
            return self._coord_map
        parser = self._get_parser()
        coordinates = [tuple(int(v) for v in coord) for coord in parser.coordinates]
        if not coordinates:
            raise ValueError("imzML input contains no pixel coordinates.")
        if any(len(coord) < 3 for coord in coordinates):
            raise ValueError("imzML coordinates must contain X, Y and Z values.")
        x_values = [coord[0] for coord in coordinates]
        y_values = [coord[1] for coord in coordinates]
        z_values = [coord[2] for coord in coordinates]
        x_origin, y_origin, z_origin = min(x_values), min(y_values), min(z_values)
        xpixels = max(x_values) - x_origin + 1
        ypixels = max(y_values) - y_origin + 1
        layers = max(z_values) - z_origin + 1
        mapped = [
            (index, coord[0] - x_origin, coord[1] - y_origin, coord[2] - z_origin)
            for index, coord in enumerate(coordinates)
        ]
        occupied = {(x, y, z) for _index, x, y, z in mapped}
        if len(occupied) != len(mapped):
            raise ValueError("imzML contains duplicate X/Y/Z pixel coordinates.")
        self._coord_map = {
            "mapped": mapped,
            "original_coordinates": coordinates,
            "x_values": sorted(set(x_values)),
            "y_values": sorted(set(y_values)),
            "z_values": sorted(set(z_values)),
            "x_origin": int(x_origin),
            "y_origin": int(y_origin),
            "z_origin": int(z_origin),
            "xpixels": int(xpixels),
            "ypixels": int(ypixels),
            "layers": int(layers),
            "observed_pixel_count": len(mapped),
            "missing_grid_position_count": int(xpixels * ypixels * layers - len(mapped)),
        }
        return self._coord_map

    def _pixel_sizes_um(self) -> Tuple[Optional[float], Optional[float]]:
        """Return X/Y pixel size in micrometres when imzML provides it.

        pyimzML reports physical coordinates in nanometres.  Estimate scale
        from differences between consecutive *observed* coordinates in each
        row/column and divide by their integer coordinate separation.  This
        retains calibration even when intermediate image positions are absent.
        """
        parser = self._get_parser()
        mapping = self._coordinates()
        original = mapping["original_coordinates"]
        physical: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        try:
            for source_index, coordinate in enumerate(original):
                xy = parser.get_physical_coordinates(source_index)
                physical[coordinate] = (float(xy[0]), float(xy[1]))
        except (KeyError, AttributeError, TypeError, ValueError, IndexError):
            return None, None

        px_samples: List[float] = []
        py_samples: List[float] = []
        rows: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        columns: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        for coordinate in original:
            x, y, z = coordinate
            rows.setdefault((y, z), []).append(coordinate)
            columns.setdefault((x, z), []).append(coordinate)

        for coordinates in rows.values():
            coordinates.sort(key=lambda item: item[0])
            for first, second in zip(coordinates, coordinates[1:]):
                delta_index = second[0] - first[0]
                if delta_index <= 0:
                    continue
                delta_nm = abs(physical[second][0] - physical[first][0])
                value = delta_nm / float(delta_index) / 1000.0
                if np.isfinite(value) and value > 0:
                    px_samples.append(value)

        for coordinates in columns.values():
            coordinates.sort(key=lambda item: item[1])
            for first, second in zip(coordinates, coordinates[1:]):
                delta_index = second[1] - first[1]
                if delta_index <= 0:
                    continue
                delta_nm = abs(physical[second][1] - physical[first][1])
                value = delta_nm / float(delta_index) / 1000.0
                if np.isfinite(value) and value > 0:
                    py_samples.append(value)

        px = float(np.median(px_samples)) if px_samples else None
        py = float(np.median(py_samples)) if py_samples else None
        return px, py

    def _build_axis(self, representation: str, storage_mode: str) -> np.ndarray:
        parser = self._get_parser()
        first_mz, _first_i = parser.getspectrum(0)
        first_mz = np.asarray(first_mz, dtype=np.float64)
        if storage_mode == "continuous":
            return first_mz.astype(np.float32)
        if representation == "profile":
            # Processed profile imzML can store a separate axis per pixel. Use
            # the most highly sampled valid source axis as the central grid, but
            # extend it with actual source-axis values when another spectrum
            # reaches a lower or higher m/z. This avoids truncating the batch
            # merely because the most highly sampled spectrum was edge-cropped,
            # without constructing an enormous union of every internal m/z value.
            def valid_axis(values):
                candidate = np.asarray(values, dtype=np.float64)
                return (
                    candidate
                    if candidate.ndim == 1
                    and candidate.size >= 2
                    and np.all(np.isfinite(candidate))
                    and np.all(np.diff(candidate) > 0)
                    else None
                )

            best = valid_axis(first_mz)
            if best is None:
                raise ValueError("The first processed-profile imzML spectrum has no valid increasing m/z axis.")
            lowest_axis = best
            highest_axis = best
            for index in range(1, len(parser.coordinates)):
                mz, _intensity = parser.getspectrum(index)
                candidate = valid_axis(mz)
                if candidate is None:
                    continue
                if (candidate.size, candidate[-1] - candidate[0]) > (best.size, best[-1] - best[0]):
                    best = candidate
                if candidate[0] < lowest_axis[0]:
                    lowest_axis = candidate
                if candidate[-1] > highest_axis[-1]:
                    highest_axis = candidate
            prefix = lowest_axis[lowest_axis < best[0]]
            suffix = highest_axis[highest_axis > best[-1]]
            if prefix.size or suffix.size:
                best = np.unique(np.concatenate([prefix, best, suffix]))
            return best.astype(np.float32)
        mz_arrays = []
        for index in range(len(parser.coordinates)):
            mz, _intensity = parser.getspectrum(index)
            mz_arrays.append(np.asarray(mz, dtype=np.float64))
        return cluster_centroid_axis(mz_arrays, self.centroid_tolerance_mz)

    def inspection_summary(self) -> Dict[str, object]:
        """Return imzML metadata without constructing a batch mass axis.

        ``_load_info`` intentionally performs expensive work needed by conversion:
        processed-profile inputs may require scanning every source m/z axis and a
        total spectrum requires reading every binary intensity array. The GUI's
        "Load file info" action does not need either result, so this method only
        parses pyimzML metadata and reads the first spectrum to provide a useful
        local m/z count/range.
        """
        parser = self._get_parser()
        params = self._get_params()
        representation = _detect_representation(params)
        storage_mode = _detect_storage_mode(params)
        polarity = getattr(parser, "polarity", None) or _detect_polarity(params)
        mapping = self._coordinates()

        n_mz = 0
        mz_min = None
        mz_max = None
        mz_note = ""
        if parser.coordinates:
            first_mz, _first_i = parser.getspectrum(0)
            first_mz = np.asarray(first_mz, dtype=np.float64)
            finite = first_mz[np.isfinite(first_mz)]
            n_mz = int(first_mz.size)
            if finite.size:
                mz_min = float(np.min(finite))
                mz_max = float(np.max(finite))
            if storage_mode != "continuous":
                mz_note = "first spectrum only; processed imzML may vary by pixel"

        # Avoid _pixel_sizes_um() here: its robust fallback walks all pixels.
        # File-level scan settings commonly provide FOV/pixel size, but pyimzML
        # does not expose them uniformly across producer variants. Unknown values
        # are preferable to an expensive all-pixel scan in a quick-info action.
        return {
            "format_name": "imzml",
            "spectrum_representation": representation,
            "storage_mode": storage_mode,
            "xpixels": int(mapping["xpixels"]),
            "ypixels": int(mapping["ypixels"]),
            "layers": int(mapping["layers"]),
            "n_mz": n_mz,
            "mz_min": mz_min,
            "mz_max": mz_max,
            "mz_note": mz_note,
            "polarity": str(polarity or ""),
            "fov_x_um": None,
            "fov_y_um": None,
        }

    def _load_info(self) -> ImagingMSInfo:
        parser = self._get_parser()
        params = self._get_params()
        representation = _detect_representation(params)
        storage_mode = _detect_storage_mode(params)
        polarity = getattr(parser, "polarity", None) or _detect_polarity(params)
        mapping = self._coordinates()
        mz_axis = self._build_axis(representation, storage_mode)
        sumspectrum = np.zeros(mz_axis.size, dtype=np.float64)
        for index in range(len(parser.coordinates)):
            mz, intensity = parser.getspectrum(index)
            if representation == "centroid":
                row = map_centroid_spectrum(mz, intensity, mz_axis, self.centroid_tolerance_mz)
            else:
                row = resample_profile(mz, intensity, mz_axis)
            sumspectrum += row.astype(np.float64)
        pixel_x, pixel_y = self._pixel_sizes_um()
        fov_x = pixel_x * mapping["xpixels"] if pixel_x is not None else None
        fov_y = pixel_y * mapping["ypixels"] if pixel_y is not None else None
        metadata = {
            "source_format": "imzML",
            "storage_mode": storage_mode,
            "spectrum_representation": representation,
            "original_coordinate_x_values": mapping["x_values"],
            "original_coordinate_y_values": mapping["y_values"],
            "original_coordinate_z_values": mapping["z_values"],
            "coordinate_origin_xyz": [mapping["x_origin"], mapping["y_origin"], mapping["z_origin"]],
            "observed_pixel_count": mapping["observed_pixel_count"],
            "missing_grid_position_count": mapping["missing_grid_position_count"],
            "centroid_consolidation_tolerance_mz": self.centroid_tolerance_mz,
            "cv_params": params,
        }
        return ImagingMSInfo(
            path=self.path,
            format_name="imzml",
            spectrum_representation=representation,
            storage_mode=storage_mode,
            xpixels=mapping["xpixels"],
            ypixels=mapping["ypixels"],
            layers=mapping["layers"],
            mz_axis=mz_axis.astype(np.float32),
            sumspectrum=sumspectrum,
            polarity=str(polarity or ""),
            fov_x_um=fov_x,
            fov_y_um=fov_y,
            pixel_size_x_um=pixel_x,
            pixel_size_y_um=pixel_y,
            metadata=metadata,
        )

    def read_layer_matrix(
        self,
        layer_index: int,
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        layer_index = validate_layer(self.info, layer_index)
        parser = self._get_parser()
        target = np.asarray(target_mz if target_mz is not None else self.info.mz_axis, dtype=np.float32)
        matrix = np.zeros((self.info.n_pixels_per_layer, target.size), dtype=np.float64)
        for source_index, x, y, z in self._coordinates()["mapped"]:
            if z != layer_index:
                continue
            mz, intensity = parser.getspectrum(source_index)
            selected_bins=reader_bin_slice(self,target_mz)
            if selected_bins is not None:
                require_equal_bins(len(intensity),self.info.n_mz)
                row=np.asarray(intensity)[selected_bins]
            elif self.info.spectrum_representation == "centroid":
                row = map_centroid_spectrum(mz, intensity, target, centroid_tolerance_mz)
            else:
                row = resample_profile(mz, intensity, target)
            matrix[y * self.info.xpixels + x] = row
        return matrix

    def close(self) -> None:
        parser = self._parser
        self._parser = None
        if parser is not None:
            ibd = getattr(parser, "ibd", None)
            close = getattr(ibd, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def iter_layer_blocks(self, layer_index, *, rows_per_block=8, pixels_per_block=None, target_mz=None, centroid_tolerance_mz=0.001):
        layer_index=validate_layer(self.info,layer_index)
        parser=self._get_parser()
        target=np.asarray(target_mz if target_mz is not None else self.info.mz_axis,dtype=np.float32)
        step=min(max(1,int(rows_per_block))*self.info.xpixels,max(1,(64<<20)//max(4,len(target)*4)))
        if pixels_per_block is not None:
            from ..reader_settings import positive_chunk_size
            step=positive_chunk_size(pixels_per_block)
        positions=sorted((y*self.info.xpixels+x,index) for index,x,y,z in self._coordinates()['mapped'] if z==layer_index)
        position=0
        for start in range(0,self.info.n_pixels_per_layer,step):
            end=min(self.info.n_pixels_per_layer,start+step)
            block=np.zeros((end-start,len(target)),dtype=np.float64)
            while position<len(positions) and positions[position][0]<end:
                pixel,index=positions[position];position+=1
                mz,intensity=parser.getspectrum(index)
                selected_bins=reader_bin_slice(self,target_mz)
                if selected_bins is not None:
                    require_equal_bins(len(intensity),self.info.n_mz)
                    block[pixel-start]=np.asarray(intensity)[selected_bins]
                elif self.info.spectrum_representation=='centroid':
                    block[pixel-start]=map_centroid_spectrum(mz,intensity,target,centroid_tolerance_mz)
                else:
                    block[pixel-start]=resample_profile(mz,intensity,target)
            yield start,end,block
