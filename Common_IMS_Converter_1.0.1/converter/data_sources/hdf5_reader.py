from __future__ import annotations

"""Reader for the converter's canonical HDF5 schema."""

from pathlib import Path
from typing import Dict, List, Optional
import json

import h5py
import numpy as np

from .base import ImagingMSInfo, ImagingMSReader, ensure_float32_matrix, validate_layer


def _numeric_keys(group: h5py.Group) -> List[str]:
    """Digit-only keys (legacy 1.0-1.2 range groups)."""
    return sorted(
        [str(k) for k in group.keys() if str(k).isdigit()],
        key=lambda value: int(value),
    )


def _range_keys(group: h5py.Group) -> List[str]:
    """``range<n>`` datasets/groups ordered by n (schema 1.3 split naming)."""
    if isinstance(group.get("range"), h5py.Group):group=group["range"]
    keys = [str(k) for k in group.keys()
            if str(k).isdigit() or (str(k).startswith("range") and str(k)[5:].isdigit())]
    return sorted(keys, key=lambda key: int(key[5:] if key.startswith("range") else key))


def _range_child(container, key: str, child: str) -> h5py.Dataset:
    """Resolve new nested range/<n> and legacy flat/grouped range<n> members."""
    if isinstance(container.get("range"), h5py.Group):container=container["range"]
    member = container[key]
    if isinstance(member, h5py.Dataset):
        return member
    return member[child]


def _read_scalar(group: h5py.Group, name: str, default=None):
    if name not in group:
        return default
    value = group[name][()]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value




def _read_h5_metadata(h5: h5py.File, name: str, default=None):
    """Read canonical v1.1 root attributes with v1.0 /attributes fallback."""
    if name in h5.attrs:
        value = h5.attrs[name]
    else:
        legacy = h5.get("attributes")
        if legacy is None:
            return default
        return _read_scalar(legacy, name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite_positive_or_none(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None

class CanonicalHDF5Reader(ImagingMSReader):
    def _load_info(self) -> ImagingMSInfo:
        with h5py.File(self.path, "r") as h5:
            xpixels = int(_read_h5_metadata(h5, "xpixels", 0))
            ypixels = int(_read_h5_metadata(h5, "ypixels", 0))
            declared_layers = int(_read_h5_metadata(h5, "layers", 0))
            if xpixels <= 0 or ypixels <= 0:
                raise ValueError("HDF5 metadata attributes xpixels and ypixels must be positive.")

            has_continuous = "continuous" in h5 and (
                "mass_range" in h5["continuous"] or "mz" in h5["continuous"])
            has_centroid = "centroid" in h5
            if not has_continuous and not has_centroid:
                raise ValueError("HDF5 input contains neither /continuous nor /centroid data.")

            if has_continuous:
                representation = "profile"
                storage_mode = "continuous"
                if "mz" in h5["continuous"]:  # legacy layout (<1.3)
                    mz_axis = np.asarray(h5["continuous/mz"], dtype=np.float64)
                else:
                    mass_range = h5["continuous/mass_range"]
                    if "mz" in mass_range:
                        mz_axis = np.asarray(mass_range["mz"], dtype=np.float64)
                    else:
                        mz_axis = np.concatenate([np.asarray(_range_child(mass_range, key, "mz"), dtype=np.float64)
                                                  for key in _range_keys(mass_range)])
                layer_group = h5.get("continuous/layer")
            else:
                representation = "centroid"
                storage_mode = "processed"
                if "mz" in h5["centroid"]:  # legacy layout (<1.3)
                    mz_axis = np.asarray(h5["centroid/mz"], dtype=np.float64)
                else:
                    mass_range_group = h5.get("centroid/mass_range")
                    if mass_range_group is None:
                        raise ValueError("Centroid HDF5 input has no /centroid/mass_range axis.")
                    if "mz" in mass_range_group:
                        mz_axis = np.asarray(mass_range_group["mz"], dtype=np.float64)
                    else:
                        mz_parts = [np.asarray(_range_child(mass_range_group, key, "mz"), dtype=np.float64)
                                    for key in _range_keys(mass_range_group)]
                        mz_axis = np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float64)
                layer_group = h5.get("centroid/layer")

            if layer_group is None:
                raise ValueError("HDF5 input has no numeric layer groups.")
            layer_keys = _numeric_keys(layer_group)
            layers = len(layer_keys) or declared_layers
            if layers <= 0:
                raise ValueError("HDF5 input contains no layers.")

            if "sumspectra/intensity" in h5 and "sumspectra/mz" in h5:
                sumspectrum = h5["sumspectra/intensity"][:]
                if sumspectrum.dtype != np.dtype("uint64"):
                    sumspectrum = sumspectrum.astype(np.float64, copy=False)
                sum_mz = np.asarray(h5["sumspectra/mz"], dtype=np.float64)
                if sum_mz.size == mz_axis.size and np.allclose(sum_mz, mz_axis, rtol=1e-6, atol=1e-6):
                    pass
                elif representation == "profile":
                    sumspectrum = np.interp(mz_axis, sum_mz, sumspectrum, left=0.0, right=0.0)
                else:
                    from .common import map_centroid_spectrum
                    sumspectrum = map_centroid_spectrum(
                        sum_mz, sumspectrum, mz_axis, tolerance_mz=0.001
                    ).astype(np.float64)
            else:
                sumspectrum = np.zeros(mz_axis.size, dtype=np.float64)
                for layer_index in range(layers):
                    step=max(1,(64<<20)//max(8,len(mz_axis)*8))
                    for start in range(0,xpixels*ypixels,step):
                        sumspectrum += np.sum(self._read_layer_from_file(h5,layer_index,representation,slice(start,min(xpixels*ypixels,start+step))),axis=0,dtype=np.float64)

            fov = _finite_positive_or_none(_read_h5_metadata(h5, "fov", None))
            fov_x = _finite_positive_or_none(_read_h5_metadata(h5, "fov_x", fov))
            fov_y = _finite_positive_or_none(_read_h5_metadata(h5, "fov_y", fov))
            unit = _read_h5_metadata(h5, "pixel_size_unit", "µm")
            scale = {"µm": 1.0, "μm": 1.0, "um": 1.0, "nm": 0.001, "mm": 1000.0, "m": 1e6}.get(str(unit).lower())
            pixel_sizes = []
            for axis in ("x", "y"):
                current = _finite_positive_or_none(_read_h5_metadata(h5, f"pixel_size_{axis}", None))
                legacy = _finite_positive_or_none(_read_h5_metadata(h5, f"pixel_size_{axis}_um", None))
                pixel_sizes.append(current * scale if current is not None and scale is not None else legacy)
            pixel_x, pixel_y = pixel_sizes
            if pixel_x is None and fov_x is not None:
                pixel_x = float(fov_x) / xpixels
            if pixel_y is None and fov_y is not None:
                pixel_y = float(fov_y) / ypixels
            z_spacing = _finite_positive_or_none(_read_h5_metadata(h5, "z_spacing_um", None))
            ignored = {"source_path", "source_path_source", "source_paths_json", "mass_range", "mass_range_source"}
            metadata = {}
            legacy = h5.get("attributes")
            if legacy is not None:
                metadata.update({name: _read_scalar(legacy, name) for name in legacy.keys() if name not in ignored})
            for name in h5.attrs.keys():
                if name in ignored:
                    continue
                metadata[name] = _read_h5_metadata(h5, name)

        return ImagingMSInfo(
            path=self.path,
            format_name="canonical_hdf5",
            spectrum_representation=representation,
            storage_mode=storage_mode,
            xpixels=xpixels,
            ypixels=ypixels,
            layers=layers,
            mz_axis=np.asarray(mz_axis, dtype=np.float64),
            sumspectrum=np.asarray(sumspectrum),
            polarity=str(metadata.get("polarity") or ""),
            fov_x_um=fov_x,
            fov_y_um=fov_y,
            pixel_size_x_um=pixel_x,
            pixel_size_y_um=pixel_y,
            z_spacing_um=z_spacing,
            metadata=metadata,
        )

    @property
    def intensity_dtype(self):
        declared = self.info.metadata.get("intensity_dtype")
        return declared if declared in {"uint64", "float64"} else "uint32"

    def _read_layer_from_file(self, h5: h5py.File, layer_index: int, representation: str, rows=slice(None)) -> np.ndarray:
        dtype = np.uint64 if h5.attrs.get("intensity_dtype") == "uint64" else np.float64
        key = str(int(layer_index) + 1)
        if representation == "profile":
            path = f"continuous/layer/{key}/intensity"
            if path in h5:
                return np.asarray(h5[path][rows], dtype=dtype)
            layer_here = h5.get(f"continuous/layer/{key}")
            if layer_here is None:
                raise KeyError(f"Missing HDF5 dataset /continuous/layer/{key}/intensity.")
            parts = [np.asarray(_range_child(layer_here, range_key, "intensity")[rows], dtype=dtype)
                     for range_key in _range_keys(layer_here)]
            if not parts:
                raise KeyError(f"Missing HDF5 dataset /continuous/layer/{key}/intensity.")
            return np.concatenate(parts, axis=1)

        combined = f"centroid/layer/{key}/intensity"
        if combined in h5:
            return np.asarray(h5[combined][rows], dtype=dtype)
        layer_here = h5.get(f"centroid/layer/{key}")
        if layer_here is None:
            raise KeyError(f"Missing centroid intensity data for layer {key}.")
        parts = [np.asarray(_range_child(layer_here, range_key, "intensity")[rows], dtype=dtype)
                 for range_key in _range_keys(layer_here)]
        if not parts:
            range_root = f"centroid/layer/{key}/mass_range"
            if range_root not in h5:
                return np.zeros((self.info.n_pixels_per_layer, 0), dtype=np.float64)
            parts = [np.asarray(h5[f"{range_root}/{range_key}/intensity"][rows], dtype=dtype)
                     for range_key in _numeric_keys(h5[range_root])]
        if not parts:
            return np.zeros((self.info.n_pixels_per_layer, 0), dtype=np.float64)
        return np.concatenate(parts, axis=1)

    def read_layer_matrix(
        self,
        layer_index: int,
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        layer_index = validate_layer(self.info, layer_index)
        with h5py.File(self.path, "r") as h5:
            matrix = self._read_layer_from_file(h5, layer_index, self.info.spectrum_representation)
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[0] != self.info.n_pixels_per_layer:
            raise ValueError("HDF5 matrix shape does not match image dimensions.")
        from ..bin_alignment import reader_bin_slice
        selected_bins=reader_bin_slice(self,target_mz)
        if selected_bins is not None:return matrix[:,selected_bins]
        if target_mz is None or np.array_equal(np.asarray(target_mz, dtype=np.float64), self.info.mz_axis):
            return matrix
        target = np.asarray(target_mz, dtype=np.float64)
        if self.info.spectrum_representation == "centroid":
            positions = np.searchsorted(self.info.mz_axis, target)
            if np.all(positions < self.info.n_mz) and np.array_equal(self.info.mz_axis[positions], target):
                return matrix[:, positions]
        if self.info.spectrum_representation == "profile":
            out = np.zeros((matrix.shape[0], target.size), dtype=np.float64)
            for row in range(matrix.shape[0]):
                out[row] = np.interp(target, self.info.mz_axis, matrix[row], left=0.0, right=0.0)
            return out
        from .common import map_centroid_spectrum
        out = np.zeros((matrix.shape[0], target.size), dtype=np.float64)
        for row in range(matrix.shape[0]):
            out[row] = map_centroid_spectrum(
                self.info.mz_axis,
                matrix[row],
                target,
                centroid_tolerance_mz,
            )
        return out

    def iter_layer_blocks(self, layer_index, *, rows_per_block=8, pixels_per_block=None, target_mz=None, centroid_tolerance_mz=0.001):
        layer_index = validate_layer(self.info, layer_index)
        step = max(1,int(rows_per_block))*self.info.xpixels
        target = np.asarray(target_mz if target_mz is not None else self.info.mz_axis,dtype=np.float64)
        # Limit each source/target block to roughly 64 MiB (at least one pixel).
        step = min(step,max(1,(64<<20)//max(8,8*(len(self.info.mz_axis)+len(target)))))
        if pixels_per_block is not None:
            from ..reader_settings import positive_chunk_size
            step=positive_chunk_size(pixels_per_block)
        with h5py.File(self.path,'r') as h5:
            for start in range(0,self.info.n_pixels_per_layer,step):
                end=min(self.info.n_pixels_per_layer,start+step)
                matrix=self._read_layer_from_file(h5,layer_index,self.info.spectrum_representation,slice(start,end))
                if matrix.shape != (end-start,len(self.info.mz_axis)):
                    raise ValueError('HDF5 block shape does not match its spatial/mass axes')
                from ..bin_alignment import reader_bin_slice
                selected_bins=reader_bin_slice(self,target_mz)
                if selected_bins is not None:
                    yield start,end,matrix[:,selected_bins]
                    continue
                if np.array_equal(target,self.info.mz_axis):
                    yield start,end,matrix
                    continue
                if self.info.spectrum_representation == "centroid":
                    positions = np.searchsorted(self.info.mz_axis, target)
                    if np.all(positions < self.info.n_mz) and np.array_equal(self.info.mz_axis[positions], target):
                        yield start, end, matrix[:, positions]
                        continue
                from .common import map_centroid_spectrum
                out=np.zeros((end-start,len(target)),dtype=np.float64)
                for row in range(end-start):
                    if self.info.spectrum_representation=='profile':
                        out[row]=np.interp(target,self.info.mz_axis,matrix[row],left=0.,right=0.)
                    else:
                        out[row]=map_centroid_spectrum(self.info.mz_axis,matrix[row],target,centroid_tolerance_mz)
                yield start,end,out
