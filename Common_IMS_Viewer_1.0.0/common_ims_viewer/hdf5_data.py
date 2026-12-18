"""Common HDF5 access for current canonical and legacy V3 layouts."""
import os
from typing import Dict, List, Optional, Sequence, Tuple
import h5py
import numpy as np

from .constants import APP_TITLE, FILE_FORMAT_NAME
from .models import MatrixPart
from .utils import _numeric_keys, _decode, _meta
from .metadata import write_metadata_value
from .legacy_layouts import (
    LEGACY_V3_LAYOUT,
    detect_legacy_v3_representations,
    legacy_exported_tic_path,
    legacy_v3_metadata,
)


# Register optional filters before reading plugin-compressed converter datasets.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass  # Standard gzip/LZF files remain usable without the optional package.


def _range_keys(group):
    return sorted((k for k in group.keys() if k.isdigit() or
                   (k.startswith("range") and k[5:].isdigit())),
                  key=lambda k:int(k[5:] if k.startswith("range") else k))


def _axis_parts(h5, kind):
    """(range key, dataset path) for canonical 1.0-1.3.1 variants."""
    root=h5.get(kind)
    if not isinstance(root,h5py.Group) or not isinstance(root.get("layer"),h5py.Group):
        return []
    if isinstance(root.get("mz"),h5py.Dataset):
        return [(None,f"{kind}/mz")]
    ranges=root.get("mass_range")
    if not isinstance(ranges,h5py.Group):return []
    if isinstance(ranges.get("mz"),h5py.Dataset):
        return [(None,f"{kind}/mass_range/mz")]
    parts=[]
    if isinstance(ranges.get("range"),h5py.Group):ranges=ranges["range"]
    for key in _range_keys(ranges):
        member=ranges[key]
        axis=member if isinstance(member,h5py.Dataset) else member.get("mz")
        if not isinstance(axis,h5py.Dataset):
            raise ValueError(f"Missing m/z dataset for /{kind}/mass_range/{key}.")
        parts.append((key,axis.name.lstrip("/")))
    return parts


def _matrix_path(h5,kind,layer,key):
    prefix=f"{kind}/layer/{layer}"
    number=str(key)[5:] if str(key).startswith("range") else str(key)
    candidates=([f"{prefix}/intensity"] if key is None else
                [f"{prefix}/range/{number}"] +
                [f"{prefix}/{key}/intensity",f"{prefix}/{key}",
                 f"{prefix}/mass_range/{key}/intensity",f"{prefix}/mass_range/{key}"])
    for path in candidates:
        if isinstance(h5.get(path),h5py.Dataset):return path
    raise ValueError(f"Missing intensity dataset for /{prefix}, range {key!r}.")


def _peak_positions(h5):
    for path in ("centroid/peakpicking/pickinfo","centroid/peakpicking/peaktable","peakpicking/peaktable","peakpicking/peakinfo"):
        ds=h5.get(path)
        if not isinstance(ds,h5py.Dataset):continue
        table=ds[:]
        if table.dtype.names and "mz" in table.dtype.names:
            return np.asarray(table["mz"],dtype=np.float64)
        columns=[str(_decode(v)) for v in ds.attrs.get("columns",[])]
        if table.ndim==2 and "mz" in columns:
            return np.asarray(table[:,columns.index("mz")],dtype=np.float64)
        if path=="centroid/peakpicking/peaktable" and table.ndim==2 and table.shape[1]==6:
            return np.asarray(table[:,4],dtype=np.float64)
    return np.zeros(0,dtype=np.float64)


def _finite_positive(value):
    """Return a positive finite float or None for missing/invalid metadata."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out) or out <= 0:
        return None
    return out

class CanonicalHDF5:
    """Common HDF5 reader with canonical and legacy V3 compatibility.

    Profile/continuous intensity matrices are accessed lazily from HDF5.
    Centroid intensity matrices are eagerly loaded into RAM on open for fast interaction.
    """

    @staticmethod
    def detect_representations(path: str) -> List[str]:
        """Return spectral representations present in supported HDF5 layouts.

        The current canonical schema is preferred.  If canonical groups are not
        present, the reader falls back to the older Ionoptika V3 worker layout
        (/mass + /spectra and/or /master/mzs + /peaks/intensities).
        Centroid is returned first because this viewer is optimized for centroid
        Imaging-MS data.
        """
        with h5py.File(os.fspath(path), "r") as h5:
            reps: List[str] = []
            for kind in ("centroid","continuous"):
                if _axis_parts(h5,kind):reps.append(kind)
            if reps:
                return reps
            return detect_legacy_v3_representations(h5)

    def __init__(self, path: str, representation: Optional[str] = None, *, eager_centroid: bool = True):
        self.path = os.fspath(path)
        self.requested_representation = representation
        self.available_representations: List[str] = []
        self.xpixels = 0
        self.ypixels = 0
        self.n_pixels = 0
        self.fov_x_um: Optional[float] = None
        self.fov_y_um: Optional[float] = None
        self.image_width_um: Optional[float] = None
        self.image_height_um: Optional[float] = None
        self.pixel_size_x_um: Optional[float] = None
        self.pixel_size_y_um: Optional[float] = None
        self.layers: List[str] = []
        self.kind = ""
        self.representation = ""
        self.storage_layout = "canonical"
        self.storage_layout_label = FILE_FORMAT_NAME
        self.mz = np.zeros(0, dtype=np.float64)
        self.parts_by_layer: Dict[str, List[MatrixPart]] = {}
        self.metadata: Dict[str, object] = {}
        self._spectrum_cache: Dict[str, np.ndarray] = {}
        self._tic_cache: Dict[str, np.ndarray] = {}
        self._norm_cache: Dict[Tuple[str, str, float, float, str], np.ndarray] = {}
        self._normalized_spectrum_cache: Dict[Tuple[str, str, float, float, str], np.ndarray] = {}
        self._centroid_ram: Dict[str, np.ndarray] = {}
        self._centroid_ram_bytes = 0
        self.peak_table_mz = np.zeros(0, dtype=np.float64)
        self._legacy_tic_path: Optional[str] = None
        self._load_layout(representation)
        if self.kind == "centroid" and eager_centroid:
            self._load_centroid_into_ram()

    @staticmethod
    def _selected_representation(requested_representation: Optional[str], has_centroid: bool, has_continuous: bool) -> str:
        requested = str(requested_representation or "").strip().lower()
        if requested in ("profile", "continuous"):
            selected = "continuous"
        elif requested in ("centroid", "centroided"):
            selected = "centroid"
        elif has_centroid:
            selected = "centroid"
        elif has_continuous:
            selected = "continuous"
        else:
            raise ValueError("File contains no supported Imaging-MS spectral data.")
        if selected == "continuous" and not has_continuous:
            raise ValueError("Continuous/profile data was requested, but this file does not contain it.")
        if selected == "centroid" and not has_centroid:
            raise ValueError("Centroided data was requested, but this file does not contain it.")
        return selected

    def _configure_spatial_calibration(self):
        """Configure physical image dimensions in micrometres.

        Current files should provide ``image_width`` and ``image_height`` in the
        metadata.  Those fields are the authoritative physical dimensions for
        the viewer.  Older files are kept compatible by falling back to the
        previous per-axis FOV / pixel-size metadata.
        """
        self.image_width_um = _finite_positive(self.metadata.get("image_width"))
        self.image_height_um = _finite_positive(self.metadata.get("image_height"))

        # Compatibility fallbacks for older HDF5 variants.
        fov = _finite_positive(self.metadata.get("fov"))
        legacy_width = _finite_positive(self.metadata.get("fov_x")) or fov
        legacy_height = _finite_positive(self.metadata.get("fov_y")) or fov
        px_x = _finite_positive(self.metadata.get("pixel_size_x_um"))
        px_y = _finite_positive(self.metadata.get("pixel_size_y_um"))

        if self.image_width_um is None:
            self.image_width_um = legacy_width or (px_x * float(self.xpixels) if px_x is not None else None)
        if self.image_height_um is None:
            self.image_height_um = legacy_height or (px_y * float(self.ypixels) if px_y is not None else None)

        self.fov_x_um = self.image_width_um
        self.fov_y_um = self.image_height_um
        self.pixel_size_x_um = (self.image_width_um / float(self.xpixels)) if self.image_width_um is not None and self.xpixels else px_x
        self.pixel_size_y_um = (self.image_height_um / float(self.ypixels)) if self.image_height_um is not None and self.ypixels else px_y

    def _load_layout(self, requested_representation: Optional[str] = None):
        with h5py.File(self.path, "r") as h5:
            canonical_continuous = bool(_axis_parts(h5,"continuous"))
            canonical_centroid = bool(_axis_parts(h5,"centroid"))

            if canonical_centroid or canonical_continuous:
                self.storage_layout = "canonical"
                self.storage_layout_label = FILE_FORMAT_NAME
                self.metadata = self._read_metadata(h5)
                self.xpixels = int(_meta(h5, "xpixels", 0))
                self.ypixels = int(_meta(h5, "ypixels", 0))
                has_continuous = canonical_continuous
                has_centroid = canonical_centroid
            else:
                legacy_reps = detect_legacy_v3_representations(h5)
                if not legacy_reps:
                    raise ValueError(
                        f"Unsupported HDF5 layout. Expected the {FILE_FORMAT_NAME} /continuous or /centroid schema, "
                        "or the older V3 layout containing /mass + /spectra and/or "
                        "/master/mzs + /peaks/intensities."
                    )
                self.storage_layout = LEGACY_V3_LAYOUT
                self.storage_layout_label = "Legacy Ionoptika V3 worker HDF5"
                self.metadata = legacy_v3_metadata(h5)
                self.xpixels = int(self.metadata.get("xpixels", 0) or 0)
                self.ypixels = int(self.metadata.get("ypixels", 0) or 0)
                has_centroid = "centroid" in legacy_reps
                has_continuous = "continuous" in legacy_reps

            complete = self.metadata.get("export_complete")
            if complete is not None:
                try:
                    complete_flag = bool(int(complete))
                except (TypeError, ValueError):
                    complete_flag = True
                if not complete_flag:
                    raise ValueError("This HDF5 file is marked as an incomplete/cancelled export.")

            if self.xpixels <= 0 or self.ypixels <= 0:
                raise ValueError("HDF5 metadata must contain positive xpixels and ypixels.")
            self.n_pixels = self.xpixels * self.ypixels
            self._configure_spatial_calibration()

            self.available_representations = (["centroid"] if has_centroid else []) + (["continuous"] if has_continuous else [])
            selected = self._selected_representation(requested_representation, has_centroid, has_continuous)

            if self.storage_layout == LEGACY_V3_LAYOUT:
                # Older V3 worker files contain one source layer per HDF5 file.
                # Display the original source layer number when it is available.
                try:
                    source_layer = str(int(self.metadata.get("source_layer_number", 1)))
                except (TypeError, ValueError):
                    source_layer = "1"
                self.layers = [source_layer]
                if selected == "continuous":
                    self.kind = "continuous"
                    self.representation = "profile"
                    self.mz = np.asarray(h5["mass"], dtype=np.float64)
                    self._validate_matrix(h5["spectra"], "spectra", self.mz.size)
                    self.parts_by_layer[source_layer] = [MatrixPart("spectra", 0, self.mz.size)]
                    self._legacy_tic_path = legacy_exported_tic_path(h5)
                else:
                    self.kind = "centroid"
                    self.representation = "centroid"
                    self.mz = np.asarray(h5["master/mzs"], dtype=np.float64)
                    self._validate_matrix(h5["peaks/intensities"], "peaks/intensities", self.mz.size)
                    self.parts_by_layer[source_layer] = [MatrixPart("peaks/intensities", 0, self.mz.size)]
                # The old master m/z list is useful for peak navigation even if the
                # user elects to view the profile representation.
                if "master/mzs" in h5:
                    try:
                        vals = np.asarray(h5["master/mzs"], dtype=np.float64)
                        self.peak_table_mz = np.sort(vals[np.isfinite(vals)])
                    except Exception:
                        self.peak_table_mz = np.zeros(0, dtype=np.float64)
            else:
                self.kind = selected
                self.representation = "profile" if selected=="continuous" else "centroid"
                self.layers = _numeric_keys(h5[f"{selected}/layer"])
                axis_parts = _axis_parts(h5,selected)
                axes,offsets = [],[0]
                for key,path in axis_parts:
                    axis=np.asarray(h5[path],dtype=np.float64)
                    if axis.ndim!=1:raise ValueError(f"/{path} must be a 1-D m/z axis.")
                    axes.append(axis);offsets.append(offsets[-1]+len(axis))
                self.mz=np.concatenate(axes) if axes else np.zeros(0,dtype=np.float64)
                for layer in self.layers:
                    parts=[]
                    for i,(key,axis_path) in enumerate(axis_parts):
                        path=_matrix_path(h5,selected,layer,key)
                        self._validate_matrix(h5[path],path,offsets[i+1]-offsets[i])
                        parts.append(MatrixPart(path,offsets[i],offsets[i+1]))
                    self.parts_by_layer[layer]=parts

            if not self.layers:
                raise ValueError("No image layers found in the HDF5 file.")
            if self.mz.ndim != 1 or self.mz.size == 0:
                raise ValueError("The m/z axis is empty.")
            if np.any(~np.isfinite(self.mz)) or np.any(np.diff(self.mz) < 0):
                raise ValueError("The m/z axis must be finite and non-decreasing.")

            if self.storage_layout == "canonical":
                vals=_peak_positions(h5)
                self.peak_table_mz=np.sort(vals[np.isfinite(vals)])

    def _load_centroid_into_ram(self):
        """Eagerly load each centroid layer into one contiguous in-memory matrix.

        The HDF5 file can store centroid data as one matrix per layer or split over
        numbered mass ranges.  In RAM both layouts are exposed as a single
        [pixel, m/z] matrix per layer.  Reading is performed in row blocks to avoid
        an additional full-size temporary allocation while the matrix is loaded.
        """
        if self.kind != "centroid":
            return
        try:
            with h5py.File(self.path, "r") as h5:
                for layer in self.layers:
                    parts = self.parts_by_layer[layer]
                    if not parts:
                        continue
                    dtype = np.result_type(*[h5[part.path].dtype for part in parts])
                    try:
                        matrix = np.empty((self.n_pixels, self.mz.size), dtype=dtype, order="C")
                    except MemoryError as exc:
                        gib = (self.n_pixels * self.mz.size * np.dtype(dtype).itemsize) / (1024 ** 3)
                        raise MemoryError(
                            f"Not enough RAM to load centroid layer {layer}. "
                            f"The layer requires about {gib:.2f} GiB as {np.dtype(dtype)}."
                        ) from exc
                    for part in parts:
                        ds = h5[part.path]
                        width = part.stop_col - part.start_col
                        # Keep the temporary read buffer small even for a single huge matrix.
                        target_bytes = 64 * 1024 * 1024
                        rows_per_block = max(1, min(self.n_pixels, target_bytes // max(1, width * np.dtype(dtype).itemsize)))
                        for start in range(0, self.n_pixels, rows_per_block):
                            stop = min(self.n_pixels, start + rows_per_block)
                            matrix[start:stop, part.start_col:part.stop_col] = ds[start:stop, :]
                    self._centroid_ram[layer] = matrix
                    self._centroid_ram_bytes += int(matrix.nbytes)
        except Exception:
            self._centroid_ram.clear()
            self._centroid_ram_bytes = 0
            raise

    @property
    def centroid_ram_bytes(self) -> int:
        return int(self._centroid_ram_bytes)

    def _ram_matrix(self, layer_index: int) -> Optional[np.ndarray]:
        if self.kind != "centroid":
            return None
        return self._centroid_ram.get(self.layer_label(layer_index))

    def _validate_matrix(self, ds: h5py.Dataset, path: str, expected_cols: int):
        if ds.ndim != 2:
            raise ValueError(f"/{path} must be two-dimensional.")
        if ds.shape[0] != self.n_pixels:
            raise ValueError(f"/{path} has {ds.shape[0]} pixels; expected {self.n_pixels}.")
        if ds.shape[1] != expected_cols:
            raise ValueError(f"/{path} has {ds.shape[1]} columns; expected {expected_cols}.")

    def layer_label(self, layer_index: int) -> str:
        return self.layers[layer_index]

    def total_spectrum(self, layer_index: int) -> np.ndarray:
        layer = self.layer_label(layer_index)
        if layer in self._spectrum_cache:
            return self._spectrum_cache[layer]
        with h5py.File(self.path,"r") as h5:
            path=f"{self.kind}/layer/{layer}/tic_spectra"
            if path in h5:
                out=np.asarray(h5[path],dtype=np.float64)
                if out.shape!=(self.mz.size,) or not np.all(np.isfinite(out)):
                    raise ValueError(f"Invalid per-layer spectrum at /{path}.")
                self._spectrum_cache[layer]=out
                return out
        ram = self._ram_matrix(layer_index)
        if ram is not None:
            out = np.sum(ram, axis=0, dtype=np.float64)
        else:
            out = np.zeros(self.mz.size, dtype=np.float64)
            with h5py.File(self.path, "r") as h5:
                for part in self.parts_by_layer[layer]:
                    ds = h5[part.path]
                    acc = np.zeros(ds.shape[1], dtype=np.float64)
                    for start in range(0, self.n_pixels, 4096):
                        stop = min(self.n_pixels, start + 4096)
                        acc += np.sum(ds[start:stop, :], axis=0, dtype=np.float64)
                    out[part.start_col:part.stop_col] = acc
        self._spectrum_cache[layer] = out
        return out

    def normalized_total_spectrum(self, layer_index: int, mode: str = "Raw", ref_mz: float = 0.0, ref_width: float = 0.0, ref_unit: str = "Da") -> np.ndarray:
        """Return the layer spectrum after applying the selected per-pixel normalization.

        The viewer's total spectrum is the sum of all pixel spectra.  For a
        normalized view we first normalize each pixel spectrum by its own
        normalization factor and only then sum across pixels.  This keeps the
        global spectrum mathematically consistent with normalized ion images and
        ROI spectra.
        """
        mode = mode.strip()
        if mode == "Raw":
            return self.total_spectrum(layer_index)
        key = (self.layer_label(layer_index), mode, float(ref_mz), float(ref_width), ref_unit)
        if key in self._normalized_spectrum_cache:
            return self._normalized_spectrum_cache[key]

        denom = self.normalization_vector(layer_index, mode, ref_mz, ref_width, ref_unit)
        out = np.zeros(self.mz.size, dtype=np.float64)
        ram = self._ram_matrix(layer_index)
        layer = self.layer_label(layer_index)
        block_rows = 1024

        if ram is not None:
            for start in range(0, self.n_pixels, block_rows):
                stop = min(self.n_pixels, start + block_rows)
                block = np.asarray(ram[start:stop, :], dtype=np.float64)
                d = denom[start:stop]
                np.divide(block, d[:, None], out=block, where=d[:, None] > 0)
                block[d <= 0, :] = 0.0
                out += np.sum(block, axis=0, dtype=np.float64)
        else:
            with h5py.File(self.path, "r") as h5:
                for start in range(0, self.n_pixels, block_rows):
                    stop = min(self.n_pixels, start + block_rows)
                    block = np.zeros((stop - start, self.mz.size), dtype=np.float64)
                    for part in self.parts_by_layer[layer]:
                        block[:, part.start_col:part.stop_col] = h5[part.path][start:stop, :]
                    d = denom[start:stop]
                    np.divide(block, d[:, None], out=block, where=d[:, None] > 0)
                    block[d <= 0, :] = 0.0
                    out += np.sum(block, axis=0, dtype=np.float64)

        out[~np.isfinite(out)] = 0.0
        self._normalized_spectrum_cache[key] = out
        return out

    def tic_vector(self, layer_index: int) -> np.ndarray:
        layer = self.layer_label(layer_index)
        if layer in self._tic_cache:
            return self._tic_cache[layer]
        ram = self._ram_matrix(layer_index)
        if ram is not None:
            values = np.sum(ram, axis=1, dtype=np.float64)
        else:
            path = self._legacy_tic_path if self.storage_layout == LEGACY_V3_LAYOUT else f"{self.kind}/layer/{layer}/tic_image"
            with h5py.File(self.path, "r") as h5:
                if self.storage_layout != LEGACY_V3_LAYOUT and path not in h5:
                    path=f"{self.kind}/tic_image/layer/{layer}"
                if path and path in h5 and h5[path].shape == (self.n_pixels,):
                    values = np.asarray(h5[path], dtype=np.float64)
                    self._tic_cache[layer] = values
                    return values
                values = np.zeros(self.n_pixels, dtype=np.float64)
                for part in self.parts_by_layer[layer]:
                    ds = h5[part.path]
                    for start in range(0, self.n_pixels, 4096):
                        stop = min(self.n_pixels, start + 4096)
                        values[start:stop] += np.sum(ds[start:stop, :], axis=1, dtype=np.float64)
        self._tic_cache[layer] = values
        return values

    def tic_image(self, layer_index: int) -> np.ndarray:
        return self.tic_vector(layer_index).reshape(self.ypixels, self.xpixels).astype(np.float32)

    def mz_indices_for_window(self, center: float, width: float, unit: str) -> np.ndarray:
        center, width = float(center), max(0.0, float(width))
        half = width if unit in ("m/z", "Da") else abs(center) * width * 1e-6
        if half == 0:
            return np.array([int(np.argmin(np.abs(self.mz - center)))], dtype=np.int64)
        lo = np.searchsorted(self.mz, center - half, side="left")
        hi = np.searchsorted(self.mz, center + half, side="right")
        if lo == hi:
            return np.array([int(np.argmin(np.abs(self.mz - center)))], dtype=np.int64)
        return np.arange(lo, hi, dtype=np.int64)

    def _read_pixel_rows(self, layer_index: int, pixels: np.ndarray) -> np.ndarray:
        pixels = np.unique(np.asarray(pixels, dtype=np.int64))
        pixels = pixels[(pixels >= 0) & (pixels < self.n_pixels)]
        out = np.zeros((pixels.size, self.mz.size), dtype=np.float64)
        if not pixels.size:
            return out
        ram = self._ram_matrix(layer_index)
        if ram is not None:
            return np.asarray(ram[pixels, :], dtype=np.float64)
        layer = self.layer_label(layer_index)
        with h5py.File(self.path, "r") as h5:
            for part in self.parts_by_layer[layer]:
                arr = np.asarray(h5[part.path][pixels.tolist(), :], dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                out[:, part.start_col:part.stop_col] = arr
        return out

    def normalization_vector(self, layer_index: int, mode: str, ref_mz: float = 0.0, ref_width: float = 0.0, ref_unit: str = "Da") -> np.ndarray:
        mode = mode.strip()
        key = (self.layer_label(layer_index), mode, float(ref_mz), float(ref_width), ref_unit)
        if key in self._norm_cache:
            return self._norm_cache[key]
        if mode == "Raw":
            out = np.ones(self.n_pixels, dtype=np.float64)
        elif mode == "TIC":
            out = self.tic_vector(layer_index).astype(np.float64)
        elif mode in ("RMS", "Median"):
            out = np.zeros(self.n_pixels, dtype=np.float64)
            layer = self.layer_label(layer_index)
            ram = self._ram_matrix(layer_index)
            # Work in blocks even for RAM-resident centroid data so RMS/median does
            # not create another full-size float64 cube.
            if ram is not None:
                for start in range(0, self.n_pixels, 1024):
                    stop = min(self.n_pixels, start + 1024)
                    block = np.asarray(ram[start:stop, :], dtype=np.float64)
                    if mode == "RMS":
                        out[start:stop] = np.sqrt(np.mean(block * block, axis=1))
                    else:
                        out[start:stop] = np.median(block, axis=1)
            else:
                with h5py.File(self.path, "r") as h5:
                    for start in range(0, self.n_pixels, 1024):
                        stop = min(self.n_pixels, start + 1024)
                        block = np.zeros((stop - start, self.mz.size), dtype=np.float64)
                        for part in self.parts_by_layer[layer]:
                            block[:, part.start_col:part.stop_col] = h5[part.path][start:stop, :]
                        if mode == "RMS":
                            out[start:stop] = np.sqrt(np.mean(block * block, axis=1))
                        else:
                            out[start:stop] = np.median(block, axis=1)
        elif mode == "Reference ion":
            idx = self.mz_indices_for_window(ref_mz, ref_width, ref_unit)
            out = self.ion_image(layer_index, idx, normalization="Raw").ravel().astype(np.float64)
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")
        out[~np.isfinite(out)] = 0.0
        self._norm_cache[key] = out
        return out

    def ion_image(self, layer_index: int, indices: Sequence[int], normalization: str = "Raw", ref_mz: float = 0.0, ref_width: float = 0.0, ref_unit: str = "Da") -> np.ndarray:
        indices = np.unique(np.asarray(indices, dtype=np.int64))
        if not indices.size:
            return np.zeros((self.ypixels, self.xpixels), dtype=np.float32)
        layer = self.layer_label(layer_index)
        out = np.zeros(self.n_pixels, dtype=np.float64)
        ram = self._ram_matrix(layer_index)
        if ram is not None:
            if indices.size == 1:
                out[:] = ram[:, int(indices[0])]
            elif np.all(np.diff(indices) == 1):
                out[:] = np.sum(ram[:, int(indices[0]):int(indices[-1]) + 1], axis=1, dtype=np.float64)
            else:
                out[:] = np.sum(ram[:, indices], axis=1, dtype=np.float64)
        else:
            with h5py.File(self.path, "r") as h5:
                for part in self.parts_by_layer[layer]:
                    inside = indices[(indices >= part.start_col) & (indices < part.stop_col)]
                    if not inside.size:
                        continue
                    local = inside - part.start_col
                    ds = h5[part.path]
                    if local.size > 1 and np.all(np.diff(local) == 1):
                        block = np.asarray(ds[:, int(local[0]):int(local[-1]) + 1], dtype=np.float64)
                    else:
                        block = np.asarray(ds[:, local.tolist()], dtype=np.float64)
                    out += block if block.ndim == 1 else np.sum(block, axis=1, dtype=np.float64)
        if normalization != "Raw":
            denom = self.normalization_vector(layer_index, normalization, ref_mz, ref_width, ref_unit)
            out = np.divide(out, denom, out=np.zeros_like(out), where=denom > 0)
        return out.reshape(self.ypixels, self.xpixels).astype(np.float32)

    def spectrum_for_pixels(self, layer_index: int, pixel_indices: Sequence[int], normalization: str = "Raw", ref_mz: float = 0.0, ref_width: float = 0.0, ref_unit: str = "Da", aggregate: str = "Average") -> np.ndarray:
        pixels = np.unique(np.asarray(pixel_indices, dtype=np.int64))
        pixels = pixels[(pixels >= 0) & (pixels < self.n_pixels)]
        if not pixels.size:
            return np.zeros(self.mz.size, dtype=np.float64)
        rows = self._read_pixel_rows(layer_index, pixels)
        if normalization != "Raw":
            denom = self.normalization_vector(layer_index, normalization, ref_mz, ref_width, ref_unit)[pixels]
            rows = np.divide(rows, denom[:, None], out=np.zeros_like(rows), where=denom[:, None] > 0)
        if aggregate == "Median":
            return np.median(rows, axis=0)
        out = np.sum(rows, axis=0, dtype=np.float64)
        if aggregate == "Average":
            out /= pixels.size
        return out

    def peak_indices(self, layer_index: int, max_peaks: Optional[int] = None, min_rel_height: float = 0.0) -> np.ndarray:
        """Return browsable peak indices without silently truncating large peak lists.

        A centroid m/z axis already *is* the feature/peak list, so every centroid
        column is exposed.  For profile data, use the canonical peak table when
        present; otherwise fall back to local maxima detection.
        """
        y = self.total_spectrum(layer_index)
        if self.kind == "centroid":
            inds = np.flatnonzero(np.isfinite(self.mz) & np.isfinite(y))
        elif self.peak_table_mz.size:
            # Map canonical detected peak m/z values onto the current profile axis.
            pos = np.searchsorted(self.mz, self.peak_table_mz)
            pos = np.clip(pos, 0, self.mz.size - 1)
            left = np.maximum(pos - 1, 0)
            choose_left = np.abs(self.mz[left] - self.peak_table_mz) < np.abs(self.mz[pos] - self.peak_table_mz)
            inds = np.where(choose_left, left, pos).astype(np.int64)
            inds = np.unique(inds)
        else:
            if y.size < 3:
                inds = np.arange(y.size)
            else:
                finite = np.isfinite(y)
                threshold = float(np.nanmax(y[finite])) * max(0.0, min_rel_height) if np.any(finite) else 0.0
                inds = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] >= threshold))[0] + 1
        if max_peaks is not None and max_peaks > 0 and inds.size > max_peaks:
            order = np.argsort(y[inds])[-int(max_peaks):]
            inds = inds[order]
        return inds[np.argsort(self.mz[inds])]

    def export_cropped_hdf5(self, destination: str, lo_mz: float, hi_mz: float, progress=None):
        if os.path.realpath(destination) == os.path.realpath(self.path):
            raise ValueError("Choose a different destination; the source file cannot be overwritten.")
        lo_mz, hi_mz = sorted((float(lo_mz), float(hi_mz)))
        mask = (self.mz >= lo_mz) & (self.mz <= hi_mz)
        indices = np.flatnonzero(mask)
        if not indices.size:
            raise ValueError("Crop range contains no m/z points/features.")
        axis = self.mz[indices].copy()
        with h5py.File(self.path, "r") as src, h5py.File(destination, "w") as dst:
            output_dtype=np.result_type(*[src[part.path].dtype for parts in self.parts_by_layer.values() for part in parts])
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            dst.attrs["cropped_massrange_start"] = float(axis[0])
            dst.attrs["cropped_massrange_end"] = float(axis[-1])
            dst.attrs["export_complete"] = 0
            dst.attrs["viewer_crop_source"] = os.path.basename(self.path)
            dst.attrs["viewer_crop_source_schema"] = str(src.attrs.get("schema_version","unknown"))
            if "layout_id" in dst.attrs:
                dst.attrs["viewer_crop_source_layout"]=dst.attrs["layout_id"]
                del dst.attrs["layout_id"]
            dst.attrs["schema_name"] = "Imaging_MS_Viewer_Crop"
            dst.attrs["schema_version"] = "viewer_crop_1"
            dst.attrs["xpixels"] = self.xpixels
            dst.attrs["ypixels"] = self.ypixels
            dst.attrs["layers"] = len(self.layers)
            dst.attrs["viewer_crop_software"] = APP_TITLE

            root = dst.create_group(self.kind)
            root.create_dataset("mz", data=axis)
            layer_root = root.create_group("layer")
            tic_root = root.create_group("tic_image").create_group("layer")
            sums = np.zeros(axis.size, dtype=np.float64)

            for li, layer in enumerate(self.layers):
                lg = layer_root.create_group(layer)
                ds_out = lg.create_dataset(
                    "intensity", shape=(self.n_pixels, axis.size), dtype=output_dtype,
                    chunks=(min(1024, self.n_pixels), min(max(1, axis.size), 2048)), compression="gzip", compression_opts=1
                )
                tic = np.zeros(self.n_pixels, dtype=np.float64)
                for start in range(0, self.n_pixels, 1024):
                    stop = min(self.n_pixels, start + 1024)
                    rows = self._read_pixel_rows(li, np.arange(start, stop, dtype=np.int64))[:, indices]
                    ds_out[start:stop, :] = rows
                    tic[start:stop] = np.sum(rows, axis=1)
                    sums += np.sum(rows, axis=0)
                    if progress:
                        progress(li, start, len(self.layers), self.n_pixels)
                tic_root.create_dataset(layer, data=tic.astype(np.float32), dtype=np.float32)

            sg = dst.create_group("sumspectra")
            sg.create_dataset("mz", data=axis)
            sg.create_dataset("intensity", data=sums, dtype=np.float64)

            # Converter 1.3 peak-table indices refer to the source profile axis.
            # Do not copy them onto a viewer crop's different feature/profile axis.
            old_table=src.get("peakpicking/peaktable")
            preserve_old=isinstance(old_table,h5py.Dataset) and old_table.dtype.names and "mz" in old_table.dtype.names and "centroid/peakpicking/peaktable" not in src
            if self.peak_table_mz.size and not preserve_old:
                keep_mz=self.peak_table_mz[(self.peak_table_mz>=lo_mz)&(self.peak_table_mz<=hi_mz)]
                pg=dst.require_group("peakpicking")
                pg.create_dataset("peaktable",data=np.asarray(list(zip(keep_mz)),dtype=[("mz","f8")]))
            # Preserve an older compound table when it already belongs to this layout.
            if self.kind == "centroid" and "peakpicking/peaktable" in src and "peakpicking/peaktable" not in dst:
                table = src["peakpicking/peaktable"][:]
                if table.dtype.names and "mz" in table.dtype.names:
                    keep = (table["mz"] >= lo_mz) & (table["mz"] <= hi_mz)
                    pg = dst.create_group("peakpicking")
                    pg.create_dataset("peaktable", data=table[keep])
            dst.attrs["export_complete"] = 1

    def export_spatial_crop(self,destination,x0,y0,x1,y1,**kwargs):
        """Export all file representations/layers with exclusive upper pixel bounds."""
        from .spatial_crop import export_spatial_crop
        return export_spatial_crop(self,destination,x0,y0,x1,y1,**kwargs)

    def _read_metadata(self, h5):
        if self.storage_layout == LEGACY_V3_LAYOUT:
            return legacy_v3_metadata(h5)
        metadata = {str(k): _decode(v) for k, v in h5.attrs.items()}
        attributes = h5.get("attributes")
        if isinstance(attributes, h5py.Group):
            for name, item in attributes.items():
                if isinstance(item, h5py.Dataset) and name not in metadata:
                    metadata[name] = _decode(item[()])
        metadata["viewer_detected_hdf5_layout"] = self.storage_layout_label
        return metadata

    def update_metadata_fields(self, values: Dict[str, str]):
        """Persist the text fields in the quick-edit form as root attributes."""
        with h5py.File(self.path, "r+") as h5:
            for name, value in values.items():
                h5.attrs[name] = value
            self.metadata = self._read_metadata(h5)
        self._configure_spatial_calibration()

    def edit_metadata_value(self, name: str, text: str):
        """Edit an existing metadata field using its stored representation."""
        with h5py.File(self.path, "r+") as h5:
            if name in ("xpixels", "ypixels"):
                # The pixel dimensions must still agree with the open spectra and ROI masks.
                if int(text) != getattr(self, name):
                    raise ValueError(f"{name} must match the stored pixel grid ({getattr(self, name)}).")
                return
            write_metadata_value(h5, self.storage_layout, name, text)
            self.metadata = self._read_metadata(h5)
        self._configure_spatial_calibration()

    def structure_summary(self) -> List[Tuple[str, str]]:
        rows: List[Tuple[str, str]] = []
        with h5py.File(self.path, "r") as h5:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    rows.append(("/" + name, f"dataset {obj.shape} {obj.dtype}"))
                else:
                    rows.append(("/" + name, "group"))
            h5.visititems(visit)
        return rows
