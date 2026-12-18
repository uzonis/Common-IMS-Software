from __future__ import annotations

"""Common reader interfaces for imaging mass-spectrometry data sources.

The converter deliberately separates file parsing from peak detection and HDF5
writing.  A reader exposes spatially flattened layers while retaining image
width/height and the original spectrum representation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np


@dataclass
class ImagingMSInfo:
    """Minimal common metadata required by the converter.

    ``spectrum_representation`` is either ``"profile"`` or ``"centroid"``.
    ``storage_mode`` describes how the source stores spectra, for example
    ``"continuous"`` or ``"processed"`` for imzML.
    """

    path: str
    format_name: str
    spectrum_representation: str
    storage_mode: str
    xpixels: int
    ypixels: int
    layers: int
    mz_axis: np.ndarray
    sumspectrum: np.ndarray
    polarity: str = ""
    fov_x_um: Optional[float] = None
    fov_y_um: Optional[float] = None
    pixel_size_x_um: Optional[float] = None
    pixel_size_y_um: Optional[float] = None
    z_spacing_um: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_pixels_per_layer(self) -> int:
        return int(self.xpixels) * int(self.ypixels)

    @property
    def n_mz(self) -> int:
        return int(np.asarray(self.mz_axis).size)

    @property
    def source_name(self) -> str:
        return Path(self.path).stem


class ImagingMSReader(ABC):
    """Abstract data source.

    Layers are zero-based in Python.  Dense matrices use the shape
    ``(ypixels * xpixels, n_mz)`` and row-major flattening:
    ``pixel_index = y * xpixels + x``.
    """

    def __init__(self, path: str):
        self.path = str(Path(path).resolve())
        self._info: Optional[ImagingMSInfo] = None

    @property
    def info(self) -> ImagingMSInfo:
        if self._info is None:
            self._info = self._load_info()
        return self._info

    @abstractmethod
    def _load_info(self) -> ImagingMSInfo:
        raise NotImplementedError

    def inspection_summary(self) -> Dict[str, Any]:
        """Return metadata suitable for the GUI's quick file-info display.

        The default implementation uses :attr:`info`. Readers for formats where
        building ``info`` is expensive may override this method with a metadata-
        only path. This keeps conversion semantics unchanged while allowing fast
        source inspection.
        """
        info = self.info
        mz_axis = np.asarray(info.mz_axis)
        return {
            "format_name": info.format_name,
            "spectrum_representation": info.spectrum_representation,
            "storage_mode": info.storage_mode,
            "xpixels": int(info.xpixels),
            "ypixels": int(info.ypixels),
            "layers": int(info.layers),
            "n_mz": int(mz_axis.size),
            "mz_min": float(mz_axis[0]) if mz_axis.size else None,
            "mz_max": float(mz_axis[-1]) if mz_axis.size else None,
            "mz_note": "",
            "polarity": info.polarity or "",
            "fov_x_um": info.fov_x_um,
            "fov_y_um": info.fov_y_um,
        }

    @abstractmethod
    def read_layer_matrix(
        self,
        layer_index: int,
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        """Return one spatially flattened layer as float32."""
        raise NotImplementedError

    def iter_layer_blocks(
        self,
        layer_index: int,
        *,
        rows_per_block: int = 8,
        pixels_per_block: Optional[int] = None,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> Iterator[Tuple[int, int, np.ndarray]]:
        """Yield ``(start_pixel, end_pixel, matrix)`` blocks.

        Readers may override this to stream data.  The fallback loads a complete
        layer and slices it into row blocks.
        """
        matrix = self.read_layer_matrix(
            layer_index,
            target_mz=target_mz,
            centroid_tolerance_mz=centroid_tolerance_mz,
        )
        rows_per_block = max(1, int(rows_per_block))
        pixels_per_block = max(1,int(pixels_per_block)) if pixels_per_block is not None else rows_per_block * int(self.info.xpixels)
        for start in range(0, matrix.shape[0], pixels_per_block):
            end = min(matrix.shape[0], start + pixels_per_block)
            yield start, end, matrix[start:end]

    def read_region_spectrum(
        self,
        layer_index: int,
        bounds: Tuple[int, int, int, int],
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        """Sum one rectangular ``(x0, y0, x1, y1)`` region."""
        x0, y0, x1, y1 = [int(v) for v in bounds]
        x0 = max(0, min(x0, self.info.xpixels))
        x1 = max(x0, min(x1, self.info.xpixels))
        y0 = max(0, min(y0, self.info.ypixels))
        y1 = max(y0, min(y1, self.info.ypixels))
        matrix = self.read_layer_matrix(
            layer_index,
            target_mz=target_mz,
            centroid_tolerance_mz=centroid_tolerance_mz,
        )
        if x1 <= x0 or y1 <= y0:
            n = len(target_mz) if target_mz is not None else matrix.shape[1]
            return np.zeros(n, dtype=np.float64)
        cube = matrix.reshape(self.info.ypixels, self.info.xpixels, matrix.shape[1])
        return np.sum(cube[y0:y1, x0:x1, :], axis=(0, 1), dtype=np.float64)

    def tic_for_layer(
        self,
        layer_index: int,
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        matrix = self.read_layer_matrix(
            layer_index,
            target_mz=target_mz,
            centroid_tolerance_mz=centroid_tolerance_mz,
        )
        return np.sum(np.nan_to_num(matrix, nan=0.0), axis=1, dtype=np.float64).astype(np.float32)

    def close(self) -> None:
        """Best-effort reader cleanup."""

    def __enter__(self) -> "ImagingMSReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def validate_layer(info: ImagingMSInfo, layer_index: int) -> int:
    layer_index = int(layer_index)
    if not 0 <= layer_index < int(info.layers):
        raise IndexError(
            f"Layer index {layer_index} is outside 0..{int(info.layers) - 1}."
        )
    return layer_index


def ensure_float32_matrix(matrix: np.ndarray, n_pixels: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != int(n_pixels):
        raise ValueError(
            f"Expected a (n_pixels, n_mz) matrix with {n_pixels} pixels; got {arr.shape}."
        )
    return arr
