from __future__ import annotations

"""V3 reader facade for metadata and non-batch helper operations.

0.7.0: the Ionoptika pythonnet/coreclr assembly is no longer used; V3
reading goes through the native reader (NativeExperiment over the ims_native
shared library)."""

import atexit
from typing import Optional
import numpy as np

from .base import ImagingMSInfo, ImagingMSReader, validate_layer
from .common import resample_profile
from ..vendor import load_experiment_config
from ..native_reader import NativeExperiment
from ..vendor import close_experiment


class V3DataReader(ImagingMSReader):
    def __init__(self, path: str):
        super().__init__(path)
        self._config = None
        self._experiment = None

    def _load_config(self):
        if self._config is None:
            self._config = load_experiment_config(self.path)
        return self._config

    @property
    def source_count_total(self):
        return np.sum(self._load_config().sumspectra, dtype=np.float64)

    def _load_info(self) -> ImagingMSInfo:
        cfg = self._load_config()
        fov = float(cfg.FoV) if cfg.FoV else None
        return ImagingMSInfo(
            path=self.path,
            format_name="ionoptika_v3",
            spectrum_representation="profile",
            storage_mode="continuous",
            xpixels=cfg.xpixels,
            ypixels=cfg.ypixels,
            layers=cfg.layers,
            mz_axis=np.asarray(cfg.mass_axis, dtype=np.float32),
            sumspectrum=np.asarray(cfg.sumspectra),
            polarity=cfg.polarity,
            fov_x_um=fov,
            fov_y_um=fov,
            pixel_size_x_um=(fov / cfg.xpixels) if fov else None,
            pixel_size_y_um=(fov / cfg.ypixels) if fov else None,
            metadata={
                "source_format": "Ionoptika V3",
                "biasvoltage": cfg.biasvoltage,
                "fov_x": fov,
                "fov_y": fov,
                "xtiles": cfg.xtiles,
                "ytiles": cfg.ytiles,
                "image_width": float(cfg.xtiles * cfg.FoV),
                "image_height": float(cfg.ytiles * cfg.FoV),
                "x_position": cfg.x_position,
                "y_position": cfg.y_position,
                "z_position": cfg.z_position,
                "polarity": cfg.polarity,
                "pulselength": cfg.dutycycle,
                "shotsperpixel": cfg.shots,
                "ionoptikav3_version": cfg.version,
                "source_mass_range_start": cfg.startmass,
                "source_mass_range_end": cfg.endmass,
                "analysis_beam": cfg.gun,
                "ion_dose_density": cfg.ion_dose_density_ions_cm2,
                "ion_beam_current_pA": cfg.ion_beam_current_pA,
                "ion_beam_anode_keV": cfg.anode_voltage_v / 1000.0 if cfg.anode_voltage_v is not None else None,
                "ion_beam_species": cfg.beam_species,
                "ion_beam_cluster_size": cfg.beam_cluster_size,
                "instrument_manufacturer": cfg.instrument_manufacturer,
                "instrument_model": cfg.instrument_model,
                "v3_optional_vendor_metadata": cfg.optional_vendor_metadata or {},
            },
        )

    def _open_experiment(self):
        if self._experiment is None:
            self._experiment = NativeExperiment(self.path)
            atexit.register(close_experiment, self._experiment)
        return self._experiment

    def read_layer_matrix(
        self,
        layer_index: int,
        *,
        target_mz: Optional[np.ndarray] = None,
        centroid_tolerance_mz: float = 0.001,
    ) -> np.ndarray:
        layer_index = validate_layer(self.info, layer_index)
        exp = self._open_experiment()
        target = np.asarray(target_mz if target_mz is not None else self.info.mz_axis, dtype=np.float32)
        from ..bin_alignment import reader_bin_slice
        selected_bins=reader_bin_slice(self,target_mz)
        axes_match = target.size == self.info.mz_axis.size and np.allclose(
            target, self.info.mz_axis, rtol=1e-6, atol=1e-6)
        output_dtype = np.uint64 if selected_bins is not None or axes_match else np.float64
        matrix = np.zeros((self.info.n_pixels_per_layer, target.size), dtype=output_dtype)
        pixels = [(x, y, y*self.info.xpixels+x)
                  for y in range(self.info.ypixels) for x in range(self.info.xpixels)]
        pixels.sort(key=lambda item: exp.pixel_index(item[0], item[1], layer_index))
        per_batch = max(1, (64 << 20) // max(8, exp.bins * 8))
        for start in range(0, len(pixels), per_batch):
            group = pixels[start:start+per_batch]
            values = exp.read_spectra_batch([p[0] for p in group], [p[1] for p in group], layer_index)
            for (x, y, position), values_here in zip(group, values):
                if values_here is None or len(values_here) < self.info.mz_axis.size:
                    raise ValueError(f"Could not read complete V3 spectrum at ({x}, {y}, {layer_index}).")
                spectrum = values_here[:self.info.mz_axis.size]
                matrix[position] = spectrum[selected_bins] if selected_bins is not None else (spectrum if axes_match else resample_profile(self.info.mz_axis, spectrum, target))
        return matrix

    def close(self) -> None:
        close_experiment(self._experiment)
        self._experiment = None
