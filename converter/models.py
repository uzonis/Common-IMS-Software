from __future__ import annotations

"""Dataclasses shared across the converter.

The public names deliberately use ``input`` rather than ``meta`` because the converter accepts several imaging-MS formats. Compatibility properties are retained
for the older V3-only implementation while it is used by the V3 extraction
backend.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

from .settings import ROW_BLOCK_TARGET_MIB


class ConversionCancelled(RuntimeError):
    """Raised when the user cooperatively cancels a conversion."""


@dataclass
class PeakPickingSettings:
    """Runtime peak-picking settings captured from the GUI.

    Every detection range owns its peak limit, Gaussian window/sigma, D2
    smoothing, SNR filter, fractional-m/z filter and spatial-consensus settings.
    The scalar values are compatibility defaults for old recipes only.
    """

    enabled: bool = True
    master_table_mode: str = "spatial_consensus_grid"
    peak_ranges: Optional[List[Tuple[float, float, int]]] = None
    peak_range_settings: Optional[List[Dict[str, Any]]] = None
    imported_peak_table_path: Optional[str] = None
    imported_peak_half_width_bins: int = 1
    sampled_grid_size_pixels: int = 32
    sampled_use_alignment: bool = True
    roi_files_by_input: Optional[Dict[str, Any]] = None
    v3_region_reader_mode: str = "single"  # 0.7.0: native ims_native reader only
    roi_coordinate_base: int = 0
    export_final_peak_table: bool = True
    export_final_peak_table_format: str = "csv"
    centroid_storage: str = "combined"  # Retained for older callers.

    # Compatibility defaults used only when an old recipe lacks per-range keys.
    numpeaks_per_range: int = 500
    consensus_tolerance_mz: float = 0.02
    consensus_min_region_support: int = 2
    consensus_min_image_support: int = 1
    snr_filter_enabled: bool = False
    minimum_snr: float = 0.0
    decimal_filter_enabled: bool = False
    decimal_lower_bound: float = 0.0
    decimal_upper_bound: float = 1.0

    @property
    def roi_files_by_meta(self) -> Optional[Dict[str, Any]]:
        """Compatibility alias used by the established V3 worker code."""
        return self.roi_files_by_input


@dataclass
class ExportSettings:
    """Runtime export settings captured from the GUI."""

    layer_index: int = 0
    export_all_layers: bool = True
    layer_selection_expression: str = "all"
    compression: Optional[str] = "gzip"
    compression_level: int = 4
    export_precision: str = "float32"  # float64 | float32 | float16 (m/z only; intensities/TIC are uint32)
    workers: Optional[int] = None
    save_continuous: bool = False
    continuous_storage: str = "combined"
    v3_reader_mode: str = "single"
    image_chunk_size: int = 100
    row_block_target_mib: int = ROW_BLOCK_TARGET_MIB
    imzml_centroid_tolerance_mz: float = 0.001
    acquisition_metadata_overrides: Optional[Dict[str, Dict[str, Any]]] = None

    @property
    def save_raw(self) -> bool:
        """Compatibility alias for the old V3 extraction backend."""
        return self.save_continuous


@dataclass
class BatchExportPlan:
    """Fully validated conversion plan used by the background thread."""

    input_paths: List[str]
    spectrum_names: List[str]
    reference_input_path: str
    reference_polarity: str
    output_dir: str
    reference_mass: np.ndarray
    reference_time: np.ndarray
    aligned_sum_data: np.ndarray
    operations_by_spec: List[List[Dict[str, Any]]]
    export: ExportSettings
    peak: PeakPickingSettings
    final_i0: int
    final_i1: int
    final_n_bins: int
    created_utc: str
    input_formats: Optional[List[str]] = None
    input_shapes: Optional[List[Dict[str, Any]]] = None
    spectrum_representations: Optional[List[str]] = None

    @property
    def meta_paths(self) -> List[str]:
        """Compatibility alias used by older V3-specific functions."""
        return self.input_paths

    @property
    def reference_meta_path(self) -> str:
        """Compatibility alias used by alignment recipes from older releases."""
        return self.reference_input_path


@dataclass
class ExperimentConfig:
    """Ionoptika V3 configuration returned by the vendor reader."""

    xpixels: int
    ypixels: int
    layers: int
    chunk_h: int
    chunk_w: int
    time_axis: np.ndarray
    mass_axis: np.ndarray
    shots: int
    FoV: int
    sumspectra: np.ndarray
    gun: str
    dutycycle: int
    biasvoltage: int
    polarity: str
    startmass: float
    endmass: float
    xtiles: int
    ytiles: int
    quadstart: int
    quadend: int
    version: str
    ion_dose_density_ions_cm2: Optional[float] = None
    ion_beam_current_pA: Optional[float] = None
    anode_voltage_v: Optional[float] = None
    beam_gas_molecule: str = ""
    beam_metal: str = ""
    beam_species: str = ""
    beam_cluster_size: Optional[int] = None
    instrument_manufacturer: str = ""
    instrument_model: str = ""
    x_position: Optional[float] = None
    y_position: Optional[float] = None
    z_position: Optional[float] = None
    optional_vendor_metadata: Optional[Dict[str, Any]] = None

