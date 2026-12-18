"""Stable non-GUI API for the modular imaging-MS converter."""

from .alignment import (
    apply_alignment_operations,
    apply_mass_correction_and_resample_to_axis,
    delete_bins_shift_pad,
    resample_to_reference,
)
from .canonical_hdf5 import (
    CanonicalHDF5Layout,
    CanonicalHDF5Writer,
    build_peak_records,
    peak_record_table_dtype,
    peak_table_dtype,
    validate_canonical_hdf5,
)
from .data_sources import detect_source_format, open_data_source
from .generic_conversion import convert_reader_to_canonical_hdf5
from .peak_detection import detect_peaks_with_qc, detector_preview_for_range
from .peak_preprocessing import (
    preprocess_peak_detection_spectrum,
    gaussian_smooth_spectrum,
    savitzky_golay_smooth_spectrum,
    normalize_smoothing_method,
    estimate_noise_sigma_first_difference,
    mz_decimal_fraction,
    decimal_fraction_is_in_bounds,
)
from .peak_tables import (
    build_spatial_consensus_master_peak_table,
    export_master_peak_table_to_file,
    import_master_peak_table_from_file,
)
from .roi import generate_grid_regions, read_roi_file
from .packages import scientific_library_versions

__all__ = [
    "apply_alignment_operations",
    "apply_mass_correction_and_resample_to_axis",
    "delete_bins_shift_pad",
    "resample_to_reference",
    "CanonicalHDF5Layout",
    "CanonicalHDF5Writer",
    "build_peak_records",
    "peak_record_table_dtype",
    "peak_table_dtype",
    "validate_canonical_hdf5",
    "detect_source_format",
    "open_data_source",
    "convert_reader_to_canonical_hdf5",
    "detect_peaks_with_qc",
    "detector_preview_for_range",
    "preprocess_peak_detection_spectrum",
    "gaussian_smooth_spectrum",
    "savitzky_golay_smooth_spectrum",
    "normalize_smoothing_method",
    "estimate_noise_sigma_first_difference",
    "mz_decimal_fraction",
    "decimal_fraction_is_in_bounds",
    "build_spatial_consensus_master_peak_table",
    "export_master_peak_table_to_file",
    "import_master_peak_table_from_file",
    "generate_grid_regions",
    "read_roi_file",
    "scientific_library_versions",
]
