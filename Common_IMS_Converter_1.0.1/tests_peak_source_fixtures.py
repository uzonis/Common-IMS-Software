import numpy as np
from converter.data_sources.base import ImagingMSInfo, ImagingMSReader
from converter.models import BatchExportPlan, ExportSettings, PeakPickingSettings

class FakeImagingReader(ImagingMSReader):
    def __init__(self, path):
        super().__init__(path)
        self.axis = np.arange(100.0, 200.0, dtype=np.float64)
        center = 120.0 if "first" in path else 170.0
        signal = np.exp(-0.5 * ((self.axis - center) / 1.4) ** 2) * 100.0
        self.matrix = np.tile(signal.astype(np.float32), (100, 1))
        self._info = ImagingMSInfo(
            path=path, format_name="imzml", spectrum_representation="profile",
            storage_mode="continuous", xpixels=10, ypixels=10, layers=1,
            mz_axis=self.axis, sumspectrum=self.matrix.sum(axis=0),
        )

    def _load_info(self):
        return self._info

    def read_layer_matrix(self, layer_index, *, target_mz=None, centroid_tolerance_mz=0.001):
        assert layer_index == 0
        return self.matrix.copy()


def fake_open(path, centroid_tolerance_mz=0.001):
    return FakeImagingReader(path)


def make_plan(mode="per_file_spatial_consensus_grid"):
    mass = np.arange(100.0, 200.0, dtype=np.float64)
    spectra = np.stack([FakeImagingReader(name).info.sumspectrum for name in ("first.imzML", "second.imzML")], axis=1)
    config = {
        "mass_min": 100.0, "mass_max": 199.0,
        "num_peaks_limit": 100, "gwindow": 7, "gsigma": 1.0, "d2window": 7,
        "consensus_tolerance_mz": 0.3,
        "consensus_min_region_support": 2,
        "consensus_min_image_support": 2,  # must be normalized to 1 in per-image mode
        "snr_filter_enabled": False,
    }
    return BatchExportPlan(
        input_paths=["first.imzML", "second.imzML"],
        spectrum_names=["first", "second"],
        reference_input_path="first.imzML", reference_polarity="positive", output_dir=".",
        reference_mass=mass, reference_time=np.arange(mass.size),
        aligned_sum_data=spectra.astype(np.float32), operations_by_spec=[[], []],
        export=ExportSettings(workers=3, layer_selection_expression="all"),
        peak=PeakPickingSettings(
            master_table_mode=mode, peak_ranges=[(100., 199., 7)],
            peak_range_settings=[config], sampled_grid_size_pixels=5,
            consensus_tolerance_mz=0.3, consensus_min_region_support=2,
            consensus_min_image_support=2,
        ),
        final_i0=0, final_i1=mass.size, final_n_bins=mass.size,
        created_utc="2026-10-15T00:00:00+00:00",
        input_formats=["imzml", "imzml"], input_shapes=[
            {"xpixels":10, "ypixels":10, "layers":1},
            {"xpixels":10, "ypixels":10, "layers":1},
        ],
        spectrum_representations=["profile", "profile"],
    )

