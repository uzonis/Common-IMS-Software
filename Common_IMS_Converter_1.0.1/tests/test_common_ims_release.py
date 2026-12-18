import gzip
import json

import h5py
import numpy as np
import pytest

from converter.roi import read_roi_file
from tests.test_cli import call


@pytest.mark.parametrize("ext", [".csv", ".xlsx"])
def test_roi_reports_missing_and_invalid_axes(tmp_path, ext):
    import pandas as pd

    path = tmp_path / ("my_roi" + ext)

    def save(data):
        frame = pd.DataFrame(data)
        if ext == ".csv":
            frame.to_csv(path, index=False)
        else:
            frame.to_excel(path, index=False)

    save({"X": [1], "Y": [1]})
    with pytest.raises(ValueError, match="Missing coordinate columns: Z"):
        read_roi_file(path, coordinate_base=1)
    save({"x": [2], "y": [2.4], "z": [4]})
    with pytest.raises(ValueError, match="Y in row 2.*Z in row 2"):
        read_roi_file(path, coordinate_base=1, shape=(2, 2, 2))
    save({"Z": [2, 2], "x": [1, 1], "Y": [2, 2]})
    assert read_roi_file(path, coordinate_base=1, shape=(2, 2, 2)) == [
        {"name": "my_roi", "coords": [(0, 1, 1)]},
    ]


def test_native_v3_common_hdf5_metadata(synthetic_meta, tmp_path):
    with gzip.open(synthetic_meta, "rt", encoding="utf-8") as file:
        source_metadata = json.load(file)
    source_metadata["Method"]["IonBeamType"] = "legacy beam type"
    with gzip.open(synthetic_meta, "wt", encoding="utf-8") as file:
        json.dump(source_metadata, file)

    output = tmp_path / "out"
    result = call("convert", synthetic_meta, "-o", output, "--continuous",
                  "--no-peak-picking", "--workers", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    path, = output.glob("*.h5")
    with h5py.File(path) as h5:
        attrs = h5.attrs
        assert attrs["HDF5_name"] == "Common_IMS_HDF5"
        assert attrs["Common_HDF5_version"] == "1.3.2"
        assert attrs["analysis_beam"] == "Bi"
        assert attrs["ion_beam_anode_keV"] == 25
        assert attrs["ion_beam_species"] == "Bi"
        assert attrs["source_mass_range_start"] == 50
        assert attrs["source_mass_range_end"] == 1000
        assert attrs["pixel_size_x"] == attrs["pixel_size_y"] == 12.5
        assert attrs["pixel_size_unit"] == "µm"
        assert all(attrs[key] == "" for key in (
            "sputter_beam_species", "sputter_beam_anode_keV", "ion_beam_species_charge",
            "spot_size", "spot_size_unit",
        ))
        assert not {
            "source_path", "mass_range", "schema_name", "schema_version", "ion_beam_charge_state",
            "pixel_size_x_um", "pixel_size_y_um", "ion_beam_anode_voltage", "ion_beam_specie", "ion_beam_type",
        }.intersection(attrs)
        assert "ion_beam_type" not in attrs["v3_optional_vendor_metadata"]


@pytest.mark.parametrize("fov_y", [50, None])
def test_reexport_derives_pixel_sizes_from_final_fov_and_drops_legacy_beam_type(tmp_path, fov_y):
    from converter.canonical_hdf5 import CanonicalHDF5Layout, CanonicalHDF5Writer
    from converter.data_sources.hdf5_reader import CanonicalHDF5Reader
    from converter.generic_conversion import convert_reader_to_canonical_hdf5

    source = tmp_path / "source.h5"
    mz = np.arange(100.0, 104.0)
    intensity = np.ones((8, 4), dtype=np.uint32)
    with CanonicalHDF5Writer(
        str(source), xpixels=4, ypixels=2, layers=1,
        continuous_mz=mz, centroid_mz=None, sumspectrum_mz=mz,
        sumspectrum_intensity=intensity.sum(axis=0), peak_records=None, peak_ranges=[],
        metadata={"fov_x": 80, "fov_y": fov_y},
        layout=CanonicalHDF5Layout(continuous=True, centroid=False),
    ) as writer:
        writer.write_continuous_block(1, 0, len(intensity), intensity)
    with h5py.File(source, "r+") as h5:
        h5.attrs.update({
            "pixel_size_x": 1, "pixel_size_y": 2, "pixel_size_unit": "nm",
            "pixel_size_y_source": "manual_override", "ion_beam_type": "old type",
            "ion_beam_type_source": "manual_override",
            "v3_optional_vendor_metadata": json.dumps({
                "ion_beam_type": "old type", "ion_beam_type_vendor_property": "Method_IonBeamType",
                "ion_beam_current_pA": 10,
            }),
        })

    with CanonicalHDF5Reader(str(source)) as reader:
        output, = convert_reader_to_canonical_hdf5(
            reader, str(tmp_path / "export.h5"), save_continuous=True, do_peak_picking=False,
            metadata_overrides={"fov_x": "96", "ion_beam_type": "override"},
        )

    with h5py.File(output, "r") as h5:
        assert h5.attrs["pixel_size_x"] == h5.attrs["fov_x"] / h5.attrs["xpixels"] == 24
        if fov_y is None:
            assert np.isnan(h5.attrs["pixel_size_y"])
        else:
            assert h5.attrs["pixel_size_y"] == h5.attrs["fov_y"] / h5.attrs["ypixels"] == 25
        assert h5.attrs["pixel_size_unit"] == "µm"
        assert h5.attrs["fov_x_source"] == "manual_override"
        assert not {"ion_beam_type", "ion_beam_type_source", "pixel_size_y_source"}.intersection(h5.attrs)
        assert json.loads(h5.attrs["v3_optional_vendor_metadata"]) == {"ion_beam_current_pA": 10}


def test_spatial_review_weights_individual_rois_equally(tmp_path, monkeypatch):
    from converter import consensus_readers, orchestration
    from tests_peak_source_fixtures import fake_open, make_plan

    monkeypatch.setattr(consensus_readers, "open_data_source", fake_open)
    monkeypatch.setattr("converter.data_sources.open_data_source", fake_open)
    plan = make_plan("spatial_consensus_roi")
    plan.peak.peak_range_settings[0].update(
        consensus_min_region_support=1, consensus_min_image_support=1,
    )
    plan.peak.roi_files_by_input = {}
    expected = []
    for path, region_count in zip(plan.input_paths, (3, 1), strict=True):
        reader = fake_open(path)
        # Multiple ROIs from the first source give it more votes than the second.
        regions = []
        for i in range(region_count):
            roi = tmp_path / f"{path}_{i}.csv"
            roi.write_text(f"X,Y,Z\n{i},0,0\n")
            regions.append(str(roi))
            values = reader.matrix[i].astype(np.float64)
            expected.append((values / values.sum()).astype(np.float32))
        plan.peak.roi_files_by_input[path] = regions
    cache = {}
    result = orchestration.generate_global_master_table_for_plan(plan, spatial_candidate_cache=cache)
    assert result["source_metadata"]["valid_regions"] == 4
    np.testing.assert_allclose(result["review_spectrum"], np.mean(expected, axis=0, dtype=np.float64))
    cached = orchestration.generate_global_master_table_for_plan(plan, spatial_candidate_cache=cache)
    np.testing.assert_array_equal(cached["review_spectrum"], result["review_spectrum"])
