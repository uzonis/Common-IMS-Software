import h5py
import numpy as np
import pytest

from converter.acquisition_metadata import merge_metadata
from converter.canonical_hdf5 import validate_canonical_hdf5
from converter.data_sources.base import ImagingMSInfo, ImagingMSReader
from converter.generic_conversion import convert_reader_to_canonical_hdf5
from converter.review_logic import delete_review_peaks, filter_master_result_for_review


def test_metadata_aliases_and_provenance_apply_only_to_changed_values():
    source = {
        "fov": 250.0,
        "anode_voltage_v": 4000,
        "anode_voltage_unit": "V",
        "ion_dose_density_ions_cm2": 1.5e9,
        "ion_dose_density_unit": "ions/cm^2",
        "image_dimension_unit": "um",
        "beam_species": "Ar",
        "beam_charge_state": 1,
        "beam_cluster_size": 5,
        "beam_metal": "Au",
        "beam_gas_molecule": "Ar",
        "ionbeam": "source description",
    }
    output = merge_metadata(source, {"fov_x": "250", "sample": "001", "operator": "A", "sample_condition": "yes"})
    assert output == {
        "fov_x": 250.0, "fov_y": 250.0, "ion_dose_density": 1.5e9,
        "ion_beam_anode_keV": 4.0, "ion_beam_species": "Ar",
        "ion_beam_cluster_size": 5,
        "operator": "A", "operator_source": "manual_override",
        "sample": "001", "sample_source": "manual_override",
        "sample_condition": "yes", "sample_condition_source": "manual_override",
    }


@pytest.mark.parametrize("removed", [[0], [0, 1, 2]])
@pytest.mark.parametrize("save_profile", [False, True])
def test_review_deletions_are_audited_and_never_integrated(tmp_path, removed, save_profile):
    axis = np.arange(100, 109, dtype=float)
    spectra = np.arange(1, 19, dtype=np.uint64).reshape(2, 9)

    class Reader(ImagingMSReader):
        intensity_dtype = "uint64"

        def _load_info(self):
            return ImagingMSInfo(
                self.path, "test", "profile", "continuous", 2, 1, 1, axis,
                spectra.sum(axis=0), fov_x_um=200, fov_y_um=200,
                metadata={"fov": 200, "beam_species": "Ar", "anode_voltage_unit": "V"},
            )

        def read_layer_matrix(self, *args, **kwargs):
            raise AssertionError("Unexpected full matrix read")

        def iter_layer_blocks(self, *args, **kwargs):
            yield 0, 2, spectra

    result = {
        "peaktable": np.array([[0, 2, 1, 1, 3, 1], [3, 5, 4, 4, 4, 4], [6, 8, 7, 7, 5, 7]]),
        "mzs": axis[[1, 4, 7]],
        "source_metadata": {
            "source_mode": "all_sumspectra",
            "peak_stats": [{"image_support": support} for support in [1, 3, 2]],
        },
    }
    reviewed = delete_review_peaks(result, removed)
    filtered = filter_master_result_for_review(reviewed, axis, [{"min_images": 3}])
    assert filtered["mzs"].tolist() == ([] if len(removed) == 3 else [104])
    assert len(filtered["source_metadata"]["deleted_peaks"]) == len(removed)
    output = tmp_path / "output.h5"
    convert_reader_to_canonical_hdf5(
        Reader("virtual source"), str(output), save_continuous=save_profile,
        peaktable=reviewed["peaktable"], peak_mzs=reviewed["mzs"],
        peak_stats=reviewed["source_metadata"]["peak_stats"],
        master_source_metadata=reviewed["source_metadata"],
        metadata_overrides={"sample": "S-001"}, compression="gzip",
    )
    assert validate_canonical_hdf5(output)["has_centroid"]
    with h5py.File(output) as h5:
        attrs = h5.attrs
        assert attrs["fov_x"] == attrs["fov_y"] == 200
        assert "fov" not in attrs and "anode_voltage_unit" not in attrs
        assert attrs["ion_beam_species"] == "Ar"
        assert attrs["sample_source"] == "manual_override"
        assert attrs["peak_table_method"] == "all_sumspectra"
        assert attrs["peak_detection_method"] == "henderson_second_derivative"
        assert attrs["peak_area_method"] == "inclusive_raw_bin_sum"
        peakinfo = h5["centroid/peakpicking/peakinfo"]
        assert peakinfo.attrs["columns"][-1] == "Deleted peak"
        rows = peakinfo[:]
        np.testing.assert_array_equal(rows[rows[:, -1] == 1, 1], result["mzs"][removed])
        np.testing.assert_array_equal(rows[rows[:, -1] == 0, 1], reviewed["mzs"])
        np.testing.assert_array_equal(rows[rows[:, -1] == 1, 7], np.array([1, 3, 2])[removed])
        expected = spectra.reshape(2, 3, 3).sum(axis=2)
        expected = np.delete(expected, removed, axis=1)
        np.testing.assert_array_equal(h5["centroid/layer/1/intensity"][:], expected)
        np.testing.assert_array_equal(h5["centroid/layer/1/tic_image"][:], expected.sum(axis=1))


def test_alignment_coefficient_edit_replays_from_unaligned_uint64_data():
    from types import SimpleNamespace
    from converter.alignment import alignment_counts, apply_alignment_operations
    from converter.gui.alignment_window import SumSpectraAlignerWindow

    window = SumSpectraAlignerWindow.__new__(SumSpectraAlignerWindow)
    window.mass = np.arange(100, 111, dtype=np.float32)
    base = np.arange(11, dtype=np.uint64) + (2 ** 53)
    window.unaligned_data = alignment_counts(base[:, None])
    window.operations_by_spec = [[
        {"type": "lock_mass", "coeffs": [1.0, 1.0], "observed_masses": [103.0], "target_masses": [104.0]},
        {"type": "insert_bins", "bins": [5], "fill": "zero"},
    ]]
    old = apply_alignment_operations(base, window.mass, window.operations_by_spec[0])
    window.data = old[:, None].copy()
    window.undo_stack = []
    window.redo_stack = []
    window.refresh_all = lambda **kwargs: None
    window.status_var = SimpleNamespace(set=lambda *args: None)
    window.spectrum_names = ["moving"]

    window._replace_calibration_coefficients(0, 0, [1.0, 0.0])
    operation = window.operations_by_spec[0][0]
    assert operation["fit_method"] == "manual_coefficients"
    assert operation["residuals"] == [-1.0]
    assert window.data.dtype == np.uint64
    expected = apply_alignment_operations(base, window.mass, window.operations_by_spec[0])
    np.testing.assert_array_equal(window.data[:, 0], expected)
    window.undo()
    np.testing.assert_array_equal(window.data[:, 0], old)


def test_tk_review_checkbox_drag_and_shift_select_the_displayed_range():
    import os
    from types import SimpleNamespace
    import tkinter as tk
    from converter.gui.peak_review_window import PeakReviewWindow

    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("Tk test requires a display.")
    root = tk.Tk()
    root.withdraw()
    try:
        axis = np.arange(100, 111, dtype=float)
        indices = np.arange(5)
        table = np.column_stack([indices, indices, indices, indices, np.ones(5), indices])
        deleted = []
        review = PeakReviewWindow(root, axis, table, axis[:5], on_delete=deleted.extend)
        root.update()

        def event(row, state=0, column="delete"):
            x, y, width, height = review.tree.bbox(str(row), column)
            return SimpleNamespace(x=x + width // 2, y=y + height // 2, state=state)

        review._start_delete_range(event(0))
        review._finish_delete_range(None)
        review._start_delete_range(event(2, state=1, column="peak"))
        assert review._checked_rows == {"0", "1", "2"}
        review._start_delete_range(event(3, column="peak"))
        review._drag_delete_range(event(4, column="peak"))
        review._finish_delete_range(None)
        review.delete_button.invoke()
        assert deleted == [0, 1, 2, 3, 4]
    finally:
        root.destroy()


def test_tk_metadata_editor_applies_only_changed_fields_to_multiple_datasets(monkeypatch):
    import os
    from contextlib import contextmanager
    import tkinter as tk
    from tkinter import ttk
    from converter.gui import input_alignment_mixin
    from converter.gui.main_window import MassSpecConverterGUI

    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("Tk test requires a display.")

    @contextmanager
    def open_source(path, **kwargs):
        from types import SimpleNamespace
        yield SimpleNamespace(info=SimpleNamespace(
            metadata={"biasvoltage": 5 if path == "a.meta" else 10},
            polarity="positive", fov_x_um=200, fov_y_um=200,
        ))

    def descendants(widget):
        for child in widget.winfo_children():
            yield child
            yield from descendants(child)

    monkeypatch.setattr(input_alignment_mixin, "open_data_source", open_source)
    root = tk.Tk()
    root.withdraw()
    try:
        app = MassSpecConverterGUI(root)
        app.meta_paths = ["a.meta", "b.meta"]
        app.open_metadata_editor()
        dialog = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
        widgets = list(descendants(dialog))
        entries = [item for item in widgets if isinstance(item, ttk.Entry)]
        from converter.acquisition_metadata import METADATA_FIELDS
        sample = entries[[row[0] for row in METADATA_FIELDS].index("sample")]
        sample.insert(0, "0007")
        apply_to_all = next(item for item in widgets if isinstance(item, ttk.Button) and item.cget("text") == "Apply to all")
        apply_to_all.invoke()
        assert app.acquisition_metadata_overrides == {
            "a.meta": {"sample": "0007"}, "b.meta": {"sample": "0007"},
        }
        sample.delete(0, tk.END)
        apply_to_all.invoke()
        assert not any(app.acquisition_metadata_overrides.values())
    finally:
        root.destroy()
