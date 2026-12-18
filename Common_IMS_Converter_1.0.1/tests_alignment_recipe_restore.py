"""Regression tests for restoring the saved reference axis on recipe import."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from converter.alignment import alignment_counts, alignment_mass_axis, select_mass_window
from converter.alignment_recipe import (
    build_alignment_recipe_payload,
    describe_reference_axis_mismatch,
    saved_reference_mass_filters,
)
from converter.gui.input_alignment_mixin import InputAlignmentMixin
from converter.utils import array_sha256


class Variable:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Label:
    def __init__(self, text):
        self.text = text

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]

    def cget(self, name):
        assert name == "text"
        return self.text


class DummyAlignmentGUI(InputAlignmentMixin):
    def __init__(self, paths, source_axes):
        self.meta_paths = paths
        self.source_axes = source_axes
        self.reference_input_path = Variable(paths[-1])  # intentionally wrong
        self.mass_min = Variable("120")
        self.mass_max = Variable("140")
        self.alignment_status = Label("Existing alignment retained")
        self.spectrum_representations = ["profile"]
        self.reference_mass = np.array([2., 4., 6.])
        self.reference_time = np.arange(3)
        self.reference_polarity = "positive"
        self.original_sum_data = np.ones((3, len(paths)), dtype=np.float32)
        self.aligned_sum_data = np.full((3, len(paths)), 7.0, dtype=np.float32)
        self.spectrum_names = [Path(path).stem for path in paths]
        self.operations_by_spec = [[] for _ in paths]
        self.alignment_key = ("prior",)
        self.input_formats = ["test"] * len(paths)
        self.input_shapes = [{} for _ in paths]
        self._suspend_peak_preview_invalidation = False
        self.was_invalidated = False
        self.messages = []

    def load_sumspectra_for_alignment(self, force=False):
        assert force
        axis = self.source_axes[self.reference_input_path.get()]
        low = float(self.mass_min.get()) if self.mass_min.get() else None
        high = float(self.mass_max.get()) if self.mass_max.get() else None
        i0, i1 = select_mass_window(axis, low, high)
        self._legacy_reference_mass = axis[i0:i1].copy()
        self.reference_mass = alignment_mass_axis(self._legacy_reference_mass)
        self.reference_time = np.arange(self.reference_mass.size)
        self.original_sum_data = np.column_stack([
            np.ones(self.reference_mass.size) * (index + 1)
            for index in range(len(self.meta_paths))
        ])
        self.original_sum_data = alignment_counts(self.original_sum_data)
        self.aligned_sum_data = self.original_sum_data.copy()
        self.spectrum_names = [Path(path).stem for path in self.meta_paths]
        self.operations_by_spec = [[] for _ in self.meta_paths]
        self.alignment_key = self._current_alignment_key()
        self.spectrum_representations = ["profile"]
        self.alignment_status.config(text="Spectrum reloaded")

    def _current_alignment_key(self):
        return (self.reference_input_path.get(), self.mass_min.get(), self.mass_max.get())

    def _invalidate_peak_preview(self, _message):
        self.was_invalidated = True

    def log(self, message):
        self.messages.append(message)


def create_case(directory):
    first = directory / "ref.meta"
    second = directory / "other.meta"
    first.write_bytes(b"ref_file_signature")
    second.write_bytes(b"other_file_signature")
    paths = [str(first), str(second)]
    axes = {
        paths[0]: np.arange(100., 201., dtype=np.float64),
        paths[1]: np.arange(100.1, 201.1, dtype=np.float64),
    }
    expected_axis = axes[paths[0]][5:81]  # 105..180 inclusive
    ops = [[], [{"type": "delete_bins", "bins": [3],
                 "reference_axis_sha256": array_sha256(expected_axis)}]]
    recipe = build_alignment_recipe_payload(
        paths, ["ref", "other"], expected_axis, ops,
        reference_input_path=paths[0], mass_min=105., mass_max=180.,
    )
    recipe_path = directory / "alignment.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    return paths, axes, recipe, recipe_path


def attempt(gui, path):
    displayed = {"error": [], "info": []}
    with patch("converter.gui.input_alignment_mixin.filedialog.askopenfilename", return_value=str(path)), \
         patch("converter.gui.input_alignment_mixin.messagebox.showerror", side_effect=lambda *args: displayed["error"].append(args)), \
         patch("converter.gui.input_alignment_mixin.messagebox.showinfo", side_effect=lambda *args: displayed["info"].append(args)):
        gui.import_alignment_recipe()
    return displayed


def test_reloads_saved_axis_filters_and_reference():
    with tempfile.TemporaryDirectory() as td:
        paths, axes, recipe, path = create_case(Path(td))
        gui = DummyAlignmentGUI(paths, axes)
        outcome = attempt(gui, path)
        assert not outcome["error"], outcome
        assert outcome["info"]
        assert gui.reference_input_path.get() == paths[0]
        assert (gui.mass_min.get(), gui.mass_max.get()) == ("105.0", "180.0")
        assert array_sha256(gui.reference_mass) == recipe["reference_mass"]["sha256_float64_le"]
        assert len(gui.operations_by_spec[1]) == 1
        assert gui.reference_mass.dtype == np.float32
        assert gui.aligned_sum_data.dtype == np.uint64
        assert np.ma.is_masked(gui.aligned_sum_data[-1, 1])
        assert gui.was_invalidated
        assert not gui._suspend_peak_preview_invalidation


def test_bad_axis_hash_rejected_without_destroying_previous_alignment():
    with tempfile.TemporaryDirectory() as td:
        paths, axes, recipe, path = create_case(Path(td))
        gui = DummyAlignmentGUI(paths, axes)
        before = gui.aligned_sum_data.copy()
        recipe["reference_mass"]["sha256_float64_le"] = "f" * 64
        path.write_text(json.dumps(recipe), encoding="utf-8")
        outcome = attempt(gui, path)
        assert outcome["error"] and not outcome["info"]
        assert "Saved axis:" in outcome["error"][0][1]
        assert "Current axis:" in outcome["error"][0][1]
        assert (gui.mass_min.get(), gui.mass_max.get()) == ("120", "140")
        assert gui.reference_input_path.get() == paths[1]
        assert np.array_equal(gui.aligned_sum_data, before)
        assert gui.alignment_status.cget("text") == "Existing alignment retained"
        assert not gui.was_invalidated
        assert not gui._suspend_peak_preview_invalidation


def test_operation_axis_mismatch_rejected_atomically():
    with tempfile.TemporaryDirectory() as td:
        paths, axes, recipe, path = create_case(Path(td))
        gui = DummyAlignmentGUI(paths, axes)
        before = gui.aligned_sum_data.copy()
        recipe["files"][1]["alignment_operations"][0]["reference_axis_sha256"] = "0" * 64
        path.write_text(json.dumps(recipe), encoding="utf-8")
        outcome = attempt(gui, path)
        assert outcome["error"] and "operation for" in outcome["error"][0][1]
        assert gui.reference_input_path.get() == paths[1]
        assert np.array_equal(gui.aligned_sum_data, before)
        assert not gui.was_invalidated


def test_legacy_recipe_without_saved_filters_uses_existing_controls():
    assert saved_reference_mass_filters({"reference_mass": {"length": 10}}) is None
    assert saved_reference_mass_filters({"reference_mass": {
        "mass_min_filter": None, "mass_max_filter": 175.25
    }}) == ("", "175.25")
    with tempfile.TemporaryDirectory() as td:
        paths, axes, recipe, path = create_case(Path(td))
        del recipe["reference_mass"]["mass_min_filter"]
        del recipe["reference_mass"]["mass_max_filter"]
        gui = DummyAlignmentGUI(paths, axes)
        gui.mass_min.set("105")
        gui.mass_max.set("180")
        path.write_text(json.dumps(recipe), encoding="utf-8")
        outcome = attempt(gui, path)
        assert not outcome["error"]
        assert gui.mass_min.get() == "105"
        assert gui.mass_max.get() == "180"


def test_invalid_saved_filter_is_safely_rejected():
    with tempfile.TemporaryDirectory() as td:
        paths, axes, recipe, path = create_case(Path(td))
        recipe["reference_mass"]["mass_min_filter"] = "nan"
        path.write_text(json.dumps(recipe), encoding="utf-8")
        gui = DummyAlignmentGUI(paths, axes)
        outcome = attempt(gui, path)
        assert outcome["error"]
        assert gui.alignment_status.cget("text") == "Existing alignment retained"
        assert gui.mass_min.get() == "120"


if __name__ == "__main__":
    test_reloads_saved_axis_filters_and_reference()
    test_bad_axis_hash_rejected_without_destroying_previous_alignment()
    test_operation_axis_mismatch_rejected_atomically()
    test_legacy_recipe_without_saved_filters_uses_existing_controls()
    test_invalid_saved_filter_is_safely_rejected()
    print("Alignment-recipe reload tests passed.")
