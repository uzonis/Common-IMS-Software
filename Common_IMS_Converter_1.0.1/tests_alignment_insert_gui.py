"""Headless regression for the 0.7.0 manual bin-insert GUI control."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

import converter.gui.alignment_window as alignment_window_module
from converter.gui.alignment_window import SumSpectraAlignerWindow
from converter.alignment import canonicalize_alignment_operation
from converter.alignment_recipe import (
    build_alignment_recipe_payload,
    match_alignment_recipe_to_meta_paths,
)


class Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def _oracle_insert(values, positions, fill):
    """Pure-Python mirror of insert_bins_shift: insert before p, shift right, drop last."""
    arr = list(values)
    for p in sorted(int(b) for b in positions if 0 < int(b) < len(arr)):
        prev = arr[p - 1] if fill == "copy_previous" else 0.0
        arr.insert(p, prev)
        arr.pop()
    return arr


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def _make_aligner(mass, columns, names):
    aligner = SumSpectraAlignerWindow.__new__(SumSpectraAlignerWindow)
    aligner.mass = np.asarray(mass, dtype=float)
    aligner.data = np.column_stack(columns).astype(np.float32)
    aligner.reference_spectrum_index = 0
    aligner.spectrum_names = names
    aligner.n_specs = len(columns)
    aligner.edit_vars = [Var(False) for _ in columns]
    aligner.operations_by_spec = [[] for _ in columns]
    aligner.undo_stack = []
    aligner.redo_stack = []
    aligner.deletion_log = []
    aligner.insertion_log = []
    aligner.selected_bin_indices = set()
    aligner.selected_bin_spectra = {}
    aligner.status_var = Var("")
    aligner.refresh_all = lambda full_reset=False: None
    return aligner


def test_insert_copy_previous_on_nan_source() -> None:
    mass = np.arange(100.0, 116.0)
    reference = np.arange(16, dtype=np.float32)
    target = reference.copy()
    # Pitfall check: the neighbour left of each insert point is NaN, so a
    # copy_previous insert must propagate NaN (mirrors the tap invariant in
    # alignment.py: the inserted row re-gathers whatever the shifted source was).
    target[2] = np.nan
    target[5] = np.nan
    aligner = _make_aligner(mass, [reference, target], ["reference", "target"])
    aligner.selected_bin_indices = {3, 6}
    aligner.edit_vars = [Var(False), Var(True)]
    original_column = aligner.data[:, 1].copy()
    try:
        aligner.insert_selected_bins("copy_previous")
    finally:
        pass
    out = aligner.data[:, 1]
    assert out.size == original_column.size == mass.size
    expected = _oracle_insert([float(v) for v in original_column], [3, 6], "copy_previous")
    assert all(_same(float(out[i]), expected[i]) for i in range(out.size))
    assert math.isnan(float(out[3])) and math.isnan(float(out[7]))
    assert float(out[6]) == 4.0  # second insert copies the shifted neighbour (source bin 4)
    # Reference spectrum is never touched.
    assert np.array_equal(aligner.data[:, 0], reference)
    op = aligner.operations_by_spec[1][-1]
    assert op["type"] == "insert_bins"
    assert op["bins"] == [3, 6]
    assert op["fill"] == "copy_previous"
    assert op["masses"] == [float(mass[3]), float(mass[6])]
    assert set(op) == {"type", "bins", "masses", "fill", "reference_axis_sha256"}
    assert len(aligner.insertion_log) == 1
    entry = aligner.insertion_log[0]
    assert entry["bins_inserted_count"] == 2 and entry["insert_fill"] == "copy_previous"
    assert entry["bin_rows"] == "3;6"
    assert aligner.selected_bin_indices == set()


def test_insert_zero_fill_on_nan_source() -> None:
    mass = np.arange(100.0, 116.0)
    reference = np.arange(16, dtype=np.float32)
    target = np.full(16, np.nan, dtype=np.float32)
    aligner = _make_aligner(mass, [reference, target], ["reference", "target"])
    aligner.selected_bin_indices = {3, 6}
    aligner.edit_vars = [Var(False), Var(True)]
    aligner.insert_selected_bins("zero")
    out = aligner.data[:, 1]
    assert out.size == mass.size
    # Per the 0.7.0 tap invariant, a zero-filled insert replaces the gathered
    # value with a literal 0 even on an all-NaN source.
    assert float(out[3]) == 0.0 and float(out[6]) == 0.0
    assert all(math.isnan(float(out[i])) for i in range(out.size) if i not in (3, 6))
    op = aligner.operations_by_spec[1][-1]
    assert op["type"] == "insert_bins" and op["fill"] == "zero" and op["bins"] == [3, 6]
    assert len(aligner.insertion_log) == 1 and aligner.insertion_log[0]["insert_fill"] == "zero"


def test_insert_both_fills_and_recipe_roundtrip() -> None:
    mass = np.arange(100.0, 116.0)
    reference = np.arange(16, dtype=np.float32)
    copy_source = reference.copy()
    zero_source = np.full(16, np.nan, dtype=np.float32)
    aligner = _make_aligner(
        mass,
        [reference, copy_source, zero_source],
        ["reference", "copy_target", "zero_target"],
    )
    # Pass A: copy_previous on spec 1.
    aligner.selected_bin_indices = {3, 6}
    aligner.edit_vars = [Var(False), Var(True), Var(False)]
    copy_before = aligner.data[:, 1].copy()
    aligner.insert_selected_bins("copy_previous")
    # Pass B: zero fill on spec 2 (selection cleared by the first pass, re-select).
    aligner.selected_bin_indices = {3, 6}
    aligner.edit_vars = [Var(False), Var(False), Var(True)]
    zero_before = aligner.data[:, 2].copy()
    aligner.insert_selected_bins("zero")
    assert aligner.data.shape == (mass.size, 3)
    copy_expected = _oracle_insert([float(v) for v in copy_before], [3, 6], "copy_previous")
    copy_out = aligner.data[:, 1]
    assert all(_same(float(copy_out[i]), copy_expected[i]) for i in range(copy_out.size))
    zero_out = aligner.data[:, 2]
    assert float(zero_out[3]) == 0.0 and float(zero_out[6]) == 0.0
    assert math.isnan(float(zero_out[0]))
    assert len(aligner.insertion_log) == 2
    assert [entry["insert_fill"] for entry in aligner.insertion_log] == [
        "copy_previous",
        "zero",
    ]
    assert [entry["bin_rows"] for entry in aligner.insertion_log] == ["3;6", "3;6"]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        meta_paths = [str(root / name) for name in ("spec_a.v3", "spec_b.v3", "spec_c.v3")]
        recipe = build_alignment_recipe_payload(
            meta_paths,
            list(aligner.spectrum_names),
            aligner.mass,
            aligner.operations_by_spec,
        )
        matched, warnings = match_alignment_recipe_to_meta_paths(recipe, meta_paths)
        assert len(matched) == 3
        assert warnings == []
        spec_a = [canonicalize_alignment_operation(op) for op in matched[1]]
        spec_b = [canonicalize_alignment_operation(op) for op in matched[2]]
        assert len(spec_a) == 1 and len(spec_b) == 1
        assert spec_a[0]["type"] == "insert_bins" and spec_a[0]["fill"] == "copy_previous"
        assert spec_b[0]["type"] == "insert_bins" and spec_b[0]["fill"] == "zero"
        assert spec_a[0]["bins"] == [3, 6] and spec_b[0]["bins"] == [3, 6]
        assert spec_a[0]["masses"] == [103.0, 106.0] and spec_b[0]["masses"] == [103.0, 106.0]
        summaries = [entry["operation_summary"] for entry in recipe["files"]]
        assert summaries[1]["insert_bins_operation_count"] == 1
        assert summaries[1]["inserted_bin_count_total"] == 2
        assert summaries[1]["inserted_bins_unique"] == [3, 6]
        assert summaries[0]["insert_bins_operation_count"] == 0
        assert summaries[0]["inserted_bin_count_total"] == 0
        assert summaries[0]["inserted_bins_unique"] == []


def main() -> None:
    old_showinfo = alignment_window_module.messagebox.showinfo
    alignment_window_module.messagebox.showinfo = lambda *args, **kwargs: None
    try:
        test_insert_copy_previous_on_nan_source()
        test_insert_zero_fill_on_nan_source()
        test_insert_both_fills_and_recipe_roundtrip()
    finally:
        alignment_window_module.messagebox.showinfo = old_showinfo
    print("Alignment insert GUI tests passed")


if __name__ == "__main__":
    main()
