import json
import tkinter as tk

import h5py
import numpy as np
import pytest

from common_ims_viewer.hdf5_data import CanonicalHDF5
from test_converter_compat import fixture
from test_viewer480_gui import gui, settle


def test_edits_preserve_hdf5_types_and_locations(tmp_path):
    path = tmp_path / "metadata.h5"
    fixture(path)
    with h5py.File(path, "r+") as h5:
        h5.attrs["shots"] = np.uint64(10)
        h5.attrs["points"] = np.array([3, 5], dtype="i2")
        h5.attrs["sample_notes"] = np.bytes_('{"old":1}')
        h5["attributes/operator"] = np.bytes_("A")
        h5["attributes/operator"].attrs["kind"] = "operator name"

    data = CanonicalHDF5(path)
    data.edit_metadata_value("shots", "18446744073709551615")
    data.edit_metadata_value("points", "[6, 8]")
    data.edit_metadata_value("sample_notes", '{"notes":"A longer JSON document"}')
    data.edit_metadata_value("operator", "A longer name")
    data.edit_metadata_value("image_width", "45.0")
    assert data.pixel_size_x_um == 15
    with pytest.raises(ValueError, match="pixel grid"):
        data.edit_metadata_value("xpixels", "2")
    with pytest.raises(ValueError, match="whole numbers"):
        data.edit_metadata_value("points", "[6.5, 8]")

    with h5py.File(path) as h5:
        assert h5.attrs["shots"] == np.iinfo("u8").max
        assert h5.attrs["shots"].dtype == np.dtype("u8")
        np.testing.assert_array_equal(h5.attrs["points"], np.array([6, 8], dtype="i2"))
        assert h5.attrs["points"].dtype == np.dtype("i2")
        assert json.loads(h5.attrs["sample_notes"]) == {"notes": "A longer JSON document"}
        assert h5["attributes/operator"][()] == b"A longer name"
        assert h5["attributes/operator"].attrs["kind"] == "operator name"
        assert "operator" not in h5.attrs
    assert CanonicalHDF5(path).metadata == data.metadata


def test_edits_legacy_json_and_alias_at_original_location(tmp_path):
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as h5:
        h5.attrs.update(xpixels=2, ypixels=1, FoV=10.0)
        h5["mass"] = [100., 101.]
        h5["spectra"] = np.ones((2, 2))
        h5["master/metadata_json"] = np.bytes_('{"a":1}')
    data = CanonicalHDF5(path)
    data.edit_metadata_value("fov", "12.5")
    data.edit_metadata_value("master_metadata_json", '{"a":2,"note":"longer"}')
    reloaded = CanonicalHDF5(path)
    assert reloaded.metadata["FoV"] == reloaded.metadata["fov"] == 12.5
    assert reloaded.metadata["master_metadata_json"] == {"a": 2, "note": "longer"}
    with h5py.File(path) as h5:
        assert "fov" not in h5.attrs


def test_edit_metadata_dialog_and_shortcut_scope(gui, monkeypatch):
    root, view, _, errors = gui
    root.refresh_shortcut_actions()
    action = next(key for key, info in root._shortcut_actions.items()
                  if info["button"] is view.identify_button)
    root._shortcut_mappings[action] = "F8"
    root._apply_shortcut_bindings()
    calls = []
    monkeypatch.setattr(view, "identify_current_peak_from_shortcut", lambda: calls.append("identify"))

    def press_shortcut(widget):
        widget.focus_force()
        settle(root)
        widget.event_generate("<KeyPress-F8>")
        settle(root)

    press_shortcut(view.viewer_tab)
    assert calls == ["identify"]
    view.notebook.select(view.experiment_tab)
    settle(root)
    press_shortcut(view.meta_tree)
    assert calls == ["identify"]
    row = next(item for item in view.meta_tree.get_children()
               if view.meta_tree.item(item, "text") == "image_width")
    view.meta_tree.selection_set(row)
    assert view.edit_selected_metadata() == "break"
    settle(root)
    dialog = next(child for child in view.winfo_children() if isinstance(child, tk.Toplevel))
    frame = dialog.winfo_children()[0]
    editor = next(child for child in frame.winfo_children() if isinstance(child, tk.Text))
    press_shortcut(editor)
    assert calls == ["identify"]
    editor.delete("1.0", "end")
    editor.insert("1.0", "60")
    buttons = frame.winfo_children()[-1]
    next(child for child in buttons.winfo_children() if child.cget("text") == "Save to HDF5").invoke()
    assert view.data.pixel_size_x_um == 20
    with h5py.File(view.data.path) as h5:
        assert h5.attrs["image_width"] == 60.0
    root.experiment_notebook.select(root.settings_tab)
    settle(root)
    press_shortcut(root.shortcut_tree)
    assert calls == ["identify"]
    assert not errors
