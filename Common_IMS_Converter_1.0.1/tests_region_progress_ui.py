"""Headless regression of compact per-file progress presentation."""
from types import SimpleNamespace
from converter.gui.conversion_mixin import ConversionMixin

class Tree:
    def __init__(self): self.rows = {}
    def get_children(self): return list(self.rows)
    def delete(self, item): self.rows.pop(item)
    def insert(self, _parent, _where, iid, values=()): self.rows[iid] = tuple(values)
    def exists(self, iid): return iid in self.rows
    def item(self, iid, values): self.rows[iid] = tuple(values)

class Label:
    def config(self, **kwargs): self.text = kwargs.get("text", "")

class Root:
    def update_idletasks(self): pass

class Bar(dict): pass

class Fake(ConversionMixin): pass

a = Fake()
a.region_file_tree = Tree()
a._region_file_progress = {}
a._last_region_progress_update = 0
a.region_progress = Bar()
a.region_progress_label = Label()
a.status_bar = Label()
a.root = Root()
a._reset_region_file_rows(["a.v3", "b.v3", "c.v3"])
assert len(a.region_file_tree.rows) == 3
assert all("Queued" in row for row in a.region_file_tree.rows.values())
a.update_region_peak_progress(2, 3, 2, 4, "b.v3", "grid2", 1, 10)
assert a.region_file_tree.rows["2"][1] == "2 / 4"
assert "50%" in a.region_file_tree.rows["2"][2]
a.update_region_peak_progress(1, 3, 4, 4, "a.v3", "grid4", 2, 12)
assert a.region_file_tree.rows["1"][3] == "Done"
a.update_region_peak_progress(2, 3, 1, 4, "b.v3", "grid1", 1, 10)
assert "50%" in a.region_file_tree.rows["2"][2]
assert len(a.region_file_tree.rows) == 3
print("Per-file region progress checks passed")
