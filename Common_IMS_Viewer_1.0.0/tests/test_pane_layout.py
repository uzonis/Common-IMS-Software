import pytest

from common_ims_viewer.constants import DEFAULT_VIEW_SETTINGS
from common_ims_viewer.settings import normalize_view_settings
from test_viewer480_gui import gui, settle


@pytest.mark.parametrize("value", [None, [], [0.8, 0.1], [float("nan"), 1], "invalid"])
def test_invalid_layout_uses_equal_panes(value):
    settings = normalize_view_settings({"pane_dividers": value})
    assert settings["pane_dividers"] == DEFAULT_VIEW_SETTINGS["pane_dividers"]


def test_pane_widths_survive_restart_and_resize(gui):
    from common_ims_viewer.app import ViewerApp

    root, view, path, _ = gui
    settle(root)
    panes = view.viewer_paned
    width = panes.winfo_width()
    assert (panes.sashpos(0), panes.sashpos(1)) == pytest.approx((width/3, 2*width/3), abs=3)
    original = panes.sashpos(0)
    for event, x in [('<ButtonPress-1>', original + 1),
                     ('<B1-Motion>', round(width * .22)),
                     ('<ButtonRelease-1>', round(width * .22))]:
        panes.event_generate(event, x=x, y=12)
        settle(root)
    assert panes.sashpos(0) < original - 10
    expected = tuple(panes.sashpos(i) / width for i in range(2))
    restarted = ViewerApp()
    try:
        restarted.geometry("1100x720")
        restored = restarted.load_file(str(path)).viewer_paned
        settle(restarted)
        for size in (1100, 1350):
            restarted.geometry(f"{size}x720")
            settle(restarted)
            assert tuple(restored.sashpos(i) for i in range(2)) == pytest.approx(
                tuple(f * restored.winfo_width() for f in expected), abs=3)
    finally:
        restarted.destroy()
