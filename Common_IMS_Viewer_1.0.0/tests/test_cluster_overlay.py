import json

import numpy as np

from test_viewer480_gui import gui


def test_cluster_legend_matches_segmentation_and_mask_colours(gui, tmp_path):
    _, view, path, _ = gui
    labels = np.array([[0, 1, 3], [3, 1, 0]])
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "mask.npy", np.where(labels == 3, 1., np.nan))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "experiments": [{
            "source_path": str(path),
            "images": [
                {"kind": "cluster_image", "data_file": "labels.npy"},
                {"kind": "cluster_mask", "data_file": "mask.npy",
                 "cluster_id": 3, "cluster_ids": [1, 3]},
            ],
        }],
    }), encoding="utf-8")
    view.dp_overlay_image_results_var.set(True)
    view.dp_image_alpha_var.set(1)
    view._dp_load_result_manifest(str(manifest))
    segmentation = view._dp_image_overlay_artists[0]
    legend = view._dp_cluster_legend
    assert [text.get_text() for text in legend.get_texts()] == ["1", "3"]
    assert segmentation.get_array().mask[0, 0]
    colours = [handle.get_facecolor() for handle in legend.get_patches()]
    np.testing.assert_array_equal(segmentation.to_rgba(segmentation.get_array())[0, 1:], colours)

    view.dp_image_result_list.selection_clear(0, "end")
    view.dp_image_result_list.selection_set(1)
    view._dp_refresh_image_overlay()
    legend = view._dp_cluster_legend
    assert [text.get_text() for text in legend.get_texts()] == ["3"]
    np.testing.assert_array_equal(legend.get_patches()[0].get_facecolor(), colours[1])
    view.dp_overlay_image_results_var.set(False)
    view._dp_refresh_image_overlay()
    assert view._dp_cluster_legend is None
    assert legend not in view.ax_img.artists
