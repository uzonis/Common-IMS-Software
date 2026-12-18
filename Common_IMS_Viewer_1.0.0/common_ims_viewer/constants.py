"""Application-wide constants."""
APP_NAME = "Common IMS Viewer"
APP_VERSION = "1.0.0"
APP_TITLE = f"{APP_NAME} {APP_VERSION}"
FILE_FORMAT_NAME = "Common HDF5"
SESSION_VERSION = 10
WORKSPACE_RECOVERY_VERSION = 1
ROI_FILE_VERSION = 1
ROI_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
OVERLAY_COLORS = ["#ff0000", "#00b7ff", "#00d05a", "#ffcc00", "#c34cff", "#ff7f0e", "#ffffff", "#e377c2", "#17becf", "#bcbd22"]
DEFAULT_VIEW_SETTINGS = {
    "pane_dividers": (1 / 3, 2 / 3),
    "mz_decimals": 6,
    "graph_font_size": 9,
    "ui_scale_percent": 100,
    "analysis_memory_mib": 1024,
    "dark_mode": False,
    "centroid_line_width": 0.55,
    "keyboard_shortcuts": {},
    "title_show_type": True,
    "title_show_mz": True,
    "title_show_window": True,
    "title_show_layer": True,
    "title_show_normalization": True,
    "title_show_experiment": False,
    "publication_dpi": 600,
    "publication_include_title": True,
    "publication_include_axes": True,
    "publication_include_colorbar": True,
    "publication_include_scale_bar": True,
    "publication_include_annotations": True,
    "ion_image_include_pixel_dimensions": True,
}
