# Common IMS Viewer

Version **1.0.0** is a desktop application for exploring imaging mass spectrometry data in **Common HDF5** files. Open an experiment to view its mass spectrum, select a peak to display its ion image, or draw regions of interest to compare spectra. The viewer supports centroid and continuous data, multiple layers, optical overlays and batch extraction.

## Getting started

1. Extract the release ZIP or clone the repository into a writable folder.
2. On Windows, double-click **Run_Viewer.bat**. On a Linux desktop, run `sh Run_Viewer.sh` from the project folder.
3. On first launch, review the installation plan and enter **Y** to download Python and the pinned dependencies into the project folder. Later launches reuse that environment.
4. Choose **Open experiment(s)…** and select a Common HDF5 file. For a small working example, open `FORMAT_EXAMPLES/centroid_combined.h5`.

The mass spectrum, ion image and tools start at equal widths. Drag either divider to change the layout. Common IMS Viewer saves the proportions when you release it and restores them the next time you open an experiment, including after a restart.

In the **Experiment** tab, double-click a metadata field to edit it and save the value to the open HDF5 file. You can edit JSON in the same dialog. The pixel grid dimensions must agree with the stored spectra, and the viewer determines the detected layout from the file structure. Configurable keyboard shortcuts are active in the **Viewer** tab.

## Setup and development

The run launcher performs setup automatically. For setup alone on Windows, run the following command from the project folder. Append `-Plan` to preview the downloads or `-Repair` to rebuild the environment.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_environment.ps1
```

On Linux, use `sh scripts/setup_environment.sh` with the optional `--plan` or `--repair` flag. Automatic setup supports Windows x64 and glibc Linux x86-64 and ARM64. See the [environment guide](LOCAL_ENVIRONMENT.md).

Application code lives in `common_ims_viewer/`. Run **Edit_GUI.bat** or `sh Edit_GUI.sh` to edit the Pygubu layout. The application loads `ui/viewer.ui` and `ui/processing.ui` directly. Keep widget IDs when editing properties or rearranging controls.

After setup, run the test suite from the project folder using `.venv\Scripts\python.exe -B -m pytest` on Windows or `.venv/bin/python -B -m pytest` on Linux. GUI checks require a desktop display.

See the [Common HDF5 schema](HDF5_SCHEMA.md) and [external processing interface](EXTERNAL_PROCESSING_INTERFACE.md) for data and processor integration. Common IMS Viewer is distributed under the [MIT License](LICENSE).

The source release downloads third-party Python packages during setup. Their copyright and license notices are available in the About tab and in [Third-party notices](THIRD_PARTY_NOTICES.txt). The installed packages also retain their own notices. External processors and their dependencies retain the terms of their own distributions.
