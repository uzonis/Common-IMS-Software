# External data-processing interface

Common IMS Viewer discovers independently maintained processing codes by looking for a file named `external_interface.py` below the parent folder selected in the **Data Processing** tab. Discovery currently descends up to four folder levels and skips common virtual-environment, build and version-control folders.

The interface is a small adapter around the processing code. It has two responsibilities:

1. advertise the processor's editable inputs and returned result types without importing heavy dependencies;
2. run a JSON-lines stdin/stdout session that receives one viewer request, reports status, and returns a result manifest.

The protocol version implemented by Common IMS Viewer 1.0.0 is `1`.

## Folder layout

A processing-code folder can use its own environment and internal structure. Only `external_interface.py` is required.

```text
MyProcessor/
├── external_interface.py       # required adapter
├── processing_code.py          # processor-specific implementation
├── requirements.txt
└── .venv/                      # optional processor-local environment
```

When present, the viewer prefers these interpreters in order:

```text
<processor>/.venv/bin/python
<processor>/.venv/Scripts/python.exe
<processor>/venv/bin/python
<processor>/venv/Scripts/python.exe
```

A descriptor can instead set `python_executable` to an absolute path or a path relative to the processor folder. If no processor-local interpreter exists, the viewer uses its own Python interpreter.

When you start an analysis, Common IMS Viewer installs dependencies listed in the processor's `requirements.txt` into a separate environment under `.cache/external-environments/`. The selected interpreter supplies the Python version. The first run may need to download packages. Later runs reuse the environment for the same requirements file contents. Installation output appears in the processing log, and folder scanning only reads descriptors.

Set `requirements_file` in the descriptor to use another requirements file, given as a path relative to the processor folder or an absolute path. Set it to `false` to use a separately managed environment, such as a GPU runtime selected by `python_executable`. Projects that use their own setup scripts should complete that setup before running in the viewer.

For processors that read the source Common HDF5 file directly, the viewer adds its installed HDF5 filters to the processor's `HDF5_PLUGIN_PATH`. This lets libraries such as h5py read datasets compressed with Zstandard. A processor launched on its own needs access to those filters in its own environment.

The processing interface tab is per experiment and sends the current experiment only. The `supports_multiple_experiments` descriptor field remains part of protocol version 1 for compatibility with processors and other clients.

## Descriptor command

The viewer runs:

```bash
python external_interface.py --describe
```

The command must print a JSON object and exit with status 0. It should use only the Python standard library so folder scanning does not import PyTorch, TensorFlow, R, MATLAB bridges, or other slow/optional dependencies.

Example:

```json
{
  "protocol_version": 1,
  "name": "Example processor",
  "version": "1.0",
  "description": "Calculates example images and spectra.",
  "supports_multiple_experiments": true,
  "parameters": [
    {
      "name": "components",
      "label": "Number of components",
      "type": "int",
      "default": 5,
      "min": 1,
      "max": 100,
      "required": true,
      "help": "Number of result components to calculate."
    },
    {
      "name": "normalization",
      "label": "Normalization",
      "type": "choice",
      "default": "TIC",
      "choices": ["Raw", "TIC"]
    },
    {
      "name": "use_gpu",
      "label": "Use GPU",
      "type": "bool",
      "default": true
    }
  ],
  "outputs": [
    {"name": "component_images", "label": "Component images", "type": "image_stack"},
    {"name": "loadings", "label": "Loading spectra", "type": "spectrum_stack"}
  ]
}
```

### Parameter types

The viewer creates controls for these types:

| Type | Viewer control | Returned JSON value |
|---|---|---|
| `bool` / `boolean` | check box | Boolean |
| `choice` / `enum` | read-only drop-down | String |
| `int` / `integer` | text entry with validation | Integer or `null` when optional and blank |
| `float` / `number` | text entry with validation | Number or `null` when optional and blank |
| `path` / `file` | text entry plus file browser | String |
| `directory` / `folder` | text entry plus folder browser | String |
| anything else | text entry | String |

Supported parameter properties are `name`, `label`, `type`, `default`, `required`, `min`, `max`, `choices`, `help`, and `must_exist`.

## Runtime handshake

The viewer starts:

```bash
python external_interface.py --stdio
```

Every protocol message is one complete JSON object on one stdout line. The interface may print ordinary non-JSON lines; the viewer records them in the processing log. JSON messages should be flushed immediately.

The expected sequence is:

1. interface emits `starting`;
2. interface completes its initialization and emits `ready`;
3. viewer writes one `analyze` command to stdin;
4. interface emits status/progress/log messages while running;
5. interface writes a result manifest and emits a `result` event;
6. interface emits `done` and exits with code 0.

### Status messages

```json
{"event":"status","state":"ready","message":"Ready to receive input data and parameters.","progress":0.0}
{"event":"status","state":"processing","message":"Calculating components 2/5.","progress":0.55}
{"event":"status","state":"done","message":"Processing complete.","progress":1.0}
```

Recognized state names include `starting`, `ready`, `receiving`, `loading`, `processing`, `saving`, `done`, `complete`, `error`, and `failed`. Progress can be `0.0–1.0` or `0–100`.

A separate progress event is also accepted:

```json
{"event":"progress","progress":0.55,"message":"Calculating components 2/5."}
```

### Log, result and error messages

```json
{"event":"log","message":"Using CUDA device 0."}
{"event":"result","manifest_path":"/absolute/path/to/result_manifest.json"}
{"event":"error","message":"Analysis failed.","details":"Optional traceback or diagnostics"}
```

The viewer's **Stop** button terminates the processor subprocess. A processor should therefore keep durable output files in the request's output folder and use atomic writes where partial files would be unsafe.

## Analyze command

After receiving `ready`, the viewer writes:

```json
{"command":"analyze","request_path":"/absolute/path/to/request.json"}
```

The request file is retained for reproducibility. Its main fields are:

```json
{
  "protocol_version": 1,
  "request_id": "unique-id",
  "viewer": {"name": "...", "version": "1.0.0"},
  "created_at": "2026-10-07T10:00:00",
  "run_directory": "/.../external_processing/run-id",
  "output_directory": "/.../external_processing/run-id/output",
  "parameters": {"components": 5, "normalization": "TIC"},
  "experiments": []
}
```

The current experiment and viewed layer are sent as the single entry in `experiments`:

```json
{
  "experiment_id": "experiment_001_ab12cd34",
  "name": "sample.h5",
  "source_path": "/data/sample.h5",
  "representation": "centroid",
  "kind": "centroid",
  "storage_layout": "canonical",
  "layer_index": 0,
  "layer_label": "1",
  "xpixels": 128,
  "ypixels": 96,
  "n_pixels": 12288,
  "n_features": 45000,
  "image_width_um": 2000.0,
  "image_height_um": 1500.0,
  "pixel_size_x_um": 15.625,
  "pixel_size_y_um": 15.625,
  "viewer_normalization": "Raw",
  "intensity_parts": [
    {
      "dataset_path": "centroid/layer/1/intensity",
      "start_col": 0,
      "stop_col": 45000
    }
  ],
  "mz_axis_file": "/.../input/experiment_001_ab12cd34/mz_axis.npy",
  "raw_total_spectrum_file": "/.../raw_total_spectrum.npy",
  "displayed_total_spectrum_file": "/.../displayed_total_spectrum.npy",
  "tic_image_file": "/.../tic_image.npy",
  "metadata": {}
}
```

`intensity_parts` describes how the selected layer's complete pixel-by-feature matrix is stored in the source HDF5 file. A processor can allocate an `(n_pixels, n_features)` array and fill each `start_col:stop_col` range from the corresponding HDF5 dataset. This supports canonical and compatible legacy files without duplicating the full matrix into the inter-process run folder.

The `.npy` files use ordinary NumPy numeric arrays and can be loaded with `numpy.load(path, allow_pickle=False)`.

## Result manifest

The processor writes a JSON result manifest and returns its path with a `result` event. Paths inside the manifest may be absolute or relative to the manifest's folder.

```json
{
  "protocol_version": 1,
  "processor": {"name": "Example processor", "version": "1.0"},
  "summary": "Calculated five components.",
  "experiments": [
    {
      "experiment_id": "experiment_001_ab12cd34",
      "name": "sample.h5",
      "source_path": "/data/sample.h5",
      "images": [
        {
          "name": "component_1",
          "label": "Component 1",
          "kind": "component_image",
          "data_file": "sample/component_001.npy",
          "cmap": "viridis",
          "shape": [96, 128]
        }
      ],
      "spectra": [
        {
          "name": "loading_1",
          "label": "Loading 1",
          "kind": "loading_spectrum",
          "mz_file": "spectra/mz.npy",
          "intensity_file": "spectra/loading_001.npy"
        }
      ]
    }
  ],
  "artifacts": [
    {"label": "Model checkpoint", "path": "model/model.pt"},
    {"label": "Analysis report", "path": "report.csv"}
  ]
}
```

### Image results

`data_file` must contain a two-dimensional numeric array with the same pixel dimensions as the source experiment. The Data Processing tab lists every returned image. The user can select one or more entries, toggle their overlay on the current ion image, and adjust a shared opacity. Each selected result uses its declared `cmap`; the ion-image colorbar remains associated with the underlying ion image.

For segmentation, use `kind: "cluster_image"` with positive integer cluster IDs and use zero for excluded pixels. The viewer assigns discrete colours and shows the cluster IDs in a legend. A result can include the `cluster_ids` list for the segmentation and its masks. For a mask with `kind: "cluster_mask"`, also set `cluster_id` so it uses the matching palette colour. Excluded and non-finite pixels are transparent.

### Spectrum results

`intensity_file` must contain a one-dimensional numeric array. `mz_file` should contain a one-dimensional array of the same length. When `mz_file` is omitted, the viewer uses the input experiment's m/z axis. Selected result spectra are drawn in the ROI spectra panel on an independent right Y-axis, while ROI spectra keep the left Y-axis. A centroid experiment renders result spectra as sticks; a continuous/profile experiment renders them as lines.

### Saving results

The experiment-level **Save results…** button creates one ZIP archive. It includes all files beneath the processor output directory, the original viewer request when available, a viewer export summary, and CSV conversions of every returned spectrum. Processors should therefore place durable result arrays, models, reports, and other artifacts inside the supplied `output_directory`.

## Minimal interface skeleton

```python
#!/usr/bin/env python3
import json
import sys

DESCRIPTOR = {
    "protocol_version": 1,
    "name": "My processor",
    "version": "1.0",
    "description": "Example processor.",
    "supports_multiple_experiments": True,
    "parameters": [],
    "outputs": []
}


def emit(event, **payload):
    print(json.dumps({"event": event, **payload}), flush=True)


if "--describe" in sys.argv:
    print(json.dumps(DESCRIPTOR), flush=True)
    raise SystemExit(0)

if "--stdio" in sys.argv:
    emit("status", state="ready", message="Ready to receive input.", progress=0.0)
    command = json.loads(sys.stdin.readline())
    request = json.load(open(command["request_path"], encoding="utf-8"))

    # Import heavy dependencies and call the real processor here.
    emit("status", state="processing", message="Processing data.", progress=0.5)
    manifest_path = run_processor(request)

    emit("result", manifest_path=manifest_path)
    emit("status", state="done", message="Done.", progress=1.0)
    raise SystemExit(0)

raise SystemExit("Use --describe or --stdio")
```

The supplied SAE proof-of-principle folder is a complete working example of this contract.
