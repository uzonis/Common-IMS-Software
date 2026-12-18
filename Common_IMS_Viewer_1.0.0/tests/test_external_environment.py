import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import h5py
import hdf5plugin
import numpy as np

from common_ims_viewer import external_processing
from test_viewer480_gui import gui, settle


def test_processor_with_only_h5py_reads_zstd(tmp_path, monkeypatch):
    source = tmp_path / "source.h5"
    values = np.arange(2048, dtype=np.int64)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("intensity", data=values, **hdf5plugin.Zstd())
    configured = str(tmp_path / "additional filters")
    monkeypatch.setenv("HDF5_PLUGIN_PATH", configured)
    env = external_processing._external_process_environment()
    assert env["HDF5_PLUGIN_PATH"].split(os.pathsep) == [configured, str(hdf5plugin.PLUGINS_PATH)]
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import h5py,sys; f=h5py.File(sys.argv[1]); "
         "assert f['intensity'][:].tolist() == list(range(2048))",
         str(source)],
        env=env, cwd=tmp_path, check=True, timeout=30,
    )


def test_external_analysis_installs_requirements_and_runs(gui, tmp_path, monkeypatch):
    root, view, _, errors = gui
    processor = tmp_path / "processor"
    processor.mkdir()
    wheel = processor / "ims_test_dependency-1.0-py3-none-any.whl"
    info = "ims_test_dependency-1.0.dist-info"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("ims_test_dependency.py", "MESSAGE = 'installed in processor environment'\n")
        archive.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: ims-test-dependency\nVersion: 1.0\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "\n".join(f"{name},," for name in archive.namelist()))
    (processor / "requirements.txt").write_text(wheel.as_uri() + "\n", encoding="utf-8")
    script = processor / "external_interface.py"
    script.write_text(
        """import json, os, sys
from pathlib import Path
if '--describe' in sys.argv:
    print(json.dumps({'name': 'Mock dependency processor'}))
    raise SystemExit(0)
from ims_test_dependency import MESSAGE
assert any(Path(part, 'existing-filters').is_file()
           for part in os.environ['HDF5_PLUGIN_PATH'].split(os.pathsep))
print(json.dumps({'event': 'status', 'state': 'ready'}), flush=True)
request = json.loads(Path(json.loads(input())['request_path']).read_text(encoding='utf-8'))
output = Path(request['output_directory'])
(output / 'dependency.txt').write_text(MESSAGE, encoding='utf-8')
manifest = output / 'manifest.json'
manifest.write_text(json.dumps({'protocol_version': 1, 'experiments': [],
    'artifacts': [{'label': 'Dependency', 'path': 'dependency.txt'}]}), encoding='utf-8')
print(json.dumps({'event': 'result', 'manifest_path': str(manifest)}), flush=True)
""",
        encoding="utf-8",
    )
    run_root = tmp_path / "runs"
    monkeypatch.setattr(external_processing, "_external_run_root", lambda: run_root)
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    (tmp_path / "existing-filters").touch()
    monkeypatch.setenv("HDF5_PLUGIN_PATH", str(tmp_path))
    descriptor = external_processing.describe_external_interface(script)
    view._dp_selected_processor = descriptor
    view.start_external_analysis()
    deadline = time.monotonic() + 60
    while view._dp_process is not None and time.monotonic() < deadline:
        settle(root)
        time.sleep(0.05)
    assert view._dp_process is None, view.dp_status_var.get()
    assert not errors
    [request] = run_root.glob("*/request.json")
    report = Path(json.loads(request.read_text(encoding="utf-8"))["output_directory"]) / "dependency.txt"
    assert report.read_text(encoding="utf-8") == "installed in processor environment"
    assert view._dp_had_result
