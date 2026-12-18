# Common IMS Viewer environment

Extract the ZIP into its own writable folder before starting it.

## Windows

Double-click **Run_Viewer.bat**. If setup is needed, it prints the complete
**ENVIRONMENT_PLAN.txt**: **CPython 3.14.10**, **uv 0.13.7** and the exact versions
of all pinned Python packages, including analysis dependencies and **pytest 9.2.0**.
Read the list and answer **Y** to download and install, or **N** to cancel.
Declining, including an empty answer, downloads and installs nothing.

For setup alone, run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_environment.ps1`. To display the download plan
without installing anything, run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_environment.ps1 -Plan` in a terminal.

Once setup completes, **Run_Viewer.bat** uses the verified local Python. It does
not fall back to system Python. Later launches do not need to download again.
Paths to HDF5 files can still be passed as quoted launcher arguments.

## Linux

Run `sh Run_Viewer.sh` (or `sh scripts/setup_environment.sh` for setup alone). The same download
plan and confirmation appear. Use `sh scripts/setup_environment.sh --plan` to preview it.
Automatic setup supports glibc Linux x86-64 and ARM64, with curl, tar and
sha256sum available. A graphical desktop/display is required for the viewer;
clipboard support continues to use wl-clipboard or xclip when available.

## What stays inside the viewer folder

| Folder | Contents |
| --- | --- |
| `.python` | Complete CPython 3.14.10 base runtime, including Tkinter |
| `.venv` | Isolated virtual environment with viewer, analysis and test packages |
| `.tools` | Pinned setup tool and its verified download |
| `.cache` | Setup downloads, temporary build files and Matplotlib cache |

No installed Python is required to bootstrap. Setup does not install Python
globally, modify PATH, or register Python in Windows. Internet access to GitHub
and PyPI is required for initial downloads. The ZIP contains source and setup
files; it creates the environment after the user's confirmation on that machine.
Normal viewer preferences and analysis exports retain their existing locations;
this change concerns Python and dependency installation.

## Version and integrity checks

`environment-packages.json` and `requirements-environment.lock` pin the complete
dependency set. Setup shows their package versions in **ENVIRONMENT_PLAN.txt**
before downloading. The uv archive, Python runtime downloads and Python package
archives are checked against SHA-256 hashes. A small template dependency is
built locally from its hash-checked source with the pinned build tools.

After installation, setup checks the Python version, both local interpreter
paths, installed package versions and imports, and records completion. A failed
or incomplete installation cannot be mistaken for a ready environment. Concurrent
setup is blocked by `.environment-setup.lock`; if a setup was interrupted and
no other setup process remains, remove only that empty lock directory and retry.

If the folder is moved, or an environment is incomplete or incompatible, the
launcher offers setup again and preserves the old `.venv` as
`.venv.previous-<timestamp>`. Create the environment in its final location:
virtual environments contain absolute paths and are not portable after creation.
To reinstall the Python runtime as well, use `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_environment.ps1 -Repair` on Windows
or `sh scripts/setup_environment.sh --repair` on Linux. Repair still asks for confirmation.
After successful setup, old environment backups can be removed manually.

## Running tests

Windows: `.venv\Scripts\python.exe -B -m pytest -q`

Linux: `.venv/bin/python -B -m pytest -q`

