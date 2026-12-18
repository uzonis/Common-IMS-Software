# Folder-local Python environment

Extract the complete ZIP to a writable folder. On Windows, double-click
`Run_V3_Converter.bat`. On glibc Linux x86-64 or ARM64, run
`sh Run_Converter.sh`. No preinstalled Python is needed for these launchers.
Windows automatic setup supports x86-64.

Before downloading or installing, the launcher displays **Python 3.14.10**,
**uv 0.13.7**, and every package's exact version, including transitive packages,
pip, build tools and pytest. The complete list is also in `ENVIRONMENT_PLAN.txt`.
Only answering Yes starts setup. No, empty input or closed input cancels it
(exit code 2). No automatic package upgrade or installation occurs on later
launches while this environment passes verification.

The first setup needs internet access to GitHub and PyPI. Downloaded uv archives
are checked against pinned SHA256 values obtained from the official release.
uv verifies the managed Python archive; package archives use the SHA256 hashes
in the supplied requirements locks. Downloads can be reused from the local cache.

Everything needed for the Python installation is under the extracted folder:

| Folder | Contents |
| --- | --- |
| `.python/` | Full managed CPython 3.14.10 runtime, including its standard library and Tkinter |
| `.venv/` | Isolated environment, all pinned packages, pip, pytest and editable converter entry point |
| `.tools/uv/` | Pinned setup executable and its verified download archive |
| `.cache/` | Setup download/build cache, temporary files and Matplotlib cache |

The system Python, Windows registry and PATH are not changed. No administrator
rights are needed for folder setup. The launchers always use this local
environment; old PYTHON_EXE and IMS_PYTHON overrides are retired. Direct Python
or installed CLI invocations still use the interpreter explicitly selected by
the caller.

This is an isolated Python environment, not an operating system container.
Normal platform libraries remain necessary (for example glibc and GUI display
libraries on Linux). Linux GUI use requires a display; `xvfb-run` can support
GUI tests on headless Linux. For native prerequisites, use your distribution's
package manager separately. The packaged V3 C library is x86-64; ARM64 may use
the Python decoder fallback or a locally compiled native library.

The pinned wheezy-template dependency is distributed as source. It builds in
pure Python using the already-installed, pinned setuptools and wheel. Setup
does not install Cython or require a C compiler. The converter itself is then
installed editable from the extracted source, without fetching extra build tools.

## Setup, repair and command line

Windows:

```bat
Setup_Environment.bat -Plan
Setup_Environment.bat
Run_V3_Converter.bat version
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\common-ims-converter.exe version
Repair_Runtime.bat
```

Linux:

```sh
sh Setup_Environment.sh --plan
sh Setup_Environment.sh
sh Run_Converter.sh version
.venv/bin/python -m pytest -q
.venv/bin/common-ims-converter version
sh Setup_Environment.sh --repair
```

Windows setup scripts accept `-Plan` and `-Repair`; Linux accepts `--plan` and
`--repair`. Plan only displays the downloads. Repair still asks for consent,
refreshes the local Python runtime and rebuilds `.venv`. The prior `.venv` is
renamed `.venv.previous-<timestamp>`, preserving its contents. Close converter
instances before repairing. Old environments can be removed manually when no
longer needed. A backup environment may reference the refreshed base Python.

Verification checks the exact Python version, local interpreter and base-runtime
paths, all pinned package versions, important imports and a completion marker.
An incomplete setup, changed pins or a moved folder triggers the setup offer.
Python virtual environments use absolute paths: after moving/copying an already
set-up folder, allow a rebuild at the new location. Extracting the ZIP at any
initial location is supported.

A setup lock prevents concurrent installations. If setup is forcibly terminated,
close any remaining setup process, remove only `.environment-setup.lock`, and
retry. Failures return code 1 and do not write a success marker. Windows error
windows pause unless `IMS_NO_PAUSE=1` is set. Initial unattended setup requires
explicitly providing Yes on standard input; launchers never infer consent.

The release ZIP excludes machine-specific environments, backups, download caches
and tools. They are created in the user's extracted copy after consent. Converter
version, peak calculations, file format and C alignment kernel remain unchanged.

Sources: [uv Python management](https://docs.astral.sh/uv/guides/install-python/),
[uv 0.13.7 release](https://github.com/astral-sh/uv/releases/tag/0.13.7),
[uv storage](https://docs.astral.sh/uv/reference/storage/).
