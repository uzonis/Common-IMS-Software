# Local environment setup troubleshooting

Current instructions are in LOCAL_ENVIRONMENT.md. The launcher always uses
`.venv`, backed by `.python` in this folder, and asks before installing anything.

- Extract the whole ZIP to a writable directory before running the launcher.
- First setup requires GitHub/PyPI access. Windows uses Windows PowerShell and
  HTTPS; Linux needs curl, tar, sha256sum, glibc and normal desktop GUI libraries.
- No/empty/closed input cancels setup. A setup error returns code 1.
- Retry an interrupted setup; it offers to preserve and rebuild an incomplete
  `.venv`. If .environment-setup.lock remains after a force-kill, close all setup
  processes and remove only that lock directory before retrying.
- For an explicit rebuild, run Repair_Runtime.bat or
  `sh Setup_Environment.sh --repair`. Close converter instances first.
- After moving an installed folder, rebuild its .venv at the new location.
- Do not use the old per-user Python fallback or install packages into the
  system Python. The launchers handle the local dependency installation.
- CLI checks: Run_V3_Converter.bat version or sh Run_Converter.sh version.
- Test/check packages with the .venv interpreter: `python -m pip check` and
  `python -m pytest -q` using its full local path.
