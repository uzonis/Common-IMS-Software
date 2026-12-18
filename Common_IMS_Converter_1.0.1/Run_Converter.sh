#!/usr/bin/env sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
sh "$root/Setup_Environment.sh"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$root/.cache/matplotlib"
exec "$root/.venv/bin/python" -B -E -s "$root/run_converter.py" "$@"
