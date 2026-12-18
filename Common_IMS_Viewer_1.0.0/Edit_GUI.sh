#!/usr/bin/env sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
sh "$root/scripts/setup_environment.sh"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$root/.cache/matplotlib"
exec "$root/.venv/bin/python" -B -E -s -m pygubudesigner "$root/ui/viewer.ui" "$@"
