#!/usr/bin/env sh
set -eu
root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
mode=${1:-}
case "$mode" in ''|--repair) ;; --plan) cat "$root/ENVIRONMENT_PLAN.txt"; exit 0 ;; *) echo 'Usage: sh Setup_Environment.sh [--plan|--repair]' >&2; exit 1 ;; esac
python="$root/.venv/bin/python"
uv="$root/.tools/uv/uv"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export MPLCONFIGDIR="$root/.cache/matplotlib"
if [ -d "$root/.environment-setup.lock" ]; then
    echo 'Another setup may be running. If interrupted, remove only .environment-setup.lock and retry.' >&2
    exit 1
fi
if [ "$mode" != --repair ] && [ -x "$python" ] && "$python" -I -B "$root/scripts/local_environment.py"; then
    exit 0
fi
cat "$root/ENVIRONMENT_PLAN.txt"
printf '\nInstall location: %s\n' "$root"
echo 'Virtual environment: .venv; complete base Python runtime: .python'
if [ -e "$root/.venv" ]; then
    echo 'The existing .venv will be renamed .venv.previous-<timestamp> before rebuilding.'
fi
echo 'Initial setup needs internet access. Later launches reuse the verified environment.'
printf 'Download and create this local Python environment? [y/N]: '
IFS= read -r answer || answer=''
case "$answer" in y|Y|yes|YES|Yes) ;; *) echo 'Setup declined. Nothing was downloaded or installed.'; exit 2 ;; esac
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) target=x86_64-unknown-linux-gnu; expected=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 ;;
    Linux:aarch64|Linux:arm64) target=aarch64-unknown-linux-gnu; expected=71279f8d3c67241e807b9d8db872d1bf541579fb9f08b7d1eb1682196d1e57dc ;;
    *) echo 'Automatic setup supports glibc Linux x86-64 and ARM64.' >&2; exit 1 ;;
esac
command -v curl >/dev/null || { echo 'Install curl with your Linux package manager and retry.' >&2; exit 1; }
command -v sha256sum >/dev/null || { echo 'sha256sum is required.' >&2; exit 1; }
mkdir "$root/.environment-setup.lock" || exit 1
trap 'rmdir "$root/.environment-setup.lock"' EXIT
trap 'exit 1' HUP INT TERM
export UV_PYTHON_INSTALL_DIR="$root/.python" UV_PYTHON_BIN_DIR="$root/.tools/python-bin"
export UV_CACHE_DIR="$root/.cache/uv" UV_PYTHON_CACHE_DIR="$root/.cache/python"
export UV_PYTHON_INSTALL_BIN=0 UV_PYTHON_INSTALL_REGISTRY=0 UV_LINK_MODE=copy
unset UV_INDEX PIP_EXTRA_INDEX_URL
export UV_DEFAULT_INDEX=https://pypi.org/simple PIP_INDEX_URL=https://pypi.org/simple
export TMPDIR="$root/.cache/tmp"
mkdir -p "$root/.tools/uv" "$TMPDIR"
archive="$root/.tools/uv/uv-0.13.7.tar.gz"
if [ ! -f "$archive" ] || [ "$(sha256sum "$archive" | cut -d ' ' -f 1)" != "$expected" ]; then
    echo 'Downloading uv 0.13.7 ...'
    curl --fail --location --proto '=https' --tlsv1.2 "https://github.com/astral-sh/uv/releases/download/0.13.7/uv-$target.tar.gz" --output "$archive"
fi
[ "$(sha256sum "$archive" | cut -d ' ' -f 1)" = "$expected" ] || { echo 'uv download SHA256 mismatch.' >&2; exit 1; }
tar -xzf "$archive" -C "$root/.tools/uv" --strip-components=1
case "$("$uv" --version)" in 'uv 0.13.7'|'uv 0.13.7 '*) ;; *) echo 'Unexpected uv version.' >&2; exit 1 ;; esac
if [ "$mode" = --repair ]; then
    "$uv" --no-config python install 3.14.10 --no-bin --no-registry --reinstall
else
    "$uv" --no-config python install 3.14.10 --no-bin --no-registry
fi
if [ -L "$root/.venv" ]; then echo 'Refusing to move a linked .venv directory.' >&2; exit 1; fi
if [ -e "$root/.venv" ]; then
    backup="$root/.venv.previous-$(date +%Y%m%d-%H%M%S)-$$"
    mv -- "$root/.venv" "$backup"
    printf 'Previous environment saved at %s\n' "$backup"
fi
"$uv" --no-config venv --managed-python --no-python-downloads --python 3.14.10 "$root/.venv"
"$uv" --no-config pip install --python "$python" --require-hashes --no-deps --only-binary :all: -r "$root/requirements-bootstrap.lock"
"$uv" --no-config pip sync --python "$python" --require-hashes --no-build-isolation "$root/requirements-environment.lock"
"$uv" --no-config pip install --python "$python" --no-deps --no-build-isolation --editable "$root"
"$python" -I -B "$root/scripts/local_environment.py" --record
echo 'Setup complete. Use sh Run_Converter.sh to start the converter.'
