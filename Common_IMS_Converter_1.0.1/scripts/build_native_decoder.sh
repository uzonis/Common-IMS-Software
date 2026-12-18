#!/usr/bin/env bash
set -euo pipefail
target="${1:-linux}"
if [[ "$target" != linux ]]; then
    echo 'Usage: bash scripts/build_native_decoder.sh linux' >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
native="$root/native"
zlib="$native/zlib-1.3.1"
sources=(adler32 crc32 inffast inflate inftrees zutil)
inputs=("$native/ims_native.c" "$native/ims_alignment.c" "$native/ims_spectrum_lod.c")
for name in "${sources[@]}"; do inputs+=("$zlib/$name.c"); done
"${CC:-cc}" -std=c99 -O3 -ffp-contract=off -fPIC -shared -fvisibility=hidden -DZ_SOLO \
    -I"$zlib" "${inputs[@]}" -lm -o "$root/converter/ims_native.so"
echo "Built $root/converter/ims_native.so (bundled zlib 1.3.1)"
