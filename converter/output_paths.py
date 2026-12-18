"""Shared allocation of centroid/continuous companion filenames."""
from pathlib import Path


def reserve_output_path(path, source_format, output_dir, reserved_outputs=None):
    reserved = reserved_outputs if reserved_outputs is not None else set()
    stem = Path(path).stem
    root = Path(output_dir)
    counter = 1
    while True:
        suffix = '' if counter == 1 else f'_{counter}'
        candidate = root / f'{stem}_Data{suffix}.h5'
        companion = candidate.with_name(f'{candidate.stem}_continuous{candidate.suffix}')
        if all(not item.exists() and str(item).casefold() not in reserved for item in (candidate, companion)):
            reserved.update(str(item).casefold() for item in (candidate, companion))
            return str(candidate)
        counter += 1
