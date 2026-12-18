"""Validate the folder-local interpreter before a launcher uses it."""
from pathlib import Path
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '.venv' / 'viewer-environment.json'


def fingerprint(root=ROOT):
    digest = hashlib.sha256()
    for name in ('environment-packages.json', 'requirements-environment.lock',
                 'requirements-bootstrap.lock', 'scripts/local_environment.py'):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def validate(root=ROOT):
    plan = json.loads((root / 'environment-packages.json').read_text(encoding='utf-8'))
    if sys.version_info[:3] != tuple(map(int, plan['python'].split('.'))):
        raise ValueError('The local environment needs Python ' + plan['python'])
    if Path(sys.prefix).resolve() != (root / '.venv').resolve():
        raise ValueError('The interpreter is not inside this folder\'s .venv')
    if not Path(sys.base_prefix).resolve().is_relative_to((root / '.python').resolve()):
        raise ValueError('The base Python runtime must be inside this folder\'s .python')
    if sys.prefix == sys.base_prefix:
        raise ValueError('A virtual environment is required')
    from packaging.markers import Marker
    for package in plan['packages']:
        if package['marker'] and not Marker(package['marker']).evaluate():
            continue
        installed = importlib.metadata.version(package['name'])
        if installed != package['version']:
            raise ValueError(f"{package['name']}: expected {package['version']}, found {installed}")
    for module in ('tkinter', 'numpy', 'scipy', 'h5py', 'hdf5plugin', 'matplotlib',
                   'PIL.Image', 'pyimzml.ImzMLParser', 'sklearn', 'umap', 'pygubu', 'pygubudesigner', 'pytest', 'pip'):
        importlib.import_module(module)
    return {'root': str(root.resolve()), 'fingerprint': fingerprint(root),
            'python': plan['python'], 'base_python': str(Path(sys.base_prefix).resolve())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='Verify and record completed setup')
    args = parser.parse_args(argv)
    try:
        expected = validate()
        if args.record:
            STATE.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
            print('Local Python environment verified: ' + str(ROOT / '.venv'))
        elif json.loads(STATE.read_text(encoding='utf-8')) != expected:
            raise ValueError('Environment setup changed or this folder was moved; rebuild .venv')
        return 0
    except Exception as exc:
        print('Local environment is not ready: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
