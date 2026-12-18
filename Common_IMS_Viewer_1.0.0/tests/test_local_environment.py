"""Local environment validation and reproducible installer manifest checks."""
from pathlib import Path
import importlib.util
import json
import re
import sys

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('viewer_local_environment', ROOT / 'scripts/local_environment.py')
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    plan = json.loads((ROOT / 'environment-packages.json').read_text())
    for name in ('environment-packages.json', 'requirements-environment.lock', 'requirements-bootstrap.lock'):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts/local_environment.py').write_bytes((ROOT / 'scripts/local_environment.py').read_bytes())
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / '.venv'))
    monkeypatch.setattr(sys, 'base_prefix', str(tmp_path / '.python/cpython-3.14.10'))
    monkeypatch.setattr(sys, 'version_info', (3, 14, 10, 'final', 0))
    versions = {p['name']: p['version'] for p in plan['packages']}
    monkeypatch.setattr(local.importlib.metadata, 'version', versions.__getitem__)
    monkeypatch.setattr(local.importlib, 'import_module', lambda _: object())
    return tmp_path, versions


def test_accepts_exact_local_runtime_and_packages(isolated):
    root, _ = isolated
    state = local.validate(root)
    assert state['root'] == str(root.resolve())
    assert state['python'] == '3.14.10'


@pytest.mark.parametrize('version', [(3, 14, 9), (3, 15, 0), (3, 13, 10)])
def test_rejects_wrong_python_patch(isolated, monkeypatch, version):
    monkeypatch.setattr(sys, 'version_info', version)
    with pytest.raises(ValueError, match='Python 3.14.10'):
        local.validate(isolated[0])


@pytest.mark.parametrize('attribute', ['prefix', 'base_prefix'])
def test_rejects_external_interpreter_or_runtime(isolated, monkeypatch, attribute):
    root, _ = isolated
    monkeypatch.setattr(sys, attribute, str(root / 'outside'))
    with pytest.raises(ValueError, match='inside this folder'):
        local.validate(root)


def test_rejects_changed_dependency_version(isolated):
    root, versions = isolated
    versions['numpy'] = '0.0.0'
    with pytest.raises(ValueError, match='numpy: expected'):
        local.validate(root)


def test_manifest_change_invalidates_setup_fingerprint(isolated):
    root, _ = isolated
    initial = local.fingerprint(root)
    with (root / 'requirements-environment.lock').open('a') as handle:
        handle.write('\n# updated\n')
    assert local.fingerprint(root) != initial


def test_missing_completion_marker_is_not_ready(isolated, monkeypatch, capsys):
    root, _ = isolated
    monkeypatch.setattr(local, 'validate', lambda: {'root': str(root)})
    monkeypatch.setattr(local, 'STATE', root / 'missing.json')
    assert local.main([]) == 1
    assert 'not ready' in capsys.readouterr().err


def test_moved_folder_is_not_ready(isolated, monkeypatch, capsys):
    root, _ = isolated
    marker = root / 'state.json'
    marker.write_text(json.dumps({'root': 'old location'}))
    monkeypatch.setattr(local, 'STATE', marker)
    monkeypatch.setattr(local, 'validate', lambda: {'root': str(root)})
    assert local.main([]) == 1
    assert 'moved' in capsys.readouterr().err


def test_plan_and_download_locks_contain_identical_versions():
    manifest = json.loads((ROOT / 'environment-packages.json').read_text())
    text = (ROOT / 'requirements-environment.lock').read_text()
    requirements = [Requirement(line.rstrip(' \\')) for line in text.splitlines()
                    if re.match(r'^[a-zA-Z0-9]', line)]
    expected = {canonicalize_name(p['name']): p for p in manifest['packages']}
    assert len(requirements) == len(expected)
    for requirement in requirements:
        package = expected[canonicalize_name(requirement.name)]
        assert str(requirement.specifier) == '==' + package['version']
        assert str(requirement.marker or '') == package['marker'].replace("'", '"')
        assert f"{package['name']}=={package['version']}" in (ROOT / 'ENVIRONMENT_PLAN.txt').read_text()
    # Every package stanza has an integrity hash, including the local pip/build tools.
    stanzas = re.split(r'(?m)(?=^[a-zA-Z0-9])', text)
    assert all('--hash=sha256:' in s for s in stanzas if re.match(r'^[a-zA-Z0-9]', s))


def test_bootstrap_tools_are_pinned_in_the_complete_lock():
    main = (ROOT / 'requirements-environment.lock').read_text()
    bootstrap = (ROOT / 'requirements-bootstrap.lock').read_text()
    lines = [line for line in bootstrap.splitlines() if re.match(r'^[a-zA-Z0-9]', line)]
    assert {Requirement(line.rstrip(' \\')).name for line in lines} == {'pip', 'setuptools', 'wheel', 'packaging'}
    assert all(line in main for line in lines)


def test_release_omits_installed_environments_and_caches(tmp_path):
    package_spec = importlib.util.spec_from_file_location('viewer_packaging', ROOT / 'scripts/package_release.py')
    packaging_module = importlib.util.module_from_spec(package_spec)
    package_spec.loader.exec_module(packaging_module)
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'Run_Viewer.bat').write_text('launcher')
    for directory in ('.venv', '.venv.previous-123', '.python', '.tools', '.cache', '.environment-setup.lock'):
        (source / directory).mkdir()
        (source / directory / 'private.bin').write_bytes(b'local runtime')
    archive = packaging_module.package(source, tmp_path / 'release.zip')
    from zipfile import ZipFile
    with ZipFile(archive) as zipped:
        assert zipped.namelist() == ['source/Run_Viewer.bat']
