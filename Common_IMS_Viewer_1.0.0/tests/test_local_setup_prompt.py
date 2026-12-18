"""Exercise first-run consent with real PowerShell, without network access."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows setup prompt')


@pytest.fixture
def clean_release(tmp_path):
    root = tmp_path / "viewer with spaces & apostrophe's"
    (root / 'scripts').mkdir(parents=True)
    for name in ('setup_environment.ps1', 'local_environment.py'):
        shutil.copyfile(ROOT / 'scripts' / name, root / 'scripts' / name)
    shutil.copyfile(ROOT / 'ENVIRONMENT_PLAN.txt', root / 'ENVIRONMENT_PLAN.txt')
    return root


@pytest.mark.parametrize('answer', ['no\n', '\n', 'anything\n'])
def test_decline_never_downloads_or_modifies_release(clean_release, answer):
    result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', str(clean_release / 'scripts/setup_environment.ps1')],
        input=answer, capture_output=True, text=True, timeout=30)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'CPython 3.14.10' in result.stdout
    assert 'numpy==2.5.4' in result.stdout
    assert 'pytest==9.2.0' in result.stdout
    assert 'Setup declined' in result.stdout
    assert not any((clean_release / name).exists() for name in
                   ('.venv', '.python', '.tools', '.cache', '.environment-setup.lock'))


def test_plan_has_no_prompt_and_no_side_effects(clean_release):
    result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', str(clean_release / 'scripts/setup_environment.ps1'), '-Plan'],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'CPython 3.14.10' in result.stdout
    assert 'Download and create' not in result.stdout
    assert sorted(p.name for p in clean_release.iterdir()) == ['ENVIRONMENT_PLAN.txt', 'scripts']


@pytest.mark.parametrize('launcher', ['Run_Viewer.bat'])
def test_batch_launcher_preserves_decline_without_using_system_python(clean_release, launcher):
    shutil.copyfile(ROOT / launcher, clean_release / launcher)
    env = dict(os.environ, IMS_VIEWER_NO_PAUSE='1')
    result = subprocess.run(['cmd.exe', '/d', '/c', launcher], cwd=clean_release,
        input='no\n', capture_output=True, text=True, timeout=30, env=env)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'Setup declined' in result.stdout
    assert 'run_viewer.py' not in result.stderr
    assert not any((clean_release / name).exists() for name in
                   ('.venv', '.python', '.tools', '.cache', '.environment-setup.lock'))
