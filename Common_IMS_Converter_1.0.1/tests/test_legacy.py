"""Run the original release checks in fresh interpreters, including Tk tests."""
from pathlib import Path
import os, subprocess, sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
FILES=sorted(p.name for p in ROOT.glob('tests_*.py') if p.name!='tests_peak_source_fixtures.py')
GUI_FILES={'tests_peak_review_smoke.py','tests_spectrum_graph_smoke.py'}

@pytest.mark.parametrize('name',FILES)
def test_original_suite(name):
    if name in GUI_FILES and os.name!='nt' and not os.environ.get('DISPLAY'):
        pytest.skip('Tk test needs DISPLAY or xvfb-run.')
    result=subprocess.run([sys.executable,'-B',name],cwd=ROOT,capture_output=True,text=True,timeout=150)
    assert result.returncode==0,result.stdout+result.stderr
