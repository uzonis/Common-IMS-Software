from pathlib import Path
import os,subprocess,sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=sorted(p.name for pattern in ('test_*.py','gui_smoke*.py') for p in ROOT.glob(pattern))

@pytest.mark.parametrize('script',SCRIPTS)
def test_existing_script(script,tmp_path):
    if script.startswith('gui_') and os.name!='nt' and not os.environ.get('DISPLAY'):
        pytest.skip('Tk smoke check requires a display.')
    env=dict(os.environ,IMAGING_MS_VIEWER_CONFIG=str(tmp_path/'viewer.json'),
             IMAGING_MS_VIEWER_DISABLE_RECOVERY='1',IMAGING_MS_EXTERNAL_RUNS=str(tmp_path/'runs'))
    result=subprocess.run([sys.executable,'-B',script],cwd=ROOT,env=env,capture_output=True,text=True,timeout=150)
    assert result.returncode==0,result.stdout+result.stderr
