from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

@pytest.fixture
def synthetic_meta(tmp_path):
    from tests_staging_canonical_e2e import build_dataset
    return Path(build_dataset(str(tmp_path/'acquisition')))
