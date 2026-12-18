"""Run pytest and the wrapped legacy scripts with Python 3.14."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    root=Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable,'-B','-m','pytest',*sys.argv[1:]],cwd=root))
