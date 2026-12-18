"""Run comparisons against actual unmodified MATLAB outputs, not a Python oracle."""
from pathlib import Path
import runpy

def main():
    test=runpy.run_path(str(Path(__file__).parent/'tests/test_henderson_matlab.py'))
    for i in range(len(test['CASES'])):
        test['test_original_matlab_detection_and_integration'](i)
    print(f"{len(test['CASES'])} actual MATLAB reference cases passed.")

if __name__=="__main__":main()
