from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import os

def package(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    exclude={'__pycache__','.venv','.python','.tools','.cache','results','.environment-setup.lock','.native-build','.pytest_cache','logs','runtime','_bootstrap','_failed_exports',
             '.git','unused code','v3reader_py','HANDOVER_FOLDER_0.7.0','build','dist'}
    with ZipFile(output,'w',compression=ZIP_DEFLATED) as archive:
        for directory, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in exclude and not d.endswith('.egg-info')
                             and not d.startswith(('.venv.previous-', '.v3_stage_', '.generic_stage_')))
            for name in sorted(files):
                path=Path(directory)/name
                if path.resolve()==output:continue
                relative=path.relative_to(root)
                if path.suffix in {'.pyc','.pyo','.log','.pdb','.lib'} or path.name=='user_settings.json':continue
                archive.write(path,str(Path(root.name)/relative))
    return output

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    print(package(root,root.parent/(root.name+'.zip')))
