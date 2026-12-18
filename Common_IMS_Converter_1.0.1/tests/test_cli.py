from pathlib import Path
import json, os, subprocess, sys
import numpy as np
import h5py
import pytest

ROOT=Path(__file__).resolve().parents[1]

def call(*args, entry='module'):
    command=([sys.executable,'-B','-m','converter'] if entry=='module' else
             [sys.executable,'-B',str(ROOT/'run_converter.py')])
    return subprocess.run(command+list(map(str,args)),cwd=ROOT,capture_output=True,text=True,timeout=90)

@pytest.mark.parametrize('entry',['module','script'])
def test_version_and_help_are_headless(entry):
    result=call('version',entry=entry)
    assert result.returncode==0,result.stderr
    from converter.settings import SCRIPT_VERSION, HDF5_SCHEMA_VERSION
    assert SCRIPT_VERSION in result.stdout and HDF5_SCHEMA_VERSION in result.stdout
    result=call('convert','--help',entry=entry)
    assert result.returncode==0
    assert '--no-compress' in result.stdout and '--alignment' in result.stdout
    assert '--roi' in result.stdout and '--precision' in result.stdout
    assert '--compress/' not in result.stdout

def test_cli_import_does_not_import_tkinter():
    script="import sys; from converter.cli import main; assert not any(n == 'tkinter' or n.startswith('tkinter.') for n in sys.modules); assert main(['version']) == 0"
    result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.parametrize('command',['validate','info'])
def test_bad_input_has_clean_error(command,tmp_path):
    result=call(command,tmp_path/'missing.h5')
    assert result.returncode==2
    assert 'error:' in result.stderr and 'Traceback' not in result.stderr

def test_info_is_machine_readable_json(synthetic_meta):
    result=call('info',synthetic_meta)
    assert result.returncode==0,result.stderr
    info=json.loads(result.stdout)
    assert info['format']=='ionoptika_v3' and info['mz_points']==512
    assert info['v3_reader']['vendor_dotnet_used'] is False

@pytest.mark.parametrize('precision',['float32','float64','float16'])
def test_continuous_cli_conversion_and_validate(synthetic_meta,tmp_path,precision):
    # First 20 synthetic bins are distinct and representable in float16.
    output=tmp_path/'result'
    result=call('convert',synthetic_meta,'-o',output,'--no-peak-picking','--continuous',
                '--precision',precision,'--mass-max','400','--no-compress','--workers','1')
    assert result.returncode==0,result.stdout+result.stderr
    paths=list(output.glob('*_continuous.h5'))
    assert len(paths)==1
    with h5py.File(paths[0]) as h5:
        assert h5['continuous/layer/1/intensity'].dtype==np.dtype('uint32')
        assert np.isfinite(h5['continuous/mass_range/mz'][:]).all()
        assert h5['continuous/layer/1/intensity'].compression is None
        from tests_staging_canonical_e2e import make_pixel_spectrum
        expected=np.stack([make_pixel_spectrum(x,y)[:20] for y in range(8) for x in range(8)])
        np.testing.assert_array_equal(h5['continuous/layer/1/intensity'][:],expected)
    result=call('validate',paths[0])
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['Common_HDF5_version']=='1.3.2'

def test_bare_arguments_and_per_file_peak_export(synthetic_meta,tmp_path):
    result=call(synthetic_meta,'-o',tmp_path/'perfile','--master-source','per_file',
                '--peak-picking','--no-continuous','--gwindow','7','--d2window','7','--workers','1')
    assert result.returncode==0,result.stdout+result.stderr
    assert list((tmp_path/'perfile').glob('*.csv'))

@pytest.mark.parametrize('values',[['1'],['1','2','3','4'],['2','1'],['1','2','1.5']])
def test_invalid_peak_range_has_no_traceback(synthetic_meta,tmp_path,values):
    result=call('convert',synthetic_meta,'-o',tmp_path/'bad','--peak-range',*values)
    assert result.returncode==2
    assert '--peak-range' in result.stderr and 'Traceback' not in result.stderr


def test_alignment_recipe_replays_unbounded_and_saved_crop(synthetic_meta,tmp_path):
    from converter.cli import _load_inputs_for_alignment
    from converter.alignment_recipe import build_alignment_recipe_payload
    for bounds in [(None,None),(1.,1000.)]:
        loaded=_load_inputs_for_alignment([str(synthetic_meta)],*bounds,0.001)
        axis=loaded['reference_mass']
        payload=build_alignment_recipe_payload([str(synthetic_meta)],['synth'],axis,
            [[{'type':'insert_bins','bins':[2],'fill':'zero'}]],reference_input_path=str(synthetic_meta),
            mass_min=bounds[0],mass_max=bounds[1])
        recipe=tmp_path/('crop.json' if bounds[0] else 'unbounded.json')
        recipe.write_text(json.dumps(payload))
        output=tmp_path/recipe.stem
        result=call('convert',synthetic_meta,'-o',output,'--alignment',recipe,
                    '--no-peak-picking','--continuous','--workers','1')
        assert result.returncode==0,result.stdout+result.stderr
        with h5py.File(next(output.glob('*_continuous.h5'))) as h5:
            assert np.all(h5['continuous/layer/1/intensity'][:,2]==0)


def test_roi_and_imported_table_cli(synthetic_meta,tmp_path):
    roi=tmp_path/'roi.csv';roi.write_text('x,y,z\n0,0,0\n1,0,0\n0,1,0\n1,1,0\n')
    for mode in ['spatial_consensus_roi','per_file_spatial_consensus_roi']:
        result=call('convert',synthetic_meta,'-o',tmp_path/mode,'--master-source',mode,
            '--roi',synthetic_meta,roi,'--peak-picking','--no-continuous','--workers','1',
            '--consensus-min-region-support','1','--gwindow','7','--d2window','7')
        assert result.returncode==0,result.stdout+result.stderr
    table=next((tmp_path/'spatial_consensus_roi').glob('*.csv'))
    result=call('convert',synthetic_meta,'-o',tmp_path/'imported','--master-source','imported_table',
        '--imported-peak-table',table,'--no-continuous','--workers','1')
    assert result.returncode==0,result.stdout+result.stderr


def test_reference_and_per_range_json(synthetic_meta,tmp_path):
    settings=tmp_path/'ranges.json'
    settings.write_text(json.dumps([
        {'mass_min':0.,'mass_max':50000.,'detection_mode':'d2_zones','num_peaks_limit':10},
        {'mass_min':50000.,'mass_max':300000.,'detection_mode':'d2_zones','num_peaks_limit':10},
    ]))
    result=call('convert',synthetic_meta,'-o',tmp_path/'ranges','--reference',synthetic_meta,
                '--peak-ranges-json',settings,'--master-source','per_file','--no-continuous','--workers','1')
    assert result.returncode==0,result.stdout+result.stderr
