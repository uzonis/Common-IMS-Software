import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import h5py
from external_interface import run_processor
from ims_emeans import segment
from ims_preprocessing import INTENSITY_NORMALIZATIONS, PREPROCESSING

class TestInterface(unittest.TestCase):
    def test_descriptor(self):
        path = Path(__file__).with_name('external_interface.py')
        d = json.loads(subprocess.check_output([sys.executable,'-S',str(path),'--describe']))
        self.assertEqual(d['protocol_version'],1)
        params = {item['name']: item for item in d['parameters']}
        self.assertEqual(params['normalization']['choices'], list(INTENSITY_NORMALIZATIONS))
        self.assertEqual(params['preprocessing']['choices'], list(PREPROCESSING))
    def test_split_hdf5(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            x=np.array([[9,1],[8,2],[0,0],[1,9],[2,8],[9,1]])
            with h5py.File(p/'data.h5','w') as f:
                f['a']=x[:,:1]; f['b']=x[:,1:]
            np.save(p/'mz.npy',[10,20])
            e=dict(experiment_id='test',name='test',source_path=str(p/'data.h5'),xpixels=3,ypixels=2,n_pixels=6,n_features=2,mz_axis_file=str(p/'mz.npy'),intensity_parts=[dict(dataset_path='a',start_col=0,stop_col=1),dict(dataset_path='b',start_col=1,stop_col=2)])
            req=dict(protocol_version=1,output_directory=str(p/'out'),parameters=dict(n_clusters=2),experiments=[e])
            with patch('ims_emeans._train',return_value=np.array([[.9,.4],[.4,.9]])):
                path=Path(run_processor(req))
            m=json.loads(path.read_text()); result=m['experiments'][0]
            np.testing.assert_array_equal(np.load(path.parent/result['images'][0]['data_file']),[[1,1,0],[2,2,1]])
            np.testing.assert_allclose(np.load(path.parent/result['spectra'][0]['intensity_file']),[26/3,4/3])
            self.assertEqual(len(result['images']),3)
            self.assertEqual(len(result['spectra']),2)
            self.assertEqual(result['images'][0]['cluster_ids'], [1, 2])
            self.assertEqual([item['cluster_id'] for item in result['images'][1:]], [1, 2])
            req['parameters'].update(normalization='l2', transform='log1p')
            with patch('ims_emeans._train', return_value=np.array([[.9,.4],[.4,.9]])):
                legacy_result = Path(run_processor(req))
            settings = json.loads((legacy_result.parent / 'statistics.json').read_text())['settings']
            self.assertEqual(settings['intensity_normalization'], 'L2')
            self.assertEqual(settings['preprocessing'], 'Log1p')

    def test_pipeline_centres_across_blocks_and_keeps_raw_cluster_spectra(self):
        raw = np.array([[[-3, 10], [-1, 10], [1, 10], [3, 10]]])
        with patch('ims_emeans._train', return_value=np.array([[-1., 0.], [1., 0.]])) as train:
            result = segment(raw, [100, 101], n_clusters=2, normalization='None',
                             preprocessing='Standardization', block_size=1)
        expected = np.column_stack((raw.ravel()[::2] / np.sqrt(5), np.zeros(4)))
        np.testing.assert_allclose(train.call_args.args[0], expected)
        np.testing.assert_array_equal(result['labels'], [[1, 1, 2, 2]])
        np.testing.assert_array_equal(result['mean_spectra'], [[-2, 10], [2, 10]])

    def test_error_protocol(self):
        path=Path(__file__).with_name('external_interface.py')
        proc=subprocess.run([sys.executable,str(path),'--stdio'],input='{"command":"wrong"}\n',text=True,capture_output=True)
        events=[json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([e.get('state',e['event']) for e in events],['starting','ready','error'])
        self.assertEqual(proc.returncode,1)

if __name__=='__main__': unittest.main()
