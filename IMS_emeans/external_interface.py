"""Common IMS Viewer external processing protocol 1."""
import json
import sys
import traceback
from pathlib import Path

from ims_preprocessing import (
    DEFAULT_NORMALIZATION, DEFAULT_PREPROCESSING, INTENSITY_NORMALIZATIONS, PREPROCESSING,
    processing_options,
)

NAME = 'e-means IMS segmentation'
VERSION = '1.3'
PARAMETERS = [
    dict(name='n_clusters', label='Number of clusters', type='int', default=6, min=1, required=True),
    dict(name='epochs', label='Training epochs', type='int', default=5, min=1, required=True),
    dict(name='normalization', label='Intensity normalization', type='choice',
         default=DEFAULT_NORMALIZATION, choices=list(INTENSITY_NORMALIZATIONS),
         help='Normalize each pixel across the supplied m/z features before preprocessing.'),
    dict(name='preprocessing', label='Preprocessing', type='choice',
         default=DEFAULT_PREPROCESSING, choices=list(PREPROCESSING),
         help='Center or scale each m/z feature across included pixels when the method calls for it.'),
    dict(name='seed', label='Random seed', type='int', default=42, min=0, max=2147483647, required=True),
    dict(name='device', label='Device', type='choice', default='auto', choices=['auto','cpu','cuda']),
]
DESCRIPTOR = dict(protocol_version=1, name=NAME, version=VERSION,
    description='Cluster pixel spectra in the currently viewed layer using Meta FAIR e-means.',
    supports_multiple_experiments=False, parameters=PARAMETERS,
    outputs=[dict(name='cluster_images', label='Segmentation and cluster masks', type='image_stack'),
             dict(name='cluster_spectra', label='Mean raw cluster spectra', type='spectrum_stack')])


def emit(event, **payload):
    print(json.dumps(dict(event=event, **payload), allow_nan=False), flush=True)


def status(state, message, progress):
    emit('status', state=state, message=message, progress=progress)


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def run_processor(request):
    import numpy as np
    import h5py
    from ims_emeans import segment
    if request.get('protocol_version') != 1:
        raise ValueError('Unsupported protocol version')
    experiments = request['experiments']
    if len(experiments) != 1:
        raise ValueError('Expected exactly one experiment')
    e = experiments[0]
    params = {p['name']:p['default'] for p in PARAMETERS}
    supplied = dict(request.get('parameters', {}))
    legacy_transform = supplied.pop('transform', None)
    if supplied.keys() - params.keys():
        raise ValueError('Unknown processing parameters')
    params.update(supplied)
    params['normalization'], params['preprocessing'] = processing_options(
        params['normalization'], supplied.get('preprocessing'), legacy_transform,
    )
    for p in PARAMETERS:
        v = params[p['name']]
        if p['type'] == 'int' and (type(v) is not int or v < p['min'] or v > p.get('max', float('inf'))):
            raise ValueError('Invalid parameter: ' + p['name'])
        if p['type'] == 'choice' and v not in p['choices']:
            raise ValueError('Invalid parameter: ' + p['name'])
    h,w,n,d = (int(e[k]) for k in ('ypixels','xpixels','n_pixels','n_features'))
    if min(h,w,n,d) <= 0 or h*w != n:
        raise ValueError('Pixel dimensions do not match matrix dimensions')
    out = Path(request['output_directory']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    def save(name, array):
        path = out / (name + '.npy')
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.save(f, array, allow_pickle=False)
        temp.replace(path)
        return path.name
    status('loading', 'Reading selected HDF5 layer.', 0.1)
    mass = np.load(e['mz_axis_file'], allow_pickle=False)
    if mass.shape != (d,):
        raise ValueError('Invalid mass axis shape')
    parts = sorted(e['intensity_parts'], key=lambda p:p['start_col'])
    with h5py.File(e['source_path'], 'r') as f:
        last = 0
        for p in parts:
            a,b = int(p['start_col']),int(p['stop_col'])
            if a != last or not a < b <= d or f[p['dataset_path']].shape != (n,b-a):
                raise ValueError('Invalid intensity part shape or column coverage')
            last = b
        if last != d:
            raise ValueError('Incomplete intensity column coverage')
        dtype = np.result_type(*[f[p['dataset_path']].dtype for p in parts])
        raw = np.empty((n,d), dtype=dtype)
        for p in parts:
            a,b = p['start_col'],p['stop_col']
            ds = f[p['dataset_path']]
            step = max(1, min(1024, 32*1024**2//max(1,(b-a)*dtype.itemsize)))
            for i in range(0,n,step):
                raw[i:i+step,a:b] = ds[i:i+step,:]
    status('processing', f"Intensity normalization: {params['normalization']}. "
           f"Preprocessing: {params['preprocessing']}. Training e-means.", 0.3)
    r = segment(raw.reshape(h,w,d), mass, **params)
    status('saving', 'Writing segmentation and spectra.', 0.85)
    cluster_ids = [i for i, count in enumerate(r['counts'], 1) if count]
    images = [dict(name='segmentation', label='e-means segmentation', kind='cluster_image',
                   data_file=save('segmentation', r['labels']), cmap='tab20', shape=[h,w],
                   cluster_ids=cluster_ids)]
    spectra = []
    mz = save('mz',r['mass'])
    for i,count in enumerate(r['counts'],1):
        if not count:
            continue
        mask = np.where(r['labels']==i,1.0,np.nan).astype(np.float32)
        images.append(dict(name=f'cluster_{i}', label=f'Cluster {i} ({count} pixels)',
                           kind='cluster_mask', data_file=save(f'cluster_{i}_mask',mask),
                           cmap='viridis', shape=[h,w], cluster_id=i, cluster_ids=cluster_ids))
        spectra.append(dict(name=f'cluster_{i}_mean', label=f'Cluster {i} mean spectrum', kind='mean_spectrum', mz_file=mz, intensity_file=save(f'cluster_{i}_mean',r['mean_spectra'][i-1])))
    artifacts = [dict(label='Training centroids', path=save('centroids',r['centroids'])),dict(label='Valid pixel mask', path=save('valid_mask',r['valid_mask']))]
    atomic_json(out/'statistics.json', dict(counts=r['counts'].tolist(), mse=r['mse'], settings=r['settings']))
    artifacts.append(dict(label='Clustering statistics',path='statistics.json'))
    manifest = dict(protocol_version=1, processor=dict(name=NAME,version=VERSION), summary=f"Segmented {int(r['counts'].sum())} pixels into {int(np.count_nonzero(r['counts']))} occupied clusters.", experiments=[dict(experiment_id=e['experiment_id'],name=e['name'],source_path=e['source_path'],images=images,spectra=spectra)],artifacts=artifacts)
    path = out/'result_manifest.json'
    atomic_json(path,manifest)
    return str(path)


def main():
    if sys.argv[1:] == ['--describe']:
        print(json.dumps(DESCRIPTOR),flush=True)
        return 0
    if sys.argv[1:] != ['--stdio']:
        print('Use --describe or --stdio',file=sys.stderr)
        return 2
    try:
        status('starting','Initializing processor.',0.0)
        import numpy
        import h5py
        import ims_emeans
        status('ready','Ready to receive input.',0.0)
        command = json.loads(sys.stdin.readline())
        if command.get('command') != 'analyze':
            raise ValueError('Expected analyze command')
        status('receiving','Reading request.',0.05)
        with open(command['request_path'],encoding='utf-8') as f:
            request = json.load(f)
        path = run_processor(request)
        emit('result',manifest_path=path)
        status('done','Processing complete.',1.0)
        return 0
    except Exception as exc:
        emit('error',message=str(exc),details=traceback.format_exc())
        return 1

if __name__ == '__main__':
    sys.exit(main())
