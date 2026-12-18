"""Isolated analysis process: safe cancellation also interrupts native solvers."""
import json
from pathlib import Path
import sys
import traceback
import numpy as np

from .analysis import read_matrix, run_analysis
from .hdf5_data import CanonicalHDF5
from .analysis_history import source_signature
from .constants import APP_TITLE


def main(request_path):
    request_path = Path(request_path)
    request = json.loads(request_path.read_text(encoding='utf-8'))
    signature=source_signature(request['source'])
    if request.get('source_signature',signature)!=signature:raise ValueError('Source file changed after the analysis was requested.')
    def report(text):
        print(text, flush=True)
    report('Reading spectra…')
    reader = CanonicalHDF5(request['source'], representation=request['representation'], eager_centroid=False)
    pixels = np.load(request_path.parent/'pixels.npy', allow_pickle=False)
    lo, hi = request['mass_range']
    columns = np.flatnonzero((reader.mz >= lo) & (reader.mz <= hi))
    x = read_matrix(reader, request['layer'], pixels, columns, memory_mib=request['memory_mib'],
                    progress=lambda n,t:report(f'Reading spectra: {n}/{t}'))
    normalization = request.get('intensity_normalization', 'None')
    report(f"Intensity normalization: {normalization}; selected m/z features only.")
    report(f"Running {request['preprocessing']} → {request['method']} on "
           f"{len(pixels)} pixels × {len(columns)} masses…")
    result = run_analysis(x, request['method'], request['preprocessing'], request['settings'],
                          intensity_normalization=normalization)
    if source_signature(request['source'])!=signature:raise ValueError('Source file changed while analysis was running; results were not published.')
    result['metadata'].update(source=request['source'], representation=request['representation'],
                              layer=reader.layer_label(request['layer']), mass_range=[lo, hi],
                              region=request['region'], image_shape=[reader.ypixels, reader.xpixels])
    result['metadata']['software'] = APP_TITLE
    from datetime import datetime,timezone
    result['metadata'].update(source_signature=signature,context_key=request.get('context_key'),
                             created_utc=datetime.now(timezone.utc).isoformat())
    import sklearn
    result['metadata']['library_versions'] = {'numpy': np.__version__, 'scikit-learn': sklearn.__version__}
    if request['method'] == 'UMAP':
        import umap
        result['metadata']['library_versions']['umap-learn'] = umap.__version__
    metadata = result.pop('metadata')
    np.savez_compressed(request_path.parent/'results.npz', **result, pixels=pixels, mz=reader.mz[columns])
    (request_path.parent/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    report('Analysis complete.')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception:
        traceback.print_exc()
        sys.exit(1)
