"""Durable, per-source result history. Arrays stay on disk until selected."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .analysis import INTENSITY_NORMALIZATIONS


def source_signature(path):
    source=Path(path).resolve();stat=source.stat()
    return {'path':os.path.normcase(str(source)),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}


def context_key(path,representation,layer):
    value={'source':source_signature(path),'representation':representation,'layer':str(layer)}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode('utf-8')).hexdigest()


def _index_path(root,key):
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('Invalid history context.')
    return Path(root)/'main_history'/(key+'.json')


def read_history(root,key):
    try:
        values=json.loads(_index_path(root,key).read_text(encoding='utf-8'))
        if not isinstance(values,dict):return {}
    except (OSError,ValueError):return {}
    out={}
    for method,paths in values.items():
        if not isinstance(paths,list):continue
        existing=[]
        for value in paths:
            if not isinstance(value,str):continue
            path=Path(value)
            if all((path/name).is_file() for name in ('metadata.json','results.npz','request.json')):existing.append(str(path))
        if existing:out[method]=existing
    return out


def record_result(root,key,method,directory):
    target=_index_path(root,key);target.parent.mkdir(parents=True,exist_ok=True)
    values=read_history(root,key);paths=values.setdefault(method,[])
    directory=str(Path(directory).resolve())
    if directory in paths:paths.remove(directory)
    paths.append(directory)
    fd,temporary=tempfile.mkstemp(prefix=key+'.',suffix='.tmp',dir=target.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as handle:json.dump(values,handle,indent=2)
        os.replace(temporary,target)
    finally:Path(temporary).unlink(missing_ok=True)
    return values


def load_result(directory):
    directory=Path(directory)
    metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('method') not in ('PCA','k-means','NMF','UMAP'):raise ValueError('Unknown analysis method in results.')
    # Legacy bundles had no separate intensity normalization step.
    metadata.setdefault('intensity_normalization','None')
    if metadata['intensity_normalization'] not in INTENSITY_NORMALIZATIONS:
        raise ValueError('Unknown intensity normalization in results.')
    with np.load(directory/'results.npz',allow_pickle=False) as bundle:
        data={key:bundle[key] for key in bundle.files}
    for key in ('scores','factors','labels','pixels','mz'):
        if key not in data:raise ValueError(f'Result bundle is missing {key}.')
    scores,factors,pixels,mz=data['scores'],data['factors'],data['pixels'],data['mz']
    if scores.ndim!=2 or scores.shape[1]<1 or factors.ndim!=2 or mz.ndim!=1 or pixels.ndim!=1:
        raise ValueError('Invalid score/factor/mass/pixel dimensions.')
    if len(pixels)!=len(scores) or factors.shape[1]!=len(mz) or len(mz)<1:
        raise ValueError('Result arrays have incompatible dimensions.')
    shape=metadata.get('image_shape')
    if not isinstance(shape,list) or len(shape)!=2 or any(type(n)!=int or n<1 for n in shape):raise ValueError('Invalid image dimensions.')
    if pixels.dtype.kind not in 'iu' or len(pixels)<1 or np.any(pixels<0) or np.any(pixels>=shape[0]*shape[1]) or np.any(np.diff(pixels.astype('i8'))<=0):
        raise ValueError('Invalid raster pixel indices in results.')
    if any(not np.isfinite(data[k]).all() for k in ('scores','factors','mz')):raise ValueError('Results must be finite.')
    method=metadata['method'];labels=data['labels']
    if method=='UMAP':
        if factors.shape[0]!=0:raise ValueError('UMAP does not have linear loading factors.')
    elif factors.shape[0]!=scores.shape[1]:raise ValueError('Score and factor counts do not match.')
    if method=='k-means':
        if labels.shape!=(len(scores),) or labels.dtype.kind not in 'iu' or np.any(labels<0) or np.any(labels>=len(factors)):
            raise ValueError('Invalid cluster labels in results.')
    return data,metadata
