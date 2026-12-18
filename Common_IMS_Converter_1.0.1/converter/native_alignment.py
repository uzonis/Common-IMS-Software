"""Native alignment bindings for floating spectra and exact uint64 counts."""
import ctypes
import os
import numpy as np
from .spectrum_decode import _NATIVE


def _load_alignment(library):
    if library is None:return None,None
    try:
        version=library.ims_alignment_version
        version.argtypes=[];version.restype=ctypes.c_char_p
        stamp=version()
        if stamp not in {b'ims_alignment 0.7.6 ABI1', b'ims_alignment 0.7.8 ABI2', b'ims_alignment 0.8.0 ABI3'}:return None,None
        function=library.ims_align_block
        function.argtypes=[ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,
                           ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                           ctypes.c_int64,ctypes.c_int64,ctypes.c_int32,ctypes.c_int32,
                           ctypes.c_void_p]
        function.restype=ctypes.c_int
        return function,stamp.decode('ascii')
    except (AttributeError,OSError):return None,None


_ALIGN,_VERSION=_load_alignment(_NATIVE)

def _load_double_alignment(library):
    if library is None or _ALIGN is None:
        return None
    try:
        function = library.ims_align_block_f64
        function.argtypes = _ALIGN.argtypes
        function.restype = ctypes.c_int
        return function
    except (AttributeError, OSError):
        return None

_ALIGN64 = _load_double_alignment(_NATIVE)



def alignment_backend(backend=None):
    selected=str(backend or os.environ.get('IMS_CONVERTER_ALIGNMENT_BACKEND','auto')).lower()
    if selected not in {'auto','native','numpy'}:
        raise ValueError('Alignment backend must be auto, native, or numpy.')
    return selected


def alignment_status():
    selected=alignment_backend()
    return {'backend':'C kernel' if _ALIGN is not None and _ALIGN64 is not None and selected!='numpy' else 'NumPy',
            'available':_ALIGN is not None and _ALIGN64 is not None,'version':_VERSION,
            'library_path':str(_NATIVE._name) if _ALIGN is not None else None,
            'requested':selected}


def try_native_alignment(block,operator,backend=None):
    selected=alignment_backend(backend)
    if selected=='numpy':return None
    if _ALIGN is None or _ALIGN64 is None:
        if selected=='native':raise RuntimeError('C alignment kernel unavailable; rebuild native library or use NumPy.')
        return None
    values=np.asarray(block)
    if values.ndim==1:values=values[None,:]
    if values.ndim!=2:raise ValueError('Alignment requires a 1-D spectrum or 2-D block.')
    weights=np.asarray(operator['wgt'])
    if values.dtype not in (np.dtype('float32'),np.dtype('float64')) or weights.dtype not in (np.dtype('float32'),np.dtype('float64')):
        if selected=='native':raise TypeError('Native alignment requires float32/float64 values and weights.')
        return None
    indices=np.asarray(operator['idx'])
    if indices.dtype.kind not in 'iu':raise ValueError('Alignment indices must be integers.')
    if indices.dtype.kind=='u' and indices.size and indices.max()>np.iinfo(np.int64).max:
        raise ValueError('Alignment index exceeds int64.')
    indices=np.require(indices,dtype=np.int64,requirements=['C','A'])
    valid=np.ascontiguousarray(operator['valid'],dtype=np.bool_)
    if indices.ndim!=2 or indices.shape!=weights.shape or valid.shape!=(indices.shape[0],):
        raise ValueError('Alignment index, weight and validity shapes disagree.')
    values=np.require(values,requirements=['C','A'])
    weights=np.require(weights,requirements=['C','A'])
    out=np.empty((len(values),len(indices)),dtype=np.float64)
    status=_ALIGN64(values.ctypes.data,len(values),values.shape[1],indices.ctypes.data,
                  weights.ctypes.data,valid.ctypes.data,len(indices),indices.shape[1],
                  values.dtype.itemsize*8,weights.dtype.itemsize*8,out.ctypes.data)
    if status!=0:raise ValueError(f'C alignment kernel rejected input (status {status}).')
    return out


_RESAMPLE_U64 = getattr(_NATIVE, "ims_resample_counts_u64", None)
if _RESAMPLE_U64 is not None:
    pointer = ctypes.c_void_p
    _RESAMPLE_U64.argtypes = [
        pointer, ctypes.c_size_t, pointer, pointer, pointer,
        pointer, ctypes.c_size_t, pointer,
    ]
    _RESAMPLE_U64.restype = ctypes.c_int


def resample_uint64(values, left, right, weights, valid):
    """Interpolate uint64 samples without converting counts to floats."""
    backend = alignment_backend()
    if backend != "numpy" and _RESAMPLE_U64 is not None:
        source = np.require(values, dtype=np.uint64, requirements=["C", "A"])
        out = np.empty(len(left), dtype=np.uint64)
        status = _RESAMPLE_U64(
            source.ctypes.data, source.size, left.ctypes.data, right.ctypes.data,
            weights.ctypes.data, valid.ctypes.data, len(out), out.ctypes.data,
        )
        if status:
            raise ValueError("C alignment kernel rejected a uint64 resampling map.")
        return out
    if backend == "native":
        raise RuntimeError("C uint64 alignment kernel unavailable. Rebuild the native library.")
    out = np.zeros(len(left), dtype=np.uint64)
    for index in np.flatnonzero(valid):
        a, b = int(values[left[index]]), int(values[right[index]])
        numerator, denominator = float(weights[index]).as_integer_ratio()
        value, remainder = divmod(a * (denominator - numerator) + b * numerator, denominator)
        if 2 * remainder > denominator or (2 * remainder == denominator and value & 1):
            value += 1
        out[index] = value
    return out
