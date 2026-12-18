"""Shared GUI, CLI and worker settings for image reads."""
def normalize_reader_mode(value):
    key=str(value).strip().lower().replace(' ','_')
    if key in {'single','single_reader','safe'}:return 'single'
    if key in {'multi','multi_reader','experimental_parallel','parallel_experimental','native','native_python'}:return 'multi'
    raise ValueError('V3 reader mode must be Single reader or Multi reader.')


def reader_mode_label(value):
    return 'Single reader' if normalize_reader_mode(value)=='single' else 'Multi reader'


def positive_chunk_size(value):
    try:
        size=int(value)
        if isinstance(value,bool) or size<1 or float(value)!=size:raise ValueError
        return size
    except (ValueError,TypeError,OverflowError):
        raise ValueError('Image chunk size must be a positive whole number of pixels.') from None


def pixel_chunks(n_pixels,size):
    size=positive_chunk_size(size)
    for start in range(0,n_pixels,size):yield start,min(n_pixels,start+size)
