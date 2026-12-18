"""Write experiment metadata back to its HDF5 attribute or dataset."""
import json
from uuid import uuid4

import h5py
import numpy as np

from .legacy_layouts import LEGACY_JSON_METADATA, LEGACY_METADATA_ALIASES, LEGACY_V3_LAYOUT
from .utils import _decode


def _edit_value(text, current, dtype):
    string_type = h5py.check_string_dtype(dtype)
    if string_type and np.ndim(current) == 0:
        # A JSON document stored as text remains a JSON document after an edit.
        original = _decode(current)
        if isinstance(original, str) and original.lstrip().startswith(("{", "[")):
            try:
                json.loads(original)
            except ValueError:
                pass
            else:
                json.loads(text)
        value = text.encode("utf-8")
        if b"\0" in value:
            raise ValueError("Text metadata cannot contain a NUL character.")
        if string_type.length and len(value) > string_type.length:
            dtype = h5py.string_dtype(string_type.encoding, length=len(value))
        return value, dtype

    shape = np.shape(current)
    parsed = json.loads(text)
    values = np.asarray(parsed, dtype=object)
    if values.shape != shape:
        raise ValueError(f"The edited value must have the original shape {shape}.")
    if string_type:
        if any(not isinstance(item, str) for item in values.flat):
            raise ValueError("Enter a JSON array of strings.")
        values = np.vectorize(lambda item: item.encode("utf-8"), otypes=[object])(values)
        if any(b"\0" in item for item in values.flat):
            raise ValueError("Text metadata cannot contain a NUL character.")
        length = max((len(item) for item in values.flat), default=0)
        if string_type.length and length > string_type.length:
            dtype = h5py.string_dtype(string_type.encoding, length=length)
    elif dtype.kind in "iu" and any(type(item) is not int for item in values.flat):
        raise ValueError("Enter whole numbers for this integer field.")
    elif dtype.kind == "b" and any(type(item) is not bool for item in values.flat):
        raise ValueError("Enter true or false for this Boolean field.")
    converted = np.asarray(values, dtype=dtype)
    return converted, dtype


def _write_dataset(dataset, value, dtype):
    if dtype == dataset.dtype:
        dataset[()] = value
        return
    # A fixed-length dataset cannot grow in place. Stage the wider copy and
    # keep the original linked until the replacement is ready to publish.
    parent = dataset.parent
    name = dataset.name.rsplit("/", 1)[-1]
    token = uuid4().hex
    staged, backup = f".metadata-new-{token}", f".metadata-old-{token}"
    try:
        replacement = parent.create_dataset_like(staged, dataset, dtype=dtype)
        replacement[()] = value
        for key in dataset.attrs:
            replacement.attrs.create(key, dataset.attrs[key], dtype=dataset.attrs.get_id(key).dtype)
        parent.move(name, backup)
        try:
            parent.move(staged, name)
        except Exception:
            parent.move(backup, name)
            raise
        del parent[backup]
    finally:
        if staged in parent:
            del parent[staged]


def write_metadata_value(h5, layout, name, text):
    dataset = None
    if layout == LEGACY_V3_LAYOUT:
        path = LEGACY_JSON_METADATA.get(name)
        if path:
            dataset = h5.get(path)
        if name not in h5.attrs and dataset is None:
            name = next((old for old, alias in LEGACY_METADATA_ALIASES.items()
                         if alias == name and old in h5.attrs), name)
    elif name not in h5.attrs:
        dataset = h5.get(f"attributes/{name}")

    if isinstance(dataset, h5py.Dataset):
        value, dtype = _edit_value(text, dataset[()], dataset.dtype)
        _write_dataset(dataset, value, dtype)
    elif name in h5.attrs:
        original_dtype = h5.attrs.get_id(name).dtype
        value, dtype = _edit_value(text, h5.attrs[name], original_dtype)
        if dtype == original_dtype:
            h5.attrs.modify(name, value)
        else:
            h5.attrs.create(name, value, dtype=dtype)
    else:
        h5.attrs[name] = text
