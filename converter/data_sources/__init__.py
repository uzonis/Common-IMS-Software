"""Pluggable imaging mass-spectrometry input readers."""
from .base import ImagingMSInfo, ImagingMSReader
from .factory import (
    deduplicate_input_collections,
    detect_source_format,
    find_supported_inputs_recursive,
    open_data_source,
    supported_input_patterns,
)

__all__ = [
    "ImagingMSInfo",
    "ImagingMSReader",
    "deduplicate_input_collections",
    "detect_source_format",
    "find_supported_inputs_recursive",
    "open_data_source",
    "supported_input_patterns",
]
