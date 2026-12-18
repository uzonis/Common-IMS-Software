"""Compatibility imports for the Henderson detector in peak_detection."""

from .peak_detection import (
    centroid_index, detect, gaussian_kernel, gaussian_smoothed_spectrum, matlab_same, second_derivative,
)

__all__ = [
    "centroid_index", "detect", "gaussian_kernel", "gaussian_smoothed_spectrum", "matlab_same", "second_derivative",
]
