"""Small data models shared by the viewer modules."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MatrixPart:
    path: str
    start_col: int
    stop_col: int


@dataclass
class IonEntry:
    mz: float
    width: float
    unit: str
    label: str = ""
    color: str = "#ff0000"
    intensity: float = 1.0
    low_cutoff: float = 0.0
    high_cutoff: float = 100.0
    displayed: bool = True

    def __post_init__(self):
        if self.unit == "Da":
            self.unit = "m/z"

    def display(self, decimals: int = 6) -> str:
        return self.label or f"m/z {self.mz:.{int(decimals)}f}"


@dataclass
class ROI:
    name: str
    color: str
    mask: np.ndarray
    visible: bool = True
    opacity: float = 0.42


@dataclass
class SelectedPeak:
    mz: float
    source: str = "Total spectrum"
    roi_name: str = ""
