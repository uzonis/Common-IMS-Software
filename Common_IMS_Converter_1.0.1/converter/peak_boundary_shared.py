"""Henderson-only method registry. Historical keys migrate to Henderson;
they never activate an alternative detector, half-height walk or baseline.
"""
from typing import Any

BOUNDARY_MODE_DEFAULT = "d2_zone"
BOUNDARY_MODES = ("d2_zone",)

BOUNDARY_MODE_LABELS = {"d2_zone": "Henderson (MATLAB) raw bin sum"}

BOUNDARY_MODE_ALIASES = {
    "d2_hybrid_local_baseline": "d2_hybrid_local_baseline",
    "d2 hybrid + baseline": "d2_hybrid_local_baseline",
    "henderson (matlab) raw bin sum": "d2_zone",
    "henderson (matlab): inflection boundaries": "d2_zone",
    "henderson": "d2_zone",
    "d2_zone": "d2_zone",
    "d2 zones (legacy)": "d2_zone",
    "d2 zones": "d2_zone",
    "d2 zone": "d2_zone",
    "d2": "d2_zone",
    "legacy": "d2_zone",
    "d2_constrained_half_apex": "d2_constrained_half_apex",
    "d2 constrained half apex": "d2_constrained_half_apex",
    "d2-constrained half apex": "d2_constrained_half_apex",
    "d2_constrained": "d2_constrained_half_apex",
    "d2-constrained half height": "d2_constrained_half_apex",
    "d2 constrained half height": "d2_constrained_half_apex",
    "constrained half height": "d2_constrained_half_apex",
    "d2-constrained half height": "d2_constrained_half_apex",
    "experimental": "d2_constrained_half_apex",
}


def normalize_boundary_mode_shared(value: Any, default: str = BOUNDARY_MODE_DEFAULT) -> str:
    """Return the canonical boundary mode name for a user-supplied value."""
    fallback = default if default in BOUNDARY_MODES else BOUNDARY_MODE_DEFAULT
    if value is None:
        return fallback
    key = str(value).strip().lower()
    if not key:
        return fallback
    mode = BOUNDARY_MODE_ALIASES.get(key)
    if mode is None:
        raise ValueError(
            "Peak boundary mode must be d2_zone, d2_constrained_half_apex or "
            f"d2_hybrid_local_baseline (got {value!r})."
        )
    return "d2_zone"


def boundary_mode_label(mode: Any) -> str:
    """Human-readable combobox label for a (possibly aliased) mode value."""
    return BOUNDARY_MODE_LABELS[normalize_boundary_mode_shared(mode)]


DETECTION_MODE_DEFAULT = "d2_zones"
DETECTION_MODES: tuple[str, ...] = ("d2_zones",)
DETECTION_MODE_LABELS: dict[str, str] = {"d2_zones": "Alex Henderson (MATLAB)"}
DETECTION_MODE_ALIASES: dict[str, str] = {
    "alex henderson (matlab)": "d2_zones",
    "henderson": "d2_zones",
    "d2_zones": "d2_zones",
    "d2 zones": "d2_zones",
    "d2 zone": "d2_zones",
    "d2 zones (current)": "d2_zones",
    "d2": "d2_zones",
    "current": "d2_zones",
    "legacy": "d2_zones",
}


def normalize_detection_mode_shared(value: Any, default: str = DETECTION_MODE_DEFAULT) -> str:
    """Return the canonical detection mode name for a user-supplied value."""
    fallback = default if default in DETECTION_MODES else DETECTION_MODE_DEFAULT
    if value is None:
        return fallback
    key = str(value).strip().lower()
    if not key:
        return fallback
    mode = DETECTION_MODE_ALIASES.get(key)
    if mode is None:
        raise ValueError(
            f"Unsupported peak detection method {value!r}. Use Henderson (d2_zones)."
        )
    return "d2_zones"


def detection_mode_label(mode: Any) -> str:
    """Human-readable combobox label for a (possibly aliased) mode value."""
    return DETECTION_MODE_LABELS[normalize_detection_mode_shared(mode)]
