from __future__ import annotations
"""XYZ ROI parsing and fixed-size pixel-grid generation."""
import math
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
from .utils import read_csv_or_xlsx_table

def _parse_coordinate(value: Any) -> int:
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError("expected a finite integer pixel coordinate")
    return int(number)


def read_roi_file(
    path: str, coordinate_base: int = 0, *,
    shape: Optional[Tuple[int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Read named X, Y, Z columns or a single column of XYZ triples."""
    if coordinate_base not in (0, 1):
        raise ValueError("ROI coordinate base must be 0 or 1.")
    name = Path(path).name
    prefix = f"ROI file {name} cannot be used"
    try:
        table = read_csv_or_xlsx_table(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{prefix}. Could not read X, Y and Z coordinates. {exc}") from exc

    axes = ("X", "Y", "Z")
    columns = {str(column).strip().upper(): column for column in table.columns}
    if table.empty:
        raise ValueError(f"{prefix}. Missing X, Y and Z coordinate values.")
    if table.index.nlevels != 1 or not np.array_equal(table.index, np.arange(len(table))):
        raise ValueError(f"{prefix}. Check the X, Y and Z delimiters. Quote XYZ triples in CSV.")

    triples = len(columns) == 1 and not any(axis in columns for axis in axes)
    if not triples:
        missing = [axis for axis in axes if axis not in columns]
        if missing:
            raise ValueError(f"{prefix}. Missing coordinate columns: {', '.join(missing)}.")
        rows = table[[columns[axis] for axis in axes]].itertuples(index=False, name=None)
    else:
        rows = (
            str(value).strip().strip("()[]{}").split(",")
            for value in table.iloc[:, 0]
        )

    coordinates = []
    errors = {}
    for row_number, row in enumerate(rows, start=2):
        xyz = []
        if len(row) > len(axes):
            raise ValueError(f"{prefix}. Row {row_number} must contain exactly X, Y and Z.")
        for index, axis in enumerate(axes):
            value = row[index] if index < len(row) else None
            try:
                if value is None or str(value).strip().lower() in {"", "nan", "<na>"}:
                    raise ValueError("missing value")
                coordinate = _parse_coordinate(value)
                if coordinate < coordinate_base:
                    raise ValueError(f"expected a value of at least {coordinate_base}")
                if shape is not None and coordinate >= shape[index] + coordinate_base:
                    raise ValueError(f"expected a value from {coordinate_base} to {shape[index] + coordinate_base - 1}")
                xyz.append(coordinate - coordinate_base)
            except (TypeError, ValueError, OverflowError) as exc:
                errors.setdefault(axis, f"{axis} in row {row_number} ({exc})")
        if len(xyz) == 3:
            coordinates.append(tuple(xyz))
    if errors:
        raise ValueError(f"{prefix}. " + ", ".join(errors.values()) + ".")

    unique = sorted(set(coordinates), key=lambda item: (item[2], item[1], item[0]))
    return [{"name": Path(path).stem or "ROI_1", "coords": unique}]


def generate_grid_regions(xpixels: int, ypixels: int, tile_size_pixels: int) -> List[Dict[str, Any]]:
    """Tile an image into fixed X-pixel by X-pixel regions.

    ``tile_size_pixels`` is the side length of each square in pixels, not the
    number of divisions along an image axis. For example, a 100 x 70 image with
    tile_size_pixels=32 produces tiles beginning at x=0,32,64,96 and
    y=0,32,64. Tiles touching the right or bottom image edge are clipped to the
    remaining pixels so that every image pixel is covered exactly once.

    Only bounding boxes are stored in the parent process; worker processes
    expand the coordinates locally to avoid large multiprocessing payloads.
    """
    xpixels = max(0, int(xpixels))
    ypixels = max(0, int(ypixels))
    tile_size_pixels = max(1, int(tile_size_pixels))
    if xpixels == 0 or ypixels == 0:
        return []

    regions: List[Dict[str, Any]] = []
    grid_row = 0
    for y0 in range(0, ypixels, tile_size_pixels):
        y1 = min(y0 + tile_size_pixels, ypixels)
        grid_col = 0
        for x0 in range(0, xpixels, tile_size_pixels):
            x1 = min(x0 + tile_size_pixels, xpixels)
            width = x1 - x0
            height = y1 - y0
            count = width * height
            if count > 0:
                regions.append({
                    "name": f"grid_y{grid_row + 1}_x{grid_col + 1}",
                    "bounds": [int(x0), int(y0), int(x1), int(y1)],
                    "coordinate_count": int(count),
                    "tile_size_requested_pixels": int(tile_size_pixels),
                    "tile_width_pixels": int(width),
                    "tile_height_pixels": int(height),
                    "is_partial_edge_tile": bool(width != tile_size_pixels or height != tile_size_pixels),
                })
            grid_col += 1
        grid_row += 1
    return regions

def _iter_region_coordinates(region: Dict[str, Any]):
    """Yield X, Y, Z coordinates. Grid regions use ``None`` for Z (selected layer)."""
    coords = region.get("coords")
    if coords is not None:
        for xyz in coords:
            if xyz is None:
                continue
            try:
                x = int(xyz[0])
                y = int(xyz[1])
                z = int(xyz[2]) if len(xyz) >= 3 and xyz[2] is not None else None
                yield x, y, z
            except Exception:
                continue
        return

    bounds = region.get("bounds")
    if bounds is not None and len(bounds) >= 4:
        x0, y0, x1, y1 = [int(v) for v in bounds[:4]]
        for y in range(y0, y1):
            for x in range(x0, x1):
                yield x, y, None

def _region_coordinate_count(region: Dict[str, Any]) -> int:
    if region.get("coordinate_count") is not None:
        try:
            return int(region.get("coordinate_count"))
        except Exception:
            pass
    if region.get("coords") is not None:
        return int(len(region["coords"]))
    bounds = region.get("bounds")
    if bounds is not None and len(bounds) >= 4:
        x0, y0, x1, y1 = [int(v) for v in bounds[:4]]
        return int(max(0, x1 - x0) * max(0, y1 - y0))
    return 0
