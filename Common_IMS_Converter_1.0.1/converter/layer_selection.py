from __future__ import annotations

"""Human-friendly one-based layer selection parsing."""

from typing import List, Optional


def parse_layer_selection(expression: str, total_layers: int) -> List[int]:
    """Parse ``all`` or expressions such as ``1-10,15,20``.

    The user-facing expression is one-based. Returned indices are zero-based,
    sorted, and unique.  A range is inclusive at both ends.
    """
    total_layers = int(total_layers)
    if total_layers < 1:
        raise ValueError("The source does not contain any layers.")
    text = str(expression or "all").strip().lower().replace(" ", "")
    if text in {"", "all", "*"}:
        return list(range(total_layers))

    values = set()
    for token in text.split(","):
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-")
            if len(pieces) != 2 or not pieces[0] or not pieces[1]:
                raise ValueError(f"Invalid layer range: {token!r}.")
            try:
                start = int(pieces[0])
                end = int(pieces[1])
            except ValueError as exc:
                raise ValueError(f"Invalid layer range: {token!r}.") from exc
            if end < start:
                raise ValueError(f"Layer range {token!r} runs backwards.")
            for value in range(start, end + 1):
                values.add(value)
        else:
            try:
                values.add(int(token))
            except ValueError as exc:
                raise ValueError(f"Invalid layer number: {token!r}.") from exc

    if not values:
        raise ValueError("No layers were selected.")
    bad = sorted(value for value in values if value < 1 or value > total_layers)
    if bad:
        raise ValueError(
            f"Layer selection contains values outside 1-{total_layers}: "
            + ", ".join(str(v) for v in bad[:20])
        )
    return [value - 1 for value in sorted(values)]


def normalize_layer_expression(expression: str) -> str:
    text = str(expression or "all").strip()
    return text if text else "all"


def layer_expression_is_all(expression: str) -> bool:
    return normalize_layer_expression(expression).lower().replace(" ", "") in {"all", "*"}
