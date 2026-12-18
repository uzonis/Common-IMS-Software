from __future__ import annotations
from .settings import SCRIPT_VERSION, HDF5_SCHEMA_VERSION

__version__ = SCRIPT_VERSION


def cli_main(argv):
    """Return the CLI entry function (``None`` when no command args are given)."""
    from .cli import main as _cli_main
    return _cli_main(list(argv))
