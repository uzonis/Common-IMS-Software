from __future__ import annotations
"""One entry point for scripts, python -m, and the installed command."""
import multiprocessing as mp
import sys

def main(argv=None):
    mp.freeze_support()
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        from .gui.main_window import main as gui_main
        gui_main()
        return 0
    from .cli import main as cli_main
    return cli_main(arguments)
