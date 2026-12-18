#!/usr/bin/env python3
"""Launcher for the Common IMS Viewer."""
import sys
from common_ims_viewer import APP_TITLE, CanonicalHDF5, ExperimentView, IonEntry, MatrixPart, ROI, SelectedPeak, ViewerApp


def main():
    app = ViewerApp()
    if len(sys.argv) > 1:
        paths = sys.argv[1:]
        app.after(100, lambda: [app.load_file(path) for path in paths])
    app.mainloop()


if __name__ == "__main__":
    main()
