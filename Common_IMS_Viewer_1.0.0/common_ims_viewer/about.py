"""About-tab construction."""
from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .constants import APP_NAME, APP_VERSION, FILE_FORMAT_NAME


_RELEASE_FOLDER = Path(__file__).resolve().parents[1]


def _show_notice(parent, filename):
    frame = ttk.Frame(parent)
    frame.pack(fill=tk.BOTH, expand=True)
    text = tk.Text(frame, wrap="word", height=22, relief=tk.SUNKEN, borderwidth=1)
    scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    try:
        notice = (_RELEASE_FOLDER / filename).read_text(encoding="utf-8")
    except OSError:
        notice = f"See {filename} in the {APP_NAME} release folder."
    text.insert("1.0", notice)
    text.configure(state="disabled")


class AboutMixin:
    def _build_about_tab(self):
        self.about_tab = ttk.Frame(self.experiment_notebook, padding=20)
        ttk.Label(self.about_tab, text=APP_NAME, font=("TkDefaultFont", 16, "bold")).pack(anchor="w")
        ttk.Label(self.about_tab, text=f"Version {APP_VERSION}").pack(anchor="w", pady=(3,10))
        ttk.Label(self.about_tab, text=f"A viewer and analysis workspace for {FILE_FORMAT_NAME} data, with centroid-focused workflows, multilayer analysis, optical registration, multi-experiment comparison and standards-based export.", wraplength=900, justify="left").pack(anchor="w")
        ttk.Label(self.about_tab, text="License: MIT", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(16,5))
        ttk.Label(self.about_tab, text="The application source code is distributed under the MIT License. A copy is included as LICENSE in the program folder.", wraplength=900, justify="left").pack(anchor="w", pady=(0,6))
        ttk.Button(self.about_tab, text="Third-party notices…",
                   command=self._open_third_party_notices).pack(anchor="w", pady=(0, 6))
        _show_notice(self.about_tab, "LICENSE")

    def _open_third_party_notices(self):
        window = tk.Toplevel(self)
        window.title(f"{APP_NAME} · Third-party notices")
        window.transient(self)
        window.geometry("760x540")
        _show_notice(window, "THIRD_PARTY_NOTICES.txt")
