"""Per-experiment bridge to independently maintained Python processing codes.

External processors are discovered by finding ``external_interface.py`` files.
The interface is intentionally file-backed and subprocess-based so a processor
can use a different Python environment and large third-party dependencies
without importing them into the viewer process.
"""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from .responsive import scrollbars, OutlineListbox
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.legend import Legend
from matplotlib.patches import Patch

from .analysis_plots import cluster_colours
from .constants import APP_NAME, APP_TITLE, APP_VERSION
from .settings import theme_palette
from .utils import _jsonable, _stick_segments


EXTERNAL_INTERFACE_FILENAME = "external_interface.py"
EXTERNAL_PROTOCOL_VERSION = 1
_DISCOVERY_SKIP_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode", ".venv", "venv", "env",
    "__pycache__", "node_modules", "build", "dist",
}


def _parse_json_line_output(text: str) -> Optional[dict]:
    """Return the last JSON object printed by a command, ignoring plain logs."""
    for raw in reversed((text or "").splitlines()):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if obj.get("event") == "descriptor" and isinstance(obj.get("descriptor"), dict):
                return obj["descriptor"]
            return obj
    return None


def _candidate_interfaces(parent: os.PathLike | str, max_depth: int = 4) -> List[Path]:
    """Find external interfaces without descending into virtual environments."""
    root = Path(parent).expanduser().resolve()
    if not root.is_dir():
        return []
    found: List[Path] = []
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        try:
            depth = len(current_path.relative_to(root).parts)
        except ValueError:
            continue
        dirs[:] = [
            d for d in dirs
            if d not in _DISCOVERY_SKIP_DIRS and not d.startswith(".") and depth < max_depth
        ]
        if EXTERNAL_INTERFACE_FILENAME in files:
            found.append(current_path / EXTERNAL_INTERFACE_FILENAME)
    return sorted(set(found), key=lambda p: str(p).lower())


def describe_external_interface(script_path: os.PathLike | str, timeout: float = 20.0) -> dict:
    """Ask an interface for its dependency-free descriptor."""
    script = Path(script_path).resolve()
    completed = subprocess.run(
        [sys.executable, str(script), "--describe"],
        cwd=str(script.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    descriptor = _parse_json_line_output(completed.stdout)
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout or "").splitlines()[-8:])
        raise RuntimeError(f"descriptor command exited with code {completed.returncode}: {tail}")
    if not isinstance(descriptor, dict):
        raise ValueError("--describe did not print a JSON descriptor")
    name = str(descriptor.get("name", "")).strip()
    if not name:
        raise ValueError("descriptor is missing a non-empty 'name'")
    try:
        protocol = int(descriptor.get("protocol_version", EXTERNAL_PROTOCOL_VERSION))
    except (TypeError, ValueError):
        raise ValueError("descriptor protocol_version must be an integer")
    if protocol != EXTERNAL_PROTOCOL_VERSION:
        raise ValueError(
            f"unsupported protocol_version {protocol}; viewer supports {EXTERNAL_PROTOCOL_VERSION}"
        )
    parameters = descriptor.get("parameters", [])
    outputs = descriptor.get("outputs", [])
    if not isinstance(parameters, list) or not all(isinstance(p, dict) for p in parameters):
        raise ValueError("descriptor 'parameters' must be a list of objects")
    if not isinstance(outputs, list) or not all(isinstance(p, dict) for p in outputs):
        raise ValueError("descriptor 'outputs' must be a list of objects")
    out = dict(descriptor)
    out["_script_path"] = str(script)
    out["_processor_dir"] = str(script.parent)
    return out


def discover_external_interfaces(
    parent: os.PathLike | str, max_depth: int = 4
) -> Tuple[List[dict], List[str]]:
    """Discover and describe processors. Invalid processors are returned as errors."""
    processors: List[dict] = []
    errors: List[str] = []
    for script in _candidate_interfaces(parent, max_depth=max_depth):
        try:
            descriptor = describe_external_interface(script)
            processors.append(descriptor)
        except Exception as exc:
            errors.append(f"{script}: {exc}")
    processors.sort(key=lambda item: str(item.get("name", "")).lower())
    return processors, errors


def _external_run_root() -> Path:
    configured = os.environ.get("IMAGING_MS_EXTERNAL_RUNS", "").strip()
    root = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[1] / "results"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _external_process_environment() -> dict:
    """Share the viewer's HDF5 filter directory with the processor process."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    try:
        from hdf5plugin import PLUGINS_PATH
    except ImportError:
        return env
    if not Path(PLUGINS_PATH).is_dir():
        return env
    configured = env.get("HDF5_PLUGIN_PATH")
    paths = (configured.split(os.pathsep) if configured else
             [os.fsdecode(h5py.h5pl.get(i)) for i in range(h5py.h5pl.size())])
    paths.append(os.fspath(PLUGINS_PATH))
    env["HDF5_PLUGIN_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, paths)))
    return env


def _safe_name(value: str, fallback: str = "item") -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value).strip())
    cleaned = cleaned.strip("._")
    return cleaned[:80] or fallback


def _resolve_result_path(base_dir: Path, value: object) -> Optional[Path]:
    if value in (None, ""):
        return None
    path = Path(os.fspath(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


class ExternalProcessingMixin:
    """Per-experiment bridge to independently maintained processing codes."""

    def build_data_processing_tab(self, parent):
        """Build the Data Processing side tab for this experiment view."""
        self._dp_processors: List[dict] = []
        self._dp_selected_processor: Optional[dict] = None
        self._dp_parameter_controls: Dict[str, dict] = {}
        self._dp_queue: queue.Queue = queue.Queue()
        self._dp_process: Optional[subprocess.Popen] = None
        self._dp_reader_thread: Optional[threading.Thread] = None
        self._dp_poll_after = None
        self._dp_ready_timeout_after = None
        self._dp_request_path = ""
        self._dp_request_sent = False
        self._dp_cancelled = False
        self._dp_scan_active = False
        self._dp_result_manifest: Optional[dict] = None
        self._dp_result_manifest_path: Optional[Path] = None
        self._dp_result_base_dir: Optional[Path] = None
        self._dp_result_experiments: List[dict] = []
        self._dp_result_experiment: Optional[dict] = None
        self._dp_result_images: List[dict] = []
        self._dp_result_spectra: List[dict] = []
        self._dp_result_artifacts: List[dict] = []
        self._dp_run_view_by_id: Dict[str, object] = {}
        self._dp_run_payload_by_id: Dict[str, dict] = {}
        self._dp_array_cache: Dict[str, np.ndarray] = {}
        self._dp_plot_after = None
        self._dp_had_result = False
        self._dp_wheel_bound = False
        self._dp_image_overlay_artists: List[object] = []
        self._dp_cluster_legend = None
        self._dp_spectrum_overlay_lines: List[object] = []
        self._dp_spectrum_overlay_sticks: List[object] = []

        # The right-side panel can be taller than the application window. A single
        # scrollable canvas keeps processor parameters, results, and logs reachable.
        shell = ttk.Frame(parent)
        shell.pack(fill=tk.BOTH, expand=True)
        self.dp_panel_canvas = tk.Canvas(shell, highlightthickness=0, borderwidth=0)
        panel_scroll = ttk.Scrollbar(shell, orient=tk.VERTICAL, command=self.dp_panel_canvas.yview)
        self.dp_panel_canvas.configure(yscrollcommand=panel_scroll.set)
        panel_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.dp_panel_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.dp_panel_inner = ttk.Frame(self.dp_panel_canvas, padding=(1, 1, 3, 6))
        self._dp_panel_window = self.dp_panel_canvas.create_window(
            (0, 0), window=self.dp_panel_inner, anchor="nw"
        )
        self.dp_panel_inner.bind("<Configure>", self._dp_panel_inner_configured)
        self.dp_panel_canvas.bind("<Configure>", self._dp_panel_canvas_configured)
        self.dp_panel_canvas.bind("<Enter>", self._dp_bind_panel_wheel)

        ttk.Label(
            self.dp_panel_inner, text="External data processing",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")
        self.dp_current_experiment_var = tk.StringVar(value="No experiment loaded")
        ttk.Label(
            self.dp_panel_inner, textvariable=self.dp_current_experiment_var,
            wraplength=235, justify="left",
        ).pack(fill=tk.X, pady=(2, 5))

        source_box = ttk.LabelFrame(self.dp_panel_inner, text="Processing-code parent folder", padding=5)
        source_box.pack(fill=tk.X)
        self.dp_parent_folder_var = tk.StringVar(value="")
        ttk.Entry(source_box, textvariable=self.dp_parent_folder_var).pack(fill=tk.X)
        source_buttons = ttk.Frame(source_box)
        source_buttons.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(source_buttons, text="Browse…", command=self.browse_data_processing_folder).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        self.dp_scan_button = ttk.Button(
            source_buttons, text="Scan", command=self.scan_data_processing_folder
        )
        self.dp_scan_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        processor_box = ttk.LabelFrame(self.dp_panel_inner, text="Python processing code", padding=5)
        processor_box.pack(fill=tk.X, pady=(6, 0))
        dp_processor_list_frame=ttk.Frame(processor_box);dp_processor_list_frame.pack(fill=tk.BOTH,expand=True)
        self.dp_processor_list = OutlineListbox(
            dp_processor_list_frame, selectmode=tk.SINGLE, exportselection=False, height=5
        )
        self.dp_processor_list.pack(fill=tk.X)
        scrollbars(self.dp_processor_list)
        self.dp_processor_list.bind("<<ListboxSelect>>", self._dp_processor_selected)
        self.dp_processor_description_var = tk.StringVar(value="No processing code selected.")
        ttk.Label(
            processor_box, textvariable=self.dp_processor_description_var,
            wraplength=225, justify="left",
        ).pack(fill=tk.X, pady=(4, 0))

        params_box = ttk.LabelFrame(self.dp_panel_inner, text="Input parameters", padding=5)
        params_box.pack(fill=tk.X, pady=(6, 0))
        self.dp_parameter_inner = ttk.Frame(params_box)
        self.dp_parameter_inner.pack(fill=tk.X)
        ttk.Label(
            self.dp_parameter_inner,
            text="Select a processing code to display its parameters.",
            wraplength=215, justify="left",
        ).grid(row=0, column=0, sticky="w")

        action_row = ttk.Frame(self.dp_panel_inner)
        action_row.pack(fill=tk.X, pady=(6, 0))
        self.dp_analyze_button = ttk.Button(
            action_row, text="Analyze", command=self.start_external_analysis
        )
        self.dp_analyze_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.dp_stop_button = ttk.Button(
            action_row, text="Stop", command=self.stop_external_analysis, state=tk.DISABLED
        )
        self.dp_stop_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.dp_progress_var = tk.DoubleVar(value=0.0)
        self.dp_progress = ttk.Progressbar(
            self.dp_panel_inner, maximum=100.0, variable=self.dp_progress_var, mode="determinate"
        )
        self.dp_progress.pack(fill=tk.X, pady=(4, 0))
        self.dp_status_var = tk.StringVar(value="Select a folder and scan for processing codes.")
        ttk.Label(
            self.dp_panel_inner, textvariable=self.dp_status_var,
            wraplength=235, justify="left",
        ).pack(fill=tk.X, pady=(3, 0))

        results_box = ttk.LabelFrame(self.dp_panel_inner, text="Results", padding=5)
        results_box.pack(fill=tk.X, pady=(7, 0))
        self.dp_result_summary_var = tk.StringVar(value="No external results loaded.")
        ttk.Label(
            results_box, textvariable=self.dp_result_summary_var,
            wraplength=220, justify="left",
        ).pack(fill=tk.X, pady=(0, 4))

        image_box = ttk.LabelFrame(results_box, text="Images", padding=4)
        image_box.pack(fill=tk.X)
        dp_image_result_list_frame=ttk.Frame(image_box);dp_image_result_list_frame.pack(fill=tk.BOTH,expand=True)
        self.dp_image_result_list = OutlineListbox(
            dp_image_result_list_frame, selectmode=tk.EXTENDED, exportselection=False, height=5
        )
        self.dp_image_result_list.pack(fill=tk.X)
        scrollbars(self.dp_image_result_list)
        self.dp_image_result_list.bind("<<ListboxSelect>>", self._dp_result_selection_changed)
        self.dp_overlay_image_results_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            image_box,
            text="Overlay selected result(s) on ion image",
            variable=self.dp_overlay_image_results_var,
            command=self._dp_schedule_result_redraw,
        ).pack(anchor="w", pady=(4, 0))
        ttk.Label(image_box, text="Overlay opacity:").pack(anchor="w", pady=(3, 0))
        self.dp_image_alpha_var = tk.DoubleVar(value=0.65)
        ttk.Scale(
            image_box, from_=0.05, to=1.0, variable=self.dp_image_alpha_var,
            command=lambda _value: self._dp_schedule_result_redraw(),
        ).pack(fill=tk.X)

        spectrum_box = ttk.LabelFrame(results_box, text="Mass spectra", padding=4)
        spectrum_box.pack(fill=tk.X, pady=(5, 0))
        dp_spectrum_result_list_frame=ttk.Frame(spectrum_box);dp_spectrum_result_list_frame.pack(fill=tk.BOTH,expand=True)
        self.dp_spectrum_result_list = OutlineListbox(
            dp_spectrum_result_list_frame, selectmode=tk.EXTENDED, exportselection=False, height=5
        )
        self.dp_spectrum_result_list.pack(fill=tk.X)
        scrollbars(self.dp_spectrum_result_list)
        self.dp_spectrum_result_list.bind("<<ListboxSelect>>", self._dp_result_selection_changed)
        self.dp_overlay_spectrum_results_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            spectrum_box,
            text="Overlay selected result(s) in ROI spectra",
            variable=self.dp_overlay_spectrum_results_var,
            command=self._dp_schedule_result_redraw,
        ).pack(anchor="w", pady=(4, 0))
        ttk.Label(
            spectrum_box,
            text="Result spectra use the right Y-axis; ROI spectra keep the left Y-axis.",
            wraplength=210, justify="left",
        ).pack(fill=tk.X, pady=(2, 0))

        artifact_box = ttk.LabelFrame(results_box, text="Returned files", padding=4)
        artifact_box.pack(fill=tk.X, pady=(5, 0))
        dp_artifact_result_list_frame=ttk.Frame(artifact_box);dp_artifact_result_list_frame.pack(fill=tk.BOTH,expand=True)
        self.dp_artifact_result_list = OutlineListbox(
            dp_artifact_result_list_frame, selectmode=tk.BROWSE, exportselection=False, height=4
        )
        self.dp_artifact_result_list.pack(fill=tk.X)
        scrollbars(self.dp_artifact_result_list)

        log_box = ttk.LabelFrame(self.dp_panel_inner, text="Processing log", padding=4)
        log_box.pack(fill=tk.X, pady=(7, 0))
        self.dp_log = tk.Text(log_box, height=6, wrap="none", state=tk.DISABLED)
        self.dp_log.pack(fill=tk.X)
        scrollbars(self.dp_log)

        self.dp_save_results_button = ttk.Button(
            self.dp_panel_inner, text="Save results…", command=self.save_external_results,
            state=tk.DISABLED,
        )
        self.dp_save_results_button.pack(fill=tk.X, pady=(7, 0))

        # A dedicated secondary axis allows result spectra and ROI spectra to keep
        # independent intensity scales while sharing m/z and navigation.
        if not hasattr(self, "ax_roi_results"):
            self.ax_roi_results = self.ax_roi.twinx()
            self.ax_roi_results.patch.set_visible(False)
            self.ax_roi_results.set_visible(False)
            self.ax_roi_results.set_ylabel("Processing result")
            self.ax_roi_results.set_zorder(self.ax_roi.get_zorder() + 1)

        self._dp_update_current_experiment_label()
        self.apply_data_processing_theme()
        self._dp_ensure_queue_polling()

    # ------------------------------------------------------------------
    # Panel layout and processor discovery
    # ------------------------------------------------------------------
    def _dp_panel_inner_configured(self, _event=None):
        try:
            self.dp_panel_canvas.configure(scrollregion=self.dp_panel_canvas.bbox("all"))
        except tk.TclError:
            pass

    def _dp_panel_canvas_configured(self, event):
        try:
            self.dp_panel_canvas.itemconfigure(self._dp_panel_window, width=max(1, event.width))
        except tk.TclError:
            pass

    def _dp_bind_panel_wheel(self, _event=None):
        if self._dp_wheel_bound:
            return
        self.bind_all("<MouseWheel>", self._dp_panel_mousewheel, add="+")
        self.bind_all("<Button-4>", self._dp_panel_mousewheel, add="+")
        self.bind_all("<Button-5>", self._dp_panel_mousewheel, add="+")
        self._dp_wheel_bound = True

    def _dp_panel_mousewheel(self, event):
        try:
            x, y = self.winfo_pointerxy()
            widget = self.winfo_containing(x, y)
            current = widget
            over_canvas = False
            while current is not None:
                if current == self.dp_panel_canvas:
                    over_canvas = True
                    break
                current = getattr(current, "master", None)
            if not over_canvas:
                return
            if getattr(event, "num", None) == 4:
                delta = -1
            elif getattr(event, "num", None) == 5:
                delta = 1
            else:
                delta = -1 if event.delta > 0 else 1
            self.dp_panel_canvas.yview_scroll(delta, "units")
        except Exception:
            return

    def _dp_update_current_experiment_label(self):
        if not hasattr(self, "dp_current_experiment_var"):
            return
        if getattr(self, "data", None) is None:
            self.dp_current_experiment_var.set("Current experiment: no HDF5 file loaded")
            return
        name = os.path.basename(getattr(self, "current_file", "")) or "Experiment"
        try:
            layer = self.data.layer_label(self.current_layer)
            self.dp_current_experiment_var.set(f"Current experiment: {name}\nLayer: {layer}")
        except Exception:
            self.dp_current_experiment_var.set(f"Current experiment: {name}")

    def refresh_data_processing_experiments(self):
        """Compatibility hook retained for older workspace code/tests."""
        self._dp_update_current_experiment_label()

    def browse_data_processing_folder(self):
        path = filedialog.askdirectory(
            parent=self, title="Select parent folder containing processing codes"
        )
        if path:
            self.dp_parent_folder_var.set(path)
            self.scan_data_processing_folder()

    def scan_data_processing_folder(self):
        if self._dp_scan_active:
            return
        parent = Path(self.dp_parent_folder_var.get().strip()).expanduser()
        if not parent.is_dir():
            messagebox.showerror(APP_TITLE, "Select an existing parent folder first.", parent=self)
            return
        self._dp_scan_active = True
        self.dp_scan_button.configure(state=tk.DISABLED)
        self.dp_status_var.set("Scanning for external_interface.py files…")
        self._dp_log_message(f"Scanning {parent}")
        worker = threading.Thread(
            target=self._dp_scan_worker, args=(str(parent),),
            name="external-interface-scan", daemon=True,
        )
        worker.start()
        self._dp_ensure_queue_polling()

    def _dp_scan_worker(self, parent: str):
        try:
            processors, errors = discover_external_interfaces(parent)
            self._dp_queue.put((
                "scan_complete",
                {"processors": processors, "errors": errors, "parent": parent},
            ))
        except Exception as exc:
            self._dp_queue.put((
                "scan_complete",
                {"processors": [], "errors": [str(exc)], "parent": parent},
            ))

    def _dp_apply_scan_results(self, payload: dict):
        self._dp_scan_active = False
        self.dp_scan_button.configure(state=tk.NORMAL)
        self._dp_processors = list(payload.get("processors", []))
        self._dp_selected_processor = None
        self.dp_processor_list.delete(0, tk.END)
        for descriptor in self._dp_processors:
            version = str(descriptor.get("version", "")).strip()
            label = str(descriptor.get("name", "Unnamed processor"))
            if version:
                label += f" ({version})"
            self.dp_processor_list.insert(tk.END, label)
        errors = list(payload.get("errors", []))
        for error in errors:
            self._dp_log_message(f"Skipped interface: {error}")
        if self._dp_processors:
            self.dp_processor_list.selection_set(0)
            self.dp_processor_list.activate(0)
            self._dp_processor_selected()
            self.dp_status_var.set(
                f"Found {len(self._dp_processors)} processing code(s)"
                + (f"; skipped {len(errors)} invalid interface(s)." if errors else ".")
            )
        else:
            self.dp_processor_description_var.set("No valid external interfaces were found.")
            self._dp_clear_parameter_form(
                "No valid external interfaces were found in the selected folder."
            )
            self.dp_status_var.set("No valid external interfaces found.")

    def _dp_processor_selected(self, _event=None):
        selection = list(self.dp_processor_list.curselection())
        if not selection:
            self._dp_selected_processor = None
            self._dp_clear_parameter_form(
                "Select a processing code to display its parameters."
            )
            return
        index = int(selection[0])
        if index < 0 or index >= len(self._dp_processors):
            return
        descriptor = self._dp_processors[index]
        self._dp_selected_processor = descriptor
        description = str(descriptor.get("description", "")).strip()
        outputs = descriptor.get("outputs", [])
        output_labels = [
            str(item.get("label") or item.get("name") or "result")
            for item in outputs if isinstance(item, dict)
        ]
        details = description or "No description supplied."
        if output_labels:
            details += "\nReturns: " + ", ".join(output_labels)
        self.dp_processor_description_var.set(details)
        self._dp_build_parameter_form(descriptor.get("parameters", []))
        self.dp_status_var.set(f"{descriptor.get('name')} is ready to launch.")

    # ------------------------------------------------------------------
    # Dynamic parameter controls
    # ------------------------------------------------------------------
    def _dp_clear_parameter_form(self, message: str = ""):
        for child in self.dp_parameter_inner.winfo_children():
            child.destroy()
        self._dp_parameter_controls = {}
        if message:
            ttk.Label(
                self.dp_parameter_inner, text=message,
                wraplength=210, justify="left",
            ).grid(row=0, column=0, sticky="w")
        self.dp_parameter_inner.update_idletasks()
        self._dp_panel_inner_configured()

    def _dp_build_parameter_form(self, specs: Sequence[dict]):
        self._dp_clear_parameter_form()
        self.dp_parameter_inner.columnconfigure(1, weight=1)
        if not specs:
            ttk.Label(
                self.dp_parameter_inner,
                text="This processor has no user-settable parameters.",
                wraplength=210, justify="left",
            ).grid(row=0, column=0, columnspan=2, sticky="w")
            return
        row = 0
        for spec in specs:
            name = str(spec.get("name", "")).strip()
            if not name:
                continue
            label = str(spec.get("label") or name)
            kind = str(spec.get("type", "string")).strip().lower()
            default = spec.get("default", False if kind in {"bool", "boolean"} else "")
            ttk.Label(
                self.dp_parameter_inner,
                text=label + (" *" if spec.get("required") else ""),
                wraplength=92, justify="left",
            ).grid(row=row, column=0, sticky="nw", padx=(0, 5), pady=(2, 0))
            control_frame = ttk.Frame(self.dp_parameter_inner)
            control_frame.grid(row=row, column=1, sticky="ew", pady=(2, 0))
            control_frame.columnconfigure(0, weight=1)
            record: dict = {"spec": dict(spec), "type": kind}

            if kind in {"bool", "boolean"}:
                var = tk.BooleanVar(value=bool(default))
                widget = ttk.Checkbutton(control_frame, variable=var)
                widget.grid(row=0, column=0, sticky="w")
            elif kind in {"choice", "enum"}:
                choices = [str(value) for value in spec.get("choices", [])]
                value = str(default) if default not in (None, "") else (choices[0] if choices else "")
                if choices and value not in choices:
                    value = choices[0]
                var = tk.StringVar(value=value)
                widget = ttk.Combobox(
                    control_frame, textvariable=var, values=choices, state="readonly"
                )
                widget.grid(row=0, column=0, sticky="ew")
            else:
                var = tk.StringVar(value="" if default is None else str(default))
                widget = ttk.Entry(control_frame, textvariable=var)
                widget.grid(row=0, column=0, sticky="ew")
                if kind in {"path", "file", "directory", "folder"}:
                    ttk.Button(
                        control_frame, text="…", width=3,
                        command=lambda n=name, k=kind: self._dp_browse_parameter_path(n, k),
                    ).grid(row=0, column=1, padx=(3, 0))
            record.update({"var": var, "widget": widget})
            self._dp_parameter_controls[name] = record
            help_text = str(spec.get("help", "")).strip()
            if help_text:
                ttk.Label(
                    self.dp_parameter_inner, text=help_text,
                    wraplength=210, justify="left",
                ).grid(row=row + 1, column=0, columnspan=2, sticky="w", pady=(0, 2))
                row += 1
            row += 1
        self._dp_panel_inner_configured()

    def _dp_browse_parameter_path(self, name: str, kind: str):
        record = self._dp_parameter_controls.get(name)
        if not record:
            return
        spec = record["spec"]
        if kind in {"directory", "folder"}:
            path = filedialog.askdirectory(
                parent=self, title=str(spec.get("label") or name)
            )
        else:
            path = filedialog.askopenfilename(
                parent=self, title=str(spec.get("label") or name)
            )
        if path:
            record["var"].set(path)

    def _dp_parameter_values(self) -> dict:
        values = {}
        for name, record in self._dp_parameter_controls.items():
            spec = record["spec"]
            kind = record["type"]
            raw = record["var"].get()
            try:
                if kind in {"bool", "boolean"}:
                    value = bool(raw)
                elif kind in {"int", "integer"}:
                    value = None if str(raw).strip() == "" and not spec.get("required") else int(str(raw).strip())
                elif kind in {"float", "number"}:
                    value = None if str(raw).strip() == "" and not spec.get("required") else float(str(raw).strip())
                else:
                    value = str(raw).strip()
            except (TypeError, ValueError):
                raise ValueError(
                    f"{spec.get('label') or name} has an invalid {kind} value."
                )
            if spec.get("required") and value in (None, ""):
                raise ValueError(f"{spec.get('label') or name} is required.")
            if value is not None and kind in {"int", "integer", "float", "number"}:
                if spec.get("min") is not None and value < float(spec["min"]):
                    raise ValueError(
                        f"{spec.get('label') or name} must be at least {spec['min']}."
                    )
                if spec.get("max") is not None and value > float(spec["max"]):
                    raise ValueError(
                        f"{spec.get('label') or name} must be at most {spec['max']}."
                    )
            if kind in {"choice", "enum"}:
                choices = [str(item) for item in spec.get("choices", [])]
                if choices and value not in choices:
                    raise ValueError(
                        f"{spec.get('label') or name} must be one of: {', '.join(choices)}"
                    )
            if kind in {"path", "file", "directory", "folder"} and value:
                resolved = str(Path(value).expanduser())
                if spec.get("must_exist") and not Path(resolved).exists():
                    raise ValueError(
                        f"{spec.get('label') or name} does not exist: {resolved}"
                    )
                value = resolved
            values[name] = value
        return values

    # ------------------------------------------------------------------
    # Experiment payload preparation
    # ------------------------------------------------------------------
    def _dp_selected_experiments(self) -> List[object]:
        return [self] if getattr(self, "data", None) is not None else []

    def _dp_prepare_experiment_payload(self, view, input_root: Path, index: int) -> dict:
        data = view.data
        layer_index = int(view.current_layer)
        layer_label = data.layer_label(layer_index)
        experiment_id = f"experiment_{index:03d}_{uuid.uuid4().hex[:8]}"
        exp_dir = input_root / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        mz_path = exp_dir / "mz_axis.npy"
        raw_total_path = exp_dir / "raw_total_spectrum.npy"
        displayed_total_path = exp_dir / "displayed_total_spectrum.npy"
        tic_path = exp_dir / "tic_image.npy"
        np.save(mz_path, np.asarray(data.mz, dtype=np.float64), allow_pickle=False)
        np.save(
            raw_total_path, np.asarray(data.total_spectrum(layer_index), dtype=np.float64),
            allow_pickle=False,
        )
        np.save(
            displayed_total_path, np.asarray(view._current_total_spectrum(), dtype=np.float64),
            allow_pickle=False,
        )
        np.save(
            tic_path, np.asarray(data.tic_image(layer_index), dtype=np.float32),
            allow_pickle=False,
        )

        parts = []
        for part in data.parts_by_layer.get(layer_label, []):
            parts.append({
                "dataset_path": str(part.path),
                "start_col": int(part.start_col),
                "stop_col": int(part.stop_col),
            })
        payload = {
            "experiment_id": experiment_id,
            "name": os.path.basename(view.current_file) or f"Experiment {index}",
            "source_path": os.path.abspath(view.current_file),
            "representation": str(data.representation),
            "kind": str(data.kind),
            "storage_layout": str(data.storage_layout),
            "layer_index": layer_index,
            "layer_label": str(layer_label),
            "xpixels": int(data.xpixels),
            "ypixels": int(data.ypixels),
            "n_pixels": int(data.n_pixels),
            "n_features": int(data.mz.size),
            "image_width_um": data.image_width_um,
            "image_height_um": data.image_height_um,
            "pixel_size_x_um": data.pixel_size_x_um,
            "pixel_size_y_um": data.pixel_size_y_um,
            "viewer_normalization": str(view.normalization_var.get()),
            "intensity_parts": parts,
            "mz_axis_file": str(mz_path),
            "raw_total_spectrum_file": str(raw_total_path),
            "displayed_total_spectrum_file": str(displayed_total_path),
            "tic_image_file": str(tic_path),
            "metadata": _jsonable(dict(data.metadata)),
        }
        self._dp_run_view_by_id[experiment_id] = view
        self._dp_run_payload_by_id[experiment_id] = payload
        return payload

    # ------------------------------------------------------------------
    # Subprocess lifecycle and stdio protocol
    # ------------------------------------------------------------------
    def start_external_analysis(self):
        if self._dp_process is not None:
            messagebox.showinfo(
                APP_TITLE, "An external analysis is already running.", parent=self
            )
            return
        if getattr(self, "data", None) is None:
            messagebox.showinfo(
                APP_TITLE, "Open an experiment before starting data processing.", parent=self
            )
            return
        descriptor = self._dp_selected_processor
        if not descriptor:
            messagebox.showinfo(APP_TITLE, "Select a processing code first.", parent=self)
            return
        try:
            parameters = self._dp_parameter_values()
            interpreter = self._dp_processor_interpreter(descriptor)
            requirements = self._dp_processor_requirements(descriptor)
        except ValueError as exc:
            messagebox.showerror(APP_TITLE, str(exc), parent=self)
            return

        processor_name = str(descriptor.get("name", "processor"))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = _external_run_root() / (
            f"{timestamp}_{_safe_name(processor_name)}_{uuid.uuid4().hex[:8]}"
        )
        input_dir = run_dir / "input"
        output_dir = run_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._dp_run_view_by_id = {}
        self._dp_run_payload_by_id = {}
        self._dp_array_cache = {}
        try:
            experiments = [self._dp_prepare_experiment_payload(self, input_dir, 1)]
        except Exception as exc:
            messagebox.showerror(
                APP_TITLE,
                f"Could not prepare the current experiment data:\n\n{exc}",
                parent=self,
            )
            return

        request = {
            "protocol_version": EXTERNAL_PROTOCOL_VERSION,
            "request_id": uuid.uuid4().hex,
            "viewer": {"name": APP_NAME, "version": APP_VERSION},
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_directory": str(run_dir),
            "output_directory": str(output_dir),
            "parameters": parameters,
            "experiments": experiments,
        }
        request_path = run_dir / "request.json"
        with request_path.open("w", encoding="utf-8") as handle:
            json.dump(request, handle, indent=2, ensure_ascii=False)
        self._dp_request_path = str(request_path)
        self._dp_request_sent = False
        self._dp_cancelled = False
        self._dp_had_result = False

        script = str(descriptor["_script_path"])
        command = [interpreter, script, "--stdio"]
        if requirements is not None:
            program = Path(__file__).with_name("external_environment.py")
            cache = Path(__file__).resolve().parents[1] / ".cache" / "external-environments"
            command = [sys.executable, str(program), script, str(requirements), interpreter, str(cache)]
        self._dp_log_message(f"Starting {processor_name}")
        self._dp_log_message(f"Interpreter: {interpreter}")
        self._dp_log_message(f"Run folder: {run_dir}")
        try:
            process_options = {}
            if os.name == "nt":
                process_options["creationflags"] = getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
            else:
                process_options["start_new_session"] = True
            process = subprocess.Popen(
                command,
                cwd=str(descriptor["_processor_dir"]),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=_external_process_environment(),
                **process_options,
            )
        except Exception as exc:
            messagebox.showerror(
                APP_TITLE, f"Could not start the processing code:\n\n{exc}", parent=self
            )
            return
        self._dp_process = process
        self.dp_analyze_button.configure(state=tk.DISABLED)
        self.dp_stop_button.configure(state=tk.NORMAL)
        self.dp_progress.configure(mode="indeterminate")
        self.dp_progress.start(12)
        self.dp_status_var.set("Processing code is starting…")
        self._dp_reader_thread = threading.Thread(
            target=self._dp_read_process_output,
            args=(process, str(request_path)),
            name="external-processing-reader",
            daemon=True,
        )
        self._dp_reader_thread.start()
        if self._dp_ready_timeout_after is not None:
            try:
                self.after_cancel(self._dp_ready_timeout_after)
            except Exception:
                pass
        self._dp_ready_timeout_after = (
            self.after(45000, self._dp_ready_timeout) if requirements is None else None
        )
        self._dp_ensure_queue_polling()

    def _dp_processor_interpreter(self, descriptor: dict) -> str:
        processor_dir = Path(descriptor["_processor_dir"])
        configured = str(descriptor.get("python_executable", "")).strip()
        candidates: List[Path] = []
        if configured:
            value = Path(configured).expanduser()
            candidate = value if value.is_absolute() else processor_dir / value
            if not candidate.is_file():
                raise ValueError(f"The processor's configured Python was not found: {candidate}")
            return str(candidate.absolute())
        candidates.extend([
            processor_dir / ".venv" / "bin" / "python",
            processor_dir / ".venv" / "Scripts" / "python.exe",
            processor_dir / "venv" / "bin" / "python",
            processor_dir / "venv" / "Scripts" / "python.exe",
        ])
        for candidate in candidates:
            if candidate.is_file():
                # Resolving a Linux venv's symlink drops its pyvenv.cfg.
                return str(candidate.absolute())
        return sys.executable

    @staticmethod
    def _dp_processor_requirements(descriptor: dict) -> Optional[Path]:
        setting = descriptor.get("requirements_file")
        if setting is False:
            return None
        configured = str(setting or "").strip()
        path = Path(descriptor["_processor_dir"]) / (configured or "requirements.txt")
        if path.is_file():
            return path.resolve()
        if configured:
            raise ValueError(f"The processor's requirements file was not found: {path}")
        return None

    def _dp_read_process_output(self, process: subprocess.Popen, request_path: str):
        try:
            stream = process.stdout
            if stream is None:
                raise RuntimeError("processing code did not expose stdout")
            for raw in stream:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    self._dp_queue.put(("external_log", line))
                    continue
                if not isinstance(event, dict):
                    self._dp_queue.put(("external_log", line))
                    continue
                self._dp_queue.put(("external_event", event))
                if (
                    event.get("event") == "status"
                    and str(event.get("state", "")).lower() == "ready"
                    and not self._dp_request_sent
                    and not self._dp_cancelled
                ):
                    try:
                        if process.stdin is None:
                            raise RuntimeError("processing code did not expose stdin")
                        command = {"command": "analyze", "request_path": request_path}
                        process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
                        process.stdin.flush()
                        self._dp_request_sent = True
                    except Exception as exc:
                        self._dp_queue.put((
                            "external_event",
                            {"event": "error", "message": f"Could not send the request: {exc}"},
                        ))
                        try:
                            process.terminate()
                        except Exception:
                            pass
                        break
        except Exception as exc:
            self._dp_queue.put((
                "external_event", {"event": "error", "message": str(exc)}
            ))
        finally:
            try:
                return_code = process.wait(timeout=5)
            except Exception:
                return_code = process.poll()
            self._dp_queue.put(("process_exit", {"returncode": return_code}))

    def _dp_ready_timeout(self):
        self._dp_ready_timeout_after = None
        if (
            self._dp_process is not None
            and self._dp_process.poll() is None
            and not self._dp_request_sent
        ):
            self._dp_log_message(
                "The processing code did not report ready status within 45 seconds."
            )
            self.dp_status_var.set("Processing code did not become ready.")
            self.stop_external_analysis()

    def stop_external_analysis(self):
        process = self._dp_process
        if process is None or process.poll() is not None:
            return
        self._dp_cancelled = True
        self.dp_status_var.set("Stopping external analysis…")
        self._dp_log_message("Stop requested; terminating the external process.")
        try:
            self._dp_terminate_process(process)
        except Exception as exc:
            self._dp_log_message(f"Could not terminate process: {exc}")
        self.after(2000, lambda proc=process: self._dp_kill_if_running(proc))

    @staticmethod
    def _dp_terminate_process(process: subprocess.Popen):
        if process.poll() is not None:
            return
        if os.name == "nt":
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if completed.returncode == 0:
                return
        if os.name != "nt":
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                return
            except Exception:
                pass
        process.terminate()

    @staticmethod
    def _dp_kill_if_running(process: subprocess.Popen):
        try:
            if process.poll() is not None:
                return
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    return
                except Exception:
                    pass
            else:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                    return
                except Exception:
                    pass
            process.kill()
        except Exception:
            pass

    def _stop_external_processing_for_shutdown(self):
        for after_id in (
            getattr(self, "_dp_poll_after", None),
            getattr(self, "_dp_ready_timeout_after", None),
            getattr(self, "_dp_plot_after", None),
        ):
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except Exception:
                    pass
        process = getattr(self, "_dp_process", None)
        if process is not None and process.poll() is None:
            try:
                self._dp_terminate_process(process)
                process.wait(timeout=1.0)
            except Exception:
                self._dp_kill_if_running(process)

    # ------------------------------------------------------------------
    # Thread-to-Tk event handling
    # ------------------------------------------------------------------
    def _dp_ensure_queue_polling(self):
        if self._dp_poll_after is None:
            try:
                self._dp_poll_after = self.after(100, self._dp_poll_queue)
            except Exception:
                self._dp_poll_after = None

    def _dp_poll_queue(self):
        self._dp_poll_after = None
        try:
            while True:
                kind, payload = self._dp_queue.get_nowait()
                if kind == "scan_complete":
                    self._dp_apply_scan_results(payload)
                elif kind == "external_log":
                    self._dp_log_message(str(payload))
                elif kind == "external_event":
                    self._dp_handle_external_event(payload)
                elif kind == "process_exit":
                    self._dp_handle_process_exit(payload)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        if self._dp_scan_active or self._dp_process is not None or not self._dp_queue.empty():
            self._dp_ensure_queue_polling()

    def _dp_handle_external_event(self, event: dict):
        kind = str(event.get("event", "log")).lower()
        if kind == "processor_launch":
            self.dp_status_var.set("Processing code is starting…")
            self._dp_ready_timeout_after = self.after(45000, self._dp_ready_timeout)
        elif kind == "status":
            state = str(event.get("state", "")).lower()
            message = str(event.get("message", state or "Status update"))
            self.dp_status_var.set(message)
            self._dp_log_message(f"[{state or 'status'}] {message}")
            if state == "ready" and self._dp_ready_timeout_after is not None:
                try:
                    self.after_cancel(self._dp_ready_timeout_after)
                except Exception:
                    pass
                self._dp_ready_timeout_after = None
            progress = event.get("progress")
            if progress is not None:
                self._dp_set_progress(progress)
            elif state in {"processing", "loading", "receiving", "saving"}:
                if str(self.dp_progress.cget("mode")) != "indeterminate":
                    self.dp_progress.configure(mode="indeterminate")
                    self.dp_progress.start(12)
            if state in {"done", "complete"}:
                self._dp_set_progress(1.0)
            elif state in {"error", "failed"}:
                self.dp_progress.stop()
        elif kind == "progress":
            self._dp_set_progress(event.get("progress", event.get("value", 0.0)))
            message = str(event.get("message", "")).strip()
            if message:
                self.dp_status_var.set(message)
        elif kind == "result":
            manifest_path = event.get("manifest_path") or event.get("path")
            if manifest_path:
                self._dp_load_result_manifest(str(manifest_path))
                self._dp_had_result = True
        elif kind == "error":
            message = str(event.get("message", "External processing failed."))
            details = str(event.get("details", "")).strip()
            self.dp_status_var.set(message)
            self._dp_log_message("ERROR: " + message)
            if details:
                self._dp_log_message(details)
        elif kind == "log":
            self._dp_log_message(str(event.get("message", "")))
        else:
            self._dp_log_message(json.dumps(event, ensure_ascii=False))

    def _dp_set_progress(self, value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if number <= 1.0:
            number *= 100.0
        number = min(100.0, max(0.0, number))
        self.dp_progress.stop()
        self.dp_progress.configure(mode="determinate")
        self.dp_progress_var.set(number)

    def _dp_handle_process_exit(self, payload: dict):
        code = payload.get("returncode")
        cancelled = self._dp_cancelled
        self.dp_progress.stop()
        self.dp_analyze_button.configure(state=tk.NORMAL)
        self.dp_stop_button.configure(state=tk.DISABLED)
        if self._dp_ready_timeout_after is not None:
            try:
                self.after_cancel(self._dp_ready_timeout_after)
            except Exception:
                pass
            self._dp_ready_timeout_after = None
        if cancelled:
            self.dp_status_var.set("External analysis was stopped.")
            self._dp_log_message("External process stopped.")
            self.dp_progress_var.set(0.0)
        elif code == 0 and self._dp_had_result:
            self.dp_status_var.set(
                "Data processing is done; select returned results to overlay them."
            )
            self.dp_progress_var.set(100.0)
        elif code == 0:
            self.dp_status_var.set(
                "Processing code exited without returning a result manifest."
            )
            self._dp_log_message(
                "The process exited normally but did not emit a result event."
            )
        else:
            self.dp_status_var.set(f"External processing failed (exit code {code}).")
            self._dp_log_message(f"External process exited with code {code}.")
        self._dp_process = None
        self._dp_reader_thread = None
        self._dp_request_sent = False
        self._dp_cancelled = False

    def _dp_log_message(self, message: str):
        if not hasattr(self, "dp_log"):
            return
        try:
            self.dp_log.configure(state=tk.NORMAL)
            timestamp = time.strftime("%H:%M:%S")
            self.dp_log.insert(tk.END, f"{timestamp}  {message}\n")
            self.dp_log.see(tk.END)
            self.dp_log.configure(state=tk.DISABLED)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # Result manifest, selection, and overlays in the main viewer
    # ------------------------------------------------------------------
    def _dp_load_result_manifest(self, manifest_path: str):
        path = Path(manifest_path).expanduser()
        if not path.is_absolute():
            request_dir = Path(self._dp_request_path).parent if self._dp_request_path else Path.cwd()
            path = request_dir / path
        path = path.resolve()
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if not isinstance(manifest, dict):
                raise ValueError("result manifest must be a JSON object")
            experiments = manifest.get("experiments", [])
            if not isinstance(experiments, list):
                raise ValueError("result manifest 'experiments' must be a list")
        except Exception as exc:
            self._dp_log_message(f"Could not load result manifest {path}: {exc}")
            self.dp_status_var.set(
                "The processing code returned an invalid result manifest."
            )
            return

        self._dp_result_manifest = manifest
        self._dp_result_manifest_path = path
        self._dp_result_base_dir = path.parent
        self._dp_result_experiments = [
            item for item in experiments if isinstance(item, dict)
        ]
        self._dp_array_cache = {}

        run_ids = set(self._dp_run_payload_by_id)
        current_source = os.path.abspath(getattr(self, "current_file", ""))
        selected = None
        for item in self._dp_result_experiments:
            if str(item.get("experiment_id", "")) in run_ids:
                selected = item
                break
        if selected is None and current_source:
            for item in self._dp_result_experiments:
                source = os.path.abspath(str(item.get("source_path", "")))
                if source == current_source:
                    selected = item
                    break
        if selected is None and self._dp_result_experiments:
            selected = self._dp_result_experiments[0]
        self._dp_result_experiment = selected

        self._dp_result_images = [
            item for item in (selected or {}).get("images", []) if isinstance(item, dict)
        ]
        self._dp_result_spectra = [
            item for item in (selected or {}).get("spectra", []) if isinstance(item, dict)
        ]
        artifacts = manifest.get("artifacts", [])
        self._dp_result_artifacts = [
            item if isinstance(item, dict) else {"label": str(item), "path": str(item)}
            for item in artifacts
        ]
        for item in (selected or {}).get("artifacts", []):
            if isinstance(item, dict):
                self._dp_result_artifacts.append(item)
            else:
                self._dp_result_artifacts.append({"label": str(item), "path": str(item)})

        self.dp_image_result_list.delete(0, tk.END)
        for index, item in enumerate(self._dp_result_images):
            self.dp_image_result_list.insert(
                tk.END,
                str(item.get("label") or item.get("name") or f"Image {index + 1}"),
            )
        self.dp_spectrum_result_list.delete(0, tk.END)
        for index, item in enumerate(self._dp_result_spectra):
            self.dp_spectrum_result_list.insert(
                tk.END,
                str(item.get("label") or item.get("name") or f"Spectrum {index + 1}"),
            )
        self.dp_artifact_result_list.delete(0, tk.END)
        for index, item in enumerate(self._dp_result_artifacts):
            self.dp_artifact_result_list.insert(
                tk.END,
                str(item.get("label") or item.get("name") or item.get("path") or f"File {index + 1}"),
            )
        if self._dp_result_images:
            self.dp_image_result_list.selection_set(0)
        if self._dp_result_spectra:
            self.dp_spectrum_result_list.selection_set(0)

        summary = str(manifest.get("summary", "")).strip()
        processor = manifest.get("processor", {}) if isinstance(manifest.get("processor"), dict) else {}
        processor_name = str(processor.get("name", "External processor"))
        experiment_name = str((selected or {}).get("name", "")).strip()
        fallback = f"Results returned by {processor_name}."
        if experiment_name:
            fallback += f"\nExperiment: {experiment_name}"
        self.dp_result_summary_var.set(summary or fallback)
        self.dp_save_results_button.configure(state=tk.NORMAL)
        self._dp_log_message(f"Loaded result manifest: {path}")
        if hasattr(self,'main_show_results_var'):self.main_show_results_var.set(False)
        self._dp_draw_result_plots()

    def _dp_current_result_experiment(self) -> Optional[dict]:
        return self._dp_result_experiment

    def _dp_result_selection_changed(self, _event=None):
        self._dp_schedule_result_redraw()

    def _dp_schedule_result_redraw(self):
        if hasattr(self,'main_show_results_var'):self.main_show_results_var.set(False)
        if self._dp_plot_after is not None:
            try:
                self.after_cancel(self._dp_plot_after)
            except Exception:
                pass
        self._dp_plot_after = self.after(80, self._dp_draw_result_plots)

    def _dp_draw_result_plots(self):
        """Compatibility name: redraw overlays in the main viewer canvases."""
        self._dp_plot_after = None
        self._dp_refresh_image_overlay()
        self._dp_refresh_spectrum_overlay()

    def _dp_load_array(self, value: object) -> Optional[np.ndarray]:
        if self._dp_result_base_dir is None:
            return None
        path = _resolve_result_path(self._dp_result_base_dir, value)
        if path is None:
            return None
        key = str(path)
        if key not in self._dp_array_cache:
            self._dp_array_cache[key] = np.load(path, allow_pickle=False)
        return np.asarray(self._dp_array_cache[key])

    def _dp_input_payload_for_result(self, result_experiment: dict) -> Optional[dict]:
        experiment_id = str(result_experiment.get("experiment_id", ""))
        if experiment_id in self._dp_run_payload_by_id:
            return self._dp_run_payload_by_id[experiment_id]
        source = os.path.abspath(str(result_experiment.get("source_path", "")))
        for payload in self._dp_run_payload_by_id.values():
            if source and os.path.abspath(str(payload.get("source_path", ""))) == source:
                return payload
        return None

    @staticmethod
    def _dp_robust_limits(array: np.ndarray) -> Tuple[float, float]:
        arr = np.asarray(array, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return 0.0, 1.0
        lo, hi = np.nanpercentile(finite, [2.0, 98.0])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.nanmin(finite))
            hi = float(np.nanmax(finite))
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + max(1e-12, abs(lo) * 1e-9)
        return float(lo), float(hi)

    def _dp_ensure_image_overlay_artists(self, count: int):
        while len(self._dp_image_overlay_artists) < count:
            artist = self.ax_img.imshow(
                np.zeros((2, 2), dtype=float),
                origin="upper", interpolation="nearest", aspect="equal",
                visible=False, zorder=2.5,
            )
            self._dp_image_overlay_artists.append(artist)

    def _dp_clear_cluster_legend(self):
        if self._dp_cluster_legend is not None:
            self._dp_cluster_legend.remove()
            self._dp_cluster_legend = None

    @staticmethod
    def _dp_set_cluster_colours(artist, item, array):
        valid = np.isfinite(array) & (array > 0)
        if item.get("kind") == "cluster_image":
            values = np.unique(array[valid])
            if np.any(values != np.floor(values)):
                raise ValueError("cluster images require integer labels")
            visible_ids = values.astype(int).tolist()
        else:
            visible_ids = [item["cluster_id"]] if valid.any() else []

        cluster_ids = item.get("cluster_ids", visible_ids)
        if (not isinstance(cluster_ids, list)
                or any(type(value) is not int or value < 1 for value in cluster_ids)
                or len(set(cluster_ids)) != len(cluster_ids)
                or not set(visible_ids).issubset(cluster_ids)):
            raise ValueError("invalid cluster IDs in the result image")
        if not visible_ids:
            artist.set_data(np.ma.masked_all(array.shape))
            return {}

        cluster_ids = sorted(cluster_ids)
        cmap, norm, _ = cluster_colours(len(cluster_ids))
        indices = np.zeros(array.shape, dtype=int)
        values = array[valid] if item.get("kind") == "cluster_image" else item["cluster_id"]
        indices[valid] = np.searchsorted(cluster_ids, values) + 1
        artist.set_data(np.ma.array(indices, mask=~valid))
        artist.set_cmap(cmap)
        artist.set_norm(norm)
        return {cluster: tuple(cmap(norm(cluster_ids.index(cluster) + 1))) for cluster in visible_ids}

    def _dp_refresh_image_overlay(self):
        if not hasattr(self, "ax_img"):
            return
        self._dp_clear_cluster_legend()
        if getattr(self,'_main_refresh_image_overlay',lambda:False)():return
        selected = [
            index for index in self.dp_image_result_list.curselection()
            if 0 <= index < len(self._dp_result_images)
        ] if hasattr(self, "dp_image_result_list") else []
        enabled = bool(
            selected
            and hasattr(self, "dp_overlay_image_results_var")
            and self.dp_overlay_image_results_var.get()
            and getattr(self, "data", None) is not None
        )
        self._dp_ensure_image_overlay_artists(len(selected))
        for artist in self._dp_image_overlay_artists:
            artist.set_visible(False)
        if not enabled:
            if hasattr(self, "img_canvas"):
                self.img_canvas.draw_idle()
            return

        alpha = float(self.dp_image_alpha_var.get())
        shown_count = 0
        cluster_swatches = {}
        for result_index in selected:
            item = self._dp_result_images[result_index]
            try:
                array = self._dp_load_array(
                    item.get("data_file") or item.get("array_file") or item.get("path")
                )
                if array is None:
                    continue
                array = np.squeeze(np.asarray(array, dtype=float))
                if array.ndim != 2:
                    raise ValueError(f"expected a 2-D image, got shape {array.shape}")
                expected_shape = (int(self.data.ypixels), int(self.data.xpixels))
                if array.shape != expected_shape:
                    raise ValueError(
                        f"image shape {array.shape} does not match experiment {expected_shape}"
                    )
                artist = self._dp_image_overlay_artists[shown_count]
                artist.set_extent((
                    -0.5, array.shape[1] - 0.5,
                    array.shape[0] - 0.5, -0.5,
                ))
                if item.get("kind") == "cluster_image" or (
                    item.get("kind") == "cluster_mask" and "cluster_id" in item
                ):
                    colours = self._dp_set_cluster_colours(artist, item, array)
                    for cluster, colour in colours.items():
                        cluster_swatches[cluster, colour] = Patch(facecolor=colour)
                else:
                    artist.set_data(np.ma.masked_invalid(array))
                    cmap_name = str(item.get("cmap", "viridis"))
                    artist.set_cmap(cmap_name if cmap_name in colormaps else "viridis")
                    artist.set_norm(Normalize(*self._dp_robust_limits(array)))
                artist.set_alpha(alpha)
                artist.set_visible(True)
                shown_count += 1
            except Exception as exc:
                self._dp_log_message(f"Could not overlay result image: {exc}")
        for artist in self._dp_image_overlay_artists[shown_count:]:
            artist.set_visible(False)
        if cluster_swatches and alpha > 0:
            keys = sorted(cluster_swatches)
            legend = Legend(
                self.ax_img, [cluster_swatches[key] for key in keys],
                [str(cluster) for cluster, _ in keys], title="Cluster",
                loc="upper right", ncols=max(1, (len(keys) + 9) // 10),
                fontsize=8, title_fontsize=8, framealpha=0.9,
                facecolor=self.ax_img.get_facecolor(), labelcolor=self.ax_img.title.get_color(),
            )
            legend.get_title().set_color(self.ax_img.title.get_color())
            self.ax_img.add_artist(legend)
            self._dp_cluster_legend = legend
        self.img_canvas.draw_idle()

    def _dp_spectrum_xy(self, item: dict, payload: Optional[dict]) -> Tuple[np.ndarray, np.ndarray]:
        y = self._dp_load_array(
            item.get("intensity_file") or item.get("y_file")
            or item.get("data_file") or item.get("path")
        )
        if y is None and isinstance(item.get("intensity"), (list,np.ndarray)):
            y = np.asarray(item["intensity"], dtype=float)
        x = self._dp_load_array(item.get("mz_file") or item.get("x_file"))
        if x is None and isinstance(item.get("mz"), (list,np.ndarray)):
            x = np.asarray(item["mz"], dtype=float)
        if x is None and payload:
            x = np.load(payload["mz_axis_file"], allow_pickle=False)
        if x is None or y is None:
            raise ValueError("spectrum result requires m/z and intensity arrays")
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.size != y.size:
            raise ValueError(
                f"m/z and intensity lengths differ ({x.size} vs {y.size})"
            )
        return x, y

    def _dp_clear_spectrum_overlay_artists(self):
        self._dp_plotted_spectra=[]
        if hasattr(self,'_hide_processing_hover'):self._hide_processing_hover()
        for artist in self._dp_spectrum_overlay_lines:
            try:
                artist.remove()
            except Exception:
                pass
        for artist in self._dp_spectrum_overlay_sticks:
            try:
                artist.remove()
            except Exception:
                pass
        self._dp_spectrum_overlay_lines = []
        self._dp_spectrum_overlay_sticks = []

    def _dp_refresh_spectrum_overlay(self):
        if not hasattr(self, "ax_roi_results"):
            return
        self._dp_clear_spectrum_overlay_artists()
        main_active=getattr(self,'_main_display_active',lambda:False)()
        main_items=self._main_spectrum_items() if main_active else []
        selected = [
            index for index in self.dp_spectrum_result_list.curselection()
            if 0 <= index < len(self._dp_result_spectra)
        ] if hasattr(self, "dp_spectrum_result_list") else []
        enabled = bool(
            selected
            and hasattr(self, "dp_overlay_spectrum_results_var")
            and self.dp_overlay_spectrum_results_var.get()
            and getattr(self, "data", None) is not None
        )
        if main_active:
            selected=list(range(len(main_items)));enabled=bool(selected)
        axis = self.ax_roi_results
        self.ax_roi.set_title('ROI spectra / processing results' if main_active else 'ROI spectra')
        if not enabled:
            axis.set_visible(False)
            self.spec_fig.subplots_adjust(right=.94)
            self._dp_update_roi_empty_text()
            if hasattr(self, "spec_canvas"):
                self.spec_canvas.draw_idle()
            return

        result_exp = self._dp_current_result_experiment()
        payload = self._dp_input_payload_for_result(result_exp) if result_exp else None
        palette = colormaps["tab10"]
        plotted_values: List[np.ndarray] = []
        for display_index, result_index in enumerate(selected):
            item = main_items[result_index] if main_active else self._dp_result_spectra[result_index]
            try:
                x, y = self._dp_spectrum_xy(item, payload)
                label = str(
                    item.get("label") or item.get("name")
                    or f"Result spectrum {result_index + 1}"
                )
                color = item.get('color',palette(display_index % 10))
                representation = str(
                    item.get("representation")
                    or getattr(self.data, "representation", "continuous")
                ).lower()
                if representation == "centroid":
                    sticks = LineCollection(
                        _stick_segments(x, y),
                        linewidths=self._centroid_line_width(),
                        colors=[color], zorder=3, label=label,
                    )
                    axis.add_collection(sticks)
                    self._dp_spectrum_overlay_sticks.append(sticks)
                else:
                    line, = axis.plot(
                        x, y, linewidth=0.9, color=color,
                        alpha=0.95, label=label, zorder=3,
                    )
                    self._dp_spectrum_overlay_lines.append(line)
                finite=np.isfinite(x)&np.isfinite(y)
                order=np.argsort(x[finite],kind='stable')
                self._dp_plotted_spectra.append(dict(x=x[finite][order],y=y[finite][order],label=label,color=color))
                visible=(x>=min(self.ax_roi.get_xlim())) & (x<=max(self.ax_roi.get_xlim()))
                plotted_values.append(y[visible] if main_active else y)
            except Exception as exc:
                self._dp_log_message(f"Could not overlay result spectrum: {exc}")

        if not plotted_values:
            axis.set_visible(False)
            self._dp_update_roi_empty_text()
            self.spec_canvas.draw_idle()
            return

        finite_parts = [
            values[np.isfinite(values)] for values in plotted_values
            if np.any(np.isfinite(values))
        ]
        if finite_parts:
            values = np.concatenate(finite_parts)
            low = float(np.min(values))
            high = float(np.max(values))
            if low >= 0:
                low = 0.0
            if high <= 0:
                high = 0.0
            span = high - low
            if span <= 0:
                span = max(abs(high), abs(low), 1.0)
            pad = span * 0.06
            axis.set_ylim(low - pad, high + pad)
        else:axis.set_ylim(0,1)
        axis.set_yscale("linear")
        axis.set_ylabel('Cluster centre (preprocessed)' if main_active and self._main_metadata['method']=='k-means'
                        else 'Loading / factor' if main_active else "Processing-result amplitude")
        axis.set_visible(True)
        self.spec_fig.subplots_adjust(right=.84)
        from matplotlib.ticker import FuncFormatter
        from .spectrum_limits import intensity_tick
        axis.yaxis.set_major_formatter(FuncFormatter(intensity_tick))
        axis.yaxis.labelpad=1
        axis.grid(False)
        axis.legend(loc="upper right", fontsize=8, frameon=False)
        self._dp_update_roi_empty_text()
        self.apply_data_processing_theme(draw=False)
        if hasattr(self,'_fit_spectrum_y_labels'):self._fit_spectrum_y_labels()
        self.spec_canvas.draw_idle()

    def _dp_update_roi_empty_text(self):
        if not hasattr(self, "empty_roi_text"):
            return
        external_visible = bool(
            hasattr(self, "ax_roi_results") and self.ax_roi_results.get_visible()
        )
        roi_visible = any(
            line.get_visible() for line in getattr(self, "roi_lines", [])
        ) or any(
            sticks.get_visible() for sticks in getattr(self, "roi_stick_collections", [])
        ) or bool(
            getattr(self, "difference_line", None) is not None
            and self.difference_line.get_visible()
        ) or bool(
            getattr(self, "difference_sticks", None) is not None
            and self.difference_sticks.get_visible()
        )
        self.empty_roi_text.set_visible(not external_visible and not roi_visible)

    def _dp_reset_results_for_new_experiment(self):
        self._dp_clear_cluster_legend()
        self._dp_result_manifest = None
        self._dp_result_manifest_path = None
        self._dp_result_base_dir = None
        self._dp_result_experiments = []
        self._dp_result_experiment = None
        self._dp_result_images = []
        self._dp_result_spectra = []
        self._dp_result_artifacts = []
        self._dp_array_cache = {}
        if hasattr(self, "dp_image_result_list"):
            self.dp_image_result_list.delete(0, tk.END)
            self.dp_spectrum_result_list.delete(0, tk.END)
            self.dp_artifact_result_list.delete(0, tk.END)
            self.dp_result_summary_var.set("No external results loaded.")
            self.dp_save_results_button.configure(state=tk.DISABLED)
        for artist in self._dp_image_overlay_artists:
            artist.set_visible(False)
        self._dp_clear_spectrum_overlay_artists()
        if hasattr(self, "ax_roi_results"):
            self.ax_roi_results.set_visible(False)
        self._dp_update_current_experiment_label()
        self._dp_update_roi_empty_text()
        if hasattr(self, "img_canvas"):
            self.img_canvas.draw_idle()
        if hasattr(self, "spec_canvas"):
            self.spec_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Result export
    # ------------------------------------------------------------------
    def save_external_results(self):
        if self._dp_result_manifest is None or self._dp_result_base_dir is None:
            messagebox.showinfo(APP_TITLE, "There are no processing results to save.", parent=self)
            return
        processor = self._dp_result_manifest.get("processor", {})
        processor_name = str(processor.get("name", "processing")) if isinstance(processor, dict) else "processing"
        experiment_name = Path(getattr(self, "current_file", "experiment")).stem or "experiment"
        initial = f"{_safe_name(experiment_name)}_{_safe_name(processor_name)}_results.zip"
        try:
            folder = _external_run_root()
        except OSError as exc:
            messagebox.showerror(APP_TITLE, f"Could not open the results folder:\n\n{exc}", parent=self)
            return
        target = filedialog.asksaveasfilename(
            parent=self,
            title="Save data-processing results",
            initialdir=str(folder),
            defaultextension=".zip",
            initialfile=initial,
            filetypes=[("ZIP archives", "*.zip"), ("All files", "*.*")],
        )
        if not target:
            return
        try:
            import csv
            import io
            import zipfile

            target_path = Path(target)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                # Preserve every processor-produced file, including models and logs.
                for file_path in sorted(self._dp_result_base_dir.rglob("*")):
                    if file_path.is_file():
                        relative = file_path.relative_to(self._dp_result_base_dir)
                        archive.write(file_path, str(Path("processor_output") / relative))
                request_path = Path(self._dp_request_path) if self._dp_request_path else None
                if request_path is not None and request_path.is_file():
                    archive.write(request_path, "request.json")

                # Also provide immediately usable CSV spectra, regardless of the
                # processor's native array format.
                result_exp = self._dp_current_result_experiment()
                payload = self._dp_input_payload_for_result(result_exp) if result_exp else None
                for index, item in enumerate(self._dp_result_spectra, start=1):
                    x, y = self._dp_spectrum_xy(item, payload)
                    label = str(item.get("label") or item.get("name") or f"spectrum_{index}")
                    buffer = io.StringIO()
                    writer = csv.writer(buffer, lineterminator="\n")
                    writer.writerow(["m/z", "intensity"])
                    writer.writerows(zip(x.tolist(), y.tolist()))
                    filename = f"{index:03d}_{_safe_name(label, 'spectrum')}.csv"
                    archive.writestr(str(Path("spectra_csv") / filename), buffer.getvalue())

                export_summary = {
                    "viewer": {"name": APP_NAME, "version": APP_VERSION},
                    "exported_at": datetime.now().isoformat(timespec="seconds"),
                    "source_experiment": getattr(self, "current_file", ""),
                    "result_manifest": self._dp_result_manifest,
                }
                archive.writestr(
                    "viewer_export_summary.json",
                    json.dumps(export_summary, indent=2, ensure_ascii=False),
                )
            self.dp_status_var.set(f"Saved processing results: {target_path}")
            self._dp_log_message(f"Saved result archive: {target_path}")
            messagebox.showinfo(
                APP_TITLE, f"Processing results were saved to:\n\n{target_path}", parent=self
            )
        except Exception as exc:
            messagebox.showerror(
                APP_TITLE, f"Could not save processing results:\n\n{exc}", parent=self
            )

    # ------------------------------------------------------------------
    # Theme integration
    # ------------------------------------------------------------------
    def apply_data_processing_theme(self, draw: bool = True):
        if not hasattr(self, "dp_panel_canvas"):
            return
        dark = bool(self.dark_mode_var.get()) if hasattr(self, "dark_mode_var") else False
        palette = theme_palette(dark)
        try:
            self.dp_panel_canvas.configure(background=palette["bg"])
            self.dp_log.configure(
                background=palette["plot_bg"], foreground=palette["fg"],
                insertbackground=palette["fg"],
            )
        except tk.TclError:
            pass
        if hasattr(self, "ax_roi_results"):
            axis = self.ax_roi_results
            axis.set_facecolor("none")
            axis.tick_params(colors=palette["fg"])
            axis.yaxis.label.set_color(palette["fg"])
            axis.xaxis.label.set_color(palette["fg"])
            for spine in axis.spines.values():
                spine.set_color(palette["edge"])
            legend = axis.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(palette["plot_bg"])
                legend.get_frame().set_edgecolor(palette["edge"])
                for text in legend.get_texts():
                    text.set_color(palette["fg"])
        if draw and hasattr(self, "spec_canvas"):
            self.spec_canvas.draw_idle()
        if hasattr(self,'_fit_spectrum_y_labels'):self._fit_spectrum_y_labels()
