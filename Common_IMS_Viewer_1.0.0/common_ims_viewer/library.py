"""Workspace-level local spectral/compound library management and matching."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Dict, Iterable, List, Optional, Tuple

from .responsive import OutlineTreeview
from .constants import APP_TITLE
from .settings import settings_config_path


PROTON = 1.007276466621
NA_ION = 22.989218
K_ION = 38.963158
LI_ION = 7.015455
NH4_ION = 18.033823
AG_ION = 106.90455
CL_ION = 34.969402
OAC_ION = 59.013304
CH3 = 15.023475


def library_config_path() -> Path:
    return settings_config_path().with_name("libraries.json")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _guess_field(fields: Iterable[str], candidates: Iterable[str]) -> str:
    index = {_norm(f): f for f in fields if f}
    for cand in candidates:
        n = _norm(cand)
        if n in index:
            return index[n]
    # relaxed substring match, but only after exact normalized matches
    for cand in candidates:
        n = _norm(cand)
        for key, original in index.items():
            if n and (n in key or key in n):
                return original
    return ""


def _detect_delimiter(text: str) -> str:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;")
        return dialect.delimiter
    except Exception:
        first = next((line for line in text.splitlines() if line.strip()), "")
        return "\t" if first.count("\t") >= max(first.count(","), first.count(";")) else ("," if first.count(",") >= first.count(";") else ";")


def _inspect_tabular(path: Path) -> Tuple[List[str], int, str]:
    # Stream large database exports (for example SwissLipids TSV) instead of
    # reading the entire file into RAM merely to inspect its columns.
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        sample = fh.read(16384)
        delim = _detect_delimiter(sample)
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter=delim)
        fields = [str(x).strip() for x in (reader.fieldnames or []) if x]
        count = sum(1 for _ in reader)
    return fields, count, delim


def _inspect_json(path: Path) -> Tuple[List[str], int]:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(obj, dict):
        for key in ("records", "data", "results", "compounds", "lipids"):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            obj = [obj]
    if not isinstance(obj, list):
        return [], 0
    fields = []
    seen = set()
    for item in obj[:100]:
        if isinstance(item, dict):
            for k in item:
                if k not in seen:
                    seen.add(k); fields.append(str(k))
    return fields, sum(1 for x in obj if isinstance(x, dict))


def _parse_msp_records(path: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if not line.strip():
                if current:
                    records.append(current); current = {}
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                current[key.strip()] = value.strip()
        if current:
            records.append(current)
    return records


def _parse_sdf_records(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    out: List[Dict[str, str]] = []
    for block in text.split("$$$$"):
        if not block.strip():
            continue
        lines = block.splitlines()
        rec: Dict[str, str] = {}
        if lines:
            rec["Name"] = lines[0].strip()
        i = 0
        while i < len(lines):
            m = re.match(r">\s*<([^>]+)>", lines[i].strip())
            if m:
                key = m.group(1).strip(); vals = []; i += 1
                while i < len(lines) and lines[i].strip():
                    vals.append(lines[i].strip()); i += 1
                rec[key] = " ".join(vals)
            i += 1
        out.append(rec)
    return out


DATABASE_PRESETS = {
    "Generic": {},
    "LIPID MAPS download": {
        "database": "LIPID MAPS",
        "mass": ("exact_mass", "exact mass", "exactmass", "monoisotopic_mass", "monoisotopic mass"),
        "name": ("name", "common_name", "common name", "abbrev", "abbreviation"),
        "formula": ("formula", "molecular_formula", "molecular formula"),
        "id": ("lm_id", "lmid", "lm id", "lipid maps id"),
        "mass_type": "Neutral exact mass",
    },
    "SwissLipids": {
        "database": "SwissLipids",
        "mass": ("Exact Mass (neutral form)", "exact mass neutral form", "Mass (pH7.3)"),
        "name": ("Name", "Abbreviation*", "Synonyms*"),
        "formula": ("Formula (pH7.3)", "Formula"),
        "id": ("SwissLipids ID", "Lipid ID"),
        "mass_type": "Neutral exact mass",
    },
    "HMDB": {
        "database": "HMDB",
        "mass": ("MONISOTOPIC_MOLECULAR_WEIGHT", "monoisotopic molecular weight", "MONOISOTOPIC_MASS", "exact_mass", "exact mass"),
        "name": ("GENERIC_NAME", "NAME", "name"),
        "formula": ("CHEMICAL_FORMULA", "FORMULA", "formula"),
        "id": ("DATABASE_ID", "ACCESSION", "HMDB_ID", "id"),
        "mass_type": "Neutral exact mass",
    },
    "ChEBI": {
        "database": "ChEBI",
        "mass": ("Monoisotopic Mass", "MONOISOTOPIC MASS", "monoisotopic_mass", "mass"),
        "name": ("ChEBI Name", "NAME", "name"),
        "formula": ("Formula", "FORMULA", "formula"),
        "id": ("ChEBI ID", "CHEBI_ID", "CHEBI ACCESSION", "ID"),
        "mass_type": "Neutral exact mass",
    },
    "MassBank": {
        "database": "MassBank",
        "mass": ("PRECURSORMZ", "PrecursorMZ", "precursor_mz", "m/z", "mz"),
        "name": ("NAME", "Name", "name"),
        "formula": ("FORMULA", "Formula", "formula"),
        "id": ("ACCESSION", "DB#", "database_id", "id"),
        "mass_type": "m/z",
    },
}


def _detect_database_preset(path: Path, fields: Iterable[str], fmt: str) -> str:
    norm_fields = {_norm(f) for f in fields}
    name = path.name.lower()
    # LMSD is the LIPID MAPS Structure Database. Give explicit LMSD/LIPID MAPS
    # indicators precedence over overlapping SwissLipids-style columns.
    if "lmsd" in name or "lipidmaps" in name or "lmid" in norm_fields or "lipidmapsid" in norm_fields:
        return "LIPID MAPS download"
    if "swisslipid" in name or "swisslipidsid" in norm_fields:
        return "SwissLipids"
    if "hmdb" in name or "databaseid" in norm_fields and any("hmdb" in f for f in norm_fields):
        return "HMDB"
    if "chebi" in name or "chebiid" in norm_fields or "chebiaccession" in norm_fields:
        return "ChEBI"
    if fmt.upper() == "MSP" and ("precursormz" in norm_fields or "accession" in norm_fields):
        return "MassBank"
    return "Generic"


def _preset_mapping(preset: str, fields: Iterable[str]):
    info = DATABASE_PRESETS.get(preset, {})
    fields = list(fields)
    return {
        "database": info.get("database", ""),
        "mass_field": _guess_field(fields, info.get("mass", ())),
        "name_field": _guess_field(fields, info.get("name", ())),
        "formula_field": _guess_field(fields, info.get("formula", ())),
        "id_field": _guess_field(fields, info.get("id", ())),
        "mass_type": info.get("mass_type", "Neutral exact mass"),
    }


def inspect_library(path: str) -> Dict[str, object]:
    p = Path(path)
    ext = p.suffix.lower()
    fields: List[str] = []
    count = 0
    delimiter = ""
    fmt = ext.lstrip(".") or "text"
    if ext in (".csv", ".tsv", ".txt"):
        fields, count, delimiter = _inspect_tabular(p)
        fmt = {",": "CSV", "\t": "TSV", ";": "Delimited"}.get(delimiter, "Delimited")
    elif ext == ".json":
        fields, count = _inspect_json(p); fmt = "JSON"
    elif ext == ".msp":
        recs = _parse_msp_records(p); count = len(recs)
        fields = list(dict.fromkeys(k for r in recs[:100] for k in r)); fmt = "MSP"
    elif ext in (".sdf", ".sd"):
        recs = _parse_sdf_records(p); count = len(recs)
        fields = list(dict.fromkeys(k for r in recs[:100] for k in r)); fmt = "SDF"
    else:
        # Try delimited text as a pragmatic default.
        fields, count, delimiter = _inspect_tabular(p); fmt = "Delimited"

    mass_field = _guess_field(fields, (
        "m/z", "mz", "precursor_mz", "precursormz", "matched m/z", "exactmass", "exact_mass",
        "monoisotopic_mass", "monoisotopicmass", "monoisotopic molecular weight", "mass", "mw",
    ))
    name_field = _guess_field(fields, ("name", "common_name", "common name", "abbrev", "abbreviation", "refmet_name", "systematic_name"))
    formula_field = _guess_field(fields, ("formula", "molecular_formula", "molecular formula"))
    id_field = _guess_field(fields, ("lm_id", "lmid", "database_id", "db#", "db_id", "id", "accession"))
    normalized_mass = _norm(mass_field)
    mass_type = "m/z" if ("mz" in normalized_mass or "precursor" in normalized_mass or "matched" in normalized_mass) else "Neutral exact mass"
    preset = _detect_database_preset(p, fields, fmt)
    if preset != "Generic":
        mapped = _preset_mapping(preset, fields)
        mass_field = mapped["mass_field"] or mass_field
        name_field = mapped["name_field"] or name_field
        formula_field = mapped["formula_field"] or formula_field
        id_field = mapped["id_field"] or id_field
        mass_type = mapped["mass_type"] or mass_type
        database = mapped["database"] or p.stem
    else:
        database = p.stem
    return {
        "path": str(p.resolve()), "name": p.stem, "database": database, "preset": preset,
        "enabled": True, "format": fmt, "record_count": count, "fields": fields,
        "delimiter": delimiter, "mass_field": mass_field, "mass_type": mass_type,
        "name_field": name_field, "formula_field": formula_field, "id_field": id_field,
    }


def _iter_records(entry: Dict[str, object]):
    """Yield records without loading large downloaded databases fully into RAM."""
    p = Path(str(entry.get("path", "")))
    ext = p.suffix.lower()
    if ext == ".msp":
        current: Dict[str, str] = {}
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line.strip():
                    if current:
                        yield current; current = {}
                    continue
                if ":" in line:
                    key, value = line.split(":", 1); current[key.strip()] = value.strip()
            if current:
                yield current
        return
    if ext in (".sdf", ".sd"):
        block: List[str] = []
        def parse_block(lines):
            rec: Dict[str, str] = {}
            if lines: rec["Name"] = lines[0].strip()
            i = 0
            while i < len(lines):
                m = re.match(r">\s*<([^>]+)>", lines[i].strip())
                if m:
                    key = m.group(1).strip(); vals = []; i += 1
                    while i < len(lines) and lines[i].strip():
                        vals.append(lines[i].strip()); i += 1
                    rec[key] = " ".join(vals)
                i += 1
            return rec
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.rstrip("\r\n") == "$$$$":
                    if block:
                        yield parse_block(block); block = []
                else:
                    block.append(line.rstrip("\r\n"))
            if block:
                yield parse_block(block)
        return
    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            for key in ("records", "data", "results", "compounds", "lipids"):
                if isinstance(obj.get(key), list):
                    obj = obj[key]; break
            else:
                obj = [obj]
        if isinstance(obj, list):
            for x in obj:
                if isinstance(x, dict):
                    yield {str(k): "" if v is None else str(v) for k, v in x.items()}
        return
    # CSV/TSV/TXT: stream row by row, important for large SwissLipids/ChEBI files.
    with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        sample = fh.read(16384)
        delim = str(entry.get("delimiter") or _detect_delimiter(sample))
        fh.seek(0)
        for r in csv.DictReader(fh, delimiter=delim):
            yield {str(k): "" if v is None else str(v).strip() for k, v in r.items() if k is not None}


def _load_records(entry: Dict[str, object]) -> List[Dict[str, str]]:
    # Backward-compatible helper used by tests/third-party code.
    return list(_iter_records(entry))


def _adduct_mz(neutral_mass: float, adduct: str) -> Optional[float]:
    a = adduct.strip()
    transforms = {
        "Neutral": (0.0, 1), "M": (0.0, 1),
        "M+H": (PROTON, 1), "M+Na": (NA_ION, 1), "M+K": (K_ION, 1), "M+Li": (LI_ION, 1),
        "M+NH4": (NH4_ION, 1), "M+Ag": (AG_ION, 1),
        "M+2H": (2 * PROTON, 2), "M+3H": (3 * PROTON, 3), "M+4H": (4 * PROTON, 4),
        "M+2Na": (2 * NA_ION, 2), "M+2K": (2 * K_ION, 2), "M+2Li": (2 * LI_ION, 2),
        "M-H": (-PROTON, 1), "M-2H": (-2 * PROTON, 2), "M-3H": (-3 * PROTON, 3), "M-4H": (-4 * PROTON, 4),
        "M-CH3": (-CH3, 1), "M.Cl": (CL_ION, 1), "M.OAc": (OAC_ION, 1),
    }
    if a not in transforms:
        return None
    delta, charge = transforms[a]
    return (neutral_mass + delta) / charge


def neutral_mass_from_adduct(ion_mz: float, adduct: str) -> Optional[float]:
    """Return neutral mass corresponding to an observed ion m/z/adduct."""
    a = adduct.strip()
    transforms = {
        "Neutral": (0.0, 1), "M": (0.0, 1),
        "M+H": (PROTON, 1), "M+Na": (NA_ION, 1), "M+K": (K_ION, 1), "M+Li": (LI_ION, 1),
        "M+NH4": (NH4_ION, 1), "M+Ag": (AG_ION, 1),
        "M+2H": (2 * PROTON, 2), "M+3H": (3 * PROTON, 3), "M+4H": (4 * PROTON, 4),
        "M+2Na": (2 * NA_ION, 2), "M+2K": (2 * K_ION, 2), "M+2Li": (2 * LI_ION, 2),
        "M-H": (-PROTON, 1), "M-2H": (-2 * PROTON, 2), "M-3H": (-3 * PROTON, 3), "M-4H": (-4 * PROTON, 4),
        "M-CH3": (-CH3, 1), "M.Cl": (CL_ION, 1), "M.OAc": (OAC_ION, 1),
    }
    if a not in transforms:
        return None
    delta, charge = transforms[a]
    return float(ion_mz) * charge - delta


def match_library_entry(entry: Dict[str, object], query_mz: float, adduct: str, ppm: float) -> List[Dict[str, object]]:
    mass_field = str(entry.get("mass_field", ""))
    if not mass_field:
        return []
    name_field = str(entry.get("name_field", ""))
    formula_field = str(entry.get("formula_field", ""))
    id_field = str(entry.get("id_field", ""))
    mass_type = str(entry.get("mass_type", "m/z"))
    tol = abs(query_mz) * float(ppm) * 1e-6
    out: List[Dict[str, object]] = []
    for rec in _iter_records(entry):
        try:
            stored_mass = float(str(rec.get(mass_field, "")).strip())
        except Exception:
            continue
        matched_mz = stored_mass if mass_type == "m/z" else _adduct_mz(stored_mass, adduct)
        if matched_mz is None or not math.isfinite(matched_mz):
            continue
        delta = matched_mz - query_mz
        if abs(delta) > tol:
            continue
        out.append({
            "name": str(rec.get(name_field, "")).strip() if name_field else "",
            "formula": str(rec.get(formula_field, "")).strip() if formula_field else "",
            "database_id": str(rec.get(id_field, "")).strip() if id_field else "",
            "database": str(entry.get("database") or entry.get("name") or "Local library"),
            "matched_mz": float(matched_mz), "delta": float(delta),
            "ppm_error": (delta / query_mz * 1e6) if query_mz else float("nan"),
            "ion": adduct, "raw": rec,
        })
    out.sort(key=lambda r: abs(float(r["delta"])))
    return out


class LibraryMixin:
    def _load_library_config(self):
        path = library_config_path()
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
        return []

    def _save_library_config(self):
        path = library_config_path(); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.local_libraries, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _build_library_tab(self):
        self.library_tab = ttk.Frame(self.experiment_notebook, padding=12)
        self.local_libraries = self._load_library_config()
        ttk.Label(self.library_tab, text="Local database libraries", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        ttk.Label(self.library_tab, text=(
            "Register downloaded compound/lipid libraries once and reuse them across all experiments. "
            "CSV/TSV/TXT, JSON, MSP and SDF files are supported. For table files, configure which field contains mass/m/z when auto-detection is not correct."
        ), wraplength=1100, justify="left").pack(anchor="w", pady=(3, 8))
        cols = ("enabled", "database", "format", "records", "mass_field", "mass_type", "path")
        self.library_tree = OutlineTreeview(self.library_tab, columns=cols, show="tree headings", selectmode="extended", height=15)
        self.library_tree.heading("#0", text="Library name")
        for col, label, width in (
            ("enabled","Enabled",70),("database","Database",150),("format","Format",75),("records","Records",80),
            ("mass_field","Mass field",140),("mass_type","Mass interpretation",130),("path","File",430),
        ):
            self.library_tree.heading(col, text=label); self.library_tree.column(col, width=width, anchor="w")
        self.library_tree.column("#0", width=170)
        self.library_tree.pack(fill=tk.BOTH, expand=True)
        self.library_tree.bind("<Double-1>", self._library_double_click)
        row = ttk.Frame(self.library_tab); row.pack(fill=tk.X, pady=(8,0))
        ttk.Button(row, text="Add downloaded library file(s)…", command=self.add_library_files).pack(side=tk.LEFT)
        ttk.Button(row, text="Configure selected library…", command=self.configure_selected_library).pack(side=tk.LEFT, padx=(5,0))
        ttk.Button(row, text="Enable / disable selected", command=self.toggle_selected_libraries).pack(side=tk.LEFT, padx=(5,0))
        ttk.Button(row, text="Remove selected", command=self.remove_selected_libraries).pack(side=tk.LEFT, padx=(5,0))
        ttk.Button(row, text="Rescan files", command=self.rescan_libraries).pack(side=tk.LEFT, padx=(5,0))
        presets = ttk.LabelFrame(self.library_tab, text="Recognized library presets", padding=6); presets.pack(fill=tk.X, pady=(10,0))
        ttk.Label(presets, text="Automatic field presets are available for downloaded LIPID MAPS, SwissLipids, HMDB, ChEBI and MassBank files. Add files using the button above; the viewer does not open external database links.", wraplength=1050, justify="left").pack(anchor="w")
        ttk.Label(self.library_tab, text=f"Library registrations are saved in: {library_config_path()}", wraplength=1100).pack(anchor="w", pady=(8,0))
        self.refresh_library_tree()

    def refresh_library_tree(self):
        if not hasattr(self, "library_tree"):
            return
        self.library_tree.delete(*self.library_tree.get_children())
        for i, entry in enumerate(self.local_libraries):
            exists = os.path.exists(str(entry.get("path", "")))
            enabled = bool(entry.get("enabled", True)) and exists
            self.library_tree.insert("", "end", iid=str(i), text=str(entry.get("name", f"Library {i+1}")), values=(
                "Yes" if enabled else ("Missing" if not exists else "No"), str(entry.get("database", "")), str(entry.get("format", "")),
                int(entry.get("record_count", 0) or 0), str(entry.get("mass_field", "")), str(entry.get("mass_type", "")), str(entry.get("path", "")),
            ))

    def add_library_files(self):
        paths = filedialog.askopenfilenames(parent=self, title="Select downloaded database library files", filetypes=[
            ("Supported libraries", "*.csv *.tsv *.txt *.json *.msp *.sdf *.sd"), ("All files", "*.*")])
        if not paths:
            return
        errors = []
        existing = {os.path.normcase(os.path.abspath(str(x.get("path", "")))) for x in self.local_libraries}
        for path in paths:
            try:
                ap = os.path.normcase(os.path.abspath(path))
                if ap in existing:
                    continue
                entry = inspect_library(path)
                self.local_libraries.append(entry); existing.add(ap)
            except Exception as exc:
                errors.append(f"{os.path.basename(path)}: {exc}")
        self._save_library_config(); self.refresh_library_tree()
        if errors:
            messagebox.showwarning(APP_TITLE, "Some libraries could not be added:\n\n" + "\n".join(errors), parent=self)

    def _selected_library_indices(self):
        return [int(x) for x in self.library_tree.selection() if str(x).isdigit() and int(x) < len(self.local_libraries)]

    def toggle_selected_libraries(self):
        for i in self._selected_library_indices():
            self.local_libraries[i]["enabled"] = not bool(self.local_libraries[i].get("enabled", True))
        self._save_library_config(); self.refresh_library_tree()

    def _library_double_click(self, event=None):
        if event is not None:
            row = self.library_tree.identify_row(event.y)
            if row:
                self.library_tree.selection_set(row)
        self.configure_selected_library()

    def remove_selected_libraries(self):
        idxs = sorted(self._selected_library_indices(), reverse=True)
        if not idxs:
            return
        for i in idxs:
            del self.local_libraries[i]
        self._save_library_config(); self.refresh_library_tree()

    def rescan_libraries(self):
        for i, old in enumerate(list(self.local_libraries)):
            path = str(old.get("path", ""))
            if not os.path.exists(path):
                continue
            try:
                new = inspect_library(path)
                # Keep the user's explicit mapping/name/database/enable state.
                for k in ("name", "database", "enabled", "mass_field", "mass_type", "name_field", "formula_field", "id_field"):
                    if k in old and old[k] not in (None, ""):
                        new[k] = old[k]
                self.local_libraries[i] = new
            except Exception:
                pass
        self._save_library_config(); self.refresh_library_tree()

    def configure_selected_library(self):
        idxs = self._selected_library_indices()
        if len(idxs) != 1:
            messagebox.showinfo(APP_TITLE, "Select exactly one library to configure.", parent=self); return
        idx = idxs[0]; entry = self.local_libraries[idx]
        fields = [str(x) for x in entry.get("fields", [])]
        win = tk.Toplevel(self); win.title("Configure local library"); win.transient(self); win.resizable(False, False)
        body = ttk.Frame(win, padding=12); body.pack(fill=tk.BOTH, expand=True)
        name_var = tk.StringVar(value=str(entry.get("name", "")))
        db_var = tk.StringVar(value=str(entry.get("database", "")))
        preset_var = tk.StringVar(value=str(entry.get("preset", "Generic")))
        mass_var = tk.StringVar(value=str(entry.get("mass_field", "")))
        mass_type_var = tk.StringVar(value=str(entry.get("mass_type", "Neutral exact mass")))
        name_field_var = tk.StringVar(value=str(entry.get("name_field", "")))
        formula_var = tk.StringVar(value=str(entry.get("formula_field", "")))
        id_var = tk.StringVar(value=str(entry.get("id_field", "")))
        specs = [("Library name", name_var, None), ("Database name", db_var, None), ("Database preset", preset_var, tuple(DATABASE_PRESETS)),
                 ("Mass field", mass_var, fields), ("Mass interpretation", mass_type_var, ("m/z", "Neutral exact mass")),
                 ("Name field", name_field_var, fields), ("Formula field", formula_var, fields), ("Database ID field", id_var, fields)]
        for row, (label, var, values) in enumerate(specs):
            ttk.Label(body, text=label + ":").grid(row=row, column=0, sticky="w", pady=3)
            if values is None:
                ttk.Entry(body, textvariable=var, width=45).grid(row=row, column=1, sticky="ew", padx=(8,0), pady=3)
            else:
                ttk.Combobox(body, textvariable=var, values=values, width=42, state="readonly").grid(row=row, column=1, sticky="ew", padx=(8,0), pady=3)
        ttk.Label(body, text="Use ‘m/z’ when the file stores ion m/z directly. Use ‘Neutral exact mass’ when the file stores the neutral monoisotopic/exact mass; the selected adduct will then be applied during matching.", wraplength=560, justify="left").grid(row=len(specs), column=0, columnspan=2, sticky="w", pady=(8,3))
        def apply_preset(*_args):
            preset = preset_var.get().strip() or "Generic"
            if preset == "Generic":
                return
            mapped = _preset_mapping(preset, fields)
            if mapped["database"]: db_var.set(mapped["database"])
            if mapped["mass_field"]: mass_var.set(mapped["mass_field"])
            if mapped["name_field"]: name_field_var.set(mapped["name_field"])
            if mapped["formula_field"]: formula_var.set(mapped["formula_field"])
            if mapped["id_field"]: id_var.set(mapped["id_field"])
            if mapped["mass_type"]: mass_type_var.set(mapped["mass_type"])
        preset_var.trace_add("write", apply_preset)
        buttons = ttk.Frame(body); buttons.grid(row=len(specs)+1, column=0, columnspan=2, sticky="ew", pady=(8,0))
        def save():
            if not mass_var.get().strip():
                messagebox.showwarning(APP_TITLE, "Choose the field that contains the library mass/m/z.", parent=win); return
            entry.update({"name": name_var.get().strip(), "database": db_var.get().strip(), "preset": preset_var.get().strip() or "Generic",
                          "mass_field": mass_var.get().strip(), "mass_type": mass_type_var.get(), "name_field": name_field_var.get(),
                          "formula_field": formula_var.get(), "id_field": id_var.get()})
            self._save_library_config(); self.refresh_library_tree(); win.destroy()
        ttk.Button(buttons, text="Save", command=save).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5,0))
        win.grab_set(); win.focus_force()

    def match_enabled_local_libraries(self, query_mz: float, adduct: str, ppm: float):
        matches = []
        errors = []
        for entry in self.local_libraries:
            if not bool(entry.get("enabled", True)):
                continue
            path = str(entry.get("path", ""))
            if not os.path.exists(path):
                continue
            try:
                matches.extend(match_library_entry(entry, query_mz, adduct, ppm))
            except Exception as exc:
                errors.append(f"{entry.get('name', os.path.basename(path))}: {exc}")
        matches.sort(key=lambda r: abs(float(r.get("delta", 0.0))))
        return matches, errors
