"""Peak metadata editing and online/local database matching."""
from __future__ import annotations

import csv
import io
import json
import math
import html
import os
import queue
import re
import threading
import urllib.parse
import urllib.request
import urllib.error
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from .constants import APP_TITLE, APP_VERSION
from .library import _adduct_mz, neutral_mass_from_adduct, match_library_entry
from .responsive import OutlineTreeview, preferred_dialog_geometry


LIPIDMAPS_ADDUCTS = (
    "M+H", "M+Na", "M+NH4", "M+K", "M+Li", "M+2H", "M+2Na",
    "M-H", "M-2H", "M-3H", "M-CH3", "M.Cl", "M.OAc", "Neutral",
)


def _pick(record, *names):
    lowered = {str(k).lower().replace(" ", "").replace("_", ""): v for k, v in record.items()}
    for name in names:
        key = name.lower().replace(" ", "").replace("_", "")
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return ""


def _strip_service_html(text: str) -> str:
    """Return plain table text from LIPID MAPS HTML/text responses.

    The public LIPID MAPS mass-search endpoint currently wraps its TSV table
    in ``<pre>...</pre>``.  The exact placement of the opening tag varies (it
    can occupy a line by itself), so deciding the delimiter before removing
    HTML causes the whole response to be parsed as a single bogus column.
    """
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(r"(?is)</?pre(?:\s+[^>]*)?>", "", text)
    text = re.sub(r"(?is)<[^>]+>", "", text)
    return text.strip()


def _clean_table_record(rec):
    cleaned = {}
    for key, value in rec.items():
        if key is None:
            continue
        k = str(key).strip()
        v = "" if value is None else str(value).strip()
        cleaned[k] = v
    return cleaned


def _records_from_whitespace_table(text: str):
    """Parse a moverz table whose tab characters were lost in transit.

    Some mirrors/proxies have returned lines where the numeric columns touch
    (for example ``885.4464.0005``).  This fallback uses the stable row shape:
    input m/z, matched m/z, delta, name, formula, ion.  It intentionally runs
    only after normal TSV parsing has failed.
    """
    rows = []
    ion_re = re.compile(r"(\[[^\]]+\](?:[+-]|\d[+-])?|Neutral)\s*$", re.I)
    formula_re = re.compile(r"([A-Z][A-Za-z0-9]*(?:[+-])?)\s*$")
    number_re = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "Input m/z" in line or "Matched m/z" in line:
            continue
        im = ion_re.search(line)
        if not im:
            continue
        ion = im.group(1).strip()
        before_ion = line[:im.start()].rstrip()
        fm = formula_re.search(before_ion)
        if not fm:
            continue
        formula = fm.group(1).strip()
        prefix = before_ion[:fm.start()].rstrip()

        # Normal whitespace-separated numeric columns.
        m = re.match(
            rf"^\s*({number_re})\s+({number_re})\s+({number_re})\s+(.+?)\s*$",
            prefix,
        )
        if m:
            input_mz, matched_mz, delta, name = m.groups()
        else:
            # Handle the observed mirror form ``matched_mz.delta`` where the
            # delimiter between matched m/z and delta disappeared.  Split the
            # first token as input m/z and then use the first plausible decimal
            # boundary after the matched mass.
            m0 = re.match(rf"^\s*({number_re})\s+(.+)$", prefix)
            if not m0:
                continue
            input_mz, remainder = m0.groups()
            parts = remainder.split(None, 1)
            if len(parts) != 2:
                continue
            joined, name = parts
            jm = re.match(r"^([+-]?\d+\.\d+)([+-]?\.\d+)$", joined)
            if not jm:
                continue
            matched_mz, delta = jm.groups()
        rows.append({
            "Input m/z": input_mz,
            "Matched m/z": matched_mz,
            "Delta": delta,
            "Name": name.strip(),
            "Formula": formula,
            "Ion": ion,
        })
    return rows


def _records_from_response(raw: bytes):
    """Parse LIPID MAPS moverz responses robustly.

    Supports the current HTML-wrapped TSV from lipidmaps.org, the plain TSV
    response from Metabolomics Workbench, compatible JSON mirrors, and a
    whitespace fallback for responses whose tabs were stripped by a proxy.
    """
    original = raw.decode("utf-8", errors="replace").strip()
    if not original:
        return []

    text = _strip_service_html(original)
    if not text:
        return []

    # Locate the actual table header rather than assuming it is line 1.  This
    # is essential for the LIPID MAPS endpoint, which may put <pre> on its own
    # line before the header.
    lines = [line for line in text.splitlines() if line.strip()]
    header_idx = next(
        (i for i, line in enumerate(lines) if "Input m/z" in line and "Matched m/z" in line),
        None,
    )
    if header_idx is not None:
        table_lines = lines[header_idx:]
        header = table_lines[0]
        if "\t" in header:
            rows = []
            reader = csv.DictReader(io.StringIO("\n".join(table_lines)), delimiter="\t")
            for rec in reader:
                if not isinstance(rec, dict):
                    continue
                cleaned = _clean_table_record(rec)
                if any(v for v in cleaned.values()):
                    rows.append(cleaned)
            if rows:
                return rows

        # Some HTTP stacks/proxies collapse tabs to variable whitespace.
        rows = _records_from_whitespace_table("\n".join(table_lines))
        if rows:
            return rows

    # Compatibility fallback in case the service returns JSON in a future or
    # mirrored deployment. Ignore status/error dictionaries so they never
    # become blank candidate rows.
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict) and x]
        if isinstance(obj, dict):
            for key in ("results", "data", "rows", "lipids"):
                value = obj.get(key)
                if isinstance(value, list):
                    return [x for x in value if isinstance(x, dict) and x]
            vals = [v for v in obj.values() if isinstance(v, dict) and v]
            if vals:
                return vals
            recognizable = {
                "name", "common_name", "sys_name", "formula", "lm_id",
                "mz", "m/z", "matched m/z", "exactmass", "exact_mass", "mass",
            }
            normalized_keys = {str(k).strip().lower() for k in obj}
            if normalized_keys & recognizable:
                return [obj]
            return []
    except Exception:
        pass

    # Last-resort CSV parsing for compatible mirrors.
    if len(lines) >= 2 and "," in lines[0]:
        return [_clean_table_record(r) for r in csv.DictReader(io.StringIO("\n".join(lines)), delimiter=",")]
    return _records_from_whitespace_table(text)



def _candidate_is_meaningful(rec):
    """Return True only for rows that contain an actual mass-search candidate."""
    name = str(_pick(rec, "name", "common_name", "sys_name", "abbrev", "abbreviation")).strip()
    formula = str(_pick(rec, "formula")).strip()
    mass_raw = _pick(rec, "Matched m/z", "matched_mz", "matchedmz", "mz", "m/z", "exactmass", "exact_mass", "mass")
    try:
        mass = float(str(mass_raw).strip())
        have_mass = math.isfinite(mass)
    except Exception:
        have_mass = False
    return have_mass and bool(name or formula)


def _fetch_lipidmaps_candidates(query_mz: float, adduct: str, tol_da: float, timeout: int = 20):
    """Query live LIPID MAPS/Moverz services with fallbacks.

    The direct LIPID MAPS mass-search endpoint is tried first because it is the
    endpoint currently returning the tabular candidate rows used by the public
    web search. The documented Metabolomics Workbench moverz endpoint and the
    LIPID MAPS REST alias are retained as fallbacks.
    """
    tol_da = min(1.0, max(0.0001, float(tol_da)))
    query = urllib.parse.urlencode({
        "CHOICE": "LIPIDS", "ion": adduct, "moverz": f"{query_mz:.8f}", "tol": f"{tol_da:.8f}"
    })
    encoded_adduct = urllib.parse.quote(adduct, safe="-.()")  # encode '+' as %2B
    urls = [
        "https://www.lipidmaps.org/tools/ms/mass3db_search_rest_LIPIDS.php?" + query,
        f"https://www.metabolomicsworkbench.org/rest/moverz/LIPIDS/{query_mz:.8f}/{encoded_adduct}/{tol_da:.8f}/txt",
        f"https://www.lipidmaps.org/rest/moverz/LIPIDS/{query_mz:.8f}/{encoded_adduct}/{tol_da:.8f}/txt",
    ]
    diagnostics = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": f"Common-IMS-Viewer/{APP_VERSION}",
                "Accept": "text/plain,text/tab-separated-values,*/*;q=0.5",
            })
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read()
                status = getattr(response, "status", 200)
                ctype = response.headers.get("Content-Type", "")
            parsed = _records_from_response(raw)
            meaningful = [r for r in parsed if _candidate_is_meaningful(r)]
            preview = raw.decode("utf-8", errors="replace")[:300].replace("\n", " ").replace("\r", " ")
            diagnostics.append({"url": url, "status": status, "content_type": ctype, "rows": len(parsed), "candidates": len(meaningful), "preview": preview})
            if meaningful:
                return meaningful, diagnostics, tol_da
        except Exception as exc:
            diagnostics.append({"url": url, "error": f"{type(exc).__name__}: {exc}"})
    return [], diagnostics, tol_da


def _format_search_diagnostics(diagnostics):
    lines = []
    for i, item in enumerate(diagnostics, start=1):
        if "error" in item:
            lines.append(f"{i}. {item['url']}\n   {item['error']}")
        else:
            lines.append(
                f"{i}. {item['url']}\n   HTTP {item.get('status')} | parsed rows: {item.get('rows', 0)} | usable candidates: {item.get('candidates', 0)}\n   Response preview: {item.get('preview', '')}"
            )
    return "\n\n".join(lines)



def _fetch_json_url(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={
        "User-Agent": f"Common-IMS-Viewer/{APP_VERSION}",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        status = getattr(response, "status", 200)
    if int(status) != 200:
        raise RuntimeError(f"HTTP {status}")
    return json.loads(raw.decode("utf-8", errors="replace"))


def _fetch_pubchem_candidates(query_mz: float, adduct: str, ppm: float, timeout: int = 20, max_records: int = 500):
    """Search PubChem by neutral monoisotopic-mass range via PUG REST.

    PubChem's mass namespace searches neutral compounds, so the observed ion
    m/z is first converted back to a neutral mass using the selected adduct.
    Returned neutral masses are then converted to ion m/z again before ppm
    filtering and display.
    """
    ppm = max(0.01, float(ppm))
    tol_mz = abs(float(query_mz)) * ppm * 1e-6
    low_neutral = neutral_mass_from_adduct(query_mz - tol_mz, adduct)
    high_neutral = neutral_mass_from_adduct(query_mz + tol_mz, adduct)
    if low_neutral is None or high_neutral is None:
        raise ValueError(f"PubChem matching does not support adduct {adduct!r}.")
    low, high = sorted((float(low_neutral), float(high_neutral)))
    if not (math.isfinite(low) and math.isfinite(high) and high > 0):
        raise ValueError("The selected m/z/adduct produced an invalid neutral-mass range.")

    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    mass_url = f"{base}/compound/monoisotopic_mass/range/{low:.8f}/{high:.8f}/cids/JSON"
    obj = _fetch_json_url(mass_url, timeout=timeout)
    cids = obj.get("IdentifierList", {}).get("CID", []) if isinstance(obj, dict) else []
    cids = [int(x) for x in cids if str(x).isdigit()]
    total_hits = len(cids)
    cids = cids[:max_records]
    if not cids:
        return [], {"mass_url": mass_url, "total_hits": 0, "used_hits": 0, "truncated": False, "neutral_range": (low, high)}

    out = []
    properties = "Title,IUPACName,MolecularFormula,MonoisotopicMass,InChIKey"
    for start in range(0, len(cids), 100):
        chunk = cids[start:start + 100]
        cid_text = ",".join(str(x) for x in chunk)
        prop_url = f"{base}/compound/cid/{cid_text}/property/{properties}/JSON"
        pobj = _fetch_json_url(prop_url, timeout=timeout)
        rows = pobj.get("PropertyTable", {}).get("Properties", []) if isinstance(pobj, dict) else []
        for rec in rows:
            if not isinstance(rec, dict):
                continue
            try:
                neutral_mass = float(rec.get("MonoisotopicMass"))
            except Exception:
                continue
            matched_mz = _adduct_mz(neutral_mass, adduct)
            if matched_mz is None or not math.isfinite(matched_mz):
                continue
            delta = float(matched_mz) - float(query_mz)
            ppm_error = delta / float(query_mz) * 1e6 if query_mz else float("nan")
            if abs(ppm_error) > ppm + 1e-9:
                continue
            cid = rec.get("CID", "")
            title = str(rec.get("Title") or "").strip()
            iupac = str(rec.get("IUPACName") or "").strip()
            out.append({
                "database": "PubChem",
                "name": title or iupac or (f"PubChem CID {cid}" if cid else "PubChem compound"),
                "formula": str(rec.get("MolecularFormula") or "").strip(),
                "database_id": str(cid),
                "ion": adduct,
                "matched_mz": float(matched_mz),
                "delta": float(delta),
                "ppm_error": float(ppm_error),
                "neutral_mass": neutral_mass,
                "inchi_key": str(rec.get("InChIKey") or "").strip(),
                "raw": rec,
            })
    out.sort(key=lambda r: abs(float(r.get("ppm_error", 0.0))))
    return out, {
        "mass_url": mass_url,
        "total_hits": total_hits,
        "used_hits": len(cids),
        "truncated": total_hits > len(cids),
        "neutral_range": (low, high),
    }


def _normalize_lipidmaps_record(rec, query_mz: float, adduct: str):
    name = str(_pick(rec, "name", "common_name", "sys_name", "abbrev", "abbreviation")).strip()
    formula = str(_pick(rec, "formula")).strip()
    database_id = str(_pick(rec, "lm_id", "lmid", "lm id")).strip()
    ion = str(_pick(rec, "ion", "adduct", "ion type")).strip() or adduct
    mass_raw = _pick(rec, "Matched m/z", "matched_mz", "matchedmz", "mz", "m/z", "exactmass", "exact_mass", "mass")
    try:
        matched_mz = float(str(mass_raw).strip())
    except Exception:
        return None
    if not math.isfinite(matched_mz) or not (name or formula):
        return None
    delta = matched_mz - float(query_mz)
    return {
        "database": "LIPID MAPS", "name": name, "formula": formula,
        "database_id": database_id, "ion": ion, "matched_mz": matched_mz,
        "delta": delta, "ppm_error": (delta / float(query_mz) * 1e6) if query_mz else float("nan"),
        "raw": rec,
    }


def _lookup_identification_snapshot(mz, options, libraries):
    """Perform shortcut lookups without reading Tk variables from a worker."""
    adduct=options['adduct'];ppm=options['ppm'];records=[];errors=[]
    if options['lipidmaps']:
        try:
            raw,diagnostics,_=_fetch_lipidmaps_candidates(mz,adduct,abs(mz)*ppm*1e-6)
            records.extend(rec for rec in (_normalize_lipidmaps_record(row,mz,adduct) for row in raw) if rec is not None)
            if not raw and diagnostics:errors.append('LIPID MAPS returned no usable candidates.')
        except Exception as exc:errors.append(f'LIPID MAPS: {exc}')
    if options['pubchem']:
        try:
            matches,_=_fetch_pubchem_candidates(mz,adduct,ppm,max_records=options['limit'])
            records.extend(matches)
        except Exception as exc:errors.append(f'PubChem: {exc}')
    if options['local']:
        for entry in libraries:
            if not entry.get('enabled',True) or not os.path.exists(str(entry.get('path',''))):continue
            try:records.extend(match_library_entry(entry,mz,adduct,ppm))
            except Exception as exc:errors.append(f"{entry.get('name','Local library')}: {exc}")
    for record in records:record['query_mz']=mz
    records=[rec for rec in records if
        (not options['name'] or options['name'] in str(rec.get('name','')).lower()) and
        (not options['formula'] or options['formula'] in str(rec.get('formula','')).lower())]
    records.sort(key=lambda rec:abs(float(rec.get('ppm_error',float('inf')))))
    return records[:options['limit']],errors


class DatabaseMixin:
    def build_identification_tab(self, parent):
        """Build the dedicated Identification workflow next to Peaks."""
        self.bind('<Destroy>',self._identification_view_destroyed,add='+')
        ttk.Label(parent, text="Peak identification", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        ttk.Label(parent, text="Click a peak in the total/ROI spectrum or select it in Peaks, choose databases and filters, then press Identify.", wraplength=245, justify="left").pack(fill=tk.X, pady=(2,6))

        src = ttk.LabelFrame(parent, text="Databases", padding=5); src.pack(fill=tk.X)
        ttk.Checkbutton(src, text="Online: LIPID MAPS", variable=self.identify_lipidmaps_var).pack(anchor="w")
        ttk.Checkbutton(src, text="Online: PubChem", variable=self.identify_pubchem_var).pack(anchor="w")
        ttk.Checkbutton(src, text="Local libraries enabled in Library tab", variable=self.identify_local_var).pack(anchor="w")

        opts = ttk.LabelFrame(parent, text="Matching and filtering", padding=5); opts.pack(fill=tk.X, pady=(6,0))
        row = ttk.Frame(opts); row.pack(fill=tk.X)
        ttk.Label(row, text="Adduct:").pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.lipidmaps_adduct_var, values=LIPIDMAPS_ADDUCTS, width=9, state="readonly").pack(side=tk.LEFT, padx=(3,8))
        ttk.Label(row, text="Tolerance ppm:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.lipidmaps_ppm_var, width=7).pack(side=tk.LEFT, padx=(3,0))
        row2 = ttk.Frame(opts); row2.pack(fill=tk.X, pady=(4,0))
        ttk.Label(row2, text="Name contains:").pack(side=tk.LEFT); ttk.Entry(row2, textvariable=self.identify_name_filter_var, width=14).pack(side=tk.LEFT, padx=(3,6))
        ttk.Label(row2, text="Formula contains:").pack(side=tk.LEFT); ttk.Entry(row2, textvariable=self.identify_formula_filter_var, width=12).pack(side=tk.LEFT, padx=(3,0))
        row3 = ttk.Frame(opts); row3.pack(fill=tk.X, pady=(4,0))
        ttk.Label(row3, text="Maximum results per peak:").pack(side=tk.LEFT)
        ttk.Spinbox(row3, from_=1, to=500, textvariable=self.identify_max_results_var, width=7).pack(side=tk.LEFT, padx=(4,0))

        actions = ttk.Frame(parent); actions.pack(fill=tk.X, pady=(7,4))
        self.identify_button=ttk.Button(actions, text="Identify", command=self.identify_current_peak)
        self.identify_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(actions, text="Bulk identify", command=self.bulk_identify_peaks).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))
        ttk.Label(parent, textvariable=self.identification_status_var, wraplength=245, justify="left").pack(fill=tk.X, pady=(0,5))

        result_frame = ttk.LabelFrame(parent, text="Identification results", padding=4); result_frame.pack(fill=tk.BOTH, expand=True)
        columns = ("query", "database", "name", "formula", "adduct", "database_id", "matched", "ppm")
        self.identification_tree = OutlineTreeview(result_frame, columns=columns, show="headings", selectmode="extended", height=12)
        for col,label,width in (("query","Peak m/z",85),("database","Database",90),("name","Candidate",180),("formula","Formula",105),("adduct","Adduct",65),("database_id","Database ID",95),("matched","Matched m/z",95),("ppm","Error ppm",70)):
            self.identification_tree.heading(col,text=label); self.identification_tree.column(col,width=width)
        ysb=ttk.Scrollbar(result_frame, orient="vertical", command=self.identification_tree.yview); xsb=ttk.Scrollbar(result_frame, orient="horizontal", command=self.identification_tree.xview)
        self.identification_tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.identification_tree.grid(row=0,column=0,sticky="nsew"); ysb.grid(row=0,column=1,sticky="ns"); xsb.grid(row=1,column=0,sticky="ew")
        result_frame.rowconfigure(0,weight=1); result_frame.columnconfigure(0,weight=1)
        ar=ttk.Frame(parent); ar.pack(fill=tk.X, pady=(4,0))
        ttk.Button(ar, text="Apply selected match", command=self.apply_selected_identification).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ar, text="Apply best matches", command=self.apply_best_identifications).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))

    def _identification_target_mz(self):
        if not self.data:
            return None
        # The spectrum click/navigation path always updates mz_var. Prefer it so
        # identification still follows a clicked peak even when the Peaks table
        # is currently filtered and cannot select that row.
        try:
            mz = float(self.mz_var.get())
            peaks = self.data.peak_indices(self.current_layer)
            if peaks.size:
                return float(self.data.mz[int(peaks[int(abs(self.data.mz[peaks]-mz).argmin())])])
        except Exception:
            pass
        sel = self.peak_tree.selection() if hasattr(self, "peak_tree") else ()
        if sel:
            try:
                return float(self.data.mz[int(sel[-1])])
            except Exception:
                pass
        return None

    def _apply_identification_filters(self, records):
        name_filter = self.identify_name_filter_var.get().strip().lower()
        formula_filter = self.identify_formula_filter_var.get().strip().lower()
        try: limit=max(1,int(self.identify_max_results_var.get()))
        except Exception: limit=50
        out=[]
        for rec in records:
            if name_filter and name_filter not in str(rec.get("name","")).lower(): continue
            if formula_filter and formula_filter not in str(rec.get("formula","")).lower(): continue
            out.append(rec)
        out.sort(key=lambda r: abs(float(r.get("ppm_error", float("inf")))))
        return out[:limit]

    def _identify_mz(self, mz, quiet=False):
        try: ppm=max(0.01,float(self.lipidmaps_ppm_var.get()))
        except Exception: ppm=5.0
        adduct=self.lipidmaps_adduct_var.get().strip() or "M+H"
        records=[]; errors=[]
        if self.identify_lipidmaps_var.get():
            try:
                raw, diagnostics, _tol = _fetch_lipidmaps_candidates(float(mz), adduct, abs(float(mz))*ppm*1e-6)
                records.extend(x for x in (_normalize_lipidmaps_record(r,float(mz),adduct) for r in raw) if x is not None)
                if not raw and diagnostics: errors.append("LIPID MAPS returned no usable candidates.")
            except Exception as exc: errors.append(f"LIPID MAPS: {exc}")
        if self.identify_pubchem_var.get():
            try:
                recs,_info=_fetch_pubchem_candidates(float(mz),adduct,ppm,max_records=max(1,int(self.identify_max_results_var.get())))
                records.extend(recs)
            except Exception as exc: errors.append(f"PubChem: {exc}")
        if self.identify_local_var.get():
            matcher=getattr(self.winfo_toplevel(),"match_enabled_local_libraries",None)
            if matcher is not None:
                try:
                    recs,local_errors=matcher(float(mz),adduct,ppm); records.extend(recs); errors.extend(local_errors or [])
                except Exception as exc: errors.append(f"Local libraries: {exc}")
        for rec in records: rec["query_mz"]=float(mz)
        return self._apply_identification_filters(records), errors

    def _refresh_identification_results(self, records):
        self._identification_results=list(records)
        if not hasattr(self,"identification_tree"): return
        self.identification_tree.delete(*self.identification_tree.get_children())
        for i,rec in enumerate(self._identification_results):
            try: matched=f"{float(rec.get('matched_mz')):.6f}"
            except Exception: matched=""
            try: ppm=f"{float(rec.get('ppm_error')):+.2f}"
            except Exception: ppm=""
            self.identification_tree.insert("","end",iid=str(i),values=(self._format_mz(rec.get("query_mz",0.0)),rec.get("database",""),rec.get("name",""),rec.get("formula",""),rec.get("ion",rec.get("adduct","")),rec.get("database_id",""),matched,ppm))

    def _identification_tab_is_open(self):
        return (self.notebook.select()==str(self.viewer_tab) and
                self.side_notebook.select()==str(self.side_pages['Identification']))

    def _identification_snapshot(self,mz):
        ppm=float(self.lipidmaps_ppm_var.get())
        if not math.isfinite(ppm):raise ValueError('Enter a finite matching tolerance.')
        options={'adduct':self.lipidmaps_adduct_var.get().strip() or 'M+H',
            'ppm':max(.01,ppm),
            'lipidmaps':bool(self.identify_lipidmaps_var.get()),
            'pubchem':bool(self.identify_pubchem_var.get()),'local':bool(self.identify_local_var.get()),
            'name':self.identify_name_filter_var.get().strip().lower(),
            'formula':self.identify_formula_filter_var.get().strip().lower(),
            'limit':max(1,int(self.identify_max_results_var.get()))}
        libraries=json.loads(json.dumps(getattr(self.winfo_toplevel(),'local_libraries',[]))) if options['local'] else []
        signatures=[]
        for entry in libraries:
            path=str(entry.get('path',''))
            try:
                stat=os.stat(path);signatures.append((path,stat.st_size,stat.st_mtime_ns))
            except OSError:signatures.append((path,None,None))
        key=json.dumps([float(mz),options,libraries,signatures],sort_keys=True)
        return options,libraries,key

    def _close_identification_popup(self):
        self._identification_request_token=getattr(self,'_identification_request_token',0)+1
        self._identification_latest_job=None
        window=getattr(self,'_identification_popup',None)
        if window is not None and window.winfo_exists():window.destroy()

    def _identification_view_destroyed(self,event):
        if event.widget is not self:return
        pending=getattr(self,'_identification_poll_after',None)
        if pending is not None:
            self.after_cancel(pending);self._identification_poll_after=None
        self._close_identification_popup()

    def _show_identification_popup(self,mz):
        window=getattr(self,'_identification_popup',None)
        if window is not None and window.winfo_exists():
            window.title(f'Identification results — m/z {self._format_mz(mz)}')
            window.deiconify();window.lift();return window
        owner=self.winfo_toplevel();window=tk.Toplevel(owner)
        self._identification_popup=window
        window.title(f'Identification results — m/z {self._format_mz(mz)}')
        window.transient(owner);window.resizable(True,True)
        window._preferred_initial_size=(1000,520);window._initial_window_owner=owner
        window.geometry(preferred_dialog_geometry(window,1000,520,owner=owner))
        window.minsize(min(560,max(1,window.winfo_screenwidth()-48)),
                       min(300,max(1,window.winfo_screenheight()-100)))
        window.protocol('WM_DELETE_WINDOW',self._close_identification_popup)
        body=ttk.Frame(window,padding=10);body.pack(fill=tk.BOTH,expand=True)
        for settings in ({'text':'Databases, adduct, tolerance and filters are configured in the Identification tab.'},
                         {'textvariable':self.identification_status_var}):
            label=ttk.Label(body,wraplength=850,**settings);label.pack(fill=tk.X,pady=(0,5))
            label.bind('<Configure>',lambda event,w=label:w.configure(wraplength=max(100,event.width-8)))
        frame=ttk.Frame(body);frame.pack(fill=tk.BOTH,expand=True)
        columns=tuple(self.identification_tree['columns'])
        tree=OutlineTreeview(frame,columns=columns,show='headings',selectmode='extended')
        self._identification_popup_tree=tree
        for column in columns:
            tree.heading(column,text=self.identification_tree.heading(column,'text'))
            tree.column(column,width=self.identification_tree.column(column,'width'),
                        stretch=column=='name')
        ybar=ttk.Scrollbar(frame,orient='vertical',command=tree.yview)
        xbar=ttk.Scrollbar(frame,orient='horizontal',command=tree.xview)
        tree.configure(yscrollcommand=ybar.set,xscrollcommand=xbar.set)
        tree.grid(row=0,column=0,sticky='nsew');ybar.grid(row=0,column=1,sticky='ns');xbar.grid(row=1,column=0,sticky='ew')
        frame.columnconfigure(0,weight=1);frame.rowconfigure(0,weight=1)
        actions=ttk.Frame(body);actions.pack(fill=tk.X,pady=(8,0))
        ttk.Button(actions,text='Apply selected match',command=self._apply_popup_identification).pack(side=tk.LEFT)
        def open_tab():
            self._close_identification_popup();self.notebook.select(self.viewer_tab)
            self.side_notebook.select(self.side_pages['Identification'])
        ttk.Button(actions,text='Open Identification tab',command=open_tab).pack(side=tk.LEFT,padx=6)
        ttk.Button(actions,text='Close',command=self._close_identification_popup).pack(side=tk.RIGHT)
        tree.bind('<Double-1>',lambda event:self._apply_popup_identification())
        tree.bind('<Return>',lambda event:self._apply_popup_identification())
        window.bind('<Escape>',lambda event:self._close_identification_popup())
        return window

    def _set_popup_identification_records(self,records,context):
        self._identification_popup_records=list(records);self._identification_popup_context=context
        self._refresh_identification_results(records)
        tree=self._identification_popup_tree;tree.delete(*tree.get_children())
        for item in self.identification_tree.get_children():
            tree.insert('','end',iid=item,values=self.identification_tree.item(item,'values'))
        if records:tree.selection_set('0');tree.focus('0')

    def identify_current_peak_from_shortcut(self):
        if self._identification_tab_is_open():return self.identify_current_peak()
        mz=self._identification_target_mz()
        if mz is None:
            messagebox.showinfo(APP_TITLE,'Click a peak in a spectrum or select a row in Peaks first.',parent=self);return
        try:options,libraries,key=self._identification_snapshot(mz)
        except (tk.TclError,TypeError,ValueError,OverflowError) as exc:
            messagebox.showwarning(APP_TITLE,f'Check the matching options in Identification:\n\n{exc}',parent=self);return
        if not any(options[name] for name in ('lipidmaps','pubchem','local')):
            messagebox.showinfo(APP_TITLE,'Select at least one database in the Identification tab.',parent=self);return
        self._show_identification_popup(mz)
        self._identification_request_token=getattr(self,'_identification_request_token',0)+1
        token=self._identification_request_token;context=(self.data,self.current_layer)
        self._identification_popup_tree.delete(*self._identification_popup_tree.get_children())
        self._identification_popup_records=[];self._identification_popup_context=context
        cache=getattr(self,'_identification_popup_cache',{})
        if key in cache:
            self._identification_latest_job=None
            records,errors=cache[key];self._set_popup_identification_records(records,context)
            self._set_identification_popup_status(mz,records,errors,cached=True);return
        self.identification_status_var.set(f'Looking up m/z {self._format_mz(mz)}…')
        job=(token,key,float(mz),context,options,libraries)
        if getattr(self,'_identification_lookup_running',False):self._identification_latest_job=job
        else:self._launch_identification_popup_lookup(job)

    def _set_identification_popup_status(self,mz,records,errors,cached=False):
        text=f'm/z {self._format_mz(mz)}: {len(records)} candidate(s).'
        if cached:text+=' Cached results.'
        if errors:text+=' Source warning(s): '+'; '.join(errors)
        self.identification_status_var.set(text)

    def _launch_identification_popup_lookup(self,job):
        self._identification_lookup_running=True;self._identification_latest_job=None
        events=queue.Queue()
        def work():
            try:events.put(_lookup_identification_snapshot(job[2],job[4],job[5]))
            except Exception as exc:events.put(([],[str(exc)]))
        threading.Thread(target=work,daemon=True,name='identification-shortcut').start()
        self._identification_poll_after=self.after(40,lambda:self._poll_identification_popup(job,events))

    def _poll_identification_popup(self,job,events):
        self._identification_poll_after=None
        if not self.winfo_exists():return
        try:records,errors=events.get_nowait()
        except queue.Empty:
            self._identification_poll_after=self.after(40,lambda:self._poll_identification_popup(job,events));return
        self._identification_lookup_running=False
        cache=getattr(self,'_identification_popup_cache',{})
        if not errors:
            if len(cache)>=64:cache.pop(next(iter(cache)))
            cache[job[1]]=(records,errors)
        self._identification_popup_cache=cache
        pending=getattr(self,'_identification_latest_job',None)
        self._identification_latest_job=None
        # Repeated shortcut presses for an in-flight query share its result.
        # The latest request's context is used, so an earlier source/layer can
        # never receive an application intended for a newer request.
        if (pending is not None and pending[0]==self._identification_request_token
                and pending[1]==job[1]):
            job=pending;pending=None
        window=getattr(self,'_identification_popup',None)
        if job[0]==self._identification_request_token and window is not None and window.winfo_exists():
            if self.data is job[3][0] and self.current_layer==job[3][1]:
                self._set_popup_identification_records(records,job[3])
                self._set_identification_popup_status(job[2],records,errors)
            else:self.identification_status_var.set('Source or layer changed. Identify the current peak again.')
        if pending is not None and pending[0]==self._identification_request_token:
            self._launch_identification_popup_lookup(pending)

    def _apply_popup_identification(self):
        context=getattr(self,'_identification_popup_context',None)
        if context is None or self.data is not context[0] or self.current_layer!=context[1]:
            self.identification_status_var.set('Source or layer changed. Identify the current peak again.');return
        tree=self._identification_popup_tree
        records=[self._identification_popup_records[int(item)] for item in tree.selection()]
        if not records:return
        self.checkpoint('Apply identification match')
        for record in records:self._apply_identification_record(record)
        self.refresh_peak_list();self._refresh_selected_peak_tree();self._update_peak_labels();self._update_roi_peak_labels()
        self.spec_canvas.draw_idle()

    def identify_current_peak(self):
        window=getattr(self,'_identification_popup',None)
        if window is not None and window.winfo_exists():self._close_identification_popup()
        mz=self._identification_target_mz()
        if mz is None:
            messagebox.showinfo(APP_TITLE,"Click a peak in a spectrum or select a row in Peaks first.",parent=self); return
        if not any((self.identify_lipidmaps_var.get(),self.identify_pubchem_var.get(),self.identify_local_var.get())):
            messagebox.showinfo(APP_TITLE,"Select at least one online or local database source.",parent=self); return
        self.set_busy(True,f"Identifying m/z {self._format_mz(mz)}…")
        try: records,errors=self._identify_mz(mz)
        finally: self.set_busy(False)
        self._refresh_identification_results(records)
        self.identification_status_var.set(f"m/z {self._format_mz(mz)}: {len(records)} candidate(s)." + (f" {len(errors)} source warning(s)." if errors else ""))
        if errors and not records:
            messagebox.showwarning(APP_TITLE, "Identification sources reported:\n\n" + "\n".join(errors), parent=self)

    def bulk_identify_peaks(self):
        window=getattr(self,'_identification_popup',None)
        if window is not None and window.winfo_exists():self._close_identification_popup()
        if not self.data: return
        selected=list(self.peak_tree.selection()) if hasattr(self,"peak_tree") else []
        items=selected or list(self.peak_tree.get_children())
        mzs=[]
        for item in items:
            try: mzs.append(float(self.data.mz[int(item)]))
            except Exception: pass
        if not mzs:
            messagebox.showinfo(APP_TITLE,"No peaks are available in the current Peaks view.",parent=self); return
        online=bool(self.identify_lipidmaps_var.get() or self.identify_pubchem_var.get())
        if online and len(mzs)>50:
            if not messagebox.askyesno(APP_TITLE,f"Bulk identification will make online requests for {len(mzs)} peaks and may take a long time. Continue?",parent=self): return
        results=[]; errors=[]
        self.set_busy(True,f"Bulk identifying {len(mzs)} peak(s)…")
        try:
            for n,mz in enumerate(mzs,1):
                self.status_var.set(f"Bulk identification {n}/{len(mzs)} — m/z {self._format_mz(mz)}")
                recs,errs=self._identify_mz(mz,quiet=True); errors.extend(errs)
                if recs: results.append(recs[0])
                self.update_idletasks()
        finally: self.set_busy(False)
        self._refresh_identification_results(results)
        self.identification_status_var.set(f"Bulk identification: best candidate found for {len(results)} of {len(mzs)} peak(s).")
        if errors and not results:
            messagebox.showwarning(APP_TITLE, "Identification sources reported:\n\n" + "\n".join(errors[:20]), parent=self)

    def _apply_identification_record(self, rec):
        if not self.data: return
        mz=float(rec.get("query_mz")); peaks=self.data.peak_indices(self.current_layer)
        if not peaks.size:return
        idx=int(peaks[int(abs(self.data.mz[peaks]-mz).argmin())]); actual=float(self.data.mz[idx]); key=self._peak_key(actual)
        if rec.get("name"): self.peak_annotations[key]=str(rec.get("name"))
        meta=self.peak_metadata.setdefault(key,{})
        for src,dst in (("formula","formula"),("ion","adduct"),("database","database"),("database_id","database_id")):
            val=str(rec.get(src,"") or "")
            if val: meta[dst]=val
        if rec.get("ppm_error") is not None: meta["ppm_error"]=float(rec.get("ppm_error"))
        if rec.get("matched_mz") is not None: meta["matched_mass"]=float(rec.get("matched_mz"))
        if rec.get("delta") is not None: meta["mass_delta_da"]=float(rec.get("delta"))

    def apply_selected_identification(self):
        if not hasattr(self,"identification_tree"):return
        sel=self.identification_tree.selection()
        if not sel:return
        self.checkpoint("Apply identification match")
        for item in sel:
            try:self._apply_identification_record(self._identification_results[int(item)])
            except Exception:pass
        self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle()

    def apply_best_identifications(self):
        if not self._identification_results:return
        best={}
        for rec in self._identification_results:
            q=float(rec.get("query_mz",0)); err=abs(float(rec.get("ppm_error",float("inf"))))
            if q not in best or err<best[q][0]: best[q]=(err,rec)
        self.checkpoint("Apply best identification matches")
        for _err,rec in best.values():self._apply_identification_record(rec)
        self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle()

    def edit_selected_peak_details(self):
        if not self.data:
            return
        sel = self.peak_tree.selection()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select a peak first.", parent=self); return
        idx = int(sel[0]); mz = float(self.data.mz[idx]); key = self._peak_key(mz)
        meta = dict(self.peak_metadata.get(key, {}))
        win = tk.Toplevel(self); win.title(f"Peak details — m/z {self._format_mz(mz)}"); win.transient(self); win.resizable(False, False)
        outer = ttk.Frame(win, padding=12); outer.pack(fill=tk.BOTH, expand=True)
        fields = [
            ("Annotation", "annotation", self.peak_annotations.get(key, "")),
            ("Formula", "formula", meta.get("formula", "")),
            ("Adduct", "adduct", meta.get("adduct", "")),
            ("Database", "database", meta.get("database", "")),
            ("Database ID", "database_id", meta.get("database_id", "")),
            ("Notes", "notes", meta.get("notes", "")),
        ]
        vars_ = {}
        for row, (label, name, value) in enumerate(fields):
            ttk.Label(outer, text=label + ":").grid(row=row, column=0, sticky="w", pady=3)
            var = tk.StringVar(value=str(value)); vars_[name] = var
            ttk.Entry(outer, textvariable=var, width=48).grid(row=row, column=1, sticky="ew", padx=(8,0), pady=3)
        outer.columnconfigure(1, weight=1)
        buttons = ttk.Frame(outer); buttons.grid(row=len(fields), column=0, columnspan=2, sticky="ew", pady=(10,0))
        def save():
            self.checkpoint("Edit peak details")
            annotation = vars_["annotation"].get().strip()
            if annotation: self.peak_annotations[key] = annotation
            else: self.peak_annotations.pop(key, None)
            m = self.peak_metadata.setdefault(key, {})
            for name in ("formula", "adduct", "database", "database_id", "notes"):
                value = vars_[name].get().strip()
                if value: m[name] = value
                else: m.pop(name, None)
            self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle(); win.destroy()
        ttk.Button(buttons, text="Save", command=save).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5,0))
        win.grab_set(); win.focus_force()

    def search_online_database_selected_peak(self):
        provider = getattr(self, "online_database_var", None)
        provider = provider.get().strip() if provider is not None else "LIPID MAPS"
        if provider == "PubChem":
            return self.search_pubchem_selected_peak()
        return self.search_lipidmaps_selected_peak()

    def search_pubchem_selected_peak(self):
        if not self.data:
            return
        sel = self.peak_tree.selection()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select one peak in the Peaks tab first.", parent=self); return
        try:
            idx = int(sel[0]); mz = float(self.data.mz[idx])
            ppm = max(0.01, float(self.lipidmaps_ppm_var.get()))
        except Exception as exc:
            messagebox.showwarning(APP_TITLE, f"Invalid PubChem search settings:\n\n{exc}", parent=self); return
        adduct = self.lipidmaps_adduct_var.get().strip() or "M+H"
        self.set_busy(True, f"Searching PubChem for m/z {self._format_mz(mz)}…")
        try:
            records, info = _fetch_pubchem_candidates(mz, adduct, ppm)
        except Exception as exc:
            self.set_busy(False)
            messagebox.showerror(APP_TITLE, f"PubChem search failed:\n\n{exc}", parent=self); return
        finally:
            self.set_busy(False)
        if not records:
            low, high = info.get("neutral_range", (float("nan"), float("nan")))
            messagebox.showinfo(
                APP_TITLE,
                f"No PubChem monoisotopic-mass matches were found for m/z {self._format_mz(mz)} at ±{ppm:g} ppm ({adduct}).\n\n"
                f"Neutral mass range searched: {low:.7f}–{high:.7f} Da.",
                parent=self,
            ); return
        title = "PubChem matches"
        if info.get("truncated"):
            title += f" — first {info.get('used_hits')} of {info.get('total_hits')} mass hits"
        self._show_generic_database_results(mz, adduct, records, title=title)

    def search_lipidmaps_selected_peak(self):
        if not self.data:
            return
        sel = self.peak_tree.selection()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select one peak in the Peaks tab first.", parent=self); return
        try:
            idx = int(sel[0]); mz = float(self.data.mz[idx])
            ppm = max(0.01, float(self.lipidmaps_ppm_var.get()))
        except Exception as exc:
            messagebox.showwarning(APP_TITLE, f"Invalid LIPID MAPS search settings:\n\n{exc}", parent=self); return
        adduct = self.lipidmaps_adduct_var.get().strip() or "M+H"
        requested_tol_da = abs(mz) * ppm * 1e-6
        self.set_busy(True, f"Searching LIPID MAPS for m/z {self._format_mz(mz)}…")
        try:
            records, diagnostics, used_tol_da = _fetch_lipidmaps_candidates(mz, adduct, requested_tol_da)
        finally:
            self.set_busy(False)
        if not records:
            details = _format_search_diagnostics(diagnostics)
            win = tk.Toplevel(self); win.title("LIPID MAPS search — no usable candidates"); win.transient(self); win.geometry("900x520")
            outer = ttk.Frame(win, padding=10); outer.pack(fill=tk.BOTH, expand=True)
            ttk.Label(outer, text=(
                f"No usable LIPID MAPS candidate rows were returned for m/z {self._format_mz(mz)} ({adduct}).\n"
                f"Requested tolerance: ±{ppm:g} ppm ({requested_tol_da:.6g} Da). Service tolerance used: ±{used_tol_da:.6g} Da.\n\n"
                "The diagnostic information below shows exactly what each live endpoint returned."
            ), justify="left", wraplength=850).pack(anchor="w")
            box = tk.Text(outer, wrap="word", height=20); box.pack(fill=tk.BOTH, expand=True, pady=(8,0)); box.insert("1.0", details or "No endpoint diagnostics available."); box.configure(state="disabled")
            ttk.Button(outer, text="Close", command=win.destroy).pack(anchor="e", pady=(8,0))
            return
        self._show_lipidmaps_results(mz, adduct, records)

    def search_local_libraries_selected_peak(self):
        if not self.data:
            return
        sel = self.peak_tree.selection()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select one peak in the Peaks tab first.", parent=self); return
        try:
            idx = int(sel[0]); mz = float(self.data.mz[idx]); ppm = max(0.01, float(self.lipidmaps_ppm_var.get()))
        except Exception as exc:
            messagebox.showwarning(APP_TITLE, f"Invalid local-library search settings:\n\n{exc}", parent=self); return
        adduct = self.lipidmaps_adduct_var.get().strip() or "M+H"
        root = self.winfo_toplevel()
        matcher = getattr(root, "match_enabled_local_libraries", None)
        if matcher is None:
            messagebox.showinfo(APP_TITLE, "No workspace library manager is available.", parent=self); return
        self.set_busy(True, f"Searching local libraries for m/z {self._format_mz(mz)}…")
        try:
            records, errors = matcher(mz, adduct, ppm)
        finally:
            self.set_busy(False)
        if errors:
            messagebox.showwarning(APP_TITLE, "Some enabled libraries could not be searched:\n\n" + "\n".join(errors), parent=self)
        if not records:
            messagebox.showinfo(APP_TITLE, f"No enabled local-library matches were found for m/z {self._format_mz(mz)} at ±{ppm:g} ppm ({adduct}).", parent=self); return
        self._show_generic_database_results(mz, adduct, records, title="Local library matches")

    def _show_generic_database_results(self, query_mz, adduct, records, title="Database matches"):
        win = tk.Toplevel(self); win.title(f"{title} — m/z {self._format_mz(query_mz)}"); win.transient(self); win.geometry("1180x500")
        outer = ttk.Frame(win, padding=8); outer.pack(fill=tk.BOTH, expand=True)
        columns = ("database", "name", "formula", "database_id", "ion", "mass", "ppm")
        tree = OutlineTreeview(outer, columns=columns, show="headings", selectmode="browse")
        for c, label, width in (("database","Database",140),("name","Name",280),("formula","Formula",130),("database_id","Database ID",130),("ion","Ion",90),("mass","Matched m/z",120),("ppm","Error (ppm)",100)):
            tree.heading(c, text=label); tree.column(c, width=width)
        normalized = []
        for rec in records:
            try:
                mass = float(rec.get("matched_mz")); ppm = float(rec.get("ppm_error")); mass_text=f"{mass:.6f}"; ppm_text=f"{ppm:+.2f}"
            except Exception:
                continue
            item = dict(rec); normalized.append(item)
            tree.insert("", "end", iid=str(len(normalized)-1), values=(rec.get("database",""), rec.get("name",""), rec.get("formula",""), rec.get("database_id",""), rec.get("ion",adduct), mass_text, ppm_text))
        tree.pack(fill=tk.BOTH, expand=True)
        ttk.Label(outer, text="Local-library precursor-mass matches. A mass match is a candidate annotation, not a confirmed identification.", wraplength=1100).pack(anchor="w", pady=(5,4))
        buttons=ttk.Frame(outer); buttons.pack(fill=tk.X)
        def apply():
            sel=tree.selection()
            if not sel: return
            rec=normalized[int(sel[0])]; psel=self.peak_tree.selection()
            if not psel: return
            idx=int(psel[0]); mz=float(self.data.mz[idx]); key=self._peak_key(mz); self.checkpoint("Apply local-library match")
            if rec.get("name"): self.peak_annotations[key]=str(rec.get("name"))
            meta=self.peak_metadata.setdefault(key,{})
            for ksrc,kdst in (("formula","formula"),("ion","adduct"),("database","database"),("database_id","database_id")):
                val=str(rec.get(ksrc,""))
                if val: meta[kdst]=val
            meta["ppm_error"]=float(rec.get("ppm_error",0.0)); meta["matched_mass"]=float(rec.get("matched_mz")); meta["mass_delta_da"]=float(rec.get("delta",0.0))
            self.refresh_peak_list(); self._refresh_selected_peak_tree(); self._update_peak_labels(); self._update_roi_peak_labels(); self.spec_canvas.draw_idle(); win.destroy()
        ttk.Button(buttons,text="Apply selected match to peak",command=apply).pack(side=tk.LEFT)
        ttk.Button(buttons,text="Close",command=win.destroy).pack(side=tk.RIGHT)
        tree.bind("<Double-1>",lambda _e:apply())

    def _show_lipidmaps_results(self, query_mz, adduct, records):
        win = tk.Toplevel(self)
        win.title(f"LIPID MAPS matches — m/z {self._format_mz(query_mz)}")
        win.transient(self)
        win.geometry("1100x470")
        outer = ttk.Frame(win, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        columns = ("name", "formula", "ion", "mass", "delta", "ppm")
        tree = OutlineTreeview(outer, columns=columns, show="headings", selectmode="browse")
        for c, label, width in (
            ("name", "Name", 320),
            ("formula", "Formula", 150),
            ("ion", "Ion", 105),
            ("mass", "Matched m/z", 130),
            ("delta", "Delta (Da)", 110),
            ("ppm", "Error (ppm)", 100),
        ):
            tree.heading(c, text=label)
            tree.column(c, width=width)

        normalized = []
        for i, rec in enumerate(records):
            name = str(_pick(rec, "name", "common_name", "sys_name", "abbrev", "abbreviation")).strip()
            formula = str(_pick(rec, "formula")).strip()
            lm_id = str(_pick(rec, "lm_id", "lmid", "lm id")).strip()
            ion_raw = str(_pick(rec, "ion", "adduct", "ion type")).strip()
            mass_raw = _pick(
                rec, "Matched m/z", "matched_mz", "matchedmz",
                "mz", "m/z", "exactmass", "exact_mass", "mass"
            )
            delta_raw = _pick(rec, "Delta", "delta_da", "mass_error", "difference")
            try:
                mass = float(str(mass_raw).strip())
                ppm = (mass - query_mz) / query_mz * 1e6 if query_mz else float("nan")
                mass_text = f"{mass:.6f}"
                ppm_text = f"{ppm:+.2f}"
            except Exception:
                mass = None
                ppm = None
                mass_text = str(mass_raw).strip()
                ppm_text = ""
            try:
                delta = float(str(delta_raw).strip())
                delta_text = f"{delta:+.6f}"
            except Exception:
                delta = (mass - query_mz) if mass is not None else None
                delta_text = f"{delta:+.6f}" if delta is not None else str(delta_raw).strip()

            # A selectable result must contain a real numeric matched mass and
            # at least a name or formula. Never let the fallback adduct turn an
            # error/status row into a blank candidate.
            if mass is None or not (name or formula):
                continue
            ion = ion_raw or adduct

            normalized.append({
                "name": name, "formula": formula, "lm_id": lm_id,
                "ion": ion, "mass": mass, "delta": delta,
                "ppm_error": ppm, "raw": rec,
            })
            tree.insert(
                "", "end", iid=str(len(normalized) - 1),
                values=(name, formula, ion, mass_text, delta_text, ppm_text),
            )

        tree.pack(fill=tk.BOTH, expand=True)
        if not normalized:
            ttk.Label(
                outer,
                text=(
                    "The LIPID MAPS service returned data, but no candidate rows could be parsed. "
                    "The response format may have changed."
                ),
            ).pack(anchor="w", pady=(5, 4))
        else:
            ttk.Label(
                outer,
                text=(
                    "Precursor-mass candidates returned by the LIPID MAPS moverz service. "
                    "These are mass matches, not confirmed identifications. "
                    "The moverz table does not necessarily provide an LM ID for each virtual lipid candidate."
                ),
            ).pack(anchor="w", pady=(5, 4))

        buttons = ttk.Frame(outer)
        buttons.pack(fill=tk.X)

        def apply():
            sel = tree.selection()
            if not sel:
                return
            rec = normalized[int(sel[0])]
            psel = self.peak_tree.selection()
            if not psel:
                return
            idx = int(psel[0])
            mz = float(self.data.mz[idx])
            key = self._peak_key(mz)
            self.checkpoint("Apply LIPID MAPS match")
            if rec["name"]:
                self.peak_annotations[key] = rec["name"]
            meta = self.peak_metadata.setdefault(key, {})
            meta.update({
                "formula": rec["formula"],
                "adduct": adduct,
                "database": "LIPID MAPS",
            })
            if rec["lm_id"]:
                meta["database_id"] = rec["lm_id"]
            else:
                meta.pop("database_id", None)
            if rec["ppm_error"] is not None:
                meta["ppm_error"] = float(rec["ppm_error"])
            if rec["mass"] is not None:
                meta["matched_mass"] = float(rec["mass"])
            if rec["delta"] is not None:
                meta["mass_delta_da"] = float(rec["delta"])
            self.refresh_peak_list()
            self._refresh_selected_peak_tree()
            self._update_peak_labels()
            self._update_roi_peak_labels()
            self.spec_canvas.draw_idle()
            win.destroy()

        ttk.Button(buttons, text="Apply selected match to peak", command=apply).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Close", command=win.destroy).pack(side=tk.RIGHT)
        tree.bind("<Double-1>", lambda _e: apply())

