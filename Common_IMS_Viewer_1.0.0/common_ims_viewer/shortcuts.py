"""Configurable keyboard shortcuts active in the experiment Viewer."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .responsive import OutlineTreeview
from .constants import APP_TITLE
from .settings import normalize_view_settings, save_global_settings


def _descends_from(widget, ancestor):
    w = widget
    while w is not None:
        if w is ancestor:
            return True
        w = getattr(w, "master", None)
    return False


def _scope_button_actions(scope_root, prefix: str, skip_subtree=None):
    """Return stable-ish semantic IDs for all persistent ttk.Button descendants."""
    rows = []

    def context_for(button):
        parts = []
        child = button
        parent = getattr(child, "master", None)
        while parent is not None and child is not scope_root:
            if isinstance(parent, ttk.Notebook):
                try:
                    title = str(parent.tab(child, "text")).strip()
                    if title:
                        parts.append(title)
                except tk.TclError:
                    pass
            if isinstance(child, ttk.LabelFrame):
                try:
                    label = str(child.cget("text")).strip()
                    if label:
                        parts.append(label)
                except tk.TclError:
                    pass
            if parent is scope_root:
                break
            child, parent = parent, getattr(parent, "master", None)
        parts.reverse()
        return parts

    def walk(widget):
        for child in widget.winfo_children():
            if isinstance(child,tk.Toplevel):
                continue  # Temporary dialog buttons are not persistent actions.
            if skip_subtree is not None and _descends_from(child, skip_subtree):
                continue
            if isinstance(child, (ttk.Button, tk.Button)):
                text = str(child.cget("text") or "Button").strip()
                ctx = context_for(child)
                label = " / ".join(ctx + [text]) if ctx else text
                rows.append((label, child))
            walk(child)

    walk(scope_root)
    counts = {}
    result = {}
    for label, button in rows:
        n = counts.get(label, 0) + 1
        counts[label] = n
        full_label = label if n == 1 else f"{label} [{n}]"
        action_id = f"{prefix}::{full_label}"
        result[action_id] = {"label": full_label, "button": button, "scope": prefix}
    return result


def shortcut_to_tk_sequence(shortcut: str):
    parts = [p.strip() for p in str(shortcut).split("+") if p.strip()]
    if not parts:
        return None
    mods, key = [], parts[-1]
    for p in parts[:-1]:
        low = p.lower()
        if low in ("ctrl", "control"): mods.append("Control")
        elif low == "shift": mods.append("Shift")
        elif low in ("alt", "option"): mods.append("Alt")
        elif low in ("cmd", "command", "meta"): mods.append("Meta")
    keymap = {
        "enter": "Return", "return": "Return", "space": "space", "tab": "Tab",
        "backspace": "BackSpace", "delete": "Delete", "home": "Home", "end": "End",
        "left": "Left", "right": "Right", "up": "Up", "down": "Down",
        "pageup": "Prior", "pagedown": "Next", "escape": "Escape", "esc": "Escape",
    }
    k = keymap.get(key.lower(), key)
    if len(k) == 1:
        k = k.lower()
    return "<" + "-".join(mods + [k]) + ">"


def _captured_shortcut(event):
    keysym = str(event.keysym or "")
    if keysym in {"Control_L", "Control_R", "Shift_L", "Shift_R", "Alt_L", "Alt_R", "Meta_L", "Meta_R", "Super_L", "Super_R"}:
        return None
    if keysym == "Escape":
        return "__CANCEL__"
    mods = []
    state = int(getattr(event, "state", 0) or 0)
    if state & 0x0004: mods.append("Ctrl")
    if state & 0x0001: mods.append("Shift")
    if state & 0x0008 or state & 0x20000: mods.append("Alt")
    # Some Tk/X11 environments report a sticky Mod1/Alt bit for an ordinary
    # printable key in this modal capture window. Prefer the requested bare
    # single-key binding in that case; Ctrl/Shift combinations remain explicit.
    if len(keysym) == 1 and mods == ["Alt"]:
        mods = []
    pretty = {
        "Return": "Enter", "space": "Space", "BackSpace": "Backspace",
        "Prior": "PageUp", "Next": "PageDown", "Escape": "Esc",
    }.get(keysym, keysym.upper() if len(keysym) == 1 else keysym)
    return "+".join(mods + [pretty])


class ShortcutMixin:
    def _build_keyboard_shortcuts_section(self, parent):
        frame = ttk.LabelFrame(parent, text="Keyboard shortcuts", padding=10)
        frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.shortcuts_frame = frame
        ttk.Label(frame, text="Shortcuts are active in the experiment Viewer tab. Select an action and press Set shortcut to remap it.", wraplength=920, justify="left").pack(anchor="w", pady=(0, 5))
        tf = ttk.Frame(frame); tf.pack(fill=tk.BOTH, expand=True)
        self.shortcut_tree = OutlineTreeview(tf, columns=("shortcut",), show="tree headings", height=12, selectmode="browse")
        self.shortcut_tree.heading("#0", text="Button / action")
        self.shortcut_tree.heading("shortcut", text="Shortcut")
        self.shortcut_tree.column("#0", width=620); self.shortcut_tree.column("shortcut", width=140)
        ysb = ttk.Scrollbar(tf, orient="vertical", command=self.shortcut_tree.yview); self.shortcut_tree.configure(yscrollcommand=ysb.set)
        self.shortcut_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); ysb.pack(side=tk.RIGHT, fill=tk.Y)
        row = ttk.Frame(frame); row.pack(fill=tk.X, pady=(5,0))
        self.shortcut_set_button = ttk.Button(row, text="Set shortcut…", command=self.set_selected_shortcut); self.shortcut_set_button.pack(side=tk.LEFT)
        self.shortcut_clear_button = ttk.Button(row, text="Clear shortcut", command=self.clear_selected_shortcut); self.shortcut_clear_button.pack(side=tk.LEFT, padx=(5,0))
        self.shortcut_refresh_button = ttk.Button(row, text="Refresh button list", command=self.refresh_shortcut_actions); self.shortcut_refresh_button.pack(side=tk.LEFT, padx=(5,0))
        self.refresh_shortcut_actions()

    def _workspace_actions(self):
        actions = _scope_button_actions(self, "workspace")
        # ExperimentView children are represented by a single generic experiment
        # catalog below rather than duplicated once per open file.
        for action_id in list(actions):
            button = actions[action_id]["button"]
            if any(_descends_from(button, view) for view in getattr(self, "_experiments", [])):
                actions.pop(action_id, None)
        return actions

    def _experiment_actions(self, view=None):
        view = view or (self._experiments[0] if getattr(self, "_experiments", []) else None)
        if view is None:
            return {}
        return _scope_button_actions(view, "experiment")

    def refresh_shortcut_actions(self):
        actions = self._workspace_actions() if hasattr(self, "winfo_children") else {}
        actions.update(self._experiment_actions())
        self._shortcut_actions = actions
        settings = normalize_view_settings(getattr(self, "global_view_settings", {}))
        mappings = dict(settings.get("keyboard_shortcuts", {}))
        # Preserve the two long-standing button shortcuts as defaults. Everything
        # else intentionally remains unassigned until the user chooses a key.
        if not any(v.lower() == "ctrl+z" for v in mappings.values()):
            undo = next((k for k in actions if k.startswith("experiment::") and k.endswith("Undo")), None)
            if undo: mappings.setdefault(undo, "Ctrl+Z")
        if not any(v.lower() == "ctrl+y" for v in mappings.values()):
            redo = next((k for k in actions if k.startswith("experiment::") and k.endswith("Redo")), None)
            if redo: mappings.setdefault(redo, "Ctrl+Y")
        self._shortcut_mappings = mappings
        if hasattr(self, "shortcut_tree"):
            self.shortcut_tree.delete(*self.shortcut_tree.get_children())
            for i, (action_id, info) in enumerate(sorted(actions.items(), key=lambda kv: (kv[1]["scope"], kv[1]["label"].lower()))):
                prefix = "Experiment" if info["scope"] == "experiment" else "Workspace"
                self.shortcut_tree.insert("", "end", iid=action_id, text=f"{prefix}: {info['label']}", values=(mappings.get(action_id, ""),))
        self._apply_shortcut_bindings()

    def _resolve_shortcut_button(self, action_id):
        if action_id.startswith("experiment::"):
            view = self.current_experiment() if hasattr(self, "current_experiment") else None
            if view is None:return None
            actions = self._experiment_actions(view)
            info = actions.get(action_id)
            return info.get("button") if info else None
        info = getattr(self, "_shortcut_actions", {}).get(action_id)
        return info.get("button") if info else None

    def _invoke_shortcut_action(self, action_id):
        view = self.current_experiment()
        if view is None or view.notebook.select() != str(view.viewer_tab):
            return None
        button = self._resolve_shortcut_button(action_id)
        if button is None:
            return "break"
        try:
            if isinstance(button, ttk.Button):
                enabled = "disabled" not in button.state()
            else:
                enabled = str(button.cget("state")) != "disabled"
            if enabled:
                if button is getattr(view, 'identify_button', None):
                    view.identify_current_peak_from_shortcut()
                else:button.invoke()
        except (tk.TclError, AttributeError):
            pass
        return "break"

    def _apply_shortcut_bindings(self):
        for sequence, binding in getattr(self, "_shortcut_bindings", {}).items():
            self.unbind(sequence, binding)
        self._shortcut_bindings = {}
        for action_id, shortcut in getattr(self, "_shortcut_mappings", {}).items():
            if action_id not in getattr(self, "_shortcut_actions", {}):
                continue
            sequence = shortcut_to_tk_sequence(shortcut)
            if not sequence or sequence in self._shortcut_bindings:
                continue
            self._shortcut_bindings[sequence] = self.bind(
                sequence, lambda _e, aid=action_id: self._invoke_shortcut_action(aid), add="+")

    def _save_shortcut_mappings(self):
        values = normalize_view_settings(getattr(self, "global_view_settings", {}))
        values["keyboard_shortcuts"] = dict(getattr(self, "_shortcut_mappings", {}))
        self.global_view_settings = normalize_view_settings(values)
        save_global_settings(self.global_view_settings)

    def set_selected_shortcut(self):
        if not hasattr(self, "shortcut_tree") or not self.shortcut_tree.selection():
            messagebox.showinfo(APP_TITLE, "Select a button/action first.", parent=self); return
        action_id = self.shortcut_tree.selection()[0]
        win = tk.Toplevel(self); win.title("Set keyboard shortcut"); win.transient(self); win.resizable(False, False)
        outer = ttk.Frame(win, padding=14); outer.pack(fill=tk.BOTH, expand=True)
        ttk.Label(outer, text="Press the desired key combination. Escape cancels.", wraplength=420).pack(anchor="w")
        current = self._shortcut_mappings.get(action_id, "Unassigned")
        label = ttk.Label(outer, text=f"Current: {current}", font=("TkDefaultFont", 11, "bold")); label.pack(anchor="w", pady=(8,0))
        win.grab_set(); win.focus_force()

        def capture(event):
            shortcut = _captured_shortcut(event)
            if shortcut is None: return "break"
            if shortcut == "__CANCEL__": win.destroy(); return "break"
            conflicts = [k for k,v in self._shortcut_mappings.items() if v.lower() == shortcut.lower() and k != action_id]
            if conflicts:
                other = getattr(self, "_shortcut_actions", {}).get(conflicts[0], {}).get("label", conflicts[0])
                if not messagebox.askyesno(APP_TITLE, f"{shortcut} is already assigned to:\n\n{other}\n\nReassign it?", parent=win):
                    return "break"
                for k in conflicts: self._shortcut_mappings.pop(k, None)
            self._shortcut_mappings[action_id] = shortcut
            self._save_shortcut_mappings(); win.destroy(); self.refresh_shortcut_actions(); return "break"
        win.bind("<KeyPress>", capture)

    def clear_selected_shortcut(self):
        if not hasattr(self, "shortcut_tree") or not self.shortcut_tree.selection(): return
        action_id = self.shortcut_tree.selection()[0]
        self._shortcut_mappings.pop(action_id, None)
        self._save_shortcut_mappings(); self.refresh_shortcut_actions()
