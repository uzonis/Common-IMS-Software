"""Landmark-assisted optical-image registration."""
from __future__ import annotations

import cmath
import math
from tkinter import messagebox

from .constants import APP_TITLE


class LandmarkRegistrationMixin:
    def _init_landmarks(self):
        self.landmarks_ims = []
        self.landmarks_optical = []
        self._landmark_capture = ""
        self._landmark_temp_ims = None
        self._landmark_artists = []

    def start_landmark_pair(self):
        if self.optical_source is None:
            messagebox.showinfo(APP_TITLE, "Load an optical image before adding registration landmarks.", parent=self); return
        self._landmark_capture = "ims"
        self._landmark_temp_ims = None
        self.measurement_mode_var.set("None")
        self.status_var.set("Landmark pair: click the target point in the IMS image first.")

    def _landmark_click(self, x, y):
        if not self._landmark_capture:
            return False
        if self._landmark_capture == "ims":
            self._landmark_temp_ims = (float(x), float(y)); self._landmark_capture = "optical"
            self.status_var.set("Landmark pair: now click the corresponding point on the optical image.")
            return True
        self.checkpoint("Add registration landmark")
        self.landmarks_ims.append(tuple(self._landmark_temp_ims))
        self.landmarks_optical.append((float(x), float(y)))
        self._landmark_capture = ""; self._landmark_temp_ims = None
        self._refresh_landmark_tree(); self.status_var.set(f"Added landmark pair {len(self.landmarks_ims)}.")
        return True

    def _refresh_landmark_tree(self):
        if hasattr(self, "landmark_tree"):
            for item in self.landmark_tree.get_children(): self.landmark_tree.delete(item)
            for i, (p, q) in enumerate(zip(self.landmarks_ims, self.landmarks_optical)):
                self.landmark_tree.insert("", "end", iid=str(i), values=(f"{p[0]:.2f}, {p[1]:.2f}", f"{q[0]:.2f}, {q[1]:.2f}"))
        for art in getattr(self, "_landmark_artists", []):
            try: art.remove()
            except Exception: pass
        self._landmark_artists = []
        for i, (p, q) in enumerate(zip(self.landmarks_ims, self.landmarks_optical), start=1):
            a, = self.ax_img.plot([p[0]],[p[1]], marker="o", markerfacecolor="none", markeredgecolor="cyan", markersize=8, markeredgewidth=1.5, zorder=25)
            b, = self.ax_img.plot([q[0]],[q[1]], marker="x", color="magenta", markersize=8, markeredgewidth=1.5, zorder=25)
            t = self.ax_img.text(p[0], p[1], str(i), color="cyan", fontsize=7, zorder=26)
            self._landmark_artists.extend([a,b,t])
        if hasattr(self, "img_canvas"): self.img_canvas.draw_idle()

    def remove_selected_landmarks(self):
        if not hasattr(self, "landmark_tree"): return
        inds = sorted((int(x) for x in self.landmark_tree.selection()), reverse=True)
        if not inds: return
        self.checkpoint("Remove registration landmark")
        for i in inds:
            if 0 <= i < len(self.landmarks_ims):
                self.landmarks_ims.pop(i); self.landmarks_optical.pop(i)
        self._refresh_landmark_tree()

    def clear_landmarks(self):
        if not self.landmarks_ims: return
        self.checkpoint("Clear registration landmarks")
        self.landmarks_ims = []; self.landmarks_optical = []; self._refresh_landmark_tree()

    def apply_landmark_registration(self):
        if len(self.landmarks_ims) < 2 or len(self.landmarks_optical) < 2:
            messagebox.showinfo(APP_TITLE, "At least two landmark pairs are required for automatic registration.", parent=self); return
        # Fit p = a*q + b in the complex plane.  This is the least-squares
        # similarity transform: translation + rotation + uniform scale.
        q = [complex(x,y) for x,y in self.landmarks_optical]
        p = [complex(x,y) for x,y in self.landmarks_ims]
        qbar = sum(q)/len(q); pbar = sum(p)/len(p)
        denom = sum(abs(z-qbar)**2 for z in q)
        if denom <= 1e-15:
            messagebox.showerror(APP_TITLE, "Optical landmarks are degenerate; choose separated landmark points.", parent=self); return
        a = sum((z-qbar).conjugate()*(w-pbar) for z,w in zip(q,p)) / denom
        scale = abs(a); angle = math.degrees(cmath.phase(a)); b = pbar - a*qbar
        if not math.isfinite(scale) or scale <= 0:
            messagebox.showerror(APP_TITLE, "Could not calculate a valid landmark transform.", parent=self); return
        self.checkpoint("Apply landmark registration")
        x = float(self.optical_x_var.get()); y = float(self.optical_y_var.get()); w = float(self.optical_w_var.get()); h = float(self.optical_h_var.get())
        center = complex(x+w/2, y+h/2); new_center = a*center + b
        new_w = w*scale; new_h = h*scale
        self.optical_w_var.set(new_w); self.optical_h_var.set(new_h)
        self.optical_x_var.set(new_center.real-new_w/2); self.optical_y_var.set(new_center.imag-new_h/2)
        self.optical_rotation_var.set(float(self.optical_rotation_var.get()) + angle)
        self.update_optical_overlay()
        # Landmark optical coordinates are in the old displayed coordinate system;
        # transform them so markers continue to identify the same optical features.
        self.landmarks_optical = [( (a*complex(qx,qy)+b).real, (a*complex(qx,qy)+b).imag ) for qx,qy in self.landmarks_optical]
        self._refresh_landmark_tree()
        residuals = [abs(complex(px,py)-complex(qx,qy)) for (px,py),(qx,qy) in zip(self.landmarks_ims,self.landmarks_optical)]
        rms = math.sqrt(sum(r*r for r in residuals)/len(residuals)) if residuals else 0.0
        self.status_var.set(f"Landmark registration applied: scale ×{scale:.5g}, rotation {angle:+.3f}°, RMS residual {rms:.3g} pixels.")
