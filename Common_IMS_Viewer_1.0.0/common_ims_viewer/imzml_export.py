"""imzML export support using pyimzML."""
from __future__ import annotations

import os
from tkinter import filedialog, messagebox

import numpy as np

from .constants import APP_TITLE


class ImzMLExportMixin:
    def export_imzml(self):
        if not self.data:
            return
        initial = os.path.splitext(os.path.basename(self.current_file))[0] + ".imzML"
        path = filedialog.asksaveasfilename(
            parent=self, title="Export imzML", initialfile=initial, defaultextension=".imzML",
            filetypes=[("imzML", "*.imzML"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            from pyimzml.ImzMLWriter import ImzMLWriter
        except Exception:
            messagebox.showerror(
                APP_TITLE,
                "imzML export requires pyimzML. Install the requirements for this viewer (pip install -r requirements.txt) and try again.",
                parent=self,
            )
            return

        polarity = str(self.data.metadata.get("polarity", "")).strip().lower()
        if polarity.startswith("pos") or polarity in {"+", "1", "positive"}:
            polarity = "positive"
        elif polarity.startswith("neg") or polarity in {"-", "-1", "negative"}:
            polarity = "negative"
        else:
            polarity = None
        spec_type = "centroid" if self.data.representation == "centroid" else "profile"
        # Every spectrum in the canonical/legacy formats shares one mass axis, so
        # imzML continuous mode avoids writing an identical m/z array per pixel.
        mode = "continuous"
        base = os.path.splitext(path)[0]
        out_imzml = base + ".imzML"
        out_ibd = base + ".ibd"
        self.set_busy(True, "Exporting imzML…")
        try:
            with ImzMLWriter(
                out_imzml, mz_dtype=np.float64, intensity_dtype=np.float32,
                mode=mode, spec_type=spec_type, polarity=polarity,
            ) as writer:
                total = len(self.data.layers) * self.data.n_pixels
                done = 0
                for li, _layer in enumerate(self.data.layers):
                    ram = self.data._ram_matrix(li)
                    for start in range(0, self.data.n_pixels, 512):
                        stop = min(self.data.n_pixels, start + 512)
                        if ram is not None:
                            rows = np.asarray(ram[start:stop, :], dtype=np.float32)
                        else:
                            rows = self.data._read_pixel_rows(li, np.arange(start, stop, dtype=np.int64)).astype(np.float32, copy=False)
                        for local, intensities in enumerate(rows):
                            p = start + local
                            x = (p % self.data.xpixels) + 1
                            y = (p // self.data.xpixels) + 1
                            z = li + 1
                            writer.addSpectrum(self.data.mz, intensities, (int(x), int(y), int(z)))
                        done += stop - start
                        self.status_var.set(f"Exporting imzML: {done:,}/{total:,} pixel spectra")
                        self.update_idletasks()
            self.status_var.set(f"imzML export complete: {out_imzml}")
            messagebox.showinfo(APP_TITLE, f"imzML export complete.\n\n{out_imzml}\n{out_ibd}", parent=self)
        except Exception as exc:
            for candidate in (out_imzml, out_ibd):
                try:
                    if os.path.exists(candidate):
                        os.remove(candidate)
                except Exception:
                    pass
            messagebox.showerror(APP_TITLE, f"imzML export failed:\n\n{exc}", parent=self)
        finally:
            self.set_busy(False)
