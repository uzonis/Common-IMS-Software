from __future__ import annotations

"""Master-peak generation, review filtering and detector-tuning actions."""

from typing import Any, Dict, List, Optional
import threading
import traceback
import copy
import time
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

from ..models import BatchExportPlan, ConversionCancelled
from ..review_logic import delete_review_peaks, filter_master_result_for_review
from ..orchestration import (
    generate_global_master_table_for_plan,
    generate_per_file_master_tables_for_plan,
    mean_aligned_sumspectrum_for_plan,
    extract_first_peak_preparation_spectrum_for_plan,
    extract_tic_image_for_peak_tuning,
    finalize_generated_master_result,
)
from ..peak_tables import build_spatial_consensus_master_peak_table, spatial_candidate_key
from ..peak_provenance import attach_source_images
from ..peak_config import master_table_cache_key, spectrum_preparation_cache_key
from ..diagnostics import diagnostic_event
from .peak_review_window import PeakReviewWindow
from .spectrum_preparation_window import SpectrumPreparationWindow
from .tic_grid_selector import TICGridSelectorWindow


class ReviewMixin:
    # ------------------------------------------------------------------
    # Post-detection review filters
    # ------------------------------------------------------------------
    def _refresh_review_filter_rows(self):
        if not hasattr(self, "review_filter_rows_frame"):
            return
        for child in self.review_filter_rows_frame.winfo_children():
            child.destroy()
        self.review_filter_rows = []
        ranges = [dict(item) for item in self.peak_ranges]
        if not ranges:
            ranges = [{
                "mass_min": float("-inf"),
                "mass_max": float("inf"),
                "decimal_filter_enabled": False,
                "decimal_lower_bound": 0.0,
                "decimal_upper_bound": 1.0,
            }]
        headers = [
            "Range", "Consensus Δm/z", "Min area", "Min SNR", "Min regions", "Min supporting images",
            "Fractional-m/z filter", "Lower", "Upper",
        ]
        for column, text in enumerate(headers):
            ttk.Label(
                self.review_filter_rows_frame, text=text, font=("Arial", 9, "bold")
            ).grid(row=0, column=column, sticky=tk.W, padx=3)
        for index, cfg in enumerate(ranges):
            lo, hi = float(cfg.get("mass_min", -np.inf)), float(cfg.get("mass_max", np.inf))
            label = f"{lo:g}–{hi:g}" if np.isfinite(lo) and np.isfinite(hi) else "All peaks"
            variables = {
                "mass_min": lo,
                "mass_max": hi,
                "consensus_tolerance_mz": tk.StringVar(value=f"{float(cfg.get('consensus_tolerance_mz', 0.02)):g}"),
                "min_area": tk.StringVar(value="0"),
                "min_snr": tk.StringVar(value="0"),
                "min_regions": tk.StringVar(value="0"),
                "min_images": tk.StringVar(value="0"),
                "decimal_enabled": tk.BooleanVar(value=bool(cfg.get("decimal_filter_enabled", False))),
                "decimal_lower": tk.StringVar(value=f"{float(cfg.get('decimal_lower_bound', 0.0)):g}"),
                "decimal_upper": tk.StringVar(value=f"{float(cfg.get('decimal_upper_bound', 1.0)):g}"),
            }
            self.review_filter_rows.append(variables)
            row = index + 1
            ttk.Label(self.review_filter_rows_frame, text=label).grid(row=row, column=0, sticky=tk.W, padx=3, pady=2)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["consensus_tolerance_mz"], width=11).grid(row=row, column=1, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["min_area"], width=11).grid(row=row, column=2, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["min_snr"], width=9).grid(row=row, column=3, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["min_regions"], width=9).grid(row=row, column=4, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["min_images"], width=9).grid(row=row, column=5, padx=3)
            ttk.Checkbutton(self.review_filter_rows_frame, variable=variables["decimal_enabled"]).grid(row=row, column=6, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["decimal_lower"], width=9).grid(row=row, column=7, padx=3)
            ttk.Entry(self.review_filter_rows_frame, textvariable=variables["decimal_upper"], width=9).grid(row=row, column=8, padx=3)

    def _read_review_filter_settings(self) -> List[Dict[str, Any]]:
        settings: List[Dict[str, Any]] = []
        for index, row in enumerate(self.review_filter_rows):
            try:
                consensus_tolerance = float(row["consensus_tolerance_mz"].get())
                area = float(row["min_area"].get())
                snr = float(row["min_snr"].get())
                regions = int(float(row["min_regions"].get()))
                images = int(row["min_images"].get())
                lower = float(row["decimal_lower"].get())
                upper = float(row["decimal_upper"].get())
            except ValueError as exc:
                raise ValueError(f"Invalid review-filter value in range {index + 1}.") from exc
            if consensus_tolerance < 0 or not np.isfinite(consensus_tolerance):
                raise ValueError("Consensus Δm/z must be finite and non-negative.")
            if not np.isfinite([area, snr]).all() or min(area, snr, regions, images) < 0:
                raise ValueError("Review area, SNR, region and image thresholds must be finite and non-negative.")
            if not 0.0 <= lower <= upper <= 1.0:
                raise ValueError("Fractional-m/z bounds must satisfy 0 <= lower <= upper <= 1.")
            settings.append({
                "mass_min": float(row["mass_min"]),
                "mass_max": float(row["mass_max"]),
                "consensus_tolerance_mz": consensus_tolerance,
                "min_area": area,
                "min_snr": snr,
                "min_regions": regions,
                "min_images": images,
                "decimal_filter_enabled": bool(row["decimal_enabled"].get()),
                "decimal_lower_bound": lower,
                "decimal_upper_bound": upper,
            })
        return settings

    def _set_review_filter_settings(self, settings: Optional[List[Dict[str, Any]]]):
        if not settings:
            return
        for row, cfg in zip(self.review_filter_rows, settings):
            row["consensus_tolerance_mz"].set(str(cfg.get("consensus_tolerance_mz", row["consensus_tolerance_mz"].get())))
            row["min_area"].set(str(cfg.get("min_area", 0.0)))
            row["min_snr"].set(str(cfg.get("min_snr", 0.0)))
            row["min_regions"].set(str(cfg.get("min_regions", 0)))
            row["min_images"].set(str(cfg.get("min_images", 0)))
            row["decimal_enabled"].set(bool(cfg.get("decimal_filter_enabled", False)))
            row["decimal_lower"].set(str(cfg.get("decimal_lower_bound", 0.0)))
            row["decimal_upper"].set(str(cfg.get("decimal_upper_bound", 1.0)))

    def _set_per_file_review_controls(self, enabled: bool) -> None:
        widgets = (
            getattr(self, "per_file_previous_btn", None),
            getattr(self, "per_file_next_btn", None),
            getattr(self, "per_file_review_selector", None),
            getattr(self, "per_file_approve_btn", None),
            getattr(self, "per_file_cancel_btn", None),
        )
        for widget in widgets:
            if widget is None:
                continue
            try:
                widget.state(["!disabled"] if enabled else ["disabled"])
            except Exception:
                pass

    def _active_review_context(self):
        """Return (cache, result, plan, per_file_index) for the active review."""
        if self._get_master_peak_mode() in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi"):
            cache = self.per_file_peak_preview_cache or {}
            results = cache.get("results")
            plan = cache.get("plan")
            if isinstance(results, list) and results and isinstance(plan, BatchExportPlan):
                index = max(0, min(int(self.per_file_review_index), len(results) - 1))
                if isinstance(results[index], dict):
                    return cache, results[index], plan, index
        cache = self.master_peak_preview_cache or {}
        result = cache.get("result")
        plan = cache.get("plan")
        if isinstance(result, dict) and isinstance(plan, BatchExportPlan):
            return cache, result, plan, None
        return None, None, None, None

    def _per_file_review_labels(self, results):
        labels = []
        total = len(results)
        for index, result in enumerate(results):
            name = str(result.get("source_name") or Path(str(result.get("source_path", ""))).name or f"Input {index + 1}")
            labels.append(f"{index + 1}/{total}  {name}  —  {len(result.get('mzs', [])):,} peaks")
        return labels

    def _show_per_file_review(self, index: int, *, mark_viewed: bool = True) -> None:
        cache = self.per_file_peak_preview_cache or {}
        results = cache.get("results")
        plan = cache.get("plan")
        if not isinstance(results, list) or not results or not isinstance(plan, BatchExportPlan):
            messagebox.showinfo("Per-file peak review", "Generate the per-file peak tables first.")
            return
        index = max(0, min(int(index), len(results) - 1))
        self.per_file_review_index = index
        if mark_viewed:
            self.per_file_review_viewed.add(index)
        labels = self._per_file_review_labels(results)
        if hasattr(self, "per_file_review_selector"):
            self.per_file_review_selector.configure(values=labels)
            self.per_file_review_selector.current(index)
        result = results[index]
        name = str(result.get("source_name") or Path(str(result.get("source_path", ""))).name or f"Input {index + 1}")
        self._open_review_result(
            result,
            title_prefix=f"Per-file peak review {index + 1}/{len(results)} — {name}",
            plan=plan,
        )
        viewed = len(self.per_file_review_viewed)
        pending = bool(self.pending_per_file_start_after_review)
        action = "Approve all tables to start conversion." if pending else "Approve all tables when inspection is complete."
        self.per_file_review_status.config(
            text=f"Viewing {index + 1}/{len(results)}: {name}. Inspected {viewed}/{len(results)} tables. {action}"
        )
        self.preview_status.config(
            text=f"Per-file table {index + 1}/{len(results)}: {len(result.get('mzs', [])):,} peaks."
        )
        self.review_filter_preview_result = None
        self.review_filter_preview_settings = None
        self.review_filter_preview_target = None
        self.review_preview_history = []

    def show_adjacent_per_file_review(self, delta: int) -> None:
        cache = self.per_file_peak_preview_cache or {}
        results = cache.get("results")
        if not isinstance(results, list) or not results:
            return
        self._show_per_file_review((self.per_file_review_index + int(delta)) % len(results))

    def show_selected_per_file_review(self) -> None:
        if not hasattr(self, "per_file_review_selector"):
            return
        index = int(self.per_file_review_selector.current())
        if index >= 0:
            self._show_per_file_review(index)

    def cancel_per_file_review_workflow(self) -> None:
        self.preview_cancel_event.set()
        self.pending_per_file_conversion_plan = None
        self.pending_per_file_start_after_review = False
        if hasattr(self, "per_file_approve_btn"):
            self.per_file_approve_btn.configure(text="Approve all tables")
        self.per_file_review_status.config(text="Pending per-file conversion was cancelled. Generated tables remain available for review.")
        self.status_bar.config(text="Per-file review available; conversion not started")

    def approve_per_file_tables(self) -> None:
        cache = self.per_file_peak_preview_cache or {}
        results = cache.get("results")
        plan = cache.get("plan")
        if not isinstance(results, list) or not results or not isinstance(plan, BatchExportPlan):
            messagebox.showinfo("Per-file peak review", "Generate the per-file peak tables first.")
            return
        missing = [index for index in range(len(results)) if index not in self.per_file_review_viewed]
        if missing:
            self._show_per_file_review(missing[0])
            messagebox.showinfo(
                "Per-file peak review",
                f"Inspect every table before approval. {len(missing)} table(s) have not yet been viewed.",
            )
            return
        cache["approved"] = True
        cache["approved_utc"] = time.time()
        self.per_file_peak_preview_cache = cache
        self.per_file_review_status.config(text=f"Approved {len(results)} per-file peak tables.")
        self.preview_status.config(text=f"Approved {len(results)} per-file tables for conversion.")
        self.status_bar.config(text="Per-file peak tables approved")
        if self.pending_per_file_start_after_review:
            pending_plan = self.pending_per_file_conversion_plan or plan
            self.pending_per_file_conversion_plan = None
            self.pending_per_file_start_after_review = False
            if hasattr(self, "per_file_approve_btn"):
                self.per_file_approve_btn.configure(text="Approve all tables")
            self._begin_conversion(pending_plan, locked_per_file_results=results)

    def begin_per_file_review_before_conversion(self, plan: BatchExportPlan) -> None:
        """Generate or reopen all per-file tables, then wait for user approval."""
        self.pending_per_file_conversion_plan = plan
        self.pending_per_file_start_after_review = True
        if hasattr(self, "per_file_approve_btn"):
            self.per_file_approve_btn.configure(text="Approve all and start conversion")
        cache = self.per_file_peak_preview_cache or {}
        if (
            cache.get("key") == master_table_cache_key(plan)
            and isinstance(cache.get("results"), list)
            and cache.get("results")
        ):
            cache["approved"] = False
            self.per_file_peak_preview_cache = cache
            self._set_per_file_review_controls(True)
            self._show_per_file_review(0)
            return
        self._start_per_file_table_generation(plan, start_after_review=True)

    def _start_per_file_table_generation(self, plan: BatchExportPlan, *, start_after_review: bool) -> None:
        if self.preview_thread is not None and self.preview_thread.is_alive():
            messagebox.showinfo("Peak review", "Peak tables are already being generated.")
            return
        self._start_peak_generation_ui()
        self._set_per_file_review_controls(False)
        self.preview_status.config(text=f"Generating {len(plan.meta_paths)} per-file peak tables…")
        self._region_file_progress = {}
        self.region_progress["value"] = 0
        self.region_progress_label.config(text="Generating per-file peak tables before conversion…")
        self.status_bar.config(text="Generating per-file peak tables…")
        self.preview_thread = threading.Thread(
            target=self._preview_per_file_worker, args=(plan, bool(start_after_review)), daemon=True
        )
        self.preview_thread.start()

    def _preview_per_file_worker(self, plan: BatchExportPlan, start_after_review: bool) -> None:
        generation = getattr(self, "_peak_generation_seq", 0)
        try:
            results = generate_per_file_master_tables_for_plan(
                plan,
                cancel_event=self.preview_cancel_event,
                log_callback=lambda message: self.root.after(0, self.log, "Preview: " + message),
                progress_callback=lambda index, total, name, count: self.root.after(
                    0, self._update_per_file_preview_progress, index, total, name, count
                ),
            )
            if self.preview_cancel_event.is_set():
                raise ConversionCancelled("Peak-table generation stopped.")
            self.root.after(0, self._per_file_tables_ready, plan, results, start_after_review, generation)
        except ConversionCancelled:
            self.root.after(0, self._preview_cancelled, generation)
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._preview_failed, str(exc), generation)

    def _update_per_file_preview_progress(self, index: int, total: int, name: str, count: int) -> None:
        if self.preview_cancel_event.is_set():
            return
        self.region_progress["value"] = 100.0 * float(index) / max(1, total)
        self.region_progress_label.config(
            text=f"Per-file table {index}/{total}: {name} — {count:,} peaks"
        )

    def _per_file_tables_ready(
        self, plan: BatchExportPlan, results: List[Dict[str, Any]], start_after_review: bool,
        generation=None,
    ) -> None:
        if generation is not None and generation != getattr(self, "_peak_generation_seq", 0):
            return
        try:
            if self.preview_cancel_event.is_set():
                self._preview_cancelled()
                return
            if not results:
                raise ValueError("No per-file peak tables were generated.")
            empty = [index + 1 for index, result in enumerate(results) if len(result.get("mzs", [])) == 0]
            if empty:
                raise ValueError(
                    "No peaks were detected for input table(s): " + ", ".join(map(str, empty))
                )
            self.per_file_peak_preview_cache = {
                "key": master_table_cache_key(plan),
                "results": results,
                "plan": plan,
                "approved": False,
            }
            self.per_file_review_index = 0
            self.per_file_review_viewed = set()
            self.pending_per_file_conversion_plan = plan if start_after_review else None
            self.pending_per_file_start_after_review = bool(start_after_review)
            if hasattr(self, "per_file_approve_btn"):
                self.per_file_approve_btn.configure(
                    text="Approve all and start conversion" if start_after_review else "Approve all tables"
                )
            labels = self._per_file_review_labels(results)
            self.per_file_review_selector.configure(values=labels)
            self._set_per_file_review_controls(True)
            self.region_progress["value"] = 100
            self.region_progress_label.config(text=f"Generated {len(results)} per-file peak tables.")
            self._show_per_file_review(0)
            self.status_bar.config(text="Inspect and approve every per-file peak table")
        except Exception as exc:
            self._preview_failed(str(exc))
        finally:
            self._finish_peak_generation_ui()

    def _cached_review_plan(self) -> BatchExportPlan:
        """Return the validated plan captured when the master table was generated.

        Review-only operations must not call ``build_export_plan``. That function
        intentionally validates source files and, for V3, opens the vendor
        Experiment to inspect layer metadata. Repeating it on every filter-preview
        click made a fast in-memory operation unnecessarily slow.
        """
        cache, _result, plan, _index = self._active_review_context()
        if isinstance(plan, BatchExportPlan):
            return plan
        cache = self.master_peak_preview_cache or {}
        # Compatibility fallback for an older in-session cache. This is retained
        # immediately, so at most one source-validation pass is performed.
        plan = self.build_export_plan(do_peak=True, save_raw=bool(self.save_raw.get()))
        cache["plan"] = plan
        self.master_peak_preview_cache = cache
        return plan

    @staticmethod
    def _review_consensus_key(settings: List[Dict[str, Any]], candidate_key: Any) -> tuple:
        return (
            str(candidate_key or ""),
            tuple(round(float(item.get("consensus_tolerance_mz", 0.0)), 12) for item in settings),
        )

    def _open_review_result(
        self,
        result: Dict[str, Any],
        *,
        title_prefix: str = "Master peak review",
        plan: Optional[BatchExportPlan] = None,
    ):
        table = result.get("peaktable")
        mzs = result.get("mzs")
        if table is None or mzs is None:
            raise ValueError("The selected settings produced no peaks.")
        plan = plan or self._cached_review_plan()
        final_axis = plan.reference_mass[plan.final_i0:plan.final_i1]
        review_spectrum = result.get("review_spectrum")
        if review_spectrum is None:
            mode = (result.get("source_metadata") or {}).get("source_mode", "")
            if "spatial_consensus" in mode:
                raise ValueError("The mean regional spectrum is unavailable. Regenerate the spatial peak table.")
            review_spectrum = mean_aligned_sumspectrum_for_plan(plan)
        review_title = f"{title_prefix} — {len(mzs):,} peaks"
        delete_callback = lambda indices: self._delete_review_peaks(result, indices)
        if self.active_peak_review_window is not None:
            try:
                if self.active_peak_review_window.window.winfo_exists():
                    self.active_peak_review_window.update_data(
                        final_axis,
                        table,
                        mzs,
                        source_metadata=result.get("source_metadata"),
                        source_spectrum=review_spectrum,
                        title=review_title,
                        on_delete=delete_callback,
                    )
                    return
            except Exception:
                self.active_peak_review_window = None
        self.active_peak_review_window = PeakReviewWindow(
            self.root,
            final_axis,
            table,
            mzs,
            source_metadata=result.get("source_metadata"),
            source_spectrum=review_spectrum,
            title=review_title,
            on_delete=delete_callback,
        )

    def _delete_review_peaks(self, displayed, indices):
        cache, result, plan, index = self._active_review_context()
        try:
            if displayed is self.review_filter_preview_result:
                self.review_filter_preview_result = delete_review_peaks(displayed, indices)
                self.apply_review_filter_preview()
            elif displayed is result:
                updated = delete_review_peaks(displayed, indices)
                if index is None:
                    cache["result"] = updated
                    self.preview_status.config(text=f"Reviewed master table contains {len(updated['mzs']):,} peaks.")
                    self._open_review_result(updated, plan=plan)
                else:
                    cache["results"][index] = updated
                    cache["approved"] = False
                    self._show_per_file_review(index)
                self.review_filter_preview_result = None
                self.review_filter_preview_settings = None
                self.review_filter_preview_target = None
                self.review_preview_history = []
            else:
                raise ValueError("Reopen the current peak review before deleting peaks.")
            self.log(f"Deleted {len(indices):,} reviewed peak(s).")
        except Exception as exc:
            messagebox.showerror("Delete selected peaks", str(exc))

    def view_master_peak_review_window(self):
        cache, result, plan, index = self._active_review_context()
        if not isinstance(result, dict) or not isinstance(plan, BatchExportPlan):
            messagebox.showinfo("Peak review", "Generate peak table(s) for review first.")
            return
        try:
            if index is None:
                self._open_review_result(result, plan=plan)
            else:
                self._show_per_file_review(index)
        except Exception as exc:
            messagebox.showerror("Peak review", str(exc))

    def _recluster_spatial_candidates_for_review(self, plan, settings, base):
        """Rebuild consensus from cached local candidates using review Δm/z values.

        No source pixels are reread. This deliberately changes only consensus
        clustering; area/SNR/region/decimal review thresholds remain post-detection
        filters applied afterwards.
        """
        mode = str(plan.peak.master_table_mode)
        per_file_spatial = mode in (
            "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi"
        )
        if not per_file_spatial and mode not in ("spatial_consensus_grid", "spatial_consensus_roi"):
            return base
        range_settings = [dict(item) for item in (plan.peak.peak_range_settings or [])]
        applied_ranges = (base.get("source_metadata") or {}).get("review_filters_applied", range_settings)
        if all(
            idx >= len(applied_ranges) or float(cfg["consensus_tolerance_mz"]) ==
            float(applied_ranges[idx].get("consensus_tolerance_mz", plan.peak.consensus_tolerance_mz))
            for idx, cfg in enumerate(settings)
        ):
            return base
        deleted = (base.get("source_metadata") or {}).get("deleted_peaks", [])
        excluded = {
            tuple(key) for peak in deleted for key in peak["stats"].get("candidate_keys", [])
        }
        cache = (base.get("_candidate_cache") or {}) if per_file_spatial else (self.spatial_candidate_preview_cache or {})
        candidates = cache.get("candidates")
        region_metadata = cache.get("region_metadata")
        if not isinstance(candidates, list) or not isinstance(region_metadata, dict):
            raise ValueError(
                "Local spatial candidates are not cached. Regenerate the master peak table once before changing consensus Δm/z."
            )
        consensus_key = (self._review_consensus_key(settings, cache.get("key")), frozenset(excluded))
        cached_consensus = self.review_consensus_preview_cache or {}
        if cached_consensus.get("key") == consensus_key and isinstance(cached_consensus.get("result"), dict):
            return cached_consensus["result"]

        for idx, cfg in enumerate(settings):
            if idx < len(range_settings):
                range_settings[idx]["consensus_tolerance_mz"] = float(cfg["consensus_tolerance_mz"])
        final_axis = plan.reference_mass[plan.final_i0:plan.final_i1]
        table, mzs, consensus_metadata = build_spatial_consensus_master_peak_table(
            [item for item in candidates if not excluded or spatial_candidate_key(item) not in excluded],
            final_axis,
            tolerance_mz=plan.peak.consensus_tolerance_mz,
            min_region_support=plan.peak.consensus_min_region_support,
            min_image_support=1 if per_file_spatial else plan.peak.consensus_min_image_support,
            peak_range_settings=[
                {**item, "consensus_min_image_support": 1} for item in range_settings
            ] if per_file_spatial else range_settings,
        )
        if per_file_spatial:
            source_path = str(base.get("source_path") or "")
            source_name = str(base.get("source_name") or source_path)
            paths = [source_path]
            names = [source_name]
        else:
            paths = plan.meta_paths
            names = plan.spectrum_names
        consensus_metadata["clusters"] = attach_source_images(
            consensus_metadata.get("clusters", []), paths, names,
        )
        result = {
            "peaktable": table,
            "mzs": mzs,
            "source_spectrum": None,
            "review_spectrum": base.get("review_spectrum"),
            "source_metadata": {
                **(dict(base.get("source_metadata") or {}) if per_file_spatial else dict(region_metadata)),
                "consensus": consensus_metadata,
                "review_reclustered_from_cached_candidates": True,
                "deleted_peaks": deleted,
            },
            "source_label": base.get("source_label", "spatial consensus"),
        }
        if per_file_spatial:
            # Preserve review identity and local candidate cache across edits.
            for field in ("source_index", "source_path", "source_name", "_candidate_cache"):
                result[field] = base.get(field)
            result["source_metadata"]["spatial_consensus"] = {
                **dict(region_metadata), "consensus": consensus_metadata
            }
        result = finalize_generated_master_result(result, plan)
        self.review_consensus_preview_cache = {
            "key": consensus_key,
            "result": result,
        }
        return result

    def preview_review_filters(self):
        cache, base, plan, per_file_index = self._active_review_context()
        if not isinstance(base, dict) or not isinstance(plan, BatchExportPlan):
            messagebox.showinfo("Review filters", "Generate peak table(s) for review first.")
            return
        try:
            started = time.perf_counter()
            settings = self._read_review_filter_settings()
            reclustered = self._recluster_spatial_candidates_for_review(plan, settings, base)
            if self.review_filter_preview_result is not None:
                self.review_preview_history.append({
                    "result": self.review_filter_preview_result,
                    "settings": self.review_filter_preview_settings,
                    "target": self.review_filter_preview_target,
                })
            filtered = filter_master_result_for_review(
                reclustered, plan.reference_mass[plan.final_i0:plan.final_i1], settings
            )
            self.review_filter_preview_result = filtered
            self.review_filter_preview_settings = settings
            self.review_filter_preview_target = ("per_file", per_file_index) if per_file_index is not None else ("global", None)
            prefix = "Per-file peak review — filter preview" if per_file_index is not None else "Master peak review — filter preview"
            self._open_review_result(filtered, title_prefix=prefix, plan=plan)
            elapsed = time.perf_counter() - started
            diagnostic_event(
                "review_filter_preview_done",
                "Applied review filters using cached master data",
                input_peaks=int(len(reclustered.get("mzs", []))),
                output_peaks=int(len(filtered.get("mzs", []))),
                elapsed_seconds=round(float(elapsed), 6),
                source_io=False,
            )
            self.log(
                f"Review preview: {len(reclustered.get('mzs', [])):,} -> "
                f"{len(filtered.get('mzs', [])):,} peaks in {elapsed:.3f}s (cached; no source I/O)."
            )
            self.review_filter_status.config(
                text=f"Preview: {len(reclustered.get('mzs', [])):,} peaks → {len(filtered.get('mzs', [])):,} after review filters. Not applied yet."
            )
        except Exception as exc:
            messagebox.showerror("Review filters", str(exc))

    def undo_review_filter_preview(self):
        if self.review_preview_history:
            item = self.review_preview_history.pop()
            self.review_filter_preview_result = item.get("result")
            self.review_filter_preview_settings = item.get("settings")
            self.review_filter_preview_target = item.get("target")
            self._set_review_filter_settings(self.review_filter_preview_settings)
            if self.review_filter_preview_result is not None:
                self._open_review_result(
                    self.review_filter_preview_result,
                    title_prefix="Peak review — restored preview",
                    plan=self._cached_review_plan(),
                )
            self.review_filter_status.config(text="Restored the previous filter preview.")
            return
        self.review_filter_preview_result = None
        self.review_filter_preview_settings = None
        self.review_filter_preview_target = None
        _cache, result, plan, index = self._active_review_context()
        if isinstance(result, dict) and isinstance(plan, BatchExportPlan):
            if index is None:
                self._open_review_result(result, title_prefix="Master peak review — unfiltered", plan=plan)
            else:
                self._show_per_file_review(index, mark_viewed=False)
        self.review_filter_status.config(text="No preview filter is active.")

    def apply_review_filter_preview(self):
        if self.review_filter_preview_result is None:
            messagebox.showinfo("Review filters", "Create a filter preview first.")
            return
        target = self.review_filter_preview_target
        applied = dict(self.review_filter_preview_result)
        metadata = dict(applied.get("source_metadata") or {})
        metadata["review_filters_applied"] = self.review_filter_preview_settings or []
        applied["source_metadata"] = metadata

        if target and target[0] == "per_file":
            index = int(target[1])
            cache = self.per_file_peak_preview_cache or {}
            results = cache.get("results")
            if not isinstance(results, list) or not 0 <= index < len(results):
                messagebox.showerror("Review filters", "The selected per-file peak table is unavailable.")
                return
            applied["source_index"] = int(results[index].get("source_index", index))
            applied["source_path"] = results[index].get("source_path")
            applied["source_name"] = results[index].get("source_name")
            results[index] = applied
            cache["results"] = results
            cache["approved"] = False
            self.per_file_peak_preview_cache = cache
            self.per_file_review_viewed.add(index)
            count = len(applied.get("mzs", []))
            self.preview_status.config(text=f"Applied review filters to per-file table {index + 1}: {count:,} peaks.")
            self.per_file_review_status.config(text="A table changed; inspect all tables and approve them again before conversion.")
            self._show_per_file_review(index, mark_viewed=False)
        else:
            if not self.master_peak_preview_cache:
                messagebox.showerror("Review filters", "The master peak table is unavailable.")
                return
            for idx, cfg in enumerate(self.review_filter_preview_settings or []):
                if idx < len(self.peak_ranges) and "consensus_tolerance_mz" in cfg:
                    updated = dict(self.peak_ranges[idx])
                    updated["consensus_tolerance_mz"] = float(cfg["consensus_tolerance_mz"])
                    self.peak_ranges[idx] = updated
            self._rebuild_range_listbox()
            self._refresh_review_filter_rows()
            self.master_peak_preview_cache["result"] = applied
            try:
                updated_plan = copy.copy(self._cached_review_plan())
                updated_plan.peak = copy.copy(updated_plan.peak)
                range_settings = [dict(item) for item in (updated_plan.peak.peak_range_settings or [])]
                for idx, cfg in enumerate(self.review_filter_preview_settings or []):
                    if idx < len(range_settings) and "consensus_tolerance_mz" in cfg:
                        range_settings[idx]["consensus_tolerance_mz"] = float(cfg["consensus_tolerance_mz"])
                updated_plan.peak.peak_range_settings = range_settings
                self.master_peak_preview_cache["plan"] = updated_plan
                self.master_peak_preview_cache["key"] = master_table_cache_key(updated_plan)
            except Exception as exc:
                self.log(f"Warning: could not refresh the in-memory reviewed-table cache key: {exc}")
            count = len(applied.get("mzs", []))
            self.preview_status.config(text=f"Applied reviewed master table: {count:,} peaks. It will be reused during conversion.")
            self._open_review_result(applied, title_prefix="Master peak review — applied", plan=self.master_peak_preview_cache.get("plan"))

        self.review_filter_preview_result = None
        self.review_filter_preview_settings = None
        self.review_filter_preview_target = None
        self.review_preview_history = []
        self.review_filter_status.config(text=f"Applied review filters; committed table contains {len(applied.get('mzs', [])):,} peaks.")

    # ------------------------------------------------------------------
    # Peak-table generation
    # ------------------------------------------------------------------
    def _start_peak_generation_ui(self):
        self._peak_generation_seq = getattr(self, "_peak_generation_seq", 0) + 1
        self.preview_cancel_event.clear()
        self.preview_btn.state(["disabled"])
        if hasattr(self, "stop_peak_btn"):
            self.stop_peak_btn.state(["!disabled"])

    def _finish_peak_generation_ui(self):
        self.preview_btn.state(["!disabled"])
        if hasattr(self, "stop_peak_btn"):
            self.stop_peak_btn.state(["disabled"])

    def stop_peak_generation(self):
        """Ask the running extraction to stop, without accepting partial tables."""
        if self.preview_thread is None or not self.preview_thread.is_alive():
            return
        self.preview_cancel_event.set()
        if hasattr(self, "stop_peak_btn"):
            self.stop_peak_btn.state(["disabled"])
        self.pending_per_file_conversion_plan = None
        self.pending_per_file_start_after_review = False
        self.preview_status.config(text="Stopping peak-table generation; discarding incomplete result…")
        self.region_progress_label.config(text="Stop requested; cleaning up reader and workers…")
        self.status_bar.config(text="Stopping peak-table generation…")
        self.log("Peak-table generation: stop requested by user.")

    def _preview_cancelled(self, generation=None):
        if generation is not None and generation != getattr(self, "_peak_generation_seq", 0):
            return
        self._finish_peak_generation_ui()
        self.preview_status.config(text="Peak-table generation stopped. No incomplete table was accepted.")
        self.region_progress_label.config(text="Stopped — incomplete peak table discarded.")
        self.status_bar.config(text="Peak-table generation stopped")
        self.log("Peak-table generation stopped and incomplete results discarded.")

    def preview_master_peak_table(self):
        if not self.enable_peak_picking.get():
            messagebox.showerror("Peak review", "Enable peak picking first.")
            return
        if not self.meta_paths:
            messagebox.showerror("Peak review", "Select at least one input file first.")
            return
        per_file_mode = self._get_master_peak_mode() in ("per_file", "per_file_spatial_consensus_grid", "per_file_spatial_consensus_roi")
        try:
            self.load_sumspectra_for_alignment(force=False)
            if self.spectrum_representations and self.spectrum_representations[0] == "centroid":
                messagebox.showinfo(
                    "Peak review",
                    "The selected source is already centroided. Its feature table is carried directly into the output and does not require profile peak detection.",
                )
                return
            plan = self.build_export_plan(do_peak=True, save_raw=bool(self.save_raw.get()))
        except Exception as exc:
            messagebox.showerror("Peak review", f"Could not prepare peak review:\n\n{exc}")
            return
        if per_file_mode:
            self.pending_per_file_conversion_plan = None
            self.pending_per_file_start_after_review = False
            if hasattr(self, "per_file_approve_btn"):
                self.per_file_approve_btn.configure(text="Approve all tables")
            self._start_per_file_table_generation(plan, start_after_review=False)
            return
        if self.preview_thread is not None and self.preview_thread.is_alive():
            messagebox.showinfo("Peak review", "A master table is already being generated.")
            return
        self._start_peak_generation_ui()
        self._region_file_progress = {}
        self._reset_region_file_rows(plan.input_paths)
        self.preview_status.config(text="Generating the global master peak table…")
        self.region_progress["value"] = 0
        self.region_progress_label.config(text="Preparing regional peak detection…")
        self.status_bar.config(text="Generating master peak table…")
        self.preview_thread = threading.Thread(
            target=self._preview_master_peak_worker, args=(plan,), daemon=True
        )
        self.preview_thread.start()

    def _preview_master_peak_worker(self, plan: BatchExportPlan):
        generation = getattr(self, "_peak_generation_seq", 0)
        try:
            result = generate_global_master_table_for_plan(
                plan,
                cancel_event=self.preview_cancel_event,
                log_callback=lambda message: self.root.after(0, self.log, "Preview: " + message),
                progress_callback=lambda image_i, image_n, region_i, region_n, image_name, region_name, local_peaks, total_candidates: self.root.after(
                    0,
                    self.update_region_peak_progress,
                    image_i,
                    image_n,
                    region_i,
                    region_n,
                    image_name,
                    region_name,
                    local_peaks,
                    total_candidates,
                ),
                spatial_candidate_cache=self.spatial_candidate_preview_cache,
            )
            if self.preview_cancel_event.is_set():
                raise ConversionCancelled("Peak-table generation stopped.")
            self.root.after(0, self._open_peak_review_from_result, result, plan, generation)
        except ConversionCancelled:
            self.root.after(0, self._preview_cancelled, generation)
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._preview_failed, str(exc), generation)

    def _open_peak_review_from_result(self, result: Dict[str, Any], plan=None, generation=None):
        if generation is not None and generation != getattr(self, "_peak_generation_seq", 0):
            return
        if self.preview_cancel_event.is_set():
            self._preview_cancelled()
            return
        try:
            mzs = result.get("mzs")
            if mzs is None or len(mzs) == 0:
                raise ValueError("The selected settings produced no global master peaks.")
            if plan is not None:
                self.master_peak_preview_cache = {
                    "key": master_table_cache_key(plan), "result": result, "plan": plan,
                }
                self.review_consensus_preview_cache = {}
                self.review_preview_history = []
                self.review_filter_preview_result = None
                self.review_filter_preview_settings = None
            self._open_review_result(result)
            self.region_progress["value"] = 100
            self.region_progress_label.config(text=f"Master peak table complete: {len(mzs):,} peaks.")
            self.preview_status.config(
                text=f"Reviewed table available: {len(mzs):,} peaks. It will be reused if detector settings remain unchanged."
            )
            self.status_bar.config(text="Master peak table ready")
        except Exception as exc:
            messagebox.showerror("Peak review", str(exc))
        finally:
            self._finish_peak_generation_ui()

    def _preview_failed(self, message: str, generation=None):
        if generation is not None and generation != getattr(self, "_peak_generation_seq", 0):
            return
        if self.preview_cancel_event.is_set():
            self._preview_cancelled()
            return
        self._finish_peak_generation_ui()
        self.preview_status.config(text="Master-table generation failed; see the log.")
        self.status_bar.config(text="Master-table generation failed")
        self.log("Peak preview failed: " + message)
        messagebox.showerror("Peak review", message)

    # ------------------------------------------------------------------
    # Detector-specific first-spectrum tuning
    # ------------------------------------------------------------------
    def _selected_peak_range_index(self) -> int:
        if not self.peak_ranges:
            raise ValueError("Add at least one peak-detection mass range first.")
        selection = self.range_listbox.curselection() if hasattr(self, "range_listbox") else ()
        return int(selection[0]) if selection else 0

    def preview_spectrum_preparation(self):
        """Extract one representative spectrum and tune the selected detector range."""
        if not self.enable_peak_picking.get():
            messagebox.showerror("Peak detector tuning", "Enable peak picking first.")
            return
        if not self.meta_paths:
            messagebox.showerror("Peak detector tuning", "Select at least one input file first.")
            return
        try:
            range_index = self._selected_peak_range_index()
            self.load_sumspectra_for_alignment(force=False)
            if self.spectrum_representations and self.spectrum_representations[0] != "profile":
                raise ValueError("Detector tuning is only applicable to profile/continuous spectra.")
            plan = self.build_export_plan(do_peak=True, save_raw=bool(self.save_raw.get()))
            key = spectrum_preparation_cache_key(plan)
        except Exception as exc:
            messagebox.showerror("Peak detector tuning", str(exc))
            return
        if self.spectrum_preparation_thread is not None and self.spectrum_preparation_thread.is_alive():
            messagebox.showinfo("Peak detector tuning", "A representative spectrum is already being extracted.")
            return
        cached = self.spectrum_preparation_preview_cache
        if cached.get("key") == key and isinstance(cached.get("result"), dict):
            self._open_spectrum_preparation_window(cached["result"], range_index)
            self.spectrum_prep_status.config(text="Using the cached representative spectrum.")
            self.status_bar.config(text="Peak detector tuning ready")
            return
        # For grid consensus, select the representative tile only once per plan.
        if str(plan.peak.master_table_mode) == "spatial_consensus_grid":
            self.spectrum_prep_preview_btn.state(["disabled"])
            self.spectrum_prep_status.config(text="Loading TIC image for grid-region selection…")
            self.spectrum_preparation_thread = threading.Thread(
                target=self._tic_selection_worker, args=(plan, key, range_index), daemon=True
            )
            self.spectrum_preparation_thread.start()
            return
        self._start_spectrum_extraction(plan, key, range_index, None)

    def _tic_selection_worker(self, plan, key, range_index):
        try:
            result = extract_tic_image_for_peak_tuning(plan)
            self.root.after(0, self._open_tic_grid_selector, plan, key, range_index, result)
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._spectrum_preparation_failed, str(exc))

    def _open_tic_grid_selector(self, plan, key, range_index, tic_result):
        self.spectrum_prep_preview_btn.state(["!disabled"])
        if getattr(self, "active_tic_grid_selector", None) is not None:
            try:
                self.active_tic_grid_selector.window.destroy()
            except Exception:
                pass
        self.active_tic_grid_selector = TICGridSelectorWindow(
            self.root,
            tic_result["tic_image"],
            int(plan.peak.sampled_grid_size_pixels),
            str(tic_result.get("source_label", plan.meta_paths[0])),
            int(tic_result.get("layer_index", 0)) + 1,
            on_select=lambda region_index, region: self._start_spectrum_extraction(
                plan, key, range_index, region_index
            ),
        )
        self.spectrum_prep_status.config(text="Click the TIC image grid tile to use for detector tuning.")

    def _start_spectrum_extraction(self, plan, key, range_index, grid_region_index):
        if self.spectrum_preparation_thread is not None and self.spectrum_preparation_thread.is_alive():
            # The TIC-loading thread may still be unwinding its final callback.
            self.spectrum_preparation_thread = None
        cached = self.spectrum_preparation_preview_cache
        if cached.get("key") == key and isinstance(cached.get("result"), dict):
            self._open_spectrum_preparation_window(cached["result"], range_index)
            self.spectrum_prep_status.config(text="Using the cached representative spectrum.")
            return
        self.spectrum_prep_preview_btn.state(["disabled"])
        self.spectrum_prep_status.config(text="Extracting the selected representative spectrum…")
        self.status_bar.config(text="Extracting detector-tuning spectrum…")
        self.spectrum_preparation_thread = threading.Thread(
            target=self._spectrum_preparation_worker,
            args=(plan, key, range_index, grid_region_index),
            daemon=True,
        )
        self.spectrum_preparation_thread.start()

    def _spectrum_preparation_worker(self, plan, key, range_index, grid_region_index=None):
        try:
            result = extract_first_peak_preparation_spectrum_for_plan(plan, grid_region_index=grid_region_index)
            self.spectrum_preparation_preview_cache = {"key": key, "result": result}
            self.root.after(0, self._spectrum_preparation_ready, result, range_index)
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._spectrum_preparation_failed, str(exc))

    def _spectrum_preparation_ready(self, result, range_index):
        self.spectrum_prep_preview_btn.state(["!disabled"])
        self.spectrum_prep_status.config(
            text=f"Representative spectrum ready: {result.get('source_label', 'spectrum')}"
        )
        self.status_bar.config(text="Peak detector tuning ready")
        self._open_spectrum_preparation_window(result, range_index)

    def _spectrum_preparation_failed(self, message):
        self.spectrum_prep_preview_btn.state(["!disabled"])
        self.spectrum_prep_status.config(text="Could not extract the detector-tuning spectrum.")
        self.status_bar.config(text="Peak detector tuning failed")
        messagebox.showerror("Peak detector tuning", message)

    def _open_spectrum_preparation_window(self, result, range_index):
        if self.active_spectrum_preparation_window is not None:
            try:
                if self.active_spectrum_preparation_window.window.winfo_exists():
                    self.active_spectrum_preparation_window.window.destroy()
            except Exception:
                pass
        self.active_spectrum_preparation_window = SpectrumPreparationWindow(
            self.root,
            result.get("mass_axis"),
            result.get("raw_spectrum"),
            dict(self.peak_ranges[range_index]),
            range_number=range_index + 1,
            source_label=result.get("source_label", "first extracted spectrum"),
            source_metadata=result.get("metadata") or {},
            auto_y_scale=bool(self.tuning_auto_y_scale.get()),
            on_apply=lambda settings, idx=range_index: self._apply_detector_range_settings(idx, settings),
        )

    def _apply_detector_range_settings(self, range_index: int, settings: Dict[str, Any]):
        if not 0 <= range_index < len(self.peak_ranges):
            messagebox.showerror("Peak detector tuning", "The selected range no longer exists.")
            return
        updated = dict(self.peak_ranges[range_index])
        updated.update(settings)
        self.peak_ranges[range_index] = updated
        self._rebuild_range_listbox()
        self.range_listbox.selection_set(range_index)
        self.range_listbox.see(range_index)
        self.load_selected_range()
        self._refresh_review_filter_rows()
        self._invalidate_peak_preview("Peak detector settings changed; regenerate the review.")
        self.spectrum_prep_status.config(
            text=f"Applied detector tuning to range {range_index + 1}: G={updated['gwindow']}/{updated['gsigma']:g}, D2={updated['d2window']}."
        )
        self.log(f"Applied first-spectrum detector tuning to peak range {range_index + 1}.")
