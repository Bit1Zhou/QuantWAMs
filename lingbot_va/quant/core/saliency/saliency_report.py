from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class SaliencyReport:
    """Per-module saliency statistics collected during calibration.

    Fields:
        weight_grad_sq: name -> [out_features, in_features] accumulated grad² of weights
            from a (possibly dummy) loss backward through the FP model.
        input_act_sq: name -> [in_features] accumulated |X|² (sum across tokens) for
            activations entering each Linear (AWQ-style per-channel act stat).
        input_xxT: name -> [in_features, in_features] accumulated X^T X used as GPTQ
            empirical Hessian. Optional (only filled when Hessian collection is enabled).
        sample_count: name -> int, number of tokens that contributed to the input_act_sq /
            input_xxT accumulation.
        meta: free-form metadata (backend, calibration source, etc.).
    """

    weight_grad_sq: dict[str, torch.Tensor] = field(default_factory=dict)
    input_act_sq: dict[str, torch.Tensor] = field(default_factory=dict)
    input_xxT: dict[str, torch.Tensor] = field(default_factory=dict)
    sample_count: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    # G3.5: per-(inference-step × weight) grad² for timestep-aware per-Linear
    # act_bit scheduling. shape per entry = [num_inference_steps, out, in].
    # Populated only by `collect_real_cotraining_saliency(..., bucket_by_inference_step=N)`
    # — older caches and Phase-1 (forward-only) reports leave it empty.
    weight_grad_sq_per_step: dict[str, torch.Tensor] = field(default_factory=dict)

    def module_names(self) -> tuple[str, ...]:
        names: set[str] = set(self.weight_grad_sq.keys())
        names.update(self.input_act_sq.keys())
        names.update(self.input_xxT.keys())
        return tuple(sorted(names))

    def column_saliency(self, name: str) -> torch.Tensor:
        """Return per-input-channel saliency score s ∈ R^{in_features}.

        Combines `grad² × act²` along the output dimension:
            s_c = sum_o (grad_sq[o, c]) * act_sq[c]
        This is the AWQ "gradient × activation" Fisher-style score used by
        idea1.md §2.1 Eq. for S^act_c. Falls back gracefully to whichever
        signal is present. A grad² buffer that was pre-allocated but never
        populated by backward (Phase 1 only) sums to zero and is treated as
        absent.
        """
        grad_sq = self.weight_grad_sq.get(name)
        act_sq = self.input_act_sq.get(name)
        grad_col = None
        if grad_sq is not None:
            col = grad_sq.float().sum(dim=0).clamp(min=0.0)
            if col.sum().item() > 0:
                grad_col = col
        if grad_col is not None and act_sq is not None:
            score = grad_col * act_sq.float().clamp(min=0.0)
            return score.clamp(min=1e-12)
        if grad_col is not None:
            return grad_col.clamp(min=1e-12)
        if act_sq is not None:
            return act_sq.float().clamp(min=1e-12)
        raise KeyError(f"No saliency data for module `{name}`.")

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weight_grad_sq": {k: v.cpu() for k, v in self.weight_grad_sq.items()},
            "input_act_sq": {k: v.cpu() for k, v in self.input_act_sq.items()},
            "input_xxT": {k: v.cpu() for k, v in self.input_xxT.items()},
            "sample_count": dict(self.sample_count),
            "meta": dict(self.meta),
        }
        # G3.5: only write per-step tensor if non-empty (back-compat with
        # older readers that don't know this key).
        if self.weight_grad_sq_per_step:
            payload["weight_grad_sq_per_step"] = {
                k: v.cpu() for k, v in self.weight_grad_sq_per_step.items()
            }
        # Direction A: per-mode input_act_sq (populated by SaliencyGradCollector
        # when MoT split is published). Optional — old caches don't have these.
        for attr in ("input_act_sq_video", "input_act_sq_action"):
            if hasattr(self, attr):
                d = getattr(self, attr)
                if isinstance(d, dict) and d:
                    payload[attr] = {k: v.cpu() for k, v in d.items()}
        for attr in ("sample_count_video", "sample_count_action"):
            if hasattr(self, attr):
                payload[attr] = dict(getattr(self, attr))
        # Phase B (2026-07-11): per-mode Hessian for full FastWAM dual-stream
        # replication. Only present when the collector was constructed with
        # `collect_per_mode_hessian=True`. Old caches will not have these keys
        # and downstream `_resolve_per_mode_hessian` will fall back to mixed
        # `input_xxT` — legacy backward-compat preserved.
        for attr in ("input_xxT_video", "input_xxT_action"):
            if hasattr(self, attr):
                d = getattr(self, attr)
                if isinstance(d, dict) and d:
                    payload[attr] = {k: v.cpu() for k, v in d.items()}
        # B2 (2026-07-12): per-mode Fisher (grad²) — populated by api.py's
        # 2-pass calibration flow when `dual_mode_per_mode_fisher=True`.
        # Same optional attach pattern as above.
        for attr in ("weight_grad_sq_video", "weight_grad_sq_action"):
            if hasattr(self, attr):
                d = getattr(self, attr)
                if isinstance(d, dict) and d:
                    payload[attr] = {k: v.cpu() for k, v in d.items()}
        torch.save(payload, out)

    @classmethod
    def merge_per_linear(
        cls,
        primary: "SaliencyReport",
        secondary: "SaliencyReport",
        use_secondary_fn,
    ) -> "SaliencyReport":
        """Build a merged report where each module name's tensors are taken
        from either `primary` or `secondary` based on `use_secondary_fn(name)`.

        Use case: per-Linear calibration-context routing. For modules whose
        deployment act_bit matches `primary`'s calibration noise level, use
        `primary`; for modules whose deployment act_bit matches `secondary`'s
        calibration level, use `secondary`. This lets a single packed_v2
        carry calibration data optimized to each Linear's deployment regime
        (e.g., attn using A4-calib + FFN A8-step using A8-calib).

        `use_secondary_fn` signature: `(module_name: str) -> bool`.

        Module-level field selection (each Linear's tensor comes wholly from
        primary OR secondary; we never blend within a single tensor):
            - weight_grad_sq[name]
            - input_act_sq[name]
            - input_xxT[name]
            - sample_count[name]
            - weight_grad_sq_per_step[name] (if present in chosen source)

        `meta` is merged: secondary keys present in both sources are reported
        under `"secondary_meta"` for traceability, and `"merged"` is set True.

        The union of module names from both reports is the merged report's
        module set; if `use_secondary_fn(name)` returns True but the module
        is missing from `secondary`, falls back to `primary` (and vice versa,
        with a warning collected in meta)."""
        merged = cls()
        all_names = set(primary.module_names()) | set(secondary.module_names())
        fallback_to_primary = 0
        fallback_to_secondary = 0
        n_from_primary = 0
        n_from_secondary = 0
        for name in sorted(all_names):
            want_secondary = bool(use_secondary_fn(name))
            chosen = secondary if want_secondary else primary
            fallback = primary if want_secondary else secondary
            # If chosen doesn't have the module's tensors, fall back to the
            # other source (must have at least one).
            chosen_has = (
                name in chosen.input_xxT
                or name in chosen.input_act_sq
                or name in chosen.weight_grad_sq
            )
            if not chosen_has:
                chosen = fallback
                if want_secondary:
                    fallback_to_primary += 1
                else:
                    fallback_to_secondary += 1
            else:
                if want_secondary:
                    n_from_secondary += 1
                else:
                    n_from_primary += 1
            if name in chosen.weight_grad_sq:
                merged.weight_grad_sq[name] = chosen.weight_grad_sq[name]
            if name in chosen.input_act_sq:
                merged.input_act_sq[name] = chosen.input_act_sq[name]
            if name in chosen.input_xxT:
                merged.input_xxT[name] = chosen.input_xxT[name]
            if name in chosen.sample_count:
                merged.sample_count[name] = chosen.sample_count[name]
            if name in chosen.weight_grad_sq_per_step:
                merged.weight_grad_sq_per_step[name] = chosen.weight_grad_sq_per_step[name]
        merged.meta = dict(primary.meta)
        merged.meta["merged"] = True
        merged.meta["merge_n_from_primary"] = n_from_primary
        merged.meta["merge_n_from_secondary"] = n_from_secondary
        merged.meta["merge_fallback_to_primary"] = fallback_to_primary
        merged.meta["merge_fallback_to_secondary"] = fallback_to_secondary
        merged.meta["secondary_meta"] = dict(secondary.meta)
        return merged

    @classmethod
    def load(cls, path: str | Path) -> "SaliencyReport":
        """Load a saliency report. Uses `mmap=True` so multiple processes
        loading the same on-disk cache share OS page cache rather than each
        allocating its own copy — critical for the video-scope cache which is
        ~60 GB on disk (24×4096² + ... fp32 Hessians)."""
        path = Path(path)
        try:
            payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        except (TypeError, RuntimeError):
            # Older torch or non-zipfile pickle → fall back to standard load.
            payload = torch.load(path, map_location="cpu")
        report = cls(
            weight_grad_sq=dict(payload.get("weight_grad_sq", {})),
            input_act_sq=dict(payload.get("input_act_sq", {})),
            input_xxT=dict(payload.get("input_xxT", {})),
            sample_count=dict(payload.get("sample_count", {})),
            meta=dict(payload.get("meta", {})),
            weight_grad_sq_per_step=dict(payload.get("weight_grad_sq_per_step", {})),
        )
        # Direction A: restore per-mode input_act_sq if present in payload.
        for attr in ("input_act_sq_video", "input_act_sq_action",
                     "sample_count_video", "sample_count_action"):
            if attr in payload:
                setattr(report, attr, dict(payload[attr]))
        # Phase B: restore per-mode Hessian if present. Absent for old caches.
        for attr in ("input_xxT_video", "input_xxT_action"):
            if attr in payload:
                setattr(report, attr, dict(payload[attr]))
        # B2: restore per-mode Fisher (grad²) if present. Absent for old caches.
        for attr in ("weight_grad_sq_video", "weight_grad_sq_action"):
            if attr in payload:
                setattr(report, attr, dict(payload[attr]))
        return report
