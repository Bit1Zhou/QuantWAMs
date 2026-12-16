from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

from .saliency_report import SaliencyReport


def _module_name_index(model: nn.Module) -> dict[str, nn.Module]:
    return {name: module for name, module in model.named_modules()}


class SaliencyGradCollector:
    """Register forward+backward hooks on selected nn.Linear modules.

    Workflow:
        with SaliencyGradCollector(model, filter_fn=..., collect_hessian=False) as col:
            for ... in calib_iterator:
                loss = compute_dummy_loss(model, ...)
                loss.backward()                  # weight.grad gets filled
                col.step()                       # accumulate grad² into buffers
                model.zero_grad(set_to_none=True)
        report = col.finalize()

    Notes:
        - `filter_fn(name, module) -> bool` chooses which Linears to track.
        - `collect_hessian=True` also accumulates X^T X (in_features × in_features),
          required by saliency-weighted GPTQ. Memory grows quadratically in
          `in_features`, so keep this on a curated set of modules.
        - Buffers live on CPU by default to avoid OOM on RTX 5000.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        filter_fn: Callable[[str, nn.Module], bool],
        collect_hessian: bool = False,
        buffer_device: str | torch.device = "cpu",
        buffer_dtype: torch.dtype = torch.float32,
        max_tokens_per_module: int | None = None,
        # Phase B (§Phase-A/B of 2026-07-11 chat, dualA revisit): when both
        # `collect_hessian=True` AND `collect_per_mode_hessian=True`, allocate
        # and accumulate SEPARATE Hessian buffers for the video-slice and
        # action-slice of the concatenated MoT input. Consumed by dual-mode
        # `_build_sgptq_linear_for_mode` in `replace.py` when the recipe knob
        # `dual_mode_per_mode_hessian=True` is set. Default False → no extra
        # storage, existing calibration pipeline bit-exact.
        collect_per_mode_hessian: bool = False,
        # ⑥ (2026-07-12): action-slice buffer reweight factor. Default 1.0
        # → bit-exact backward compat.
        #
        # Semantic (A-variant): scale the accumulator buffers ONLY, leave
        # `_sample_count_action` at the raw physical count. Consequence in
        # `finalize()`:
        #
        #   input_act_sq_action_mean = _input_act_sq_action / sample_count_action
        #                            = (k × raw_sum) / raw_count
        #                            = k × per-sample-mean
        #
        # → per-mode SmoothQuant α_action = √(k × act_sq_mean) / √W_max
        #                                 = √k × α_action_orig
        # so the action branch migrates √k× more scale from activation to
        # weight. For k=8 that's ~2.83× stronger α on action.
        #
        # `_input_xxT_action` is also scaled by k (kept for the "reweight-
        # everything" semantic), but GPTQ is scale-invariant to the Hessian
        # magnitude — `damping = damping × diag_mean(H)` scales with H — so
        # per-mode Hessian scaling is a numerical no-op for the GPTQ solve.
        # The one place ⑥ actually changes anything is SmoothQuant α_action.
        action_reweight: float = 1.0,
    ) -> None:
        self.model = model
        self.filter_fn = filter_fn
        self.collect_hessian = bool(collect_hessian)
        self.collect_per_mode_hessian = bool(collect_per_mode_hessian) and bool(collect_hessian)
        _ar = float(action_reweight)
        if _ar <= 0.0:
            raise ValueError(f"action_reweight must be > 0, got {_ar}")
        self.action_reweight = _ar
        self.buffer_device = torch.device(buffer_device)
        self.buffer_dtype = buffer_dtype
        self.max_tokens_per_module = (
            None if max_tokens_per_module is None else int(max_tokens_per_module)
        )

        self._target_modules: dict[str, nn.Linear] = {}
        self._weight_grad_sq: dict[str, torch.Tensor] = {}
        self._input_act_sq: dict[str, torch.Tensor] = {}
        self._input_xxT: dict[str, torch.Tensor] = {}
        self._sample_count: dict[str, int] = {}
        # Direction A: per-mode input_act_sq collection. Populated only when
        # `quant.mode_context.get_split()` returns non-None during pre_hook
        # (i.e., calibration is going through a LingBot MoT forward that
        # published its split boundaries). Kept separate from `_input_act_sq`
        # so downstream can choose mixed vs per-mode.
        self._input_act_sq_video: dict[str, torch.Tensor] = {}
        self._input_act_sq_action: dict[str, torch.Tensor] = {}
        self._sample_count_video: dict[str, int] = {}
        self._sample_count_action: dict[str, int] = {}
        # Phase B (2026-07-11): per-mode Hessian for full FastWAM dual-stream
        # replication. Populated only when `collect_per_mode_hessian=True` was
        # passed at construction AND MoT split is published during a forward.
        # Kept separate from `_input_xxT` so downstream can pick mixed vs per-mode.
        self._input_xxT_video: dict[str, torch.Tensor] = {}
        self._input_xxT_action: dict[str, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._attached = False

    # ------------------------------------------------------------------ scan
    def _scan(self) -> None:
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self.filter_fn(name, module):
                continue
            self._target_modules[name] = module
            self._weight_grad_sq[name] = torch.zeros(
                module.weight.shape,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._input_act_sq[name] = torch.zeros(
                module.in_features,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._input_act_sq_video[name] = torch.zeros(
                module.in_features,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._input_act_sq_action[name] = torch.zeros(
                module.in_features,
                dtype=self.buffer_dtype,
                device=self.buffer_device,
            )
            self._sample_count[name] = 0
            self._sample_count_video[name] = 0
            self._sample_count_action[name] = 0
            if self.collect_hessian and not self.collect_per_mode_hessian:
                # Standard path: mixed Hessian is the primary — pre-allocate.
                self._input_xxT[name] = torch.zeros(
                    (module.in_features, module.in_features),
                    dtype=self.buffer_dtype,
                    device=self.buffer_device,
                )
            # Phase B (per-mode Hessian on): skip mixed pre-allocation to save
            # ~35 GB of CPU RAM. Mixed is only needed for Linears whose input
            # shape doesn't fit the MoT split (cross-attn K/V, ~60 modules ×
            # 37.7 MB ≈ 2.3 GB). Those get lazy-allocated in the pre-hook.
            if self.collect_per_mode_hessian:
                # Two extra Hessian buffers per Linear (in²+in² fp32 → 2× the
                # already-large mixed Hessian). Peak calibration memory: ~+22 GB
                # for the 300 Linear × (3072² × 4 bytes × 2 modes) ≈ 22 GB.
                self._input_xxT_video[name] = torch.zeros(
                    (module.in_features, module.in_features),
                    dtype=self.buffer_dtype,
                    device=self.buffer_device,
                )
                self._input_xxT_action[name] = torch.zeros(
                    (module.in_features, module.in_features),
                    dtype=self.buffer_dtype,
                    device=self.buffer_device,
                )

    # ------------------------------------------------------------------ hooks
    def _make_pre_hook(self, name: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if len(inputs) == 0 or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0].detach()
            if x.shape[-1] <= 0:
                return

            # Direction A: check if a MoT split has been published by
            # forward_train. If yes, we're in LingBot mixed-token mode and
            # can split video vs action for per-mode stat collection.
            from quant.mode_context import get_split
            split = get_split()

            flat = x.reshape(-1, x.shape[-1])
            count = self._sample_count[name]
            cap = self.max_tokens_per_module
            if cap is not None and count >= cap:
                return
            take = flat.shape[0]
            if cap is not None:
                take = min(take, cap - count)
            flat = flat[:take]
            flat_compute = flat.float()
            act_sq_local = flat_compute.pow(2).sum(dim=0).to(
                device=self.buffer_device, dtype=self.buffer_dtype
            )
            self._input_act_sq[name].add_(act_sq_local)
            self._sample_count[name] = count + take

            # Determine whether per-mode split successfully applies for this
            # call. If yes AND Phase B is on, we can SKIP the mixed Hessian
            # accumulation for this call — per-mode Hessian covers this
            # Linear. If per-mode fails (split shape mismatch, cross-attn
            # K/V, etc.) or per-mode is off, fall back to mixed.
            per_mode_will_apply = False
            if (
                self.collect_per_mode_hessian
                and split is not None
                and x.ndim >= 2
            ):
                v_start, v_end, a_start, a_end = split
                seq_len = x.shape[-2]
                if v_end <= seq_len and a_end <= seq_len:
                    per_mode_will_apply = True

            if self.collect_hessian and not per_mode_will_apply:
                # Legacy path OR Phase B fallback for cross-attn K/V:
                # accumulate mixed Hessian. Lazy-alloc (Phase B skipped the
                # pre-alloc in _scan) so cross-attn K/V modules take up
                # ~2.3 GB total instead of full 35 GB.
                if name not in self._input_xxT:
                    self._input_xxT[name] = torch.zeros(
                        (flat_compute.shape[-1], flat_compute.shape[-1]),
                        dtype=self.buffer_dtype,
                        device=self.buffer_device,
                    )
                xxT_local = flat_compute.t().mm(flat_compute).to(
                    device=self.buffer_device, dtype=self.buffer_dtype
                )
                self._input_xxT[name].add_(xxT_local)

            # Per-mode split (Direction A). Only applies when the input
            # tensor still has the [B, seq, hidden] layout (attn/ffn Linears
            # before any reshape). Best-effort: skip if shapes don't match.
            if split is not None and x.ndim >= 2:
                v_start, v_end, a_start, a_end = split
                seq_dim = -2  # (..., seq, hidden)
                seq_len = x.shape[seq_dim]
                if v_end <= seq_len and a_end <= seq_len:
                    x_v = x.narrow(seq_dim, v_start, v_end - v_start)
                    x_a = x.narrow(seq_dim, a_start, a_end - a_start)
                    fv = x_v.reshape(-1, x_v.shape[-1]).float()
                    fa = x_a.reshape(-1, x_a.shape[-1]).float()
                    # ⑥ (A-variant): action_reweight scales action-slice
                    # BUFFERS only. `_sample_count_action` stays at the raw
                    # physical count so `finalize()`'s per-sample-mean
                    # normalization gives `k × per-sample-mean` for
                    # input_act_sq_action → per-mode SmoothQuant α_action
                    # is scaled by √k. Hessian scaling is a GPTQ no-op
                    # (scale-invariant solve) but kept for semantic clarity.
                    ar = self.action_reweight
                    self._input_act_sq_video[name].add_(
                        fv.pow(2).sum(dim=0).to(
                            device=self.buffer_device, dtype=self.buffer_dtype
                        )
                    )
                    act_sq_a_local = fa.pow(2).sum(dim=0).to(
                        device=self.buffer_device, dtype=self.buffer_dtype
                    )
                    if ar == 1.0:
                        self._input_act_sq_action[name].add_(act_sq_a_local)
                    else:
                        self._input_act_sq_action[name].add_(act_sq_a_local, alpha=ar)
                    self._sample_count_video[name] += fv.shape[0]
                    # NOTE: intentionally NOT scaling sample_count_action —
                    # doing so would cancel the buffer scaling in finalize's
                    # `/sample_count_action` division, reducing ⑥ to a math
                    # no-op. See class docstring for the A-variant semantic.
                    self._sample_count_action[name] += fa.shape[0]

                    # Phase B: per-mode Hessian (X^T X per mode-slice).
                    # Only runs when explicitly enabled — accumulator tensors
                    # only exist in that case.
                    if self.collect_per_mode_hessian:
                        xxT_v = fv.t().mm(fv).to(
                            device=self.buffer_device, dtype=self.buffer_dtype
                        )
                        xxT_a = fa.t().mm(fa).to(
                            device=self.buffer_device, dtype=self.buffer_dtype
                        )
                        self._input_xxT_video[name].add_(xxT_v)
                        if ar == 1.0:
                            self._input_xxT_action[name].add_(xxT_a)
                        else:
                            # Scaling H_action is a GPTQ no-op (scale invariant).
                            # Kept for semantic consistency with the buffer.
                            self._input_xxT_action[name].add_(xxT_a, alpha=ar)

        return hook

    def attach(self) -> "SaliencyGradCollector":
        if self._attached:
            raise RuntimeError("SaliencyGradCollector already attached.")
        self._scan()
        for name, module in self._target_modules.items():
            self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(name)))
        self._attached = True
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached = False

    def __enter__(self) -> "SaliencyGradCollector":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    # ------------------------------------------------------------------ step
    def step(self) -> None:
        """Accumulate the current weight.grad² into per-module buffers.

        Call this AFTER `loss.backward()` and BEFORE `optimizer.zero_grad()`.
        Safe to call when no backward has been done yet — modules without a
        grad will be skipped.
        """
        any_added = False
        for name, module in self._target_modules.items():
            grad = module.weight.grad
            if grad is None:
                continue
            self._weight_grad_sq[name].add_(
                grad.detach().to(device=self.buffer_device, dtype=self.buffer_dtype).pow(2)
            )
            any_added = True
        if any_added:
            self._grad_sq_step_count = getattr(self, "_grad_sq_step_count", 0) + 1

    @property
    def grad_sq_step_count(self) -> int:
        return int(getattr(self, "_grad_sq_step_count", 0))

    # ------------------------------------------------------------------ finalize
    def finalize(self, meta: dict[str, Any] | None = None) -> SaliencyReport:
        # NOTE: Hessian and per-mode Hessian buffers are large (~35 GB each for
        # LingBot 300-Linear scope). We use `.detach()` (share storage) rather
        # than `.detach().clone()` so peak CPU RAM during finalize doesn't
        # temporarily double (was blowing 128 GB machines pre-fix). After this
        # method returns, the collector is typically dropped by the caller and
        # the storage becomes solely owned by `report`. Small tensors (grad_sq
        # snapshots for per-mode Fisher) are still safely referenced by the
        # report itself, so no dangling.
        report = SaliencyReport(
            weight_grad_sq={k: v.detach() for k, v in self._weight_grad_sq.items()},
            input_act_sq={
                k: (v / max(self._sample_count[k], 1)).detach()
                for k, v in self._input_act_sq.items()
            },
            input_xxT={k: v.detach() for k, v in self._input_xxT.items()},
            sample_count=dict(self._sample_count),
            meta=dict(meta or {}),
        )
        # Attach per-mode input_act_sq as extra attributes (SaliencyReport
        # dataclass doesn't have these fields; downstream reads via getattr).
        # Only populated if any tokens were seen for that mode.
        if any(v > 0 for v in self._sample_count_video.values()):
            report.input_act_sq_video = {
                k: (v / max(self._sample_count_video[k], 1)).detach()
                for k, v in self._input_act_sq_video.items()
            }
            report.sample_count_video = dict(self._sample_count_video)
        if any(v > 0 for v in self._sample_count_action.values()):
            report.input_act_sq_action = {
                k: (v / max(self._sample_count_action[k], 1)).detach()
                for k, v in self._input_act_sq_action.items()
            }
            report.sample_count_action = dict(self._sample_count_action)
        # Phase B: per-mode Hessian, only attached if actually accumulated.
        if self.collect_per_mode_hessian and self._input_xxT_video:
            report.input_xxT_video = {
                k: v.detach() for k, v in self._input_xxT_video.items()
            }
            report.input_xxT_action = {
                k: v.detach() for k, v in self._input_xxT_action.items()
            }
        report.meta.setdefault("module_names", tuple(self._target_modules.keys()))
        report.meta.setdefault("collect_hessian", self.collect_hessian)
        report.meta.setdefault("collect_per_mode_hessian", self.collect_per_mode_hessian)
        report.meta.setdefault("action_reweight", float(self.action_reweight))
        report.meta.setdefault("grad_sq_step_count", self.grad_sq_step_count)
        return report

    # ------------------------------------------------------------------ utility
    def target_names(self) -> Iterable[str]:
        return self._target_modules.keys()
