"""Calibration runners for Fast-WAM.

Two phases that share `SaliencyGradCollector`:

1. **Forward-only Hessian / activation stats**. Uses `model.infer_action(...)`
   under `torch.no_grad()` (the public path). Collects per-Linear `XX^T` and
   `|X|^2` via the collector's forward hooks. Stable, low memory.

2. **(Optional) Dummy-backward Fisher**. Bypasses the `@torch.no_grad()` on
   `infer_action` via `__wrapped__`, runs the same forward, captures the
   action_expert.head output, and backprops `||head_out||^2` as a self-
   distillation Fisher proxy. Yields per-weight `grad^2` that feeds the
   saliency-weighted GPTQ.

The dummy backward is optional because:
- Hessian-only calibration already gives a fully working GPTQ pipeline.
- Backward through the 10-step action denoise can OOM on small GPUs; we
  default to `num_inference_steps=1` for Phase 2.
"""

from __future__ import annotations

import functools
import types
from typing import Callable, Iterable, Optional

import torch
import torch.nn as nn

from .saliency.grad_collector import SaliencyGradCollector
from .saliency.saliency_report import SaliencyReport


def _unwrap_no_grad(bound_method) -> Callable:
    """Return the inner function under any number of decorator wrappers.

    `torch.no_grad()` as a decorator sets `__wrapped__` via functools.wraps,
    so we walk back until no further wrap exists. Returns the *unbound*
    underlying function; caller must pass `self` explicitly.
    """
    fn = bound_method.__func__ if hasattr(bound_method, "__func__") else bound_method
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


# Methods on FastWAM that are decorated with @torch.no_grad() and are reached
# during the `infer_action` codepath. To let backward propagate through them
# we rebind each as an instance-level method that calls the *unwrapped*
# function (preserves the original class definition for everyone else).
_NO_GRAD_METHODS_TO_UNBIND = (
    "infer_action",
    "_predict_action_noise_with_cache",
    "_predict_action_noise",
)


def _install_grad_enabled_methods(model) -> dict:
    saved: dict = {}
    cls = type(model)
    for name in _NO_GRAD_METHODS_TO_UNBIND:
        cls_attr = getattr(cls, name, None)
        if cls_attr is None:
            continue
        unwrapped = cls_attr
        while hasattr(unwrapped, "__wrapped__"):
            unwrapped = unwrapped.__wrapped__
        if unwrapped is cls_attr:
            continue  # not actually decorated
        # Save whatever is currently on the instance (None if class-level).
        saved[name] = model.__dict__.get(name, None)
        setattr(model, name, types.MethodType(unwrapped, model))
    return saved


def _restore_grad_methods(model, saved: dict) -> None:
    for name, original in saved.items():
        if original is None:
            # Was using class-level method; remove instance override.
            try:
                delattr(model, name)
            except AttributeError:
                pass
        else:
            setattr(model, name, original)


def default_linear_filter(target_prefixes: tuple[str, ...]) -> Callable[[str, nn.Module], bool]:
    """Filter that picks `nn.Linear` modules under any of the given dotted
    prefixes (matching the existing `_is_*_block_linear` helpers in
    `src/fastwam/utils/quantization.py`).
    """
    prefixes = tuple(str(p) for p in target_prefixes)

    def _filter(name: str, module: nn.Module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        return any(name.startswith(p) for p in prefixes)

    return _filter


@torch.no_grad()
def collect_forward_stats(
    model,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    calib_inputs: Iterable[dict],
    collect_hessian: bool = True,
    max_tokens_per_module: Optional[int] = None,
    progress_log: bool = True,
) -> SaliencyReport:
    """Phase 1: run `model.infer_action(**obs)` for each calibration sample.

    `calib_inputs` yields dicts of kwargs to forward verbatim to
    `infer_action`. The model itself is left untouched (eval mode, no_grad).
    """
    collector = SaliencyGradCollector(
        model,
        filter_fn=filter_fn,
        collect_hessian=collect_hessian,
        max_tokens_per_module=max_tokens_per_module,
    )
    with collector:
        for idx, kwargs in enumerate(calib_inputs):
            model.infer_action(**kwargs)
            if progress_log:
                print(f"[calibration] forward stats iter {idx + 1} done", flush=True)
    report = collector.finalize(
        meta={
            "phase": "forward_stats",
            "collect_hessian": collect_hessian,
        }
    )
    return report


def collect_dummy_backward_grad_sq(
    model,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    calib_inputs: Iterable[dict],
    existing_report: Optional[SaliencyReport] = None,
    progress_log: bool = True,
    num_inference_steps_override: Optional[int] = 1,
) -> SaliencyReport:
    """Phase 2: run forward-with-grad, backprop `||head_out||^2` Fisher loss.

    Captures the output of `model.action_expert.head` via a forward hook to
    avoid relying on the post-`.detach()` return value of `infer_action`.
    The hook fires once per denoise step; we sum-of-squares them all.
    """
    collector = SaliencyGradCollector(
        model,
        filter_fn=filter_fn,
        collect_hessian=False,  # already have it from Phase 1 (or not needed)
        max_tokens_per_module=None,
    )
    collector.attach()

    head: nn.Module = model.action_expert.head
    captured: list[torch.Tensor] = []

    def _hook(_module, _inputs, output):
        if isinstance(output, torch.Tensor):
            captured.append(output)

    handle = head.register_forward_hook(_hook)

    # Replace `infer_action` and inner @torch.no_grad helpers with their
    # unwrapped versions so backward can flow. Restored in `finally`.
    saved_methods = _install_grad_enabled_methods(model)

    # Make sure the modules we want grad² on actually have requires_grad=True.
    # FastWAM is loaded with .eval() which keeps requires_grad as-is, but be
    # defensive in case downstream pipelines disabled grad on these params.
    # We also need grad to *propagate* through the rest of the model.mot
    # graph (cross_attn, head, action_encoder, etc.) for the loss to reach
    # the tracked modules — so flip on requires_grad for the whole mot.
    saved_requires_grad: dict[str, bool] = {}
    if hasattr(model, "mot"):
        for pname, p in model.mot.named_parameters():
            saved_requires_grad[pname] = p.requires_grad
            p.requires_grad_(True)
    for module in collector._target_modules.values():
        if isinstance(module.weight, torch.Tensor):
            module.weight.requires_grad_(True)

    try:
        for idx, kwargs in enumerate(calib_inputs):
            if num_inference_steps_override is not None:
                kwargs = {
                    **kwargs,
                    "num_inference_steps": int(num_inference_steps_override),
                }
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                model.infer_action(**kwargs)
            if not captured:
                if progress_log:
                    print(
                        f"[calibration] iter {idx + 1}: no captured outputs",
                        flush=True,
                    )
                continue
            grad_ok = [t for t in captured if t.requires_grad]
            if progress_log:
                print(
                    f"[calibration] iter {idx + 1}: "
                    f"captured={len(captured)} with_grad={len(grad_ok)} "
                    f"is_grad_enabled={torch.is_grad_enabled()}",
                    flush=True,
                )
            if not grad_ok:
                continue
            loss = torch.stack([t.float().pow(2).sum() for t in grad_ok]).sum()
            loss.backward()
            collector.step()
            model.zero_grad(set_to_none=True)
            if progress_log:
                print(
                    f"[calibration] dummy-backward iter {idx + 1} | "
                    f"loss={float(loss.detach().cpu()):.4e}",
                    flush=True,
                )
    finally:
        handle.remove()
        collector.detach()
        _restore_grad_methods(model, saved_methods)
        if hasattr(model, "mot"):
            for pname, p in model.mot.named_parameters():
                if pname in saved_requires_grad:
                    p.requires_grad_(saved_requires_grad[pname])

    report = collector.finalize(meta={"phase": "dummy_backward"})
    if existing_report is not None:
        merged = SaliencyReport(
            weight_grad_sq=dict(report.weight_grad_sq),
            input_act_sq=dict(existing_report.input_act_sq),
            input_xxT=dict(existing_report.input_xxT),
            sample_count=dict(existing_report.sample_count),
            meta={**existing_report.meta, **report.meta, "phase": "merged"},
        )
        # Update grad_sq from new report even if existing had some
        for k, v in report.weight_grad_sq.items():
            merged.weight_grad_sq[k] = v
        return merged
    return report


def collect_real_cotraining_saliency(
    model,
    *,
    filter_fn: Callable[[str, nn.Module], bool],
    cotrain_inputs: Iterable[dict],
    collect_hessian: bool = True,
    max_tokens_per_module: Optional[int] = None,
    progress_log: bool = True,
    action_only: bool = False,
    # B2 (2026-07-12): mirror of `action_only` — mutes the action-side loss
    # so backward gradients come only from the video-flow loss. Used by
    # api.py's per-mode Fisher 2-pass flow: pass 1 = video_only, pass 2 =
    # action_only, each producing its own weight_grad_sq snapshot.
    # `action_only` and `video_only` cannot both be True.
    video_only: bool = False,
    activation_bit: int = 16,
    # Phase B (2026-07-11 chat): when True, allocate + accumulate SEPARATE
    # video-slice and action-slice Hessians for per-mode GPTQ in Direction A.
    # Default False → identical behavior to pre-Phase-B for all recipes that
    # don't set the `dual_mode_per_mode_hessian` knob.
    collect_per_mode_hessian: bool = False,
    # ⑥ (2026-07-12): scale action-slice contributions to per-mode statistics
    # by this factor (compensates for the ~8:1 video:action token imbalance in
    # LingBot MoT calibration). Default 1.0 → bit-exact backward compat.
    action_reweight: float = 1.0,
) -> SaliencyReport:
    """Single-pass calibration that uses the real FastWAM cotraining loss.

    For each `sample` in `cotrain_inputs`:
        1. Forward `model.training_loss(sample)` with grad enabled.
           Forward-pre-hooks on matched Linears collect input_act_sq + (optional) X^T X.
        2. Backprop `loss_total`. Optimizer state is untouched; we just need
           `weight.grad` to flow into the collector.
        3. `collector.step()` accumulates `grad²` per matched Linear.

    This is the "real cotraining saliency" path: gradients come from the
    actual Wan video flow-matching + action flow-matching loss the model was
    trained with, not the dummy `||head_out||²` proxy.

    When `action_only=True`, `loss_lambda_video` is temporarily set to 0 so
    only the action-prediction gradient flows. Raw video loss is still
    reported for diagnostics. Restored in `finally`.

    When `activation_bit < 16`, a forward-pre-hook applies straight-through-
    estimator A8 (or other bit) fake quantization to every matched Linear's
    input *during this calibration pass only*. The resulting grad² reflects
    weight importance under A8 noise — what the deployment quantizer will
    actually see. This is the direct test of "saliency is noise-context-
    dependent" (idea1.md finding #10). Hooks are removed in `finally`.
    """
    if int(activation_bit) not in (4, 8, 16):
        raise ValueError(f"activation_bit must be one of {{4, 8, 16}}, got {activation_bit}")
    if action_only and video_only:
        raise ValueError("action_only and video_only cannot both be True.")
    collector = SaliencyGradCollector(
        model,
        filter_fn=filter_fn,
        collect_hessian=collect_hessian,
        max_tokens_per_module=max_tokens_per_module,
        collect_per_mode_hessian=collect_per_mode_hessian,
        action_reweight=action_reweight,
    )
    collector.attach()

    # Install STE A8 fake-quant on matched Linears (only when activation_bit<16).
    # We use a forward-pre-hook so collector's own pre-hook (which reads the
    # *original* input for input_act_sq / Hessian) runs first, then ours
    # rewrites the input that the Linear actually computes on. PyTorch invokes
    # pre-hooks in registration order, and collector.attach() was already
    # called above — so registering ours now puts it strictly after collector's,
    # giving collector the un-quantized X (the right thing for Hessian) and
    # the Linear the A8-quantized X (the right thing for noise-context grad²).
    from .modules.sgptq_linear import _fake_quant_per_token_symmetric_ste
    a8_hooks: list = []
    if int(activation_bit) < 16:
        def _make_pre_hook(n_bit: int):
            def _pre_hook(_module, inputs):
                if not inputs:
                    return inputs
                x = inputs[0]
                x_q = _fake_quant_per_token_symmetric_ste(x, n_bit)
                return (x_q,) + tuple(inputs[1:])
            return _pre_hook
        for name, module in collector._target_modules.items():
            handle = module.register_forward_pre_hook(_make_pre_hook(int(activation_bit)))
            a8_hooks.append(handle)
        if progress_log:
            print(
                f"[calibration] installed STE A{int(activation_bit)} fake-quant pre-hooks "
                f"on {len(a8_hooks)} matched Linears (noise-context saliency)",
                flush=True,
            )

    saved_requires_grad: dict[str, bool] = {}
    if hasattr(model, "mot"):
        for pname, p in model.mot.named_parameters():
            saved_requires_grad[pname] = p.requires_grad
            p.requires_grad_(True)
    for module in collector._target_modules.values():
        if isinstance(module.weight, torch.Tensor):
            module.weight.requires_grad_(True)

    original_lambda_video = getattr(model, "loss_lambda_video", None)
    original_lambda_action = getattr(model, "loss_lambda_action", None)
    if action_only:
        # LingBot's `_training_loss` (cotrain_data.py) reads
        # `loss_lambda_video/_action` off the model with default 1.0, so we
        # can set them directly — no pre-existing attributes required.
        model.loss_lambda_video = 0.0
        model.loss_lambda_action = 1.0
        if progress_log:
            print(
                "[calibration] action-only mode | lambda_video=0 lambda_action=1 "
                f"(raw video loss still reported per iter)",
                flush=True,
            )
    elif video_only:
        # B2: mute action loss so backward flows only from the video branch.
        model.loss_lambda_video = 1.0
        model.loss_lambda_action = 0.0
        if progress_log:
            print(
                "[calibration] video-only mode | lambda_video=1 lambda_action=0 "
                f"(raw action loss still reported per iter)",
                flush=True,
            )

    iter_count = 0
    try:
        for idx, sample in enumerate(cotrain_inputs):
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss, loss_dict = model.training_loss(sample)
            if not loss.requires_grad:
                if progress_log:
                    print(
                        f"[calibration] cotrain iter {idx + 1}: loss has no grad, skipping",
                        flush=True,
                    )
                continue
            loss.backward()
            collector.step()
            iter_count += 1
            if progress_log:
                # `loss_dict` stores weighted contributions: lambda * raw_loss.
                # Recover raw values from the CURRENT model lambdas (already
                # respects action_only override). When a lambda is 0 (e.g. video
                # muted), the raw value is unrecoverable from this pass — print
                # NaN to avoid lying.
                cur_lambda_video = float(getattr(model, "loss_lambda_video", 1.0))
                cur_lambda_action = float(getattr(model, "loss_lambda_action", 1.0))
                raw_video = (
                    loss_dict["loss_video"] / cur_lambda_video
                    if cur_lambda_video != 0.0
                    else float("nan")
                )
                raw_action = (
                    loss_dict["loss_action"] / cur_lambda_action
                    if cur_lambda_action != 0.0
                    else float("nan")
                )
                print(
                    f"[calibration] cotrain iter {idx + 1} | "
                    f"loss={float(loss.detach().cpu()):.4e} "
                    f"loss_video_w={float(loss_dict['loss_video']):.4e} "
                    f"loss_action_w={float(loss_dict['loss_action']):.4e} "
                    f"loss_video_raw={raw_video:.4e} loss_action_raw={raw_action:.4e}",
                    flush=True,
                )
            model.zero_grad(set_to_none=True)
    finally:
        for h in a8_hooks:
            h.remove()
        collector.detach()
        if hasattr(model, "mot"):
            for pname, p in model.mot.named_parameters():
                if pname in saved_requires_grad:
                    p.requires_grad_(saved_requires_grad[pname])
        if action_only or video_only:
            # Restore or remove — if the model never had these attributes,
            # `getattr(model, ..., None)` returned None → delete the ones we
            # temporarily set.
            if original_lambda_video is None:
                if hasattr(model, "loss_lambda_video"):
                    delattr(model, "loss_lambda_video")
            else:
                model.loss_lambda_video = original_lambda_video
            if original_lambda_action is None:
                if hasattr(model, "loss_lambda_action"):
                    delattr(model, "loss_lambda_action")
            else:
                model.loss_lambda_action = original_lambda_action

    report = collector.finalize(
        meta={
            "phase": "real_cotrain",
            "collect_hessian": collect_hessian,
            "cotrain_iter_count": iter_count,
            "action_only": bool(action_only),
            "video_only": bool(video_only),
            "activation_bit_in_calibration": int(activation_bit),
        }
    )
    return report
