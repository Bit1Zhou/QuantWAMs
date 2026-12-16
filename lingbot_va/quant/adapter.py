"""LingBot-VA quant adapter — 1:1 mirror of FastWAM's experiments/libero/libero_quant_adapter.py.

Translates the EasyDict lingbot cfg into the flat dict schema that
`quant.core.runtime.apply_helper.apply_sgptq_from_config` consumes, and
provides the three callback factories (Linear walker, cotrain inputs
provider, Atom calibration forward fn) that the helper expects.

Model architecture: single-stream `WanTransformer3DModel` with 30 blocks.
Each block has 10 quantizable Linears (4 attn1 QKV+O, 4 attn2 QKV+O,
2 FFN gate/out) = 300 in-block Linears total.

The 14 non-block Linears (patch_embedding_mlp, action_embedder,
condition_embedder{,_action}.{time_embedder,text_embedder,time_proj},
proj_out, action_proj_out) are kept in fp16 by default — they are shared
across all denoise steps but represent < 1% of total FLOPs.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict


# ---------------------------------------------------------------------------
# SGPTQ config schema (60 keys, exact same shape as libero_quant_adapter)
# ---------------------------------------------------------------------------

SGPTQ_KEYS = (
    "enabled", "scope", "n_bit", "group_size", "zero_point",
    "use_saliency_weighting", "use_dummy_backward", "damping",
    "calib_iters", "calib_max_tokens",
    "saliency_cache_path",
    "kv_cache_quant_enabled", "kv_cache_n_bit",
    "packed_checkpoint_path", "save_packed_checkpoint_path", "real_packed_w",
    "fused_actquant", "cuda_graph_denoise", "reuse_kv_buffers",
    "awq_smoothing", "awq_grid_size", "real_packed",
    "cotrain_calib_enabled", "cotrain_calib_num_samples",
    "cotrain_calib_seed", "cotrain_calib_task_name",
    "cotrain_calib_sampling",
    "cotrain_action_only",
    "mixed_precision_enabled", "mixed_bit_high", "mixed_bit_low",
    "mixed_fraction_high", "mixed_saliency_reducer",
    "mixed_action_min_w8_fraction",
    "act_bit",
    "smoothquant_a_enabled", "smoothquant_a_alpha",
    "smoothquant_a_unified_saliency",
    "cotrain_calib_act_bit",
    "hadamard_enabled", "hadamard_include_cross_attn", "rotate_before_gptq",
    "hadamard_seed", "hadamard_block_size",
    "attention_act_bit_override",
    "act_bit_schedule_ffn",
    "unified_action_schedule", "unified_video_bit", "unified_cache_write_bit",
    "per_linear_act_bit_schedule_enabled",
    "per_linear_schedule_num_high_steps",
    "per_linear_schedule_num_mid_steps",
    "per_linear_schedule_bits_high",
    "per_linear_schedule_bits_mid",
    "per_linear_schedule_bits_low",
    "per_linear_schedule_num_inference_steps",
    "per_linear_schedule_reducer",
    "mot_head_rotation_enabled", "mot_head_rotation_seed",
    "mot_head_rotation_num_heads", "mot_head_rotation_head_dim",
    "atom_enabled", "atom_outlier_pct", "atom_mask_sharing",
    "atom_include_ffn",
    "per_linear_override_pattern", "per_linear_override_schedule_csv",
    "per_linear_cache_write_only",
    "mixed_calib_secondary_cache_path", "mixed_calib_routing_pattern",
    "dual_mode_enabled",
    # Phase B (2026-07-11): per-mode Hessian for FastWAM dual-stream replication
    "dual_mode_per_mode_hessian",
    # Phase C (2026-07-11): Atom cross-branch shared mask for MoT head-space
    "dual_mode_atom_mask_sharing",
    # ⑥ (2026-07-12): action-slice reweight for LingBot 8:1 video:action imbalance
    "dual_mode_action_reweight",
    # B2 (2026-07-12): per-mode Fisher (2-pass calibration) for real per-mode α
    "dual_mode_per_mode_fisher",
    # B3 (2026-07-12): per-mode W-bit assignment from per-mode Fisher
    "dual_mode_per_mode_bit_plan",
    # 2026-07-13: task_filter for single-task calibration ablation
    "cotrain_calib_task_filter",
    "verbose",
)


# ---------------------------------------------------------------------------
# Regex pattern translation table (FastWAM name → LingBot name)
# ---------------------------------------------------------------------------
# FastWAM had separate video_expert / action_expert branches (MoT). LingBot
# is single-stream so "cross-attn on the action side" collapses to plain
# cross-attn on the shared backbone (attn2). The dominant-cell recipe
# `action_expert.*cross_attn\.o` maps to `blocks\.\d+\.attn2\.to_out\.0`.

LINGBOT_PATTERN_MAP: dict[str, str] = {
    # FastWAM regex                                              → LingBot regex
    r"action_expert.*self_attn\.q":                                r"blocks\.\d+\.attn1\.to_q",
    r"action_expert.*self_attn\.k":                                r"blocks\.\d+\.attn1\.to_k",
    r"action_expert.*self_attn\.v":                                r"blocks\.\d+\.attn1\.to_v",
    r"action_expert.*self_attn\.o":                                r"blocks\.\d+\.attn1\.to_out\.0",
    r"action_expert.*cross_attn\.q":                               r"blocks\.\d+\.attn2\.to_q",
    r"action_expert.*cross_attn\.k":                               r"blocks\.\d+\.attn2\.to_k",
    r"action_expert.*cross_attn\.v":                               r"blocks\.\d+\.attn2\.to_v",
    r"action_expert.*cross_attn\.o":                               r"blocks\.\d+\.attn2\.to_out\.0",
    r"video_expert.*cross_attn\.o":                                r"blocks\.\d+\.attn2\.to_out\.0",
    r"\.(self_attn|cross_attn)\.":                                 r"blocks\.\d+\.(attn1|attn2)\.",
    r"\.(self_attn|cross_attn)\.[qkvo]$":                          r"blocks\.\d+\.(attn1|attn2)\.to_(q|k|v|out\.0)$",
}


# LingBot Linear-class regexes (Atom mask_sharing uses these to bucket
# modules; FastWAM had 2 expert × 20 groups = 40 buckets, LingBot has 6).

LINGBOT_LINEAR_CLASSES: tuple[tuple[str, str], ...] = (
    ("attn1_qkv",   r"^blocks\.\d+\.attn1\.to_[qkv]$"),
    ("attn1_o",     r"^blocks\.\d+\.attn1\.to_out\.0$"),
    ("attn2_qkv",   r"^blocks\.\d+\.attn2\.to_[qkv]$"),
    ("attn2_o",     r"^blocks\.\d+\.attn2\.to_out\.0$"),
    ("ffn_gate",    r"^blocks\.\d+\.ffn\.net\.0\.proj$"),
    ("ffn_out",     r"^blocks\.\d+\.ffn\.net\.2$"),
)


# ---------------------------------------------------------------------------
# EasyDict cfg → flat dict
# ---------------------------------------------------------------------------

def _is_none_like(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, str):
        return x.strip() == "" or x.strip().lower() in ("none", "null")
    return False


def build_sgptq_config_from_cfg(cfg: EasyDict) -> dict:
    """Translate `cfg.sgptq.<key>` into the flat dict schema.

    Keys whose value is `None` (or None-like) are **omitted** from the
    output so that `apply_sgptq_from_config`'s `cfg.get(key, default)`
    fallbacks fire. Empty-string knobs (regex patterns, CSV schedules)
    are kept as `""` — the helper treats "" as "disabled".
    """
    if not hasattr(cfg, "sgptq"):
        raise ValueError("cfg is missing the `sgptq` sub-EasyDict.")
    sq = cfg.sgptq

    # Knobs that MUST be present as "" (not omitted) because "" means
    # "explicitly disabled" downstream.
    STRING_DISABLE_KEYS = {
        "per_linear_override_pattern", "per_linear_override_schedule_csv",
        "mixed_calib_secondary_cache_path", "mixed_calib_routing_pattern",
        "act_bit_schedule_ffn",
    }

    out: dict = {}
    for k in SGPTQ_KEYS:
        val = sq.get(k, None)
        if k in STRING_DISABLE_KEYS:
            out[k] = "" if _is_none_like(val) else str(val)
            continue
        if k.endswith("_path") or k.endswith("_cache_path"):
            if _is_none_like(val):
                continue  # omit → apply_helper defaults to None internally
            out[k] = str(val)
            continue
        if val is None:
            continue  # omit → apply_helper's cfg.get(key, default) fires
        out[k] = val
    return out


# ---------------------------------------------------------------------------
# Linear walker (300 in-block Linears)
# ---------------------------------------------------------------------------

def collect_lingbot_quantizable_linears(
    model: nn.Module,
    *,
    scope: str = "transformer_blocks",
) -> dict[str, nn.Module]:
    """Return {name: linear-like} for every Linear that our SGPTQ recipes touch.

    `scope`:
      - "transformer_blocks" (default): the 300 in-block Linears (attn1/2
        Q/K/V/O + FFN gate/out on all 30 blocks). Mirrors FastWAM's
        `video_and_action_blocks` scope semantics.
      - "all": also includes the 14 non-block embedders / projections.

    Matches both `nn.Linear` (before SGPTQ apply) and
    `SgptqFakeQuantLinear` (after apply), so the diagnostic count is
    correct at either stage.
    """
    if scope not in ("transformer_blocks", "all"):
        raise ValueError(f"Unknown scope: {scope!r}")
    # Import lazily to avoid a hard dep on quant.core at adapter-import time.
    from .core.modules.sgptq_linear import SgptqFakeQuantLinear
    from .core.modules.sgptq_real_packed_linear import SgptqRealPackedLinear
    QUANTIZABLE_CLASSES: tuple = (nn.Linear, SgptqFakeQuantLinear, SgptqRealPackedLinear)

    out: dict[str, nn.Module] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, QUANTIZABLE_CLASSES):
            continue
        if scope == "transformer_blocks" and not name.startswith("blocks."):
            continue
        out[name] = mod
    return out


# ---------------------------------------------------------------------------
# Cotrain inputs provider (Fisher saliency calibration)
# ---------------------------------------------------------------------------

def make_lingbot_cotrain_inputs_provider(
    model: nn.Module,
    *,
    cfg: EasyDict,
    dataset_root: str,
    num_samples: int = 32,
    seed: int = 0,
    sampling: str = "random",
    task_filter: Optional[str] = None,
    progress_log: bool = True,
) -> Callable[[], Iterable[dict]]:
    """Return a callable yielding `num_samples` batches for Fisher backward.

    Delegates to `quant.cotrain_data.build_lingbot_cotrain_samples`, which
    reads the same `MultiLatentLeRobotDataset` that lingbot's Trainer uses,
    so calibration statistics are drawn from the exact training-time
    distribution (no VAE / T5 re-encoding needed — latents already cached).

    `sampling` ∈ {"random", "stratified"}:
        - "random" (default) — shuffle all episode indices with `seed`, take
          the first `num_samples`. Matches historical behavior.
        - "stratified" — group episodes by task label (from
          `meta/episodes.jsonl`), distribute `num_samples` roughly equally
          across all tasks. Any remainder is drawn randomly. Guarantees each
          task gets at least floor(num_samples / n_tasks) samples.
    """
    from .cotrain_data import build_lingbot_cotrain_samples

    def _provider():
        return build_lingbot_cotrain_samples(
            model,
            cfg=cfg,
            dataset_root=dataset_root,
            num_samples=int(num_samples),
            seed=int(seed),
            sampling=str(sampling),
            task_filter=task_filter,
            progress_log=bool(progress_log),
        )

    return _provider


def make_lingbot_cotrain_loss_fn(cfg: EasyDict) -> Callable[[nn.Module, dict], torch.Tensor]:
    """Return a callable `(model, sample) -> scalar loss` matching lingbot's
    `Trainer.compute_loss` formula: `latent_mse_weighted + action_mse_weighted`.
    """
    from .cotrain_data import make_cotrain_loss_fn
    return make_cotrain_loss_fn(cfg)


# ---------------------------------------------------------------------------
# Atom calibration forward function (post-fusion outlier statistics)
# ---------------------------------------------------------------------------

def _build_synthetic_lingbot_input(
    *,
    cfg: EasyDict,
    action_mode: bool,
    device: str,
    dtype: torch.dtype,
    seed: int = 0,
    latent_hw: int = 16,
) -> dict:
    """Build a single-batch synthetic `input_dict` matching what
    `WanTransformer3DModel.forward(input_dict, ...)` expects.

    Token count math (must match model._input_embed):
      video:  tokens = F/p1 * H_lat/p2 * W_lat/p3
              with patch_size=[1,2,2] and (F, H_lat, W_lat)
      action: tokens = F * action_per_frame * 1 (patch_size=1 on all axes)

    `grid_id` length must equal `tokens` — RoPE expects a per-token 3-tuple.
    """
    B = 1
    C_latent = 48
    F = int(cfg.frame_chunk_size)
    patch = getattr(cfg, "patch_size", (1, 2, 2))
    p1, p2, p3 = int(patch[0]), int(patch[1]), int(patch[2])

    if action_mode:
        action_dim = int(cfg.action_dim)
        action_per_frame = int(cfg.action_per_frame)
        # Action latent shape: (B, action_dim, F, action_per_frame, 1)
        latent_shape = (B, action_dim, F, action_per_frame, 1)
        n_tokens = F * action_per_frame * 1
    else:
        # Small H_lat/W_lat to keep memory low; must be divisible by patch.
        H_lat = latent_hw
        W_lat = latent_hw
        assert F % p1 == 0 and H_lat % p2 == 0 and W_lat % p3 == 0, (
            f"F={F} H={H_lat} W={W_lat} not divisible by patch={patch}"
        )
        latent_shape = (B, C_latent, F, H_lat, W_lat)
        n_tokens = (F // p1) * (H_lat // p2) * (W_lat // p3)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    noisy_latents = torch.randn(*latent_shape, device=device, dtype=dtype, generator=gen)

    # timesteps: shape (B, F) — one per frame chunk.
    timesteps = torch.full((B, F), 500, device=device, dtype=torch.long)

    # text_emb: (B, L_text, text_dim=4096).
    L_text = 32
    text_emb = torch.zeros(B, L_text, 4096, device=device, dtype=dtype)

    # grid_id: (B, 3, n_tokens) — dim 1 is the (frame, h, w) tuple, dim 2
    # indexes tokens. Matches WanRotaryPosEmbed.forward's `grid_ids[:, k, :]`.
    grid_id = torch.zeros(B, 3, n_tokens, device=device, dtype=torch.long)

    return {
        "noisy_latents": noisy_latents,
        "timesteps": timesteps,
        "text_emb": text_emb,
        "grid_id": grid_id,
    }


def make_lingbot_atom_calib_forward_fn(
    model: nn.Module,
    *,
    cfg: EasyDict,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
) -> Callable[[], Any]:
    """Return a callable that runs synthetic forward(s) through
    `WanTransformer3DModel` so Atom hooks record post-fusion `act_sq` on
    every attention Linear.

    When `cfg.sgptq.dual_mode_enabled` is True (Direction A), the callable
    runs BOTH modes back-to-back — first `action_mode=False` (video),
    then `action_mode=True` (action) — so each DualLinear branch gets
    per-mode `_atom_calib_act_sq` populated. Without this the action
    branch would never fire during atom calib and its mask would end up
    empty.
    """
    dual_mode = bool(cfg.sgptq.get("dual_mode_enabled", False))

    def _forward():
        with torch.no_grad():
            input_dict_v = _build_synthetic_lingbot_input(
                cfg=cfg, action_mode=False, device=device, dtype=dtype, seed=seed,
            )
            _ = model(input_dict_v, action_mode=False)
            if dual_mode:
                input_dict_a = _build_synthetic_lingbot_input(
                    cfg=cfg, action_mode=True, device=device, dtype=dtype, seed=seed,
                )
                _ = model(input_dict_a, action_mode=True)

    return _forward


__all__ = [
    "SGPTQ_KEYS",
    "LINGBOT_PATTERN_MAP",
    "LINGBOT_LINEAR_CLASSES",
    "build_sgptq_config_from_cfg",
    "collect_lingbot_quantizable_linears",
    "make_lingbot_cotrain_inputs_provider",
    "make_lingbot_cotrain_loss_fn",
    "make_lingbot_atom_calib_forward_fn",
]
