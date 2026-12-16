"""SGPTQ packed-checkpoint save/load (skip GPTQ on subsequent loads).

Mirrors `fastwam.utils.quantization.{save,load}_awq_packed_checkpoint` so the
50-task RoboTwin sweep workers don't redo GPTQ in every subprocess.

Format v1 (legacy uniform W4 / no activation quant):
  - format:            "fastwam_sgptq_packed_v1"
  - scope, n_bit, group_size, zero_point: validation tags
  - module_specs:      [{name, in_features, out_features, bias, n_bit, group_size}, ...]
  - mot_state_dict:    model.mot.state_dict() AFTER SgptqFakeQuantLinear swap
  - proprio_encoder_state_dict: optional, if model has it

Format v2 (mixed-precision + A8 + SmoothQuant support):
  - format:            "fastwam_sgptq_packed_v2"
  - scope, group_size, zero_point: validation tags (n_bit varies per Linear)
  - module_specs:      [{name, in_features, out_features, bias, n_bit, group_size,
                        act_bit, has_act_smooth_scale}, ...]
  - mot_state_dict:    same — state_dict() already captures the act_smooth_scale
                        buffer for modules that have it
  - mixed_precision:   bool — true when n_bit differs across Linears
  - act_bits_used:     sorted list of unique act_bit values seen
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..release_config import validate_weight_bits
from .modules.sgptq_linear import SgptqFakeQuantLinear
from .runtime.replace import _get_module_by_name, _set_module_by_name


SGPTQ_PACKED_CHECKPOINT_FORMAT = "fastwam_sgptq_packed_v1"            # fake-quant bf16, uniform bit
SGPTQ_PACKED_CHECKPOINT_FORMAT_V2 = "fastwam_sgptq_packed_v2"         # fake-quant bf16 + mixed bit + A8 + SmoothQuant
SGPTQ_PACKED_CHECKPOINT_FORMAT_V3 = "fastwam_sgptq_packed_v3"         # dual-mode (Direction A): video + action branches
SGPTQ_REAL_PACKED_CHECKPOINT_FORMAT = "fastwam_sgptq_real_packed_v1"  # INT4 packed (legacy llm-awq)
SGPTQ_REAL_PACKED_V4_FORMAT = "lingbot_sgptq_real_packed_v4"          # W4/W8 packed codes (E4-A & Plan C)
SGPTQ_REAL_PACKED_V4_FORMATS = (
    SGPTQ_REAL_PACKED_V4_FORMAT,
    "fastwam_sgptq_real_packed_v4",
)


def _state_dict_to_cpu(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.detach().cpu().contiguous() if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }


def _sgptq_branch_spec(branch: SgptqFakeQuantLinear) -> dict[str, Any]:
    """Build a per-branch spec entry from an SgptqFakeQuantLinear.

    Used both by the single-mode v2 format (one spec per Linear) and by
    the dual-mode v3 format (two spec entries per Linear — `video` and
    `action` — nested under `"video_spec"` / `"action_spec"` keys).
    """
    has_smooth = branch.act_smooth_scale is not None
    has_rotation = branch.online_rotation_seed is not None
    spec: dict[str, Any] = {
        "n_bit": int(branch.n_bit),
        "act_bit": int(branch.act_bit),
        "has_act_smooth_scale": bool(has_smooth),
        "has_online_rotation": bool(has_rotation),
    }
    if has_rotation:
        spec["rotation_seed"] = int(branch.online_rotation_seed)
        spec["rotation_block_size"] = int(branch.online_rotation_block_size)
    if branch.act_bit_schedule is not None:
        spec["has_act_bit_schedule"] = True
        spec["act_bit_schedule"] = [int(b) for b in branch.act_bit_schedule]
    else:
        spec["has_act_bit_schedule"] = False
    atom_idx = getattr(branch, "atom_outlier_idx", None)
    if atom_idx is not None and isinstance(atom_idx, torch.Tensor) and atom_idx.numel() > 0:
        spec["has_atom_outlier"] = True
        spec["atom_outlier_count"] = int(atom_idx.numel())
    else:
        spec["has_atom_outlier"] = False
    return spec


def _sgptq_module_specs(model: nn.Module, module_names: tuple[str, ...]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for name in module_names:
        module = _get_module_by_name(model, name)
        # LingBot's `apply_ac` wraps every transformer block with
        # `_checkpoint_wrapped_module`, inflating module names to e.g.
        # `blocks.0._checkpoint_wrapped_module.attn1.to_q`. Strip the wrapper
        # from spec + state_dict keys so Stage 2 (inference, no ac) can load
        # via `load_state_dict(strict=False)` without silent misses.
        clean_name = name.replace("._checkpoint_wrapped_module.", ".")

        rot_seed = None
        rot_block = None
        act_bit_schedule_list: list[int] | None = None
        if isinstance(module, SgptqFakeQuantLinear):
            bias_flag = module.bias is not None
            act_bit = int(module.act_bit)
            has_smooth = module.act_smooth_scale is not None
            has_rotation = module.online_rotation_seed is not None
            if has_rotation:
                rot_seed = int(module.online_rotation_seed)
                rot_block = int(module.online_rotation_block_size)
            if module.act_bit_schedule is not None:
                act_bit_schedule_list = [int(b) for b in module.act_bit_schedule]
        else:
            raise TypeError(
                f"Expected SgptqFakeQuantLinear at {name}, got {type(module).__name__}."
            )
        spec_entry = {
            "name": clean_name,
            "in_features": int(module.in_features),
            "out_features": int(module.out_features),
            "bias": bias_flag,
            "n_bit": int(module.n_bit),
            "group_size": int(module.group_size),
            "act_bit": act_bit,
            "has_act_smooth_scale": bool(has_smooth),
            "has_online_rotation": bool(has_rotation),
            "has_act_bit_schedule": act_bit_schedule_list is not None,
            "dual_mode": False,
            "rotate_before_gptq": bool(getattr(module, "rotate_before_gptq", False)),
            "has_wq_codes": bool(getattr(module, "wq_codes", None) is not None),
        }
        if has_rotation:
            spec_entry["rotation_seed"] = rot_seed
            spec_entry["rotation_block_size"] = rot_block
        if act_bit_schedule_list is not None:
            spec_entry["act_bit_schedule"] = act_bit_schedule_list
        atom_idx = getattr(module, "atom_outlier_idx", None) if isinstance(
            module, SgptqFakeQuantLinear) else None
        if atom_idx is not None and isinstance(atom_idx, torch.Tensor) and atom_idx.numel() > 0:
            spec_entry["has_atom_outlier"] = True
            spec_entry["atom_outlier_count"] = int(atom_idx.numel())
        else:
            spec_entry["has_atom_outlier"] = False
        specs.append(spec_entry)
    return specs


def save_sgptq_packed_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    module_names: tuple[str, ...],
    scope: str,
    n_bit: int,
    group_size: int,
    zero_point: bool,
    source_checkpoint_path: str | Path,
    real_packed: bool = False,
) -> None:
    # LingBot-VA is single-stream (WanTransformer3DModel without MoT split);
    # FastWAM MoT models have `model.mot`. Fall back to `model` so the
    # packed state_dict captures the transformer body in either case. The
    # legacy `"mot_state_dict"` payload key is preserved for backward compat.
    mot_module = getattr(model, "mot", model)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    specs = _sgptq_module_specs(model, module_names)

    # Auto-promote to v2 when fake-quant payload uses any feature v1 can't
    # describe: per-Linear bit widths, activation quant, per-Linear smooth
    # scales, or online Hadamard rotation. Auto-promote to v3 when ANY
    # module is dual-mode (Direction A). Real-packed path keeps v1.
    any_dual_mode = any(bool(s.get("dual_mode", False)) for s in specs)
    use_v2 = False
    n_bits = {int(s["n_bit"]) for s in specs}
    act_bits = {int(s["act_bit"]) for s in specs}
    any_smooth = any(bool(s["has_act_smooth_scale"]) for s in specs)
    any_rotation = any(bool(s.get("has_online_rotation", False)) for s in specs)
    any_act_bit_schedule = any(bool(s.get("has_act_bit_schedule", False)) for s in specs)
    if not real_packed and (
        len(n_bits) > 1 or act_bits != {16} or any_smooth or any_rotation or any_act_bit_schedule
    ):
        use_v2 = True

    if real_packed:
        fmt = SGPTQ_REAL_PACKED_CHECKPOINT_FORMAT
    elif any_dual_mode:
        fmt = SGPTQ_PACKED_CHECKPOINT_FORMAT_V3
    elif use_v2:
        fmt = SGPTQ_PACKED_CHECKPOINT_FORMAT_V2
    else:
        fmt = SGPTQ_PACKED_CHECKPOINT_FORMAT
    # Also strip `_checkpoint_wrapped_module.` from state_dict keys — must
    # match the spec name-cleaning done in `_sgptq_module_specs`.
    raw_sd = _state_dict_to_cpu(mot_module.state_dict())
    clean_sd = {
        k.replace("._checkpoint_wrapped_module.", "."): v
        for k, v in raw_sd.items()
    }
    payload: dict[str, Any] = {
        "format": fmt,
        "real_packed": bool(real_packed),
        "scope": str(scope),
        "n_bit": int(n_bit),
        "group_size": int(group_size),
        "zero_point": bool(zero_point),
        "module_specs": specs,
        "mot_state_dict": clean_sd,
        "source_checkpoint_path": str(source_checkpoint_path),
    }
    if use_v2 or any_dual_mode:
        payload["mixed_precision"] = bool(len(n_bits) > 1)
        payload["act_bits_used"] = sorted(act_bits)
        payload["any_smooth"] = bool(any_smooth)
    if any_dual_mode:
        payload["dual_mode"] = True
        payload["n_dual_modules"] = int(sum(bool(s.get("dual_mode", False)) for s in specs))
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None:
        payload["proprio_encoder_state_dict"] = _state_dict_to_cpu(proprio_encoder.state_dict())
    torch.save(payload, output_path)


def load_sgptq_packed_payload(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        payload = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):
        payload = torch.load(p, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid SGPTQ packed checkpoint (not a dict): {path}")
    fmt = payload.get("format")
    if fmt not in (
        SGPTQ_PACKED_CHECKPOINT_FORMAT,
        SGPTQ_PACKED_CHECKPOINT_FORMAT_V2,
        SGPTQ_PACKED_CHECKPOINT_FORMAT_V3,
        SGPTQ_REAL_PACKED_CHECKPOINT_FORMAT,
    ):
        raise ValueError(f"Invalid SGPTQ packed checkpoint format {fmt!r}: {path}")
    if not isinstance(payload.get("module_specs"), list) or len(payload["module_specs"]) == 0:
        raise ValueError(f"SGPTQ packed checkpoint has no module_specs: {path}")
    if not isinstance(payload.get("mot_state_dict"), dict):
        raise ValueError(f"SGPTQ packed checkpoint has no mot_state_dict: {path}")
    return payload


def validate_sgptq_packed_payload(
    payload: dict[str, Any],
    *,
    scope: str,
    n_bit: int,
    group_size: int,
    zero_point: bool,
) -> None:
    # group_size + zero_point + scope always validated. n_bit is only validated
    # for v1 (uniform); v2 stores per-Linear n_bit in module_specs so the
    # caller-supplied n_bit is just a "default" and we don't enforce it.
    fmt = payload.get("format")
    is_v2_or_v3 = fmt in (
        SGPTQ_PACKED_CHECKPOINT_FORMAT_V2,
        SGPTQ_PACKED_CHECKPOINT_FORMAT_V3,
    )
    expected: dict[str, Any] = {
        "scope": str(scope),
        "group_size": int(group_size),
        "zero_point": bool(zero_point),
    }
    if not is_v2_or_v3:
        expected["n_bit"] = int(n_bit)
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"SGPTQ packed checkpoint mismatch for {key}: "
                f"expected {value!r}, got {payload.get(key)!r}."
            )


def _empty_sgptq_linear_like(spec: dict[str, Any], *, dtype: torch.dtype, device) -> SgptqFakeQuantLinear:
    """Build a zero-init SgptqFakeQuantLinear matching the spec. Weights/scales
    will be overwritten by `load_state_dict(strict=False)`. v2 specs also carry
    `act_bit` and `has_act_smooth_scale` — when present, we pre-allocate the
    corresponding buffer/attribute so load_state_dict actually populates them
    (otherwise act_smooth_scale would be silently dropped because the target
    buffer doesn't exist)."""
    in_features = int(spec["in_features"])
    out_features = int(spec["out_features"])
    group_size = int(spec["group_size"])
    n_bit = int(spec["n_bit"])
    bias = bool(spec["bias"])
    num_groups = max(1, in_features // group_size)
    weight = torch.zeros((out_features, in_features), dtype=dtype, device=device)
    bias_tensor = torch.zeros(out_features, dtype=dtype, device=device) if bias else None
    scales = torch.ones((out_features, num_groups), dtype=dtype, device=device)
    zeros = torch.zeros((out_features, num_groups), dtype=dtype, device=device)
    # v1 specs lack these keys → defaults (act_bit=16, no smoothing) preserve
    # legacy behavior.
    act_bit = int(spec.get("act_bit", 16))
    has_smooth = bool(spec.get("has_act_smooth_scale", False))
    act_smooth_scale = (
        torch.ones(in_features, dtype=dtype, device=device) if has_smooth else None
    )
    # Online Hadamard rotation: store seed/block_size as metadata; the
    # actual R is materialized lazily in `_ROTATION_CACHE` on first forward,
    # shared across all Linears with the same in_features.
    has_rotation = bool(spec.get("has_online_rotation", False))
    rotation_seed = int(spec.get("rotation_seed", 0)) if has_rotation else None
    rotation_block = int(spec.get("rotation_block_size", 1024)) if has_rotation else None
    # G3 timestep-aware act_bit: schedule of ints indexed by global denoise
    # step counter at forward time. None preserves the static `act_bit` path.
    has_schedule = bool(spec.get("has_act_bit_schedule", False))
    act_bit_schedule = (
        list(spec.get("act_bit_schedule")) if has_schedule else None
    )
    module = SgptqFakeQuantLinear(
        in_features=in_features,
        out_features=out_features,
        weight=weight,
        bias=bias_tensor,
        scales=scales,
        zeros=zeros,
        n_bit=n_bit,
        group_size=group_size,
        act_bit=act_bit,
        act_smooth_scale=act_smooth_scale,
        online_rotation_seed=rotation_seed,
        online_rotation_block_size=rotation_block,
        act_bit_schedule=act_bit_schedule,
        rotate_before_gptq=bool(spec.get("rotate_before_gptq", False)),
    )
    # A1: pre-allocate the atom_outlier_idx buffer if the spec carried one.
    # Without this step, load_state_dict(strict=False) would silently drop
    # the on-disk `atom_outlier_idx` entry because the target buffer slot
    # doesn't exist yet. Use zeros as init; load_state_dict overwrites.
    if bool(spec.get("has_atom_outlier", False)):
        k = int(spec.get("atom_outlier_count", 0))
        if k > 0:
            module.install_atom_outlier_mask(
                torch.zeros(k, dtype=torch.int16, device=device)
            )
    return module


def _real_packed_v4_linear_from_spec(
    spec: dict[str, Any],
    rec: dict[str, Any],
    *,
    dtype: torch.dtype,
    device,
    default_layout: str = "nmajor",
):
    """Build an `SgptqRealPackedLinear` directly from a packed_v4 record.

    Pre-allocates bias / act_smooth_scale / atom_outlier_idx buffers so
    `load_state_dict(strict=False)` populates them cleanly from `aux_state_dict`.
    """
    from .modules.sgptq_real_packed_linear import SgptqRealPackedLinear

    in_features = int(spec["in_features"])
    out_features = int(spec["out_features"])
    has_smooth = bool(spec.get("has_act_smooth_scale", False))
    has_rotation = bool(spec.get("has_online_rotation", False))
    has_schedule = bool(spec.get("has_act_bit_schedule", False))
    has_atom = bool(spec.get("has_atom_outlier", False))
    k_atom = int(spec.get("atom_outlier_count", 0)) if has_atom else 0

    module = SgptqRealPackedLinear(
        in_features=in_features,
        out_features=out_features,
        qweight=rec["qweight"].to(device=device, non_blocking=True),
        scales=rec["scales"].to(device=device, dtype=dtype, non_blocking=True),
        zeros=rec["zeros"].to(device=device, dtype=dtype, non_blocking=True),
        n_bit=int(rec["n_bit"]),
        group_size=int(spec["group_size"]),
        bias=(
            torch.zeros(out_features, dtype=dtype, device=device)
            if bool(spec["bias"])
            else None
        ),
        act_bit=int(spec.get("act_bit", 16)),
        act_smooth_scale=(
            torch.ones(in_features, dtype=dtype, device=device)
            if has_smooth
            else None
        ),
        act_bit_schedule=(
            list(spec["act_bit_schedule"]) if has_schedule else None
        ),
        rotation_seed=(
            int(spec.get("rotation_seed", 0)) if has_rotation else None
        ),
        rotation_block_size=(
            int(spec.get("rotation_block_size", 1024)) if has_rotation else None
        ),
        atom_outlier_idx=(
            torch.zeros(k_atom, dtype=torch.int16, device=device)
            if k_atom > 0
            else None
        ),
        weight_in_rotated_basis=bool(spec.get("rotate_before_gptq", False)),
        weight_layout=str(rec.get("layout", default_layout)),
    )
    return module


def load_sgptq_real_packed_v4_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device,
    dtype: torch.dtype,
) -> tuple[str, ...]:
    """Load packed_v4 DIRECTLY, never materializing bf16 weights for in-scope Linears.

    Mirrors FastWAM's `load_sgptq_real_packed_v4_checkpoint`, supporting LingBot-VA's
    single-stream `WanTransformer3DModel` (`getattr(model, "mot", model)`).
    Works cleanly on CPU-first (or meta-init -> CPU) models so unquantized bf16
    weights never touch GPU memory.
    """
    path = Path(path)
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    fmt = payload.get("format")
    if fmt not in SGPTQ_REAL_PACKED_V4_FORMATS:
        raise ValueError(
            f"{path} is not packed_v4 (expected one of {SGPTQ_REAL_PACKED_V4_FORMATS}, got {fmt!r})"
        )
    if not payload.get("code_recovery_ok", False):
        raise ValueError(f"{path} was built with failing code recovery; refusing.")

    validate_weight_bits([int(spec["n_bit"]) for spec in payload["module_specs"]])
    real = payload["real"]
    for spec in payload["module_specs"]:
        name = str(spec["name"])
        record = real.get(name)
        if record is None or int(record["n_bit"]) != int(spec["n_bit"]):
            raise ValueError(f"Missing or incompatible packed weights for {name!r} in {path}.")
    default_layout = str(payload.get("weight_layout", "kmajor"))
    module_names: list[str] = []
    for spec in payload["module_specs"]:
        name = str(spec["name"])
        rec = real[name]
        existing = _get_module_by_name(model, name)
        if not isinstance(existing, nn.Linear):
            raise TypeError(
                f"Expected nn.Linear before packed_v4 load at {name}, "
                f"got {type(existing).__name__}."
            )
        _set_module_by_name(
            model,
            name,
            _real_packed_v4_linear_from_spec(
                spec, rec, dtype=dtype, device=device, default_layout=default_layout
            ),
        )
        module_names.append(name)

    target = getattr(model, "mot", model)
    # Use assign=False on already-allocated CPU/GPU tensors (load_state_dict copies
    # aux weights — biases, act_smooth_scale, atom_outlier_idx, non-quantized params).
    aux_sd = payload["aux_state_dict"]
    target.load_state_dict(aux_sd, strict=False)
    proprio = getattr(model, "proprio_encoder", None)
    if proprio is not None and payload.get("proprio_encoder_state_dict") is not None:
        proprio.load_state_dict(payload["proprio_encoder_state_dict"], strict=True)

    # Clear cached masks/signed_smooth built from placeholder zero buffers before load_state_dict.
    from .modules.sgptq_real_packed_linear import SgptqRealPackedLinear
    for m in model.modules():
        if isinstance(m, SgptqRealPackedLinear):
            m.invalidate_caches()

    return tuple(module_names)


def prepare_sgptq_packed_model_for_load(
    model: nn.Module,
    payload: dict[str, Any],
    *,
    device,
    dtype: torch.dtype,
) -> tuple[str, ...]:
    """Replace nn.Linear at each spec'd path with a zero-init module matching
    the on-disk format (fake-quant vs real INT4 packed). load_state_dict
    then populates the buffers."""
    real_packed = bool(payload.get("real_packed", False)) or (
        payload.get("format") == SGPTQ_REAL_PACKED_CHECKPOINT_FORMAT
    )
    module_names: list[str] = []
    for spec in payload["module_specs"]:
        if not isinstance(spec, dict):
            raise ValueError("Invalid SGPTQ packed module spec.")
        name = str(spec["name"])
        existing = _get_module_by_name(model, name)
        if not isinstance(existing, nn.Linear):
            raise TypeError(
                f"Expected nn.Linear before packed SGPTQ load at {name}, "
                f"got {type(existing).__name__}."
            )
        if real_packed or bool(spec.get("dual_mode", False)):
            raise ValueError(
                "Legacy INT4 packed and dual-mode checkpoints are not supported in this release."
            )
        replacement = _empty_sgptq_linear_like(spec, dtype=dtype, device=device)
        _set_module_by_name(model, name, replacement)
        module_names.append(name)
    return tuple(module_names)


def load_sgptq_packed_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device,
    dtype: torch.dtype,
    scope: str,
    n_bit: int,
    group_size: int,
    zero_point: bool,
) -> tuple[str, ...]:
    payload = load_sgptq_packed_payload(path)
    validate_weight_bits([int(spec["n_bit"]) for spec in payload["module_specs"]])
    validate_sgptq_packed_payload(
        payload,
        scope=scope,
        n_bit=n_bit,
        group_size=group_size,
        zero_point=zero_point,
    )
    module_names = prepare_sgptq_packed_model_for_load(model, payload, device=device, dtype=dtype)
    # Same MoT/lingbot fallback as save_sgptq_packed_checkpoint.
    getattr(model, "mot", model).load_state_dict(payload["mot_state_dict"], strict=False)
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None and "proprio_encoder_state_dict" in payload:
        proprio_encoder.load_state_dict(payload["proprio_encoder_state_dict"], strict=True)
    return module_names
