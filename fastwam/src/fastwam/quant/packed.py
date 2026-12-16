"""Real bit-packed W4/W8 (`packed_v4`) serialization and CPU-first direct loader.

Artifact format: `fastwam_sgptq_real_packed_v4`
  - Stores genuine packed `uint8` weight codes (`[K//2, N]` for W4, `[K, N]` for W8)
    with per-group-128 BF16 `scales` and `zeros` (`[num_groups, N]`).
  - Self-contained: bundles `aux_state_dict` (biases, SmoothQuant scales, 2% Atom
    indices, non-quantized MoT tensors) and `proprio_encoder_state_dict`, so
    CPU-first loading never touches the 12 GB unquantized BF16 checkpoint on GPU
    (eliminating the +6.76 GB load-time VRAM spike).
  - Requires the released 20% W8 / 80% W4 layer allocation.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
import torch.nn as nn

from .algo.bit_assignment import DEFAULT_HIGH_FRACTION, HIGH_BIT, LOW_BIT
from .hadamard import make_rotation_matrix
from .modules.sgptq_linear import SgptqFakeQuantLinear
from .modules.sgptq_real_packed_linear import SgptqRealPackedLinear
from .runtime.replace import _get_module_by_name, _set_module_by_name


REAL_PACKED_V4_FORMAT = "fastwam_sgptq_real_packed_v4"
GROUP_SIZE = 128


def _validate_release_bits(specs: list[dict[str, Any]]) -> None:
    """Reject incompatible checkpoints before installing any layers."""
    if len(specs) != 600:
        raise ValueError(f"Expected 600 in-block Linears, got {len(specs)}.")
    bits = [int(spec["n_bit"]) for spec in specs]
    n_w8, n_w4 = bits.count(HIGH_BIT), bits.count(LOW_BIT)
    expected_w8 = round(len(bits) * DEFAULT_HIGH_FRACTION)
    if n_w8 != expected_w8 or n_w4 != len(bits) - expected_w8:
        raise ValueError(
            f"Expected {expected_w8}/{len(bits)} W8 layers (20%) and the rest W4; "
            f"got {n_w8} W8 and {n_w4} W4. "
            "Rebuild the checkpoint with the release scripts."
        )


def _sd_prefix(name: str) -> str:
    """Map module_specs name -> mot_state_dict key prefix."""
    if name.startswith("video_expert."):
        return "mixtures.video." + name[len("video_expert."):]
    if name.startswith("action_expert."):
        return "mixtures.action." + name[len("action_expert."):]
    return name


def _state_dict_to_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().to(device="cpu").contiguous() if torch.is_tensor(v) else v
        for k, v in state_dict.items()
    }


def _collect_module_specs(model: nn.Module) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not isinstance(module, SgptqFakeQuantLinear):
            continue
        atom_idx = getattr(module, "atom_outlier_idx", None)
        sched = getattr(module, "act_bit_schedule", None)
        specs.append(
            {
                "name": name,
                "in_features": int(module.in_features),
                "out_features": int(module.out_features),
                "bias": module.bias is not None,
                "n_bit": int(module.n_bit),
                "group_size": int(module.group_size),
                "act_bit": int(module.act_bit),
                "has_act_smooth_scale": module.act_smooth_scale is not None,
                "has_online_rotation": module.online_rotation_seed is not None,
                "rotation_seed": (
                    int(module.online_rotation_seed)
                    if module.online_rotation_seed is not None
                    else None
                ),
                "rotation_block_size": (
                    int(module.online_rotation_block_size)
                    if module.online_rotation_block_size is not None
                    else None
                ),
                "rotate_before_gptq": bool(getattr(module, "rotate_before_gptq", False)),
                "has_act_bit_schedule": sched is not None,
                "act_bit_schedule": list(sched) if sched is not None else None,
                "has_atom_outlier": atom_idx is not None and int(atom_idx.numel()) > 0,
                "atom_outlier_count": int(atom_idx.numel()) if atom_idx is not None else 0,
            }
        )
    if not specs:
        raise ValueError("No SgptqFakeQuantLinear modules found to pack.")
    return specs


def pack_kmajor(q_nk: torch.Tensor, n_bit: int) -> torch.Tensor:
    """Pack integer codes `[N, K]` into K-major `uint8` (`[K//2, N]` W4 or `[K, N]` W8)."""
    q_kn = q_nk.t().contiguous()
    if n_bit == 8:
        return q_kn.to(torch.uint8)
    lo = q_kn[0::2].to(torch.uint8) & 0xF
    hi = q_kn[1::2].to(torch.uint8) & 0xF
    return (lo | (hi << 4)).contiguous()


def recover_codes(
    w_stored: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    n_bit: int,
    group_size: int,
    rotation: torch.Tensor | None,
) -> tuple[torch.Tensor, float, float]:
    """Recover on-lattice W4/W8 integer codes and verify round-trip relative error."""
    K = w_stored.shape[1]
    qmax = (1 << n_bit) - 1
    w = w_stored.to(torch.float32)
    if rotation is not None:
        w = w @ rotation.t()
    s = scales.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :K]
    z = zeros.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :K]
    q = torch.round(w / s.clamp(min=1e-12) + z).clamp_(0, qmax)

    w_err = (((q - z) * s - w).norm() / w.norm().clamp(min=1e-12)).item()
    redeq = (q - z) * s
    if rotation is not None:
        redeq = redeq @ rotation
    rel = (
        (redeq.to(torch.bfloat16).float() - w_stored.float()).norm()
        / w_stored.float().norm().clamp(min=1e-12)
    ).item()
    return q.to(torch.int32), w_err, rel


@torch.no_grad()
def pack_state_to_v4_payload(
    *,
    specs: list[dict[str, Any]],
    mot_state_dict: dict[str, torch.Tensor],
    proprio_encoder_state_dict: dict[str, torch.Tensor] | None,
    group_size: int = GROUP_SIZE,
    zero_point: bool = True,
    scope: str = "video_and_action_blocks",
    source_name: str = "external_checkpoint",
    meta: dict[str, Any] | None = None,
    device: str | torch.device = "cuda:0",
    progress_log: bool = True,
) -> dict[str, Any]:
    """Pack quantized BF16 weights + scales/zeros into real bit-packed `packed_v4`."""
    _validate_release_bits(specs)
    t0 = time.time()
    dev = torch.device(device if (torch.cuda.is_available() and str(device).startswith("cuda")) else "cpu")
    rot_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    real: dict[str, dict[str, Any]] = {}
    consumed: set[str] = set()
    bad_modules: list[tuple[str, float, float]] = []
    max_w_err = 0.0
    max_rel = 0.0
    bytes_packed = 0
    bytes_bf16 = 0

    for i, sp in enumerate(specs, start=1):
        name = str(sp["name"])
        pre = _sd_prefix(name)
        n_bit = int(sp["n_bit"])
        w = mot_state_dict[f"{pre}.weight"].to(dev)
        sc = mot_state_dict[f"{pre}.scales"].to(dev)
        zr = mot_state_dict[f"{pre}.zeros"].to(dev)
        consumed |= {f"{pre}.weight", f"{pre}.scales", f"{pre}.zeros"}

        plan_c = bool(sp.get("rotate_before_gptq", False))
        rotation = None
        if (not plan_c) and bool(sp.get("has_online_rotation", False)):
            rot_seed = int(sp.get("rotation_seed", 0))
            rot_bs = int(sp.get("rotation_block_size", 1024))
            key = (int(w.shape[1]), rot_seed, rot_bs)
            rotation = rot_cache.get(key)
            if rotation is None:
                rot_cache.clear()
                rotation = make_rotation_matrix(
                    int(w.shape[1]),
                    seed=rot_seed,
                    block_size=rot_bs,
                    device=dev,
                    dtype=torch.float32,
                )
                rot_cache[key] = rotation

        q_nk, w_err, rel = recover_codes(w, sc, zr, n_bit, group_size, rotation)
        max_w_err = max(max_w_err, w_err)
        max_rel = max(max_rel, rel)
        if w_err > 1e-2 or rel > 2e-2:
            bad_modules.append((name, w_err, rel))

        qweight = pack_kmajor(q_nk, n_bit).cpu()
        scales_kn = sc.t().contiguous().to(torch.bfloat16).cpu()
        zeros_kn = zr.t().contiguous().to(torch.bfloat16).cpu()
        real[name] = {
            "n_bit": n_bit,
            "in_features": int(w.shape[1]),
            "out_features": int(w.shape[0]),
            "qweight": qweight,
            "scales": scales_kn,
            "zeros": zeros_kn,
        }
        bytes_bf16 += w.numel() * 2
        bytes_packed += (
            qweight.numel() * qweight.element_size()
            + scales_kn.numel() * scales_kn.element_size()
            + zeros_kn.numel() * zeros_kn.element_size()
        )
        if progress_log and i % 100 == 0:
            print(
                f"[fastwam-v4] packed {i}/{len(specs)} modules | "
                f"{bytes_packed / 1e9:.2f} GB (from {bytes_bf16 / 1e9:.2f} GB bf16)",
                flush=True,
            )

    if bad_modules:
        preview = "; ".join(f"{n}(w_err={e:.2e}, rel={r:.2e})" for n, e, r in bad_modules[:5])
        raise RuntimeError(
            f"Code recovery failed on {len(bad_modules)}/{len(specs)} modules: {preview}"
        )

    aux_state_dict = {
        k: (v.detach().cpu().contiguous() if torch.is_tensor(v) else v)
        for k, v in mot_state_dict.items()
        if k not in consumed
    }
    total_params = bytes_bf16 // 2
    eff_bpp = (8.0 * bytes_packed / total_params) if total_params else 0.0

    payload: dict[str, Any] = {
        "format": REAL_PACKED_V4_FORMAT,
        "scope": str(scope),
        "group_size": int(group_size),
        "zero_point": bool(zero_point),
        "layout": "kmajor",
        "code_recovery_ok": True,
        "max_weight_err": float(max_w_err),
        "max_roundtrip_rel": float(max_rel),
        "packed_bytes": int(bytes_packed),
        "bf16_bytes": int(bytes_bf16),
        "effective_bpp": float(eff_bpp),
        "source_checkpoint_name": str(source_name),
        "module_specs": specs,
        "real": real,
        "aux_state_dict": aux_state_dict,
        "meta": dict(meta or {}),
    }
    if proprio_encoder_state_dict is not None:
        payload["proprio_encoder_state_dict"] = _state_dict_to_cpu(proprio_encoder_state_dict)

    if progress_log:
        print(
            f"[fastwam-v4] verified {len(specs)}/{len(specs)} modules OK in {time.time() - t0:.1f}s | "
            f"{bytes_bf16 / 1e9:.2f} GB -> {bytes_packed / 1e9:.2f} GB "
            f"({bytes_bf16 / max(1, bytes_packed):.2f}x, {eff_bpp:.3f} bpp) | "
            f"max_rel={max_rel:.3e}",
            flush=True,
        )
    return payload


def save_real_packed_v4_from_model(
    model: nn.Module,
    output_path: str | Path,
    *,
    source_name: str,
    meta: dict[str, Any] | None = None,
    device: str | torch.device = "cuda:0",
    progress_log: bool = True,
) -> dict[str, Any]:
    """Extract quantized weights from `model`, bit-pack to `packed_v4`, and save atomically."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = _collect_module_specs(model)
    mot_sd = _state_dict_to_cpu(model.mot.state_dict())
    proprio = getattr(model, "proprio_encoder", None)
    proprio_sd = _state_dict_to_cpu(proprio.state_dict()) if proprio is not None else None
    payload = pack_state_to_v4_payload(
        specs=specs,
        mot_state_dict=mot_sd,
        proprio_encoder_state_dict=proprio_sd,
        source_name=source_name,
        meta=meta,
        device=device,
        progress_log=progress_log,
    )
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return payload


def load_release_payload(path: str | Path) -> dict[str, Any]:
    """Load and validate a `packed_v4` release artifact via mmap on CPU."""
    p = Path(path)
    try:
        payload = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):
        payload = torch.load(p, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid release artifact (not a dict): {p}")
    fmt = payload.get("format")
    if fmt != REAL_PACKED_V4_FORMAT:
        raise ValueError(
            f"Release artifact {p} must have format {REAL_PACKED_V4_FORMAT!r}, got {fmt!r}."
        )
    if not bool(payload.get("code_recovery_ok", False)):
        raise ValueError(f"Refusing to load {p}: code_recovery_ok is not True.")
    if not isinstance(payload.get("module_specs"), list) or not payload["module_specs"]:
        raise ValueError(f"Release artifact {p} has empty module_specs.")
    if not isinstance(payload.get("real"), dict) or not payload["real"]:
        raise ValueError(f"Release artifact {p} has empty real code dictionary.")
    if not isinstance(payload.get("aux_state_dict"), dict):
        raise ValueError(f"Release artifact {p} is missing aux_state_dict.")
    _validate_release_bits(payload["module_specs"])
    for spec in payload["module_specs"]:
        name = spec["name"]
        record = payload["real"].get(name)
        if record is None or int(record["n_bit"]) != int(spec["n_bit"]):
            raise ValueError(f"Missing or incompatible packed weights for {name!r} in {p}.")
    return payload


def _real_packed_v4_linear_from_spec(
    spec: dict[str, Any],
    rec: dict[str, Any],
    *,
    dtype: torch.dtype,
    device: str | torch.device,
) -> SgptqRealPackedLinear:
    in_features = int(spec["in_features"])
    out_features = int(spec["out_features"])
    has_smooth = bool(spec.get("has_act_smooth_scale", False))
    has_rotation = bool(spec.get("has_online_rotation", False))
    has_schedule = bool(spec.get("has_act_bit_schedule", False))

    module = SgptqRealPackedLinear(
        in_features=in_features,
        out_features=out_features,
        qweight=rec["qweight"].to(device=device, non_blocking=True),
        scales=rec["scales"].to(device=device, non_blocking=True),
        zeros=rec["zeros"].to(device=device, non_blocking=True),
        n_bit=int(rec["n_bit"]),
        group_size=int(spec.get("group_size", GROUP_SIZE)),
        bias=(
            torch.zeros(out_features, dtype=dtype, device=device)
            if bool(spec.get("bias", False))
            else None
        ),
        act_bit=int(spec.get("act_bit", 4)),
        act_smooth_scale=(
            torch.ones(in_features, dtype=dtype, device=device) if has_smooth else None
        ),
        act_bit_schedule=(list(spec["act_bit_schedule"]) if has_schedule else None),
        rotation_seed=(int(spec.get("rotation_seed", 0)) if has_rotation else None),
        rotation_block_size=(
            int(spec.get("rotation_block_size", 1024)) if has_rotation else None
        ),
        atom_outlier_idx=None,
        weight_in_rotated_basis=bool(spec.get("rotate_before_gptq", False)),
    )
    if bool(spec.get("has_atom_outlier", False)):
        k = int(spec.get("atom_outlier_count", 0))
        if k > 0:
            module.atom_outlier_idx = torch.zeros(k, dtype=torch.int16, device=device)
    return module


def load_real_packed_v4_direct(
    model: nn.Module,
    path: str | Path,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Install `SgptqRealPackedLinear` modules directly from `packed_v4` (CPU-safe)."""
    payload = load_release_payload(path)
    real = payload["real"]
    module_names: list[str] = []

    for spec in payload["module_specs"]:
        name = str(spec["name"])
        rec = real[name]
        existing = _get_module_by_name(model, name)
        if not isinstance(existing, (nn.Linear, SgptqFakeQuantLinear)):
            raise TypeError(
                f"Expected nn.Linear before packed_v4 load at {name!r}, "
                f"got {type(existing).__name__}."
            )
        _set_module_by_name(
            model,
            name,
            _real_packed_v4_linear_from_spec(spec, rec, dtype=dtype, device=device),
        )
        module_names.append(name)

    model.mot.load_state_dict(payload["aux_state_dict"], strict=False)
    proprio = getattr(model, "proprio_encoder", None)
    if proprio is not None and payload.get("proprio_encoder_state_dict") is not None:
        proprio.load_state_dict(payload["proprio_encoder_state_dict"], strict=True)

    for m in model.modules():
        if isinstance(m, SgptqRealPackedLinear):
            m._keep_mask = None
            m._signs = None

    return tuple(module_names), payload


def can_use_cpu_first_real_packed_load(artifact_path: Optional[Union[str, Path]]) -> bool:
    """Return True if `artifact_path` exists as a valid `packed_v4` file."""
    if artifact_path is None:
        return False
    p = Path(artifact_path)
    if not p.is_file():
        return False
    try:
        payload = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return False
    return (
        isinstance(payload, dict)
        and payload.get("format") == REAL_PACKED_V4_FORMAT
        and bool(payload.get("code_recovery_ok", False))
    )


def ensure_cpu_checkpoint_if_needed(
    model: nn.Module,
    artifact_path: Union[str, Path],
    checkpoint_path: Optional[Union[str, Path]],
    load_checkpoint_fn: Optional[Callable[[nn.Module, str], Any]] = None,
) -> bool:
    """Skip reading the 12 GB BF16 checkpoint on CPU when `packed_v4` is self-contained."""
    if checkpoint_path is None:
        return False
    p = Path(artifact_path)
    payload = load_release_payload(p)
    needs_proprio = (
        getattr(model, "proprio_encoder", None) is not None
        and payload.get("proprio_encoder_state_dict") is None
    )
    if needs_proprio:
        if load_checkpoint_fn is not None:
            load_checkpoint_fn(model, str(checkpoint_path))
        elif hasattr(model, "load_checkpoint"):
            model.load_checkpoint(str(checkpoint_path))
        return True
    return False


def finalize_cpu_first_real_packed_model(
    model: nn.Module,
    target_device: Union[str, torch.device],
) -> nn.Module:
    """Release replaced CPU BF16 tensors and move compact `packed_v4` model to GPU once."""
    gc.collect()
    dev = torch.device(target_device)
    model = model.to(dev).eval()
    if hasattr(model, "device"):
        model.device = dev
    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.empty_cache()
    return model


__all__ = [
    "GROUP_SIZE",
    "REAL_PACKED_V4_FORMAT",
    "can_use_cpu_first_real_packed_load",
    "ensure_cpu_checkpoint_if_needed",
    "finalize_cpu_first_real_packed_model",
    "load_real_packed_v4_direct",
    "load_release_payload",
    "pack_kmajor",
    "pack_state_to_v4_payload",
    "recover_codes",
    "save_real_packed_v4_from_model",
]
