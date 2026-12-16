"""Start the LingBot-VA WebSocket server with QuantWAMs Real-Quant (`packed_v4`).

Fixed released stack:
  - CPU-first zero-spike direct `packed_v4` load (Plan C, N-major W4/W8, MEAN Top-20%)
  - E1 single-pass fused `group128 A4 + 2% Shared-Basis Atom` across all 300/300 Linears
    on 44/50 Action denoising steps (Video, Cache Write C8, Action steps 39..44 at A8)
  - E4 N-major coalesced W4/W8 Triton GEMM + E6 CUDA-graph capture/replay with
    sync-free static KV slicing and `reuse_kv_buffers`
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import sys
from pathlib import Path
from unittest.mock import patch

from easydict import EasyDict

from .release_config import (
    SUPPORTED_TARGETS,
    configure_release_runtime,
    quant_config,
    target_step_counts,
)


logger = logging.getLogger(__name__)

_CURRENT_STEP = {"video": 0, "action": 0}
_LAST_MODE: str | None = None
_MAX_STEPS = {"video": 20, "action": 50}


def _install_denoise_context(transformer):
    from quant.core.modules.sgptq_linear import set_denoise_step
    from quant.mode_context import set_forward_phase, set_inference_mode

    def _pre_hook(_module, args, kwargs):
        global _LAST_MODE
        mode = "action" if bool(kwargs.get("action_mode", False)) else "video"
        update_cache = int(kwargs.get("update_cache", 0) or 0)
        set_inference_mode(mode)
        set_forward_phase(update_cache)

        if _LAST_MODE is not None and _LAST_MODE != mode:
            _CURRENT_STEP[mode] = 0
        _LAST_MODE = mode

        if update_cache != 0:
            set_denoise_step(0)
            return

        raw_step = int(_CURRENT_STEP[mode])
        step = min(raw_step, _MAX_STEPS[mode] - 1)
        set_denoise_step(step)
        _CURRENT_STEP[mode] = raw_step + 1

    return transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)


def _patched_load_transformer_factory(cfg):
    from wan_va.modules.utils import load_transformer as original_load_transformer

    def _patched(transformer_path, torch_dtype, torch_device, **kwargs):
        from quant.adapter import build_sgptq_config_from_cfg
        from quant.core.runtime.apply_helper import (
            apply_sgptq_from_config,
            can_use_cpu_first_real_packed_load,
            finalize_cpu_first_real_packed_model,
        )
        from quant.model_loader import (
            _attach_infer_action_alias,
            _patch_forward_publish_inference_mode,
            load_lingbot_transformer_skeleton_cpu,
        )

        sgptq_cfg = build_sgptq_config_from_cfg(cfg)
        if can_use_cpu_first_real_packed_load(sgptq_cfg):
            logger.info(
                "[quantwams] CPU-first zero-spike packed_v4 load: %s",
                sgptq_cfg["real_packed_w"],
            )
            attn_mode = kwargs.get("attn_mode", "torch")
            model = load_lingbot_transformer_skeleton_cpu(
                transformer_path, torch_dtype=torch_dtype, attn_mode=attn_mode
            )
            apply_sgptq_from_config(
                model,
                sgptq_cfg,
                source_checkpoint_path=str(transformer_path),
                device="cpu",
                dtype=torch_dtype,
                progress_log=True,
            )
            model = finalize_cpu_first_real_packed_model(model, torch_device)
        else:
            model = original_load_transformer(
                transformer_path, torch_dtype, torch_device, **kwargs
            )
            _attach_infer_action_alias(model)
            _patch_forward_publish_inference_mode(model)
            apply_sgptq_from_config(
                model,
                sgptq_cfg,
                source_checkpoint_path=str(transformer_path),
                device=torch_device,
                dtype=torch_dtype,
                progress_log=True,
            )

        rt = configure_release_runtime(model)
        if hasattr(model, "set_reuse_kv_buffers"):
            model.set_reuse_kv_buffers(True)
        _install_denoise_context(model)
        logger.info(
            "[quantwams] ready | modules=%d W8=%d W4=%d rot=%d planc=%d atom=%d g=%d",
            rt["modules"],
            rt["w8"],
            rt["w4"],
            rt["rot"],
            rt["planc"],
            rt["atom"],
            rt["a4_group_size"],
        )
        return model

    return _patched


def _install_scheduler_reset() -> None:
    from wan_va.utils import FlowMatchScheduler

    original = FlowMatchScheduler.set_timesteps

    def _patched(self, num_inference_steps, training=False):
        global _LAST_MODE
        result = original(self, num_inference_steps, training=training)
        if not training:
            _CURRENT_STEP["video"] = 0
            _CURRENT_STEP["action"] = 0
            _LAST_MODE = None
        return result

    FlowMatchScheduler.set_timesteps = _patched
    patched_classes = {id(FlowMatchScheduler)}

    try:
        import utils as path_utils

        path_scheduler = path_utils.FlowMatchScheduler
        if id(path_scheduler) not in patched_classes:
            path_scheduler.set_timesteps = _patched
    except (ImportError, AttributeError):
        pass


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", choices=SUPPORTED_TARGETS, required=True)
    parser.add_argument(
        "--packed-checkpoint",
        required=True,
        help="Path to the Plan C N-major bit-packed `packed_v4` checkpoint (.pt).",
    )
    return parser.parse_known_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args, server_args = _parse_args()
    packed_path = Path(args.packed_checkpoint).expanduser().resolve()
    if not packed_path.is_file():
        raise FileNotFoundError(f"Packed v4 checkpoint not found: {packed_path}")

    video_steps, action_steps = target_step_counts(args.target)
    _MAX_STEPS["video"] = video_steps
    _MAX_STEPS["action"] = action_steps

    cfg = EasyDict(
        sgptq=quant_config(
            args.target,
            real_packed_v4_path=packed_path,
            build=False,
        )
    )

    import wan_va  # noqa: F401
    import wan_va.modules.utils  # noqa: F401
    import wan_va.wan_va_server as wan_va_server

    server_dir = str(Path(wan_va_server.__file__).parent)
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    importlib.import_module("modules.utils")
    _install_scheduler_reset()

    patched_loader = _patched_load_transformer_factory(cfg)
    patches = (
        patch("wan_va.modules.utils.load_transformer", patched_loader),
        patch("wan_va.wan_va_server.load_transformer", patched_loader),
        patch("modules.utils.load_transformer", patched_loader),
    )
    with contextlib.ExitStack() as stack:
        for loader_patch in patches:
            stack.enter_context(loader_patch)
        sys.argv = [sys.argv[0], *server_args]
        wan_va_server.init_logger()
        wan_va_server.main()


if __name__ == "__main__":
    main()
