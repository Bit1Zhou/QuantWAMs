"""LIBERO calibration callbacks for the fixed release recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from omegaconf import DictConfig

from fastwam.quant import CALIBRATION_SAMPLES


def make_cotrain_inputs_provider(
    model: torch.nn.Module,
    *,
    project_root: Path,
    seed: int = 0,
    progress_log: bool = True,
) -> Callable[[], Iterable[dict]]:
    from fastwam.quant.cotrain_calib_data import build_cotrain_calib_samples

    def _provider():
        return build_cotrain_calib_samples(
            model,
            project_root=project_root,
            task_name="libero",
            num_samples=CALIBRATION_SAMPLES,
            seed=int(seed),
            progress_log=bool(progress_log),
        )

    return _provider


def _synthetic_observation(width: int, height: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "agentview_image": rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(
            0, 256, size=(height, width, 3), dtype=np.uint8
        ),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
    }


def make_atom_calib_forward_fn(
    model: torch.nn.Module,
    processor,
    cfg: DictConfig,
    *,
    model_device: str,
    input_w: int,
    input_h: int,
    action_horizon: int,
    task_description: str = "perform task",
) -> Callable[[], Any]:
    from experiments.libero.eval_libero_single import _obs_to_model_input
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    def _forward():
        obs = _synthetic_observation(width=input_w, height=input_h)
        image, proprio, _ = _obs_to_model_input(
            obs,
            cfg=cfg,
            processor=processor,
            width=input_w,
            height=input_h,
            device=model_device,
            dtype=model.torch_dtype,
        )
        with torch.no_grad():
            return model.infer_action(
                prompt=DEFAULT_PROMPT.format(task=task_description),
                input_image=image,
                action_horizon=int(action_horizon),
                negative_prompt=str(cfg.EVALUATION.get("negative_prompt", "")),
                text_cfg_scale=float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
                num_inference_steps=10,
                proprio=proprio,
                sigma_shift=cfg.EVALUATION.get("sigma_shift"),
                seed=None if cfg.get("seed") is None else int(cfg.seed),
                rand_device=str(cfg.EVALUATION.get("rand_device", "cpu")),
                tiled=bool(cfg.EVALUATION.get("tiled", False)),
            )

    return _forward


__all__ = ["make_atom_calib_forward_fn", "make_cotrain_inputs_provider"]
