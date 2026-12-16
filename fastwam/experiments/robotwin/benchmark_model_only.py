"""Build the RoboTwin quantized artifact and run one simulator-free forward."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for entry in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from experiments.robotwin.fastwam_policy.deploy_policy import get_model


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _stats_path(cfg: DictConfig, checkpoint: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit:
        path = _path(str(explicit))
        if path.is_file():
            return path
    for candidate in (
        checkpoint.parent / "dataset_stats.json",
        checkpoint.with_name(f"{checkpoint.stem}_dataset_stats.json"),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Set EVALUATION.dataset_stats_path to the RoboTwin statistics JSON.")


def _state_dim(policy) -> int:
    meta = policy.processor.shape_meta["state"][0]
    shape = meta.get("raw_shape", meta.get("shape"))
    return int(np.prod(shape)) if isinstance(shape, (list, tuple)) else int(shape)


def _synthetic_observation(policy) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    return {
        "observation": {
            "head_camera": {
                "rgb": rng.integers(0, 256, size=(256, 320, 3), dtype=np.uint8)
            },
            "left_camera": {
                "rgb": rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8)
            },
            "right_camera": {
                "rgb": rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8)
            },
        },
        "joint_action": {"vector": np.zeros(_state_dim(policy), dtype=np.float32)},
    }


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("Pass ckpt=/path/to/robotwin_checkpoint.pt")
    checkpoint = _path(str(cfg.ckpt))
    stats = _stats_path(cfg, checkpoint)
    policy = get_model(
        {
            "sim_cfg_path": str(PROJECT_ROOT / "configs" / "sim_robotwin.yaml"),
            "sim_task": "robotwin",
            "ckpt_setting": str(checkpoint),
            "dataset_stats_path": str(stats),
            "saliency_cache_path": str(_path(str(cfg.EVALUATION.saliency_cache_path))),
            "quant_checkpoint_path": str(_path(str(cfg.EVALUATION.quant_checkpoint_path))),
            "calibration_seed": int(cfg.EVALUATION.calibration_seed),
            "w8_frac": float(cfg.EVALUATION.get("w8_frac", 0.20)),
            "mixed_precision": str(cfg.mixed_precision),
            "device": str(cfg.EVALUATION.device),
            "action_horizon": cfg.EVALUATION.action_horizon,
            "replan_steps": int(cfg.EVALUATION.replan_steps),
            "num_inference_steps": 10,
            "sigma_shift": cfg.EVALUATION.sigma_shift,
            "seed": int(cfg.seed),
            "text_cfg_scale": float(cfg.EVALUATION.text_cfg_scale),
            "negative_prompt": str(cfg.EVALUATION.negative_prompt),
            "rand_device": str(cfg.EVALUATION.rand_device),
            "tiled": bool(cfg.EVALUATION.tiled),
        }
    )
    observation = _synthetic_observation(policy)
    policy.ensure_quantized(observation, "perform task")
    action = policy._infer_action_chunk_raw(observation, "perform task")
    artifact = _path(str(cfg.EVALUATION.quant_checkpoint_path))
    print(
        f"RoboTwin artifact ready: {artifact} | action_shape={tuple(action.shape)}"
    )


if __name__ == "__main__":
    main()
