"""Launch one RoboTwin task with the fixed FastWAM release policy."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_NAME = "fastwam_policy"


def _path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _stats_path(cfg: DictConfig, checkpoint: Path) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit:
        path = _path(explicit)
        if path.is_file():
            return path
    for candidate in (
        checkpoint.parent / "dataset_stats.json",
        checkpoint.with_name(f"{checkpoint.stem}_dataset_stats.json"),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Set EVALUATION.dataset_stats_path to the RoboTwin statistics JSON.")


def _ensure_policy_link(robotwin_root: Path) -> None:
    source = (PROJECT_ROOT / "experiments" / "robotwin" / POLICY_NAME).resolve()
    target = robotwin_root / "policy" / POLICY_NAME
    if target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f"Conflicting policy symlink: {target} -> {target.resolve()}")
        return
    if target.exists():
        raise RuntimeError(f"Refusing to replace existing path: {target}")
    target.symlink_to(source, target_is_directory=True)


def _format(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return str(value)
    return repr(str(value))


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None or cfg.EVALUATION.task_name is None:
        raise ValueError("Both ckpt and EVALUATION.task_name are required.")
    checkpoint = _path(cfg.ckpt)
    robotwin_root = _path(cfg.EVALUATION.robotwin_root)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (robotwin_root / "script" / "eval_policy.py").is_file():
        raise FileNotFoundError(f"Invalid RoboTwin checkout: {robotwin_root}")
    _ensure_policy_link(robotwin_root)

    output_dir = _path(cfg.EVALUATION.output_dir) / str(cfg.EVALUATION.task_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_config = PROJECT_ROOT / "experiments" / "robotwin" / POLICY_NAME / "deploy_policy.yml"
    values = {
        "task_name": cfg.EVALUATION.task_name,
        "task_config": cfg.EVALUATION.task_config,
        "ckpt_setting": checkpoint,
        "seed": cfg.seed,
        "policy_name": POLICY_NAME,
        "instruction_type": cfg.EVALUATION.instruction_type,
        "eval_num_episodes": cfg.EVALUATION.eval_num_episodes,
        "eval_output_dir": output_dir,
        "sim_cfg_path": PROJECT_ROOT / "configs" / "sim_robotwin.yaml",
        "sim_task": "robotwin",
        "mixed_precision": cfg.mixed_precision,
        "device": cfg.EVALUATION.device,
        "dataset_stats_path": _stats_path(cfg, checkpoint),
        "saliency_cache_path": _path(cfg.EVALUATION.saliency_cache_path),
        "quant_checkpoint_path": _path(cfg.EVALUATION.quant_checkpoint_path),
        "calibration_seed": cfg.EVALUATION.calibration_seed,
        "w8_frac": float(cfg.EVALUATION.get("w8_frac", 0.20)),
        "action_horizon": cfg.EVALUATION.action_horizon,
        "replan_steps": cfg.EVALUATION.replan_steps,
        "num_inference_steps": 10,
        "sigma_shift": cfg.EVALUATION.sigma_shift,
        "text_cfg_scale": cfg.EVALUATION.text_cfg_scale,
        "negative_prompt": cfg.EVALUATION.negative_prompt,
        "rand_device": cfg.EVALUATION.rand_device,
        "tiled": cfg.EVALUATION.tiled,
        "skip_get_obs_within_replan": cfg.EVALUATION.skip_get_obs_within_replan,
    }
    overrides: list[str] = []
    for key, value in values.items():
        overrides.extend([f"--{key}", _format(value)])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    pythonpath = [str(PROJECT_ROOT), str(PROJECT_ROOT / "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    subprocess.run(
        [
            sys.executable,
            "script/eval_policy.py",
            "--config",
            str(policy_config),
            "--overrides",
            *overrides,
        ],
        cwd=robotwin_root,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
