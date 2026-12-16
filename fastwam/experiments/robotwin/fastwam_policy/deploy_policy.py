"""RoboTwin policy adapter for the fixed FastWAM release recipe."""

from __future__ import annotations

import inspect
import logging
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
for entry in (PROJECT_ROOT, SRC_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.quant import (
    WEIGHT_HIGH_FRACTION,
    CALIBRATION_SAMPLES,
    apply_quantwams,
    can_use_cpu_first_real_packed_load,
    ensure_cpu_checkpoint_if_needed,
    finalize_cpu_first_real_packed_model,
)
from fastwam.quant.cotrain_calib_data import build_cotrain_calib_samples

logger = logging.getLogger(__name__)


def _path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _required_file(value: Any, label: str) -> Path:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        raise ValueError(f"{label} is required.")
    path = _path(value)
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def _dtype(value: str) -> torch.dtype:
    value = str(value).strip().lower()
    if value == "no":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported mixed_precision: {value}")


def _optional_int(value: Any) -> int | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value}")


def _compose_config(usr_args: Dict[str, Any]) -> DictConfig:
    config_path = usr_args.get("sim_cfg_path")
    if config_path:
        path = _path(config_path)
        config_name = path.name
        config_dir = path.parent
    else:
        config_dir = PROJECT_ROOT / "configs"
        config_name = str(usr_args.get("sim_cfg_name") or "sim_robotwin.yaml")
    overrides = []
    if usr_args.get("sim_task"):
        overrides.append(f"task={usr_args['sim_task']}")
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(config_name=config_name, overrides=overrides)


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(image.astype(np.uint8), mode="RGB").resize(size_wh, Image.BILINEAR),
        dtype=np.uint8,
    )


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        *,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: Path,
        dataset_stats_path: Path,
        saliency_cache_path: Path,
        quant_checkpoint_path: Path,
        calibration_seed: int,
        w8_frac: float,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        sigma_shift: float | None,
        seed: int | None,
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        num_video_frames: int,
    ) -> None:
        model_cfg = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg.load_text_encoder = True

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(stats)

        self.checkpoint_path = checkpoint_path
        self.saliency_cache_path = saliency_cache_path
        self.quant_checkpoint_path = quant_checkpoint_path
        self.calibration_seed = int(calibration_seed)
        self.w8_frac = float(w8_frac)
        self.device = str(device)
        self.model_dtype = model_dtype
        self.action_horizon = int(action_horizon)
        self.replan_steps = max(1, min(int(replan_steps), self.action_horizon))
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.num_video_frames = int(num_video_frames)
        self.pending_actions: deque[np.ndarray] = deque()
        self._quantized = False

        if can_use_cpu_first_real_packed_load(self.quant_checkpoint_path):
            logger.info("CPU-first zero-spike packed_v4 load: %s", self.quant_checkpoint_path)
            self.model = instantiate(model_cfg, model_dtype=model_dtype, device="cpu")
            ensure_cpu_checkpoint_if_needed(
                self.model, self.quant_checkpoint_path, self.checkpoint_path
            )
            apply_quantwams(
                self.model,
                target="robotwin",
                saliency_cache_path=self.saliency_cache_path,
                quant_checkpoint_path=self.quant_checkpoint_path,
                w8_frac=self.w8_frac,
                source_checkpoint_path=self.checkpoint_path,
                device="cpu",
                dtype=self.model_dtype,
            )
            self.model = finalize_cpu_first_real_packed_model(self.model, self.device)
            self._quantized = True
        else:
            self.model = instantiate(model_cfg, model_dtype=model_dtype, device=device)
            self.model.load_checkpoint(str(checkpoint_path))
            self.model = self.model.to(device).eval()
            if self.quant_checkpoint_path.is_file():
                self._apply_quantization()

    def _cotrain_provider(self):
        return build_cotrain_calib_samples(
            self.model,
            project_root=PROJECT_ROOT,
            task_name="robotwin",
            num_samples=CALIBRATION_SAMPLES,
            seed=self.calibration_seed,
            progress_log=True,
        )

    def _apply_quantization(
        self,
        observation: Dict[str, Any] | None = None,
        instruction: str | None = None,
    ) -> None:
        if self._quantized:
            return
        artifact_exists = self.quant_checkpoint_path.is_file()
        atom_forward = None
        provider = None
        if not artifact_exists:
            if observation is None or instruction is None:
                raise RuntimeError("A representative RoboTwin observation is required to build the artifact.")
            provider = self._cotrain_provider
            atom_forward = lambda: self._infer_action_chunk_raw(observation, instruction)
        apply_quantwams(
            self.model,
            target="robotwin",
            saliency_cache_path=self.saliency_cache_path,
            quant_checkpoint_path=self.quant_checkpoint_path,
            w8_frac=self.w8_frac,
            cotrain_inputs_provider=provider,
            atom_calib_forward_fn=atom_forward,
            source_checkpoint_path=self.checkpoint_path,
            device=self.device,
            dtype=self.model_dtype,
        )
        self._quantized = True

    def ensure_quantized(self, observation: Dict[str, Any], instruction: str) -> None:
        self._apply_quantization(observation, instruction)

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected one merged state key.")
        state_key = state_meta[0]["key"]
        batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        action_meta = self.processor.shape_meta["action"]
        if action.ndim != 3 or len(action_meta) != 1:
            raise ValueError(f"Unexpected action shape or metadata: {tuple(action.shape)}")
        key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][key]
        return normalizer.backward(action.to(dtype=torch.float32, device="cpu")).numpy()

    def _image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        obs = observation["observation"]
        head = _resize_rgb(obs["head_camera"]["rgb"], (320, 256))
        left = _resize_rgb(obs["left_camera"]["rgb"], (160, 128))
        right = _resize_rgb(obs["right_camera"]["rgb"], (160, 128))
        image = np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device=self.model.device, dtype=self.model.torch_dtype)
        return tensor * (2.0 / 255.0) - 1.0

    def _infer_action_chunk_raw(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        kwargs: Dict[str, Any] = {
            "prompt": DEFAULT_PROMPT.format(task=instruction),
            "input_image": self._image_tensor(observation),
            "action_horizon": self.action_horizon,
            "proprio": self._normalize_state(state),
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": 10,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
            kwargs["num_video_frames"] = self.num_video_frames
        with torch.no_grad():
            prediction = self.model.infer_action(**kwargs)
        return self._denormalize_action(prediction["action"])[0]

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        self.ensure_quantized(observation, instruction)
        chunk = self._infer_action_chunk_raw(observation, instruction)
        for action in chunk[: self.replan_steps]:
            self.pending_actions.append(np.asarray(action, dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError("An observation is required at each replan boundary.")
            self._fill_action_queue(observation, task_env.get_instruction())
        task_env.take_action(self.pending_actions.popleft(), action_type="qpos")

    def reset(self) -> None:
        self.pending_actions.clear()


def get_model(usr_args: Dict[str, Any]):
    cfg = _compose_config(usr_args)
    checkpoint = _required_file(usr_args.get("ckpt_setting"), "ckpt_setting")
    stats = _required_file(
        usr_args.get("dataset_stats_path") or cfg.EVALUATION.dataset_stats_path,
        "dataset_stats_path",
    )
    device = str(usr_args.get("device") or cfg.EVALUATION.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this release evaluation.")
    num_steps = int(usr_args.get("num_inference_steps") or cfg.EVALUATION.num_inference_steps)
    if num_steps != 10:
        raise ValueError("quantwams requires exactly 10 inference steps.")
    action_horizon = _optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        action_horizon = int(cfg.data.train.num_frames) - 1

    return WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=checkpoint,
        dataset_stats_path=stats,
        saliency_cache_path=_path(
            usr_args.get("saliency_cache_path") or cfg.EVALUATION.saliency_cache_path
        ),
        quant_checkpoint_path=_path(
            usr_args.get("quant_checkpoint_path") or cfg.EVALUATION.quant_checkpoint_path
        ),
        calibration_seed=int(
            usr_args.get("calibration_seed", cfg.EVALUATION.calibration_seed)
        ),
        w8_frac=float(usr_args.get("w8_frac", cfg.EVALUATION.get("w8_frac", WEIGHT_HIGH_FRACTION))),
        device=device,
        model_dtype=_dtype(usr_args.get("mixed_precision") or cfg.mixed_precision),
        action_horizon=action_horizon,
        replan_steps=int(usr_args.get("replan_steps") or cfg.EVALUATION.replan_steps),
        sigma_shift=_optional_float(usr_args.get("sigma_shift", cfg.EVALUATION.sigma_shift)),
        seed=_optional_int(usr_args.get("seed", cfg.seed)),
        text_cfg_scale=float(usr_args.get("text_cfg_scale", cfg.EVALUATION.text_cfg_scale)),
        negative_prompt=str(usr_args.get("negative_prompt", cfg.EVALUATION.negative_prompt)),
        rand_device=str(usr_args.get("rand_device", cfg.EVALUATION.rand_device)),
        tiled=_as_bool(usr_args.get("tiled", cfg.EVALUATION.tiled)),
        num_video_frames=(int(cfg.data.train.num_frames) - 1)
        // int(cfg.data.train.action_video_freq_ratio)
        + 1,
    )


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    model.step(TASK_ENV, observation)


def reset_model(model):
    model.reset()


__all__ = ["WorldActionRobotWinPolicy", "eval", "get_model", "reset_model"]
