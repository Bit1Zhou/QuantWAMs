"""Build the deterministic 32-sample real-data calibration set."""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import Any, Sequence

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf


def _load_data_cfg(config_dir: Path, task_name: str) -> DictConfig:
    """Compose the Hydra `data.train` config under a given task without running Hydra main."""
    from hydra.core.global_hydra import GlobalHydra
    initialize_kwargs = {
        "config_dir": str(config_dir.resolve()),
        "version_base": "1.3",
    }
    if GlobalHydra.instance().is_initialized():
        cfg = compose(config_name="base", overrides=[f"task={task_name}"])
    else:
        with initialize_config_dir(**initialize_kwargs):
            cfg = compose(config_name="base", overrides=[f"task={task_name}"])
    return cfg


def _live_text_context_factory(model):
    """Return a bound-method replacement for `RobotVideoDataset._get_cached_text_context`.

    The replacement runs the policy's T5 text encoder per prompt and returns
    `(context [L,D], mask [L])` on CPU, matching the cache file format.
    """

    def _live(self, prompt: str):
        context, mask = model.encode_prompt([prompt])
        return context[0].detach().to("cpu"), mask[0].detach().to("cpu", dtype=torch.bool)

    return _live


def _maybe_unsqueeze(value, target_ndim: int) -> torch.Tensor:
    if value is None:
        return value
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    while value.ndim < target_ndim:
        value = value.unsqueeze(0)
    return value


def _to_batched(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert single-sample tensors (no batch dim) into batch-size-1 tensors."""
    return {
        "video": _maybe_unsqueeze(sample["video"], 5),
        "action": _maybe_unsqueeze(sample["action"], 3),
        "proprio": _maybe_unsqueeze(sample["proprio"], 3),
        "context": _maybe_unsqueeze(sample["context"], 3),
        "context_mask": _maybe_unsqueeze(sample["context_mask"], 2),
        "image_is_pad": _maybe_unsqueeze(sample["image_is_pad"], 2),
        "action_is_pad": _maybe_unsqueeze(sample["action_is_pad"], 2),
    }


def build_cotrain_calib_samples(
    model,
    *,
    project_root: Path,
    task_name: str,
    num_samples: int,
    seed: int = 0,
    config_dir_name: str = "configs",
    progress_log: bool = True,
) -> list[dict[str, Any]]:
    """Return `num_samples` cotrain-style batches ready for `model.training_loss`.

    Each entry is a dict with batch-size-1 tensors for `video / action /
    proprio / context / context_mask / image_is_pad / action_is_pad`.
    """
    if int(num_samples) != 32:
        raise ValueError(f"This release requires exactly 32 calibration samples, got {num_samples}")
    if int(seed) != 0:
        raise ValueError(f"This release requires calibration seed 0, got {seed}")
    if getattr(model, "text_encoder", None) is None or getattr(model, "tokenizer", None) is None:
        raise ValueError(
            "Real cotraining saliency requires a live T5 text encoder on the policy. "
            "Set `model.load_text_encoder=true` in your config."
        )

    config_dir = (Path(project_root) / config_dir_name).resolve()
    cfg = _load_data_cfg(config_dir, task_name)
    if cfg.data is None or cfg.data.train is None:
        raise ValueError("Composed config is missing `data.train`.")

    dataset_cfg = OmegaConf.to_container(cfg.data.train, resolve=True)
    dataset_dirs = [str((Path(project_root) / d).resolve()) for d in dataset_cfg["dataset_dirs"]]
    # Prompts are encoded by the loaded policy instead of a precomputed cache.
    dataset_cfg["dataset_dirs"] = dataset_dirs
    if dataset_cfg.get("pretrained_norm_stats") is not None:
        stats_rel = Path(dataset_cfg["pretrained_norm_stats"])
        if not stats_rel.is_absolute():
            dataset_cfg["pretrained_norm_stats"] = str((Path(project_root) / stats_rel).resolve())

    dataset_cfg_oc = OmegaConf.create(dataset_cfg)
    # Dataset construction writes its resolved statistics into the work dir.
    from fastwam.utils import misc

    work_dir = misc.get_work_dir()
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    dataset = instantiate(dataset_cfg_oc)
    dataset._get_cached_text_context = MethodType(_live_text_context_factory(model), dataset)

    rng = np.random.default_rng(int(seed))
    total = len(dataset)
    if total <= 0:
        raise RuntimeError("RobotVideoDataset reports zero length.")
    if total < int(num_samples):
        raise RuntimeError(
            f"Calibration dataset has only {total} samples; 32 distinct samples are required."
        )
    pick_count = int(num_samples)
    indices: Sequence[int] = rng.choice(total, size=pick_count, replace=False).tolist()

    samples: list[dict[str, Any]] = []
    for i, idx in enumerate(indices):
        sample = dataset[int(idx)]
        batched = _to_batched(sample)
        samples.append(batched)
        if progress_log:
            print(
                "[cotrain-calib] "
                f"prepared sample {i + 1}/{pick_count} dataset_idx={int(idx)} "
                f"video={tuple(batched['video'].shape)} action={tuple(batched['action'].shape)}",
                flush=True,
            )
    return samples


__all__ = ["build_cotrain_calib_samples"]
