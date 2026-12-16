"""Cotrain calibration data provider + training-loss helper for LingBot-VA.

Mirrors `wan_va.train.Trainer._add_noise + _prepare_input_dict + compute_loss`
so we can run one deterministic backward pass through the real training
objective (`latent_loss + action_loss`) for Fisher saliency collection —
without instantiating the full Trainer (which starts WandB, wraps FSDP,
allocates optimizer state, etc.).

Public API:
    build_lingbot_cotrain_samples(cfg, dataset_root, num_samples, seed, device)
        Load a small deterministic subset of `MultiLatentLeRobotDataset` and
        materialize each item on CPU. Returns a list of raw batch dicts.

    make_cotrain_loss_fn(cfg, device)
        Returns a callable `(model, sample) -> (loss, loss_dict)` matching
        the signature `collect_real_cotraining_saliency` expects.

    attach_training_loss(model, cfg, device)
        Monkey-patch `model.training_loss(sample)` — required by the
        FastWAM calibration path in `calibration.collect_real_cotraining_saliency`.

Same math as lingbot's Trainer; only the fixture (single-GPU, no FSDP, no
WandB) differs.
"""

from __future__ import annotations

import json
import random
import types
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from easydict import EasyDict
from einops import rearrange

from wan_va.utils import (
    FlowMatchScheduler,
    data_seq_to_patch,
    get_mesh_id,
    sample_timestep_id,
)


class _CotrainHelper:
    """Bundle scheduler + step helpers extracted from lingbot's Trainer.

    Instances are lightweight (2 FlowMatchScheduler objects + patch_size);
    safe to create per apply_sgptq call.
    """

    def __init__(self, cfg: EasyDict, device: torch.device | str = "cuda:0"):
        self.device = torch.device(device)
        self.patch_size = cfg.get("patch_size", (1, 2, 2))
        # Match Trainer.__init__ setup
        self.train_scheduler_latent = FlowMatchScheduler(
            shift=float(cfg.snr_shift), sigma_min=0.0, extra_one_step=True,
        )
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(
            shift=float(cfg.action_snr_shift), sigma_min=0.0, extra_one_step=True,
        )
        self.train_scheduler_action.set_timesteps(1000, training=True)
        # gradient_accumulation_steps only affects loss scale — 1 for calib
        self.gradient_accumulation_steps = 1

    # ---- mirrors Trainer._add_noise (train.py:168) --------------------
    def _add_noise(
        self,
        latent: torch.Tensor,
        train_scheduler: FlowMatchScheduler,
        action_mask: Optional[torch.Tensor] = None,
        action_mode: bool = False,
        noisy_cond_prob: float = 0.0,
    ) -> dict:
        B, C, Fr, H, W = latent.shape
        timestep_ids = sample_timestep_id(
            batch_size=Fr, num_train_timesteps=train_scheduler.num_train_timesteps
        )
        noise = torch.zeros_like(latent).normal_()
        timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
        noisy_latents = train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
        targets = train_scheduler.training_target(latent, noise, timesteps)

        patch_f, patch_h, patch_w = self.patch_size
        if action_mode:
            patch_f = patch_h = patch_w = 1
        latent_grid_id = get_mesh_id(
            latent.shape[-3] // patch_f,
            latent.shape[-2] // patch_h,
            latent.shape[-1] // patch_w,
            t=1 if action_mode else 0,
            f_w=1,
            f_shift=0,
            action=action_mode,
        ).to(self.device)
        latent_grid_id = latent_grid_id[None].repeat(B, 1, 1)

        if torch.rand(1).item() < noisy_cond_prob:
            cond_timestep_ids = sample_timestep_id(
                batch_size=Fr,
                min_timestep_bd=0.5,
                max_timestep_bd=1.0,
                num_train_timesteps=train_scheduler.num_train_timesteps,
            )
            noise = torch.zeros_like(latent).normal_()
            cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(device=self.device)
            latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
        else:
            cond_timesteps = torch.zeros_like(timesteps)

        if action_mask is not None:
            noisy_latents = noisy_latents * action_mask.float()
            targets = targets * action_mask.float()
            latent = latent * action_mask.float()

        return dict(
            timesteps=timesteps[None].repeat(B, 1),
            noisy_latents=noisy_latents,
            targets=targets,
            latent=latent,
            cond_timesteps=cond_timesteps[None].repeat(B, 1),
            grid_id=latent_grid_id,
        )

    # ---- mirrors Trainer._prepare_input_dict (train.py:220) -----------
    @torch.no_grad()
    def prepare_input_dict(self, batch_dict: dict) -> dict:
        latent_dict = self._add_noise(
            latent=batch_dict["latents"],
            train_scheduler=self.train_scheduler_latent,
            action_mask=None,
            action_mode=False,
            noisy_cond_prob=0.5,
        )
        action_dict = self._add_noise(
            latent=batch_dict["actions"],
            train_scheduler=self.train_scheduler_action,
            action_mask=batch_dict["actions_mask"],
            action_mode=True,
            noisy_cond_prob=0.0,
        )
        latent_dict["text_emb"] = batch_dict["text_emb"]
        action_dict["text_emb"] = batch_dict["text_emb"]
        action_dict["actions_mask"] = batch_dict["actions_mask"]

        return {
            "latent_dict": latent_dict,
            "action_dict": action_dict,
            # Fixed values (vs Trainer's random) for deterministic calibration.
            "chunk_size": 2,
            "window_size": 32,
        }

    # ---- mirrors Trainer.compute_loss (train.py:259) ------------------
    def compute_loss(self, input_dict: dict, pred: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        latent_pred, action_pred = pred
        action_pred = rearrange(
            action_pred,
            "b (f n) c -> b c f n 1",
            f=input_dict["action_dict"]["targets"].shape[-3],
        )
        latent_pred = data_seq_to_patch(
            self.patch_size,
            latent_pred,
            input_dict["latent_dict"]["targets"].shape[-3],
            input_dict["latent_dict"]["targets"].shape[-2],
            input_dict["latent_dict"]["targets"].shape[-1],
            batch_size=latent_pred.shape[0],
        )
        Bn, Fn = input_dict["latent_dict"]["timesteps"].shape
        latent_loss_weight = self.train_scheduler_latent.training_weight(
            input_dict["latent_dict"]["timesteps"].flatten()
        ).reshape(Bn, Fn)
        action_loss_weight = self.train_scheduler_action.training_weight(
            input_dict["action_dict"]["timesteps"].flatten()
        ).reshape(Bn, Fn)

        # video loss
        latent_loss = F.mse_loss(
            latent_pred.float(),
            input_dict["latent_dict"]["targets"].float().detach(),
            reduction="none",
        )
        latent_loss = latent_loss * latent_loss_weight[:, None, :, None, None]
        latent_loss = latent_loss.permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1)
        latent_loss_per_frame = latent_loss.sum(dim=1)
        latent_mask_per_frame = torch.ones_like(latent_loss).sum(dim=1)
        latent_loss = (latent_loss_per_frame / (latent_mask_per_frame + 1e-6)).mean()

        # action loss
        action_loss = F.mse_loss(
            action_pred.float(),
            input_dict["action_dict"]["targets"].float().detach(),
            reduction="none",
        )
        action_loss = action_loss * action_loss_weight[:, None, :, None, None]
        action_loss = action_loss * input_dict["action_dict"]["actions_mask"].float()
        action_mask = input_dict["action_dict"]["actions_mask"].float().permute(0, 2, 3, 4, 1)
        action_loss = action_loss.permute(0, 2, 3, 4, 1).flatten(0, 1).flatten(1)
        action_mask = action_mask.flatten(0, 1).flatten(1)
        action_loss_per_frame = action_loss.sum(dim=1)
        action_mask_per_frame = action_mask.sum(dim=1)
        action_loss = (action_loss_per_frame / (action_mask_per_frame + 1e-6)).mean()

        return (
            latent_loss / self.gradient_accumulation_steps,
            action_loss / self.gradient_accumulation_steps,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _batchify(sample: dict) -> dict:
    """Add batch dim to each tensor in a sample (dataset returns unbatched)."""
    out = {}
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.unsqueeze(0)
        else:
            out[k] = v
    return out


def _group_episodes_by_task(dataset_root: str) -> Optional[dict[str, list[int]]]:
    """Try to read `meta/episodes.jsonl` and group episode indices by task label.

    Returns a dict {task_label: [episode_idx, ...]} or None if the metadata
    file cannot be located or parsed. Used by stratified sampling to guarantee
    balanced task coverage in the cotrain calibration set.
    """
    root = Path(dataset_root).resolve()
    # `episodes.jsonl` sits under `<repo_id>/meta/`. `dataset_root` may point
    # either at the repo dir itself, or at a parent that contains it; try both.
    candidates = [
        root / "meta" / "episodes.jsonl",
        # If `dataset_root` is the raw HF layout (with 0.0.0/repo_name subdirs),
        # we also try one/two levels deeper for the first match.
    ]
    for sub in root.rglob("meta/episodes.jsonl"):
        candidates.append(sub)
        break  # only first hit — cotrain uses one root

    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            grouped: dict[str, list[int]] = {}
            with open(candidate) as f:
                for line in f:
                    d = json.loads(line)
                    tasks = d.get("tasks") or []
                    if not tasks:
                        continue
                    task_label = str(tasks[0])
                    ep_idx = int(d["episode_index"])
                    grouped.setdefault(task_label, []).append(ep_idx)
            if grouped:
                return grouped
        except (json.JSONDecodeError, OSError, KeyError, ValueError):
            continue
    return None


def _stratified_sample_indices(
    total: int,
    num_samples: int,
    task_groups: dict[str, list[int]],
    rng: random.Random,
) -> list[int]:
    """Distribute `num_samples` roughly equally across the K task buckets in
    `task_groups`. When num_samples % K != 0, the remainder slots are drawn
    randomly from the full residual pool.

    Guarantees:
      - Every task with at least 1 episode gets at least floor(N/K) samples
        (assuming K ≤ N).
      - Remainder is randomly distributed with the same seed → deterministic.
      - Falls back to pure-random if num_samples > total (impossible ratio).
    """
    tasks = sorted(task_groups.keys())  # deterministic order
    K = len(tasks)
    if K == 0 or num_samples >= total:
        # Degenerate cases → fall through to caller's shuffle path
        indices = list(range(total))
        rng.shuffle(indices)
        return indices[: int(num_samples)]

    per_task = num_samples // K
    remainder = num_samples - per_task * K

    picked: list[int] = []
    used: set[int] = set()
    # Per-task quota
    for task in tasks:
        block = list(task_groups[task])
        rng.shuffle(block)
        take = min(per_task, len(block))
        for idx in block[:take]:
            picked.append(idx)
            used.add(idx)

    # Remainder from the residual pool (any not-yet-picked episode)
    if remainder > 0:
        residual = [i for i in range(total) if i not in used]
        rng.shuffle(residual)
        picked.extend(residual[:remainder])

    # Final shuffle so downstream doesn't see block-by-block order
    rng.shuffle(picked)
    return picked[:num_samples]


def build_lingbot_cotrain_samples(
    model: torch.nn.Module,
    *,
    cfg: EasyDict,
    dataset_root: Optional[str] = None,
    num_samples: int = 32,
    seed: int = 0,
    sampling: str = "random",
    task_filter: Optional[str] = None,
    progress_log: bool = True,
) -> list[dict]:
    """Load `num_samples` deterministic raw batches from the libero dataset.

    Returns a list of dicts, each with keys {latents, text_emb, actions,
    actions_mask} — each tensor unsqueezed to add batch dim 1.
    Tensors are on CPU; caller is responsible for `.to(device)` inside the
    training_loss method.

    `dataset_root` overrides `cfg.dataset_path` if set. Used by the manager
    to point at a custom extracted dataset dir.

    Bypasses `MultiLatentLeRobotDataset`'s `multiprocessing.Pool` (which
    forks 8+ workers and can fan out into 100+ subprocesses via lerobot's
    ffmpeg / HF loaders when a CUDA context is already live in the parent).
    We instantiate `LatentLeRobotDataset` directly since we only have one
    info.json to load anyway.
    """
    from wan_va.dataset.lerobot_latent_dataset import (
        LatentLeRobotDataset,
        recursive_find_file,
    )

    # Build a mutable cfg copy so we don't leak edits into the caller's cfg
    dataset_cfg = EasyDict(dict(cfg))
    if dataset_root is not None:
        dataset_cfg.dataset_path = str(dataset_root)
    # ensure the fields the dataset reads are present
    assert "empty_emb_path" in dataset_cfg, "cfg.empty_emb_path is required"
    assert "obs_cam_keys" in dataset_cfg, "cfg.obs_cam_keys is required"
    dataset_cfg.setdefault("cfg_prob", 0.0)  # 0 → always use real prompt (deterministic)

    if progress_log:
        print(f"[cotrain_data] scanning {dataset_cfg.dataset_path} for meta/info.json ...", flush=True)
    # LatentLeRobotDataset does `self.root = HF_LEROBOT_HOME / repo_id`; when
    # repo_id is relative that yields a bogus ~/.cache/huggingface/... path.
    # Force absolute so HF_LEROBOT_HOME's path-append becomes a no-op.
    scan_root = str(Path(dataset_cfg.dataset_path).resolve())
    repo_paths = recursive_find_file(scan_root, "info.json")
    repo_paths = [p.split("/meta/info.json")[0] for p in repo_paths]
    if not repo_paths:
        raise RuntimeError(
            f"No meta/info.json found under {dataset_cfg.dataset_path!r}"
        )
    if progress_log:
        print(f"[cotrain_data] found {len(repo_paths)} dataset root(s); "
              f"loading first: {repo_paths[0]}", flush=True)

    # Instantiate directly (single-process; avoid the top-level Pool)
    ds = LatentLeRobotDataset(repo_id=repo_paths[0], config=dataset_cfg)
    total = len(ds)
    if total <= 0:
        raise RuntimeError(f"Dataset is empty at {dataset_cfg.dataset_path!r}")

    rng = random.Random(int(seed))
    sampling_mode = str(sampling or "random").strip().lower()

    # task_filter (2026-07-13): restrict the sampling pool to episodes belonging
    # to a single task label (e.g. "libero_10_8" to isolate the long-horizon
    # two-object task). Used to test whether task-specific calibration coverage
    # is the causal bottleneck for a task's closed-loop underperformance.
    # Mutually exclusive with stratified sampling; overrides it with warning.
    if task_filter:
        _task_groups = _group_episodes_by_task(scan_root)
        if _task_groups is None:
            raise RuntimeError(
                f"task_filter={task_filter!r} requested but episodes.jsonl "
                f"metadata not found under {scan_root}. Cannot filter without "
                "per-episode task labels."
            )
        if task_filter not in _task_groups:
            _avail = sorted(_task_groups.keys())
            _preview = "\n".join(f"  - {t!r}" for t in _avail)
            raise ValueError(
                f"task_filter={task_filter!r} not found in dataset. Available "
                f"labels ({len(_avail)} total):\n{_preview}\n"
                f"Note: labels are natural-language strings from meta/episodes.jsonl, "
                f"NOT eval-side `libero_10_N` shorthand. Copy an exact string "
                f"from the list above."
            )
        _pool = list(_task_groups[task_filter])
        if progress_log:
            print(
                f"[cotrain_data] task_filter={task_filter!r}: restricting to "
                f"{len(_pool)} episodes (of {total} total). "
                f"Requested num_samples={num_samples}.",
                flush=True,
            )
        rng.shuffle(_pool)
        if len(_pool) >= int(num_samples):
            picked = _pool[: int(num_samples)]
        else:
            # Sample with replacement — long-horizon tasks may have fewer
            # episodes than we want calib samples. Repetition is OK for
            # calibration: same forward + backward run twice adds equal
            # contribution to Fisher/Hessian accumulators.
            if progress_log:
                print(
                    f"[cotrain_data] task_filter pool ({len(_pool)}) < "
                    f"num_samples ({num_samples}); sampling WITH replacement",
                    flush=True,
                )
            picked = [rng.choice(_pool) for _ in range(int(num_samples))]
        if sampling_mode == "stratified":
            print(
                "[cotrain_data] WARNING: task_filter overrides stratified — "
                "stratified sampling is task-balanced by definition, "
                "single-task filter is incompatible.",
                flush=True,
            )
    elif sampling_mode == "stratified":
        # Group episodes by task label from episodes.jsonl. If metadata
        # unreadable, fall back to random with a clear warning.
        task_groups = _group_episodes_by_task(scan_root)
        if task_groups is None:
            if progress_log:
                print(
                    "[cotrain_data] WARNING: stratified sampling requested but "
                    "episodes.jsonl metadata not found — falling back to random",
                    flush=True,
                )
            indices = list(range(total))
            rng.shuffle(indices)
            picked = indices[: int(num_samples)]
        else:
            n_tasks = len(task_groups)
            picked = _stratified_sample_indices(total, int(num_samples), task_groups, rng)
            if progress_log:
                per_task = int(num_samples) // n_tasks
                remainder = int(num_samples) - per_task * n_tasks
                print(
                    f"[cotrain_data] stratified sampling: {n_tasks} tasks × "
                    f"{per_task} per-task + {remainder} random remainder "
                    f"= {len(picked)} samples",
                    flush=True,
                )
    else:
        # Original random-shuffle-take-N behavior (default, backward compat)
        indices = list(range(total))
        rng.shuffle(indices)
        picked = indices[: int(num_samples)]

    samples: list[dict] = []
    for i, idx in enumerate(picked):
        raw = ds[idx]
        samples.append(_batchify(raw))
        if progress_log and (i + 1) % 8 == 0:
            print(f"[cotrain_data] loaded {i + 1}/{len(picked)} samples", flush=True)

    if progress_log:
        print(f"[cotrain_data] {len(samples)} cotrain samples ready", flush=True)
    return samples


def make_cotrain_loss_fn(
    cfg: EasyDict,
    device: torch.device | str = "cuda:0",
) -> Callable[[torch.nn.Module, dict], tuple[torch.Tensor, dict]]:
    """Return `training_loss(model, sample) -> (loss, loss_dict)` compatible
    with `calibration.collect_real_cotraining_saliency`.
    """
    helper = _CotrainHelper(cfg, device=device)

    def _training_loss(model: torch.nn.Module, sample: dict) -> tuple[torch.Tensor, dict]:
        # Move sample tensors to model's device
        model_device = next(model.parameters()).device
        moved = {}
        for k, v in sample.items():
            moved[k] = v.to(model_device) if isinstance(v, torch.Tensor) else v
        input_dict = helper.prepare_input_dict(moved)
        pred = model(input_dict, train_mode=True)
        latent_loss, action_loss = helper.compute_loss(input_dict, pred)
        # Respect the FastWAM-style `loss_lambda_video/action` mute knobs so
        # calibration.py's `action_only=True` / `video_only=True` paths take
        # effect. Both default to 1.0 when unset — normal joint loss.
        lambda_video = float(getattr(model, "loss_lambda_video", 1.0))
        lambda_action = float(getattr(model, "loss_lambda_action", 1.0))
        loss_v_w = lambda_video * latent_loss
        loss_a_w = lambda_action * action_loss
        loss = loss_v_w + loss_a_w
        return loss, {
            # weighted contributions — dividing by the corresponding lambda
            # recovers the raw sub-loss (calibration.py's per-iter log does
            # this).
            "loss_video": loss_v_w.detach(),
            "loss_action": loss_a_w.detach(),
        }

    return _training_loss


def attach_training_loss(
    model: torch.nn.Module,
    cfg: EasyDict,
    device: torch.device | str = "cuda:0",
) -> None:
    """Monkey-patch `model.training_loss(sample)` — required by
    `collect_real_cotraining_saliency` (FastWAM calibration entry point).
    """
    loss_fn = make_cotrain_loss_fn(cfg, device=device)

    def _training_loss(self, sample: dict):
        return loss_fn(self, sample)

    model.training_loss = types.MethodType(_training_loss, model)


__all__ = [
    "build_lingbot_cotrain_samples",
    "make_cotrain_loss_fn",
    "attach_training_loss",
]
