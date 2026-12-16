"""E6 — CUDA-graph runner for LingBot-VA video & action denoise loops.

Ported from FastWAM (`src/fastwam/quant/runtime/graph_runner.py`) and adapted
for LingBot-VA's single-stream `WanTransformer3DModel` with persistent growing
self-attention KV cache.

KEY DESIGN POINTS (avoiding the subtle pitfalls documented in FastWAM E6):
1. **Precision-equivalence step classes**:
   Every quantized Linear's `_effective_act_bit()` depends on `(mode, phase=0,
   step)` and passes `QMAX` as a Triton `constexpr` (frozen at capture time).
   `DenoiseGraphRunner` enumerates `(m._effective_act_bit() for m in modules)`
   across `step = 0..num_steps-1` and captures ONE CUDA graph per distinct
   precision signature:
     - Unified recipe Action loop (50 steps): 2 graphs (Class 0: 44×A4, Class 1: 6×A8)
     - Unified recipe Video loop (20/25 steps): 1 graph (Class 0: all A8)
2. **Duck-typed module collection**:
   `collect_sgptq_modules` checks `callable(getattr(m, "_effective_act_bit", None))`
   so it works identically on `SgptqFakeQuantLinear` AND `SgptqRealPackedLinear`
   (preventing the FastWAM E4-A bug where real-packed modules were silently missed).
3. **Sync-free static-slice KV cache + pointer-safe caching**:
   Before each denoise loop (`update_cache == 0`), `prepare_static_denoise_kv`
   compacts committed historical KV tokens into `[0..h_len)` ONCE outside the
   graph, so inside the graph every `WanAttention.attn1` writes new `key/value`
   into static slice `[h_len : h_len + key_size]` and runs unmasked SDPA over
   `[:h_len + key_size]` — zero `.nonzero()`, zero `.any()`, zero extra KV VRAM!
   Graph cache keys include `(mode, h_len, key_size, input shapes, kv_ptrs_hash)`
   so stale pointers can NEVER be replayed across buffer reallocations.
4. **Shared CUDA graph memory pool + fail-safe eager fallback**:
   All graphs share a single `pool = g.pool()` to avoid multiplying workspace
   VRAM; any capture/replay failure logs full `exc_info=True` and falls back to
   eager safely.
"""
from __future__ import annotations

import logging
from typing import Callable, Sequence

import torch

logger = logging.getLogger(__name__)


def collect_sgptq_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """All quantized Linears whose effective act_bit can vary by step/mode."""
    return [
        m
        for _, m in model.named_modules()
        if callable(getattr(m, "_effective_act_bit", None))
    ]


# Global toggle (default OFF for backward compatibility).
_CUDA_GRAPH_DENOISE: bool = False
_IN_GRAPH_CAPTURE: bool = False


def set_cuda_graph_denoise(enabled: bool) -> None:
    global _CUDA_GRAPH_DENOISE
    _CUDA_GRAPH_DENOISE = bool(enabled)


def get_cuda_graph_denoise() -> bool:
    return bool(_CUDA_GRAPH_DENOISE)


def is_graph_capturing() -> bool:
    """True while DenoiseGraphRunner is warming up / capturing a CUDA graph.

    Used by `server_wrap._make_denoise_pre_hook` to avoid clobbering the
    target `step_idx` during capture of non-zero precision classes (e.g.,
    Action protected steps 39..44 at A8).
    """
    return bool(_IN_GRAPH_CAPTURE)


class DenoiseGraphRunner:
    """Capture one CUDA graph per precision-config equivalence class for a fixed
    `(mode, h_len, key_size, input_shapes, kv_ptrs)` signature."""

    def __init__(
        self,
        *,
        step_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        mode: str,
        num_steps: int,
        modules: Sequence[torch.nn.Module],
        shared_pool=None,
        shared_static_in: dict[str, torch.Tensor] | None = None,
        warmup: int = 3,
    ) -> None:
        self.step_fn = step_fn
        self.mode = str(mode)
        self.num_steps = int(num_steps)
        self.modules = list(modules)
        self.warmup = int(warmup)

        self.step_class: list[int] | None = None
        self._class_sigs: dict[int, tuple[int, ...]] = {}
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._static_in: dict[str, torch.Tensor] | None = shared_static_in
        self._pool = shared_pool
        self.disabled = False
        self.n_captures = 0

    def compute_step_classes(self) -> list[int]:
        from ..modules.sgptq_linear import get_denoise_step, set_denoise_step
        from quant.mode_context import (
            get_forward_phase,
            get_inference_mode,
            set_forward_phase,
            set_inference_mode,
            clear_forward_phase,
            clear_inference_mode,
        )

        prev_step = get_denoise_step()
        prev_mode = get_inference_mode()
        prev_phase = get_forward_phase()
        sigs: dict[tuple, int] = {}
        classes: list[int] = []
        try:
            set_inference_mode(self.mode)
            set_forward_phase(0)
            for i in range(self.num_steps):
                set_denoise_step(i)
                sig = tuple(m._effective_act_bit() for m in self.modules)
                classes.append(sigs.setdefault(sig, len(sigs)))
        finally:
            set_denoise_step(prev_step)
            if prev_mode is None:
                clear_inference_mode()
            else:
                set_inference_mode(prev_mode)
            set_forward_phase(prev_phase)
        self.step_class = classes
        self._class_sigs = {cid: sig for sig, cid in sigs.items()}
        logger.info(
            "[graph] mode=%s %d steps -> %d precision class(es) (unique bits=%s)",
            self.mode,
            self.num_steps,
            len(sigs),
            [sorted(set(s)) for s in sigs.keys()],
        )
        return classes

    def _capture(self, cls_id: int, step_idx: int) -> None:
        global _IN_GRAPH_CAPTURE
        from ..modules.sgptq_linear import set_denoise_step
        from quant.mode_context import set_forward_phase, set_inference_mode

        expected_sig = self._class_sigs.get(cls_id)
        _IN_GRAPH_CAPTURE = True
        try:
            set_inference_mode(self.mode)
            set_forward_phase(0)
            set_denoise_step(step_idx)
            if expected_sig is not None:
                actual_sig = tuple(m._effective_act_bit() for m in self.modules)
                assert actual_sig == expected_sig, (
                    f"[graph] precision signature mismatch before capture "
                    f"(mode={self.mode} step={step_idx} cls={cls_id})"
                )

            # Warm up on a side stream so Triton JIT, cuBLAS workspace, and lazy
            # rotation/keep-mask buffers finish allocating BEFORE graph capture.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(self.warmup):
                    set_inference_mode(self.mode)
                    set_forward_phase(0)
                    set_denoise_step(step_idx)
                    self.step_fn(self._static_in)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            ctx = (
                torch.cuda.graph(g, pool=self._pool)
                if self._pool is not None
                else torch.cuda.graph(g)
            )
            set_inference_mode(self.mode)
            set_forward_phase(0)
            set_denoise_step(step_idx)
            with ctx:
                out = self.step_fn(self._static_in)
            if self._pool is None:
                self._pool = g.pool()
            torch.cuda.synchronize()
        finally:
            _IN_GRAPH_CAPTURE = False

        self._graphs[cls_id] = (g, out)
        self.n_captures += 1
        logger.info(
            "[graph] captured mode=%s cls=%d (from step=%d, bits=%s, total_captures=%d)",
            self.mode,
            cls_id,
            step_idx,
            sorted(set(expected_sig)) if expected_sig else [],
            self.n_captures,
        )

    def bind_loop_constants(self, input_dict: dict[str, torch.Tensor]) -> None:
        """Copy loop-invariant tensors (`text_emb`, `grid_id`) into static buffers."""
        if self._static_in is None:
            self._static_in = {
                k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                for k, v in input_dict.items()
            }
        else:
            for k in ("text_emb", "grid_id"):
                if k in input_dict and isinstance(input_dict[k], torch.Tensor):
                    self._static_in[k].copy_(input_dict[k])

    def run(self, step_idx: int, input_dict: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Replay captured graph for `step_idx`. Returns None on failure -> eager."""
        if self.disabled:
            return None
        try:
            if self.step_class is None:
                self.compute_step_classes()
            cls = self.step_class[step_idx % self.num_steps]

            if self._static_in is None:
                self.bind_loop_constants(input_dict)
            else:
                # Copy per-step dynamic tensors (`noisy_latents`, `timesteps`)
                # plus loop constants in case caller skipped bind_loop_constants.
                self._static_in["noisy_latents"].copy_(input_dict["noisy_latents"])
                self._static_in["timesteps"].copy_(input_dict["timesteps"])
                if step_idx == 0:
                    self._static_in["text_emb"].copy_(input_dict["text_emb"])
                    self._static_in["grid_id"].copy_(input_dict["grid_id"])

            if cls not in self._graphs:
                self._capture(cls, step_idx)

            self._graphs[cls][0].replay()
            return self._graphs[cls][1]
        except Exception:
            logger.warning(
                "[graph] capture/replay failed (mode=%s step=%d) — disabling graph runner, "
                "falling back to eager.",
                self.mode,
                step_idx,
                exc_info=True,
            )
            self.disabled = True
            self._graphs.clear()
            return None

    def reset(self) -> None:
        self._graphs.clear()
        self._static_in = None
        self.step_class = None


class LingBotDenoiseGraphManager:
    """Manages CUDA graph runners across chunks & episodes for `WanTransformer3DModel`.

    Keyed by `(mode, h_len, key_size, num_steps, input_shapes, kv_ptrs_hash)`.
    When `WanTransformer3DModel` reuses KV-cache backing buffers across episodes
    (opt-in `reuse_kv_buffers=True`), `kv_ptrs_hash` stays constant so all graphs
    captured during Episode 0 are reused across all subsequent episodes with ZERO
    recaptures! If buffers are reallocated (e.g. RoboTwin T5 GPU-swap reset),
    old pointer entries are automatically purged and re-captured safely.
    """

    def __init__(self, max_cached_runners: int = 128) -> None:
        self._runners: dict[tuple, DenoiseGraphRunner] = {}
        self._shared_static_ins: dict[tuple, dict[str, torch.Tensor]] = {}
        self._modes_seen: set[str] = set()
        self._kv_ptrs_hash: int | None = None
        self._shared_pool = None
        self._modules: list[torch.nn.Module] | None = None
        self._max_cached_runners = int(max_cached_runners)
        self.disabled = False

    def reset(self) -> None:
        for r in self._runners.values():
            r.reset()
        self._runners.clear()
        self._shared_static_ins.clear()
        self._modes_seen.clear()
        self._kv_ptrs_hash = None
        self._shared_pool = None

    def begin_loop(
        self,
        transformer: torch.nn.Module,
        *,
        mode: str,
        cache_name: str,
        key_size: int,
        num_steps: int,
        sample_input_dict: dict[str, torch.Tensor],
    ) -> DenoiseGraphRunner | None:
        """Prepare static-slice KV cache and return a graph runner for this loop."""
        if not _CUDA_GRAPH_DENOISE or self.disabled:
            return None
        try:
            action_mode = (mode == "action")
            # Prepare sync-free static-slice KV on every WanAttention.attn1
            h_len, kv_ptrs_hash = transformer.prepare_static_denoise_kv(
                cache_name, int(key_size)
            )
            # If underlying KV-cache tensors were reallocated, drop all stale graphs!
            if self._kv_ptrs_hash is not None and kv_ptrs_hash != self._kv_ptrs_hash:
                logger.info("[graph] KV buffer pointers changed — purging stale graphs")
                self.reset()
            self._kv_ptrs_hash = kv_ptrs_hash

            if self._modules is None:
                self._modules = collect_sgptq_modules(transformer)

            in_shapes = tuple(
                (k, tuple(v.shape), str(v.dtype))
                for k, v in sorted(sample_input_dict.items())
                if isinstance(v, torch.Tensor)
            )
            sig = (mode, int(h_len), int(key_size), int(num_steps), in_shapes, kv_ptrs_hash)
            runner = self._runners.get(sig)
            if runner is not None:
                # Refresh LRU order
                self._runners[sig] = self._runners.pop(sig)
            else:
                if len(self._runners) >= self._max_cached_runners:
                    # Evict least-recently-used entry to cap graph metadata memory.
                    oldest_key = next(iter(self._runners))
                    self._runners.pop(oldest_key).reset()

                static_key = (mode, in_shapes)
                shared_static = self._shared_static_ins.get(static_key)
                if shared_static is None:
                    shared_static = {
                        k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                        for k, v in sample_input_dict.items()
                    }
                    self._shared_static_ins[static_key] = shared_static

                warmup_iters = 3 if mode not in self._modes_seen else 1
                self._modes_seen.add(mode)

                def step_fn(static_in: dict[str, torch.Tensor]) -> torch.Tensor:
                    return transformer(
                        static_in,
                        update_cache=0,
                        cache_name=cache_name,
                        action_mode=action_mode,
                    )

                runner = DenoiseGraphRunner(
                    step_fn=step_fn,
                    mode=mode,
                    num_steps=num_steps,
                    modules=self._modules,
                    shared_pool=self._shared_pool,
                    shared_static_in=shared_static,
                    warmup=warmup_iters,
                )
                self._runners[sig] = runner

            runner.bind_loop_constants(sample_input_dict)
            if self._shared_pool is None and runner._pool is not None:
                self._shared_pool = runner._pool
            return runner
        except Exception:
            logger.warning(
                "[graph] begin_loop failed — disabling CUDA graph manager, eager fallback.",
                exc_info=True,
            )
            transformer.clear_static_denoise_kv()
            self.disabled = True
            self.reset()
            return None

    def end_loop(self, transformer: torch.nn.Module, runner: DenoiseGraphRunner | None = None) -> None:
        transformer.clear_static_denoise_kv()
        if runner is not None:
            if self._shared_pool is None and runner._pool is not None:
                self._shared_pool = runner._pool
            if runner.disabled:
                self.disabled = True

    @property
    def total_captures(self) -> int:
        return sum(r.n_captures for r in self._runners.values())


__all__ = [
    "DenoiseGraphRunner",
    "LingBotDenoiseGraphManager",
    "collect_sgptq_modules",
    "set_cuda_graph_denoise",
    "get_cuda_graph_denoise",
    "is_graph_capturing",
]
