"""E6 — CUDA-graph runner for the denoise-step body.

WHY (measured, see realquant/E2_RESULTS.md):
  * The fused activation-quant kernel costs ~6 us of device time and ~42 us of
    Triton launch overhead; its runtime is flat across a 1750x range of input
    size. Kernel-level optimization is exhausted.
  * 74-83% of FastWAM's wall time is launch/gap, not device work.
  * Prototype on the real action-expert Linear chain: 205.6 ms -> 48.7 ms
    (4.22x) with two graphs, BIT-EXACT on replay.

THE ONE SUBTLE PART — why more than one graph is needed.

`SgptqFakeQuantLinear._effective_act_bit()` reads the module-global
`_DENOISE_STEP` in *Python*, and the fused kernel takes the bit-width as a
Triton `constexpr`. Both are therefore frozen at capture time. A single graph
would silently pin every step to whichever step was captured.

We do not hard-code "two graphs for [4x9,8]". Instead we compute, for each
denoise step, the tuple of effective act_bits across all quantized Linears,
and group steps by that signature. Any schedule then works, and the graph
count is exactly the number of distinct precision configurations
(2 for `g3h8`, 1 for a uniform recipe, 10 for a fully-varying one).

Safety: capture failures are caught and the runner disables itself
permanently, falling back to eager. A missing optimization must never break
a sweep.
"""
from __future__ import annotations

import logging
from typing import Callable, Sequence

import torch

logger = logging.getLogger(__name__)


class DenoiseGraphRunner:
    """Capture one CUDA graph per act_bit-equivalence class of denoise step.

    `step_fn(latents, timestep) -> pred` must be a pure function of those two
    tensors given fixed model state — everything else (video KV cache, context,
    attention mask) is closed over and must not change between capture and
    replay.
    """

    def __init__(
        self,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        num_steps: int,
        modules: Sequence[torch.nn.Module],
        warmup: int = 3,
    ) -> None:
        self.step_fn = step_fn
        self.num_steps = int(num_steps)
        self.modules = list(modules)
        self.warmup = int(warmup)

        self.step_class: list[int] | None = None
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._static_lat: torch.Tensor | None = None
        self._static_ts: torch.Tensor | None = None
        self._pool = None
        self.disabled = False
        self.n_captures = 0

    # ------------------------------------------------------------------
    def compute_step_classes(self) -> list[int]:
        """Group denoise steps by their full per-Linear act_bit signature."""
        from ..modules.sgptq_linear import get_denoise_step, set_denoise_step

        prev = get_denoise_step()
        sigs: dict[tuple, int] = {}
        classes: list[int] = []
        try:
            for i in range(self.num_steps):
                set_denoise_step(i)
                sig = tuple(m._effective_act_bit() for m in self.modules)
                classes.append(sigs.setdefault(sig, len(sigs)))
        finally:
            set_denoise_step(prev)
        self.step_class = classes
        logger.info(
            "[graph] %d denoise steps -> %d distinct precision configs %s",
            self.num_steps, len(sigs), classes,
        )
        return classes

    # ------------------------------------------------------------------
    def _capture(self, cls_id: int, step_idx: int) -> None:
        from ..modules.sgptq_linear import set_denoise_step

        set_denoise_step(step_idx)

        # Warm up on a side stream: forces Triton JIT, cuBLAS algo selection
        # and any lazy buffer allocation to happen BEFORE capture. Capturing
        # a first-call JIT would either fail or bake in a compile.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup):
                self.step_fn(self._static_lat, self._static_ts)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        # Share one memory pool across all graphs so N precision configs do
        # not allocate N copies of the intermediate workspace.
        ctx = (torch.cuda.graph(g, pool=self._pool) if self._pool is not None
               else torch.cuda.graph(g))
        with ctx:
            out = self.step_fn(self._static_lat, self._static_ts)
        if self._pool is None:
            self._pool = g.pool()
        torch.cuda.synchronize()

        self._graphs[cls_id] = (g, out)
        self.n_captures += 1
        logger.info("[graph] captured precision-config %d (from step %d)",
                    cls_id, step_idx)

    # ------------------------------------------------------------------
    def run(self, step_idx: int, latents: torch.Tensor,
            timestep: torch.Tensor) -> torch.Tensor | None:
        """Replay the graph for `step_idx`. Returns None if unavailable, in
        which case the caller must run the eager path."""
        if self.disabled:
            return None
        try:
            if self.step_class is None:
                self.compute_step_classes()
            cls = self.step_class[step_idx % self.num_steps]

            if self._static_lat is None:
                # Graph-owned input buffers. Cloning (not aliasing) is required:
                # the caller rebinds `latents` to a fresh tensor every step.
                self._static_lat = latents.detach().clone()
                self._static_ts = timestep.detach().clone()

            self._static_lat.copy_(latents)
            self._static_ts.copy_(timestep)

            if cls not in self._graphs:
                self._capture(cls, step_idx)

            self._graphs[cls][0].replay()
            # The caller consumes this before the next replay; CUDA stream
            # ordering makes that safe without a copy.
            return self._graphs[cls][1]
        except Exception as exc:  # never break a run over an optimization
            # Log the FULL exception: a truncated CUDA-capture error is
            # useless, and capture failures are exactly what we need to debug.
            logger.warning(
                "[graph] capture/replay failed — disabling CUDA-graph path, "
                "falling back to eager for the rest of this process.",
                exc_info=True,
            )
            self.disabled = True
            self._graphs.clear()
            return None

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Drop captured graphs (e.g. when the KV cache or shapes change)."""
        self._graphs.clear()
        self._static_lat = None
        self._static_ts = None
        self._pool = None
        self.step_class = None


def collect_sgptq_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """All quantized Linears whose effective act_bit can vary by step.

    Duck-typed on `_effective_act_bit` rather than on a class list, because
    that method IS the contract `compute_step_classes` needs. An earlier
    version tested `isinstance(m, SgptqFakeQuantLinear)` and so collected
    nothing once `SgptqRealPackedLinear` replaced those modules: the step
    signature became the empty tuple for every step, all 10 steps collapsed
    into one precision class, and step 9 (A8) was served by the graph
    captured at step 0 (A4). Output was deterministically wrong by 7.1e-2
    with no error raised -- exactly the failure this module's header warns
    about. Caught by realquant/verify_e6_robotwin.py.
    """
    return [m for _, m in model.named_modules()
            if callable(getattr(m, "_effective_act_bit", None))]


# ---------------------------------------------------------------------------
# Global enable flag (mirrors `set_fused_actquant`), default OFF.
# ---------------------------------------------------------------------------
_CUDA_GRAPH_DENOISE: bool = False


def set_cuda_graph_denoise(enabled: bool) -> None:
    global _CUDA_GRAPH_DENOISE
    _CUDA_GRAPH_DENOISE = bool(enabled)


def get_cuda_graph_denoise() -> bool:
    return bool(_CUDA_GRAPH_DENOISE)


class ActionLoopGraphState:
    """Owns the static tensors the captured action-loop graphs read from.

    THE BUG THIS EXISTS TO PREVENT
    ------------------------------
    `mot.prefill_video_cache` allocates a **fresh** `list[dict[str, Tensor]]`
    on every inference. A graph captured against inference N's cache holds
    those exact pointers. Replaying it on inference N+1 would read freed or
    reused memory and emit silently-wrong actions — it would pass a
    single-inference test and corrupt a sweep.

    So the per-inference state (video KV cache, context, masks) is copied into
    buffers allocated ONCE and closed over by `step_fn`. Cost is ~40 MB against
    a 25 GB footprint.

    Shape changes (different video seq len, different num_steps) invalidate
    everything and force a re-capture.
    """

    def __init__(self) -> None:
        self.runner: DenoiseGraphRunner | None = None
        self._static: dict | None = None
        self._sig: tuple | None = None

    @staticmethod
    def _signature(kv_cache, context, context_mask, attention_mask,
                   video_seq_len, num_steps) -> tuple:
        def sh(t):
            return None if t is None else tuple(t.shape)
        return (
            tuple((sh(d["k"]), sh(d["v"])) for d in kv_cache),
            sh(context), sh(context_mask), sh(attention_mask),
            int(video_seq_len), int(num_steps),
        )

    def reset(self) -> None:
        if self.runner is not None:
            self.runner.reset()
        self.runner = None
        self._static = None
        self._sig = None

    def bind(
        self,
        *,
        predict_fn: Callable[..., torch.Tensor],
        kv_cache,
        context,
        context_mask,
        attention_mask,
        video_seq_len: int,
        num_steps: int,
        modules: Sequence[torch.nn.Module],
    ) -> "DenoiseGraphRunner | None":
        """Refresh the static buffers for this inference and return a runner.

        Returns None when the graph path is disabled, so the caller keeps its
        ordinary eager branch.
        """
        if not _CUDA_GRAPH_DENOISE:
            return None
        try:
            sig = self._signature(kv_cache, context, context_mask,
                                  attention_mask, video_seq_len, num_steps)
            if sig != self._sig:
                # First bind, or geometry changed -> rebuild from scratch.
                self.reset()
                self._sig = sig
                self._static = {
                    "kv": [{"k": d["k"].detach().clone(),
                            "v": d["v"].detach().clone()} for d in kv_cache],
                    "context": None if context is None else context.detach().clone(),
                    "context_mask": (None if context_mask is None
                                     else context_mask.detach().clone()),
                    "attention_mask": (None if attention_mask is None
                                       else attention_mask.detach().clone()),
                }
                st = self._static

                def step_fn(latents, timestep):
                    return predict_fn(
                        latents_action=latents,
                        timestep_action=timestep,
                        context=st["context"],
                        context_mask=st["context_mask"],
                        video_kv_cache=st["kv"],
                        attention_mask=st["attention_mask"],
                        video_seq_len=video_seq_len,
                        profile=None,
                    )

                self.runner = DenoiseGraphRunner(
                    step_fn, num_steps=num_steps, modules=modules)
                logger.info("[graph] action-loop static buffers allocated "
                            "(%d KV layers)", len(kv_cache))
            else:
                # Same geometry: refresh contents in place, keep the graphs.
                st = self._static
                for s, d in zip(st["kv"], kv_cache):
                    s["k"].copy_(d["k"])
                    s["v"].copy_(d["v"])
                if st["context"] is not None and context is not None:
                    st["context"].copy_(context)
                if st["context_mask"] is not None and context_mask is not None:
                    st["context_mask"].copy_(context_mask)
                if st["attention_mask"] is not None and attention_mask is not None:
                    st["attention_mask"].copy_(attention_mask)
            return self.runner
        except Exception as exc:
            logger.warning("[graph] bind failed (%s: %s) — eager fallback",
                           type(exc).__name__, str(exc)[:200])
            self.reset()
            return None


__all__ = [
    "DenoiseGraphRunner",
    "ActionLoopGraphState",
    "collect_sgptq_modules",
    "set_cuda_graph_denoise",
    "get_cuda_graph_denoise",
]
