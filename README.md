<div align="center">

<h1>QuantWAMs: Calibrating at the Right Granularity<br>for World Action Models</h1>

<p>
  <a href="https://quantwams.github.io/"><img src="https://img.shields.io/badge/Project-Page-007ec6?logo=github&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2607.28405"><img src="https://img.shields.io/badge/PDF-arXiv-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/bitZhou/QuantWAMs"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-HuggingFace-ffd21e" alt="HuggingFace"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-007ec6" alt="License"></a>
</p>

<p>
  <b>Jiacheng Zhou</b>, <b>Jinfan Lv</b>, <b>Ruixuan Li</b>, <b>Yan Wang</b>, <b>Longtai Zhang</b>, <b>Wenqiang Zhang</b>, <b>Lizhe Qi</b>
  <br>
  <sub>Fudan University &middot; Shanghai Key Lab of Intelligent Information Processing &middot; East China Normal University</sub>
</p>

<p>
  <b>English</b> &nbsp;|&nbsp; <a href="./README_zh.md">简体中文</a>
</p>

</div>

---

<p align="center">
  <img src="./assets/pipeline.png" width="96%" alt="QuantWAMs Overview Pipeline">
</p>

## Release Checklist

- [x] **Fake-Quantization & Calibration Code** — Full QuantWAMs PTQ pipeline (32-sample co-training saliency, mixed-precision W4/W8 bit assignment, SmoothQuant, Block-1024 Hadamard rotation, Shared-Basis Atom calibration, and closed-loop evaluation scripts) for both [FastWAM](./fastwam) and [LingBot-VA](./lingbot_va).
- [x] **Real-Quant Triton Kernels & Runtime** — Real bit-packed `packed_v4` weights & CPU-first zero-spike loader, fused activation quantization Triton kernels (**E1**), real bit-packed W4/W8 Triton GEMM (**E4**), and CUDA-graphed denoising (**E6**).
- [x] **Pretrained Quantized Weights (Fake-Quant & Real-Quant)** — Hosted on HuggingFace ([`bitZhou/QuantWAMs`](https://huggingface.co/bitZhou/QuantWAMs)) with both `packed_v4` (real-quant) and `packed_v2` (fake-quant) checkpoints.

## Overview

**QuantWAMs** is a post-training quantization (PTQ) and real-quant inference framework tailored for **World Action Models (WAMs)**. Instead of applying generic open-loop LLM/DiT quantization heuristics, QuantWAMs aligns every quantization decision with model structure, the joint video–action objective, and closed-loop rollout dynamics:

- **Shared-Basis Outlier Calibration**: Combines SmoothQuant ($\alpha = 0.5$), Block-1024 Hadamard rotation, and `2%` static Shared-Basis Atom BF16 keepers pooled only across coordinate-compatible modules.
- **Co-Training-Objective Saliency**: Allocates layer-wise W4/W8 mixed precision from 32 real joint video–action calibration samples (`seed = 0`) using empirical-Fisher saliency.
- **Rollout-Protected Activations & Real-Quant Triton Stack**: Preserves critical denoising steps/phases at A8 while executing A4/W4/W8 inference with bit-packed `packed_v4` weights, fused activation quantization Triton kernels (**E1**), real bit-packed W4/W8 Triton GEMM (**E4**), CUDA-graphed denoising (**E6**), and CPU-first zero-spike loading.

This repository releases the complete standalone packages and Triton kernels for both **FastWAM** ([`fastwam/`](./fastwam)) and **LingBot-VA** ([`lingbot_va/`](./lingbot_va)).

---

## Released Configurations

| Model | Scope |
| :--- | :--- |
| **[FastWAM](./fastwam/README.md)** | All 600 in-block linear layers |
| **[LingBot-VA](./lingbot_va/README.md)** | All 300 in-block linear layers |

---

## Pretrained Quantized Weights (HuggingFace)

All unified Top-20% checkpoints (both Real-Quant **`packed_v4`** and Fake-Quant **`packed_v2`**) are hosted on [Hugging Face](https://huggingface.co/bitZhou/QuantWAMs):

| Model | Benchmark | Config | Real-Quant (`packed_v4`) | Fake-Quant (`packed_v2`) |
| :--- | :--- | :--- | :--- | :--- |
| **FastWAM** | RoboTwin 2.0 | `SUM Top-20%` (`120/600` W8), `rot=0`, `ATTN_SCHED=1` | `fastwam/realquant/robotwin_w8_20_v4.pt` (`4.5 GB`) | `fastwam/fakequant/robotwin_w8_20_v2.pt` (`12 GB`) |
| **FastWAM** | LIBERO 4-Suite | `SUM Top-20%` (`120/600` W8), `rot=360`, `ATTN_SCHED=1` | `fastwam/realquant/libero_w8_20_v4.pt` (`4.6 GB`) | `fastwam/fakequant/libero_w8_20_v2.pt` (`12 GB`) |
| **LingBot-VA** | LIBERO-Long | `MEAN Top-20%` (`60/300` W8), Plan C (`rot=300`) | `lingbot_va/realquant/libero_w8_mean_20_planc_v4.pt` (`3.5 GB`) | `lingbot_va/fakequant/libero_w8_mean_20_planc_v2.pt` (`9.7 GB`) |
| **LingBot-VA** | RoboTwin 2.0 | `MEAN Top-20%` (`60/300` W8), Plan C (`rot=300`) | `lingbot_va/realquant/robotwin_w8_mean_20_planc_v4.pt` (`3.2 GB`) | `lingbot_va/fakequant/robotwin_w8_mean_20_planc_v2.pt` (`9.7 GB`) |

Download directly with `huggingface-cli`:

```bash
# Download FastWAM Real-Quant checkpoints (Top-20%)
huggingface-cli download bitZhou/QuantWAMs \
  fastwam/realquant/robotwin_w8_20_v4.pt \
  fastwam/realquant/libero_w8_20_v4.pt \
  --local-dir ./downloads

# Download LingBot-VA Real-Quant checkpoints (Top-20%)
huggingface-cli download bitZhou/QuantWAMs \
  lingbot_va/realquant/libero_w8_mean_20_planc_v4.pt \
  lingbot_va/realquant/robotwin_w8_mean_20_planc_v4.pt \
  --local-dir ./downloads
```

> All checkpoints can also be reproduced from scratch with the upstream base weights and 32 calibration samples using `fastwam/scripts/{run,run_libero}.sh --build-only` or `lingbot_va/scripts/build_{libero,robotwin}.sh`.

---

## Repository Structure

```text
QuantWAMs/
├── assets/
│   └── pipeline.png            # Overview pipeline figure
├── fastwam/                    # Standalone FastWAM QuantWAMs Real-Quant package
│   ├── README.md / README_zh.md
│   ├── configs/                # sim_robotwin.yaml, sim_libero.yaml
│   ├── experiments/            # RoboTwin & LIBERO evaluators (CPU-first packed_v4)
│   ├── scripts/                # setup_benchmarks.sh, run.sh, run_libero.sh
│   ├── src/fastwam/quant/      # E1/E4 Triton kernels, E6 CUDA Graph, packed_v4, recipe
│   ├── tests/                  # Standalone unit & Triton kernel parity tests
│   └── tools/                  # inspect_quant_artifact.py
├── lingbot_va/                 # Standalone LingBot-VA QuantWAMs Real-Quant package
│   ├── README.md / README_zh.md
│   ├── evaluation/             # LIBERO & RoboTwin WebSocket clients
│   ├── quant/                  # build_checkpoint, pack_v4, server_wrap, robotwin_server, core/
│   ├── scripts/                # build_{libero,robotwin}.sh, run_libero.sh, run_robotwin_*.sh
│   ├── tests/                  # Standalone config & Triton kernel parity tests
│   ├── tools/                  # inspect_quant_artifact.py
│   └── wan_va/                 # LingBot-VA transformer & server with E6 CUDA Graph hooks
├── LICENSE                     # Apache-2.0
└── NOTICE                      # Upstream attributions
```

---

## Quick Start

### FastWAM ([Full Guide](./fastwam/README.md))

```bash
cd fastwam
bash scripts/setup_benchmarks.sh
pip install -e . --no-deps

# RoboTwin 2.0 (rot=0)
FASTWAM_CHECKPOINT=/path/to/robotwin_uncond_3cam_384.pt \
FASTWAM_DATASET_STATS=/path/to/robotwin_uncond_3cam_384_dataset_stats.json \
bash scripts/run.sh

# LIBERO 4-Suite (rot=360)
FASTWAM_CHECKPOINT=/path/to/libero_uncond_2cam224.pt \
FASTWAM_DATASET_STATS=/path/to/libero_uncond_2cam224_dataset_stats.json \
bash scripts/run_libero.sh
```

### LingBot-VA ([Full Guide](./lingbot_va/README.md))

```bash
cd lingbot_va

# Build Plan C N-major packed_v4 checkpoint (or download directly from HuggingFace)
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-libero-long \
DATASET_ROOT=/path/to/libero-long-lerobot \
bash scripts/build_libero.sh

# Evaluate LIBERO-Long
LINGBOTVA_LIBERO_CHECKPOINT=/path/to/lingbot-va-posttrain-libero-long \
PACKED_CHECKPOINT=artifacts/libero/quantwams_v4.pt \
bash scripts/run_libero.sh

# Evaluate RoboTwin 2.0 (24 GB low-VRAM Real-Quant server + client)
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-robotwin \
PACKED_CHECKPOINT=artifacts/robotwin/quantwams_v4.pt \
bash scripts/run_robotwin_server.sh
```

---

## Citation

If you find **QuantWAMs** useful in your research, please consider citing:

```bibtex
@misc{zhou2026quantwamscalibratingrightgranularity,
      title={QuantWAMs: Calibrating at the Right Granularity for World Action Models},
      author={Jiacheng Zhou and Jinfan Lv and Ruixuan Li and Longtai Zhang and Yan Wang and Wenqiang Zhang and Lizhe Qi},
      year={2026},
      eprint={2607.28405},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.28405},
}
```

## Acknowledgements

This codebase builds upon [FastWAM](https://github.com/yuantianyuan01/FastWAM), [LingBot-VA](https://github.com/Robbyant/lingbot-va), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). We thank the authors for open-sourcing their work.
