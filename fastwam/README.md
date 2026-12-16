# FastWAM QuantWAMs Release

[中文文档](./README_zh.md)

Standalone Real-Quant release of **`quantwams`** for **FastWAM** on **RoboTwin 2.0** and **LIBERO (4-Suite)**.

## Released Configuration

All `600 / 600` in-block Linears (`video_expert.blocks.*` and `action_expert.blocks.*`) are quantized from 32 real cotraining calibration samples (`seed = 0`, calibration activation bit `8`):

- **Mixed-precision weights**: The top 20% of layers by `SUM` saliency use W8 (120 layers). The remaining 480 use W4.
- **Fixed Per-Target Hadamard Rotation (`block_size = 1024`, `seed = 0`)**:
  - **RoboTwin**: disabled (`rot = 0 / 600`).
  - **LIBERO**: enabled (`rot = 360 / 600`, self-attention + FFN).
- **Outlier Suppression**:
  - SmoothQuant (`alpha = 0.5`) on all `600 / 600` Linears.
  - `2%` MoT-aware shared head-space Atom BF16 keepers (`sharing = "mixed"`, cross-expert `.o` pooling) on all `480` Attention Linears.
- **Activation Schedule (`ATTN_SCHED = 1`)**:
  - Per-token symmetric activations across all `600 / 600` Linears with `[4×9, 8]` across the 10 denoising steps (`A4` on `t = 0..8`, `A8` on `t = 9`).
- **Real-Quant Runtime Stack (Always Enabled)**:
  - Real `uint8` bit-packed `packed_v4` (`fastwam_sgptq_real_packed_v4`, K-major) with bundled `aux_state_dict` and `proprio_encoder_state_dict`.
  - E1 fused Triton activation quantization (`fused_actquant.py`), E4 packed Triton W4/W8 GEMM (`packed_gemm.py`), E6 CUDA-graphed denoise loop (`graph_runner.py`), and CPU-first direct loading.

## Layout

```text
Release/
├── configs/                 # sim_robotwin.yaml, sim_libero.yaml
├── experiments/             # RoboTwin & LIBERO evaluators with CPU-first packed_v4 loading
├── licenses/                # Third-party license texts
├── patches/                 # RoboTwin numerical stability patch
├── scripts/
│   ├── setup_benchmarks.sh  # Fetch pinned LIBERO & RoboTwin simulator commits
│   ├── run.sh               # RoboTwin build/inspect/eval
│   └── run_libero.sh        # LIBERO 4-suite build/inspect/eval
├── src/fastwam/
│   ├── models/wan22/        # FastWAM model with CUDA-graph & CPU-first .to() support
│   └── quant/               # kernels (E1, E4), modules, runtime (E6), packed_v4, recipe
├── tests/                   # Standalone unit & Triton kernel parity tests
└── tools/
    └── inspect_quant_artifact.py
```

## Quick Start

### 1. Fetch Pinned Simulators & Install

```bash
bash scripts/setup_benchmarks.sh
pip install -e . --no-deps
```

### 2. RoboTwin 2.0 (`rot = 0`)

```bash
FASTWAM_CHECKPOINT=/path/to/robotwin_uncond_3cam_384.pt \
FASTWAM_DATASET_STATS=/path/to/robotwin_uncond_3cam_384_dataset_stats.json \
FASTWAM_NUM_GPUS=4 \
bash scripts/run.sh
```

### 3. LIBERO 4-Suite (`rot = 360`)

```bash
FASTWAM_CHECKPOINT=/path/to/libero_uncond_2cam224.pt \
FASTWAM_DATASET_STATS=/path/to/libero_uncond_2cam224_dataset_stats.json \
FASTWAM_NUM_GPUS=4 \
bash scripts/run_libero.sh
```

### 4. Inspect Artifacts & Run Tests

```bash
python tools/inspect_quant_artifact.py artifacts/libero/quantwams_w8_20_v4.pt --target libero

python -m unittest discover -s tests -v
```
