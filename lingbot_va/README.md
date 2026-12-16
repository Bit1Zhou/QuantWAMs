# LingBot-VA QuantWAMs Release

[中文文档](./README_zh.md)

Standalone Real-Quant release of **`quantwams`** for **LingBot-VA** on **LIBERO-Long (`libero_10`)** and **RoboTwin 2.0**.

## Released Configuration

This release ships a single fixed quantization configuration applied across all `300 / 300` in-block Linears (`blocks.0..29`, calibrated from 32 real cotraining samples, `seed = 0`, calibration activation bit `8`):

- **Mixed-Precision Weights (`MEAN Top-20%`, `group_size = 128` asymmetric)**:
  - `60 / 300` Linears at **W8**, `240 / 300` Linears at **W4**.
  - **Plan C (`rotate_before_gptq = True`)**: weights are quantized natively in the Block-1024 Hadamard rotated basis and stored as N-major `uint8` bit-packed `packed_v4` (`lingbot_sgptq_real_packed_v4`), eliminating all runtime inverse FHT transforms.
- **Rotations & Outlier Suppression**:
  - SmoothQuant (`alpha = 0.5`) on all `300 / 300` Linears.
  - Presigned Block-1024 Hadamard rotation (`seed = 0`) on all `300 / 300` Linears (including cross-attention `attn2`).
  - `2%` static Shared-Basis Atom BF16 keepers (`sharing = "per_expert_layer_class"`) on all `240` Attention Linears.
- **Phase-Aware Activations**:
  - Video denoising (`20` steps LIBERO / `25` steps RoboTwin), KV-cache writes (`C8`), and Action steps `39..44` (6 steps) run at **A8**.
  - The remaining `44 / 50` Action denoising steps (`88.0%` Action MACs) across **all `300 / 300` Linears** run single-pass fused **`group128 A4 + 2% Atom`**.
- **Real-Quant Runtime Stack (Always Enabled)**:
  - **E1**: single-pass fused `group128` + Atom activation quantization Triton kernel (`fused_actquant.py`).
  - **E4**: N-major coalesced W4/W8 Triton GEMM (`packed_gemm.py`).
  - **E6**: CUDA-graphed denoise loop (`graph_runner.py`) with sync-free static KV slicing and `reuse_kv_buffers`.
  - **CPU-first `packed_v4` loader**: skips reading the 9.8 GB BF16 safetensors weights during inference startup.
  - **RoboTwin 24 GB server (`quant.robotwin_server`)**: offloads unused `vae.decoder` / `vae_half.decoder` to CPU and streams UMT5-XXL blocks onto GPU with a 2,048-entry prompt LRU cache.

## Layout

```text
Release/
├── evaluation/              # LIBERO & RoboTwin WebSocket evaluation clients
├── quant/
│   ├── build_checkpoint.py  # Build Plan C N-major packed_v4 checkpoint
│   ├── pack_v4.py           # Internal Plan C N-major bit-packer
│   ├── release_config.py    # Fixed single-recipe configuration & runtime guard
│   ├── server_wrap.py       # LIBERO Real-Quant WebSocket server wrapper
│   ├── robotwin_server.py   # Low-VRAM RoboTwin Real-Quant WebSocket server
│   └── core/                # E1/E4 Triton kernels, E6 CUDA Graph, Saliency-GPTQ, Atom
├── requirements/            # Server & simulator client dependencies
├── scripts/
│   ├── build_libero.sh      # Build & validate LIBERO packed_v4 checkpoint
│   ├── build_robotwin.sh    # Build & validate RoboTwin packed_v4 checkpoint
│   ├── run_libero.sh        # Launch LIBERO Real-Quant servers + clients
│   ├── run_robotwin_server.sh
│   └── run_robotwin_client.sh
├── tests/                   # Standalone config & Triton kernel tests
├── tools/
│   └── inspect_quant_artifact.py
└── wan_va/                  # LingBot-VA model & server with E6 CUDA Graph hooks
```

## Quick Start

### 1. Build & Validate Plan C `packed_v4` Checkpoints

```bash
# LIBERO-Long
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-libero-long \
DATASET_ROOT=/path/to/libero-long-lerobot \
bash scripts/build_libero.sh

# RoboTwin 2.0
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-robotwin \
DATASET_ROOT=/path/to/lerobot-robotwin \
bash scripts/build_robotwin.sh
```

If `SALIENCY_OUTPUT` already exists, `--dataset-root` is skipped automatically.

### 2. Evaluate LIBERO-Long

```bash
LINGBOTVA_LIBERO_CHECKPOINT=/path/to/lingbot-va-posttrain-libero-long \
PACKED_CHECKPOINT=artifacts/libero/quantwams_v4.pt \
PHYSICAL_GPUS=4 \
bash scripts/run_libero.sh
```

### 3. Evaluate RoboTwin 2.0

```bash
# Terminal 1: Start low-VRAM Real-Quant servers
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-robotwin \
PACKED_CHECKPOINT=artifacts/robotwin/quantwams_v4.pt \
NUM_SERVERS=8 PHYSICAL_GPUS=8 \
bash scripts/run_robotwin_server.sh

# Terminal 2: Launch RoboTwin clients
ROBOTWIN_ROOT=/path/to/RoboTwin \
NUM_SERVERS=8 PHYSICAL_GPUS=8 \
bash scripts/run_robotwin_client.sh
```

### 4. Inspect Artifacts & Run Tests

```bash
python tools/inspect_quant_artifact.py artifacts/libero/quantwams_v4.pt
python -m unittest discover -s tests -v
```
