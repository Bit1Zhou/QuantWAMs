# FastWAM QuantWAMs 真量化开源发布版

[English README](./README.md)

本目录为 **FastWAM** 在 **RoboTwin 2.0** 与 **LIBERO（4-Suite）** 上的独立 **`quantwams`** 真量化开源发布版。

## 开源配置

对全部 `600 / 600` 层块内 Linear（`video_expert.blocks.*` 与 `action_expert.blocks.*`），使用 32 条真实联合训练校准样本（`seed = 0`，校准激活位宽 `8`）执行量化：

- **混合精度权重**：按 `SUM` 敏感度排序，前 20% 的层使用 W8（120 层），其余使用 W4（480 层）。
- **按任务固定的 Hadamard 旋转（`block_size = 1024`, `seed = 0`）**：
  - **RoboTwin**：固定关闭（`rot = 0 / 600`）。
  - **LIBERO**：固定开启（`rot = 360 / 600`，`self_attn + ffn`）。
- **异常值抑制**：
  - 全 `600 / 600` 层 SmoothQuant（`alpha = 0.5`）。
  - 全 `480` 个 Attention 层 `2%` MoT 跨流共享头空间 Atom BF16 异常通道保护（`sharing = "mixed"`）。
- **激活调度（`ATTN_SCHED = 1`）**：
  - 全 `600 / 600` 层采用 per-token 对称激活量化，10 步去噪固定为 `[4×9, 8]`（`t = 0..8` 走 A4，`t = 9` 升 A8）。
- **真量化运行时栈（默认常开）**：
  - 真 `uint8` 位打包 `packed_v4`（`fastwam_sgptq_real_packed_v4`，K-major），内置 `aux_state_dict` 与 `proprio_encoder_state_dict`。
  - E1 融合激活量化 Triton 核（`fused_actquant.py`）、E4 真打包 W4/W8 Triton GEMM（`packed_gemm.py`）、E6 CUDA Graph 去噪循环（`graph_runner.py`）与 CPU-First 直载。

## 快速开始

### 1. 拉取固定版本仿真器与安装

```bash
bash scripts/setup_benchmarks.sh
pip install -e . --no-deps
```

### 2. 运行 RoboTwin 2.0（`rot = 0`）

```bash
FASTWAM_CHECKPOINT=/path/to/robotwin_uncond_3cam_384.pt \
FASTWAM_DATASET_STATS=/path/to/robotwin_uncond_3cam_384_dataset_stats.json \
FASTWAM_NUM_GPUS=4 \
bash scripts/run.sh
```

### 3. 运行 LIBERO 4-Suite（`rot = 360`）

```bash
FASTWAM_CHECKPOINT=/path/to/libero_uncond_2cam224.pt \
FASTWAM_DATASET_STATS=/path/to/libero_uncond_2cam224_dataset_stats.json \
FASTWAM_NUM_GPUS=4 \
bash scripts/run_libero.sh
```

### 4. 校验产物与运行独立单元测试

```bash
python tools/inspect_quant_artifact.py artifacts/libero/quantwams_w8_20_v4.pt --target libero

python -m unittest discover -s tests -v
```
