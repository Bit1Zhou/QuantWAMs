# LingBot-VA QuantWAMs 真量化开源发布版

[English README](./README.md)

本目录为 **LingBot-VA** 在 **LIBERO-Long（`libero_10`）** 与 **RoboTwin 2.0** 上的独立 **`quantwams`** 真量化开源发布版。

## 开源配置

本发布版固定单一公开配方，覆盖全部 `300 / 300` 层块内 Linear（`blocks.0..29`，基于 32 条真实联合训练校准样本，`seed = 0`，校准激活位宽 `8`）：

- **混合精度权重（`MEAN Top-20%`，`group_size = 128` 非对称）**：
  - `60 / 300` 层 **W8**，`240 / 300` 层 **W4**。
  - **Plan C（`rotate_before_gptq = True`）**：在 Block-1024 Hadamard 旋转基中原生量化权重，并以 N-major `uint8` 真位打包保存为 `packed_v4`（`lingbot_sgptq_real_packed_v4`），推理期零逆 FHT 变换开销。
- **旋转与异常值抑制**：
  - 全 `300 / 300` 层 SmoothQuant（`alpha = 0.5`）。
  - 全 `300 / 300` 层预签名 Block-1024 Hadamard 旋转（`seed = 0`，包含交叉注意力 `attn2`）。
  - 全 `240` 个 Attention 层 `2%` 静态 Shared-Basis Atom BF16 异常通道保护（`sharing = "per_expert_layer_class"`）。
- **分阶段激活量化**：
  - Video 去噪（LIBERO `20` 步 / RoboTwin `25` 步）、KV Cache 写入（`C8`）以及 Action 第 `39..44` 步（6 步）运行 **A8**。
  - 其余 `44 / 50` 步 Action 去噪（占 Action MACs `88.0%`）在**全部 `300 / 300` 层**运行单遍融合 **`group128 A4 + 2% Atom`**。
- **真量化运行时栈（默认常开）**：
  - **E1**：单遍融合 `group128` + Atom 激活量化 Triton 核（`fused_actquant.py`）。
  - **E4**：N-major 合并访存 W4/W8 Triton GEMM（`packed_gemm.py`）。
  - **E6**：CUDA Graph 去噪捕获/重放（`graph_runner.py`），配合零同步静态 KV 切片与 `reuse_kv_buffers`。
  - **CPU-First `packed_v4` 直载**：推理启动不加载 9.8 GB 浮点 safetensors 权重。
  - **RoboTwin 24 GB 低显存服务端（`quant.robotwin_server`）**：将未使用的 `vae.decoder` / `vae_half.decoder` 卸载至 CPU，并对 UMT5-XXL 文本编码器逐块流式送入 GPU（带 2,048 条 prompt LRU 缓存）。

## 快速开始

### 1. 构建并校验 Plan C `packed_v4` 权重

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

若 `SALIENCY_OUTPUT` 已存在，将自动复用缓存并跳过 `--dataset-root`。

### 2. 运行 LIBERO-Long 评测

```bash
LINGBOTVA_LIBERO_CHECKPOINT=/path/to/lingbot-va-posttrain-libero-long \
PACKED_CHECKPOINT=artifacts/libero/quantwams_v4.pt \
PHYSICAL_GPUS=4 \
bash scripts/run_libero.sh
```

### 3. 运行 RoboTwin 2.0 评测

```bash
# 终端 1：启动低显存真量化服务端
CHECKPOINT_ROOT=/path/to/lingbot-va-posttrain-robotwin \
PACKED_CHECKPOINT=artifacts/robotwin/quantwams_v4.pt \
NUM_SERVERS=8 PHYSICAL_GPUS=8 \
bash scripts/run_robotwin_server.sh

# 终端 2：启动 RoboTwin 评测客户端
ROBOTWIN_ROOT=/path/to/RoboTwin \
NUM_SERVERS=8 PHYSICAL_GPUS=8 \
bash scripts/run_robotwin_client.sh
```

### 4. 校验产物与运行独立单元测试

```bash
python tools/inspect_quant_artifact.py artifacts/libero/quantwams_v4.pt
python -m unittest discover -s tests -v
```
