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
  <a href="./README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

</div>

---

<p align="center">
  <img src="./assets/pipeline.png" width="96%" alt="QuantWAMs 框架总览">
</p>

## 开源进度

- [x] **Fake-Quant 量化与校准代码** — 完整的 QuantWAMs 训练后量化流程（32 样本联合训练敏感度、W4/W8 混合精度分配、SmoothQuant、Block-1024 Hadamard 旋转、Shared-Basis Atom 校准与闭环评测脚本），覆盖 [FastWAM](./fastwam) 与 [LingBot-VA](./lingbot_va)。
- [x] **Real-Quant Triton Kernel 与运行时栈** — 真位打包 `packed_v4` 与 CPU-First 零显存尖峰直载、融合激活量化 Triton 核（**E1**）、真打包 W4/W8 Triton GEMM（**E4**）与 CUDA Graph 去噪循环（**E6**）。
- [x] **预量化权重（Fake-Quant 与 Real-Quant）** — 托管于 HuggingFace（[`bitZhou/QuantWAMs`](https://huggingface.co/bitZhou/QuantWAMs)），同时提供真量化 `packed_v4` 与伪量化 `packed_v2` 权重。

## 简介

**QuantWAMs** 是面向 **世界动作模型（World Action Models, WAMs）** 的训练后量化（PTQ）与真量化推理框架。区别于通用的开环 LLM/DiT 量化启发式方案，QuantWAMs 将每一项量化决策与模型结构、联合视频–动作目标及闭环执行动态精准对齐：

- **共享基底离群值校准（Shared-Basis Outlier Calibration）**：结合 SmoothQuant（$\alpha = 0.5$）、Block-1024 Hadamard 旋转与仅在坐标空间兼容模块间池化的 `2%` 静态 Shared-Basis Atom BF16 异常通道保护。
- **联合训练目标敏感度分配（Co-Training-Objective Saliency）**：基于 32 条真实联合训练样本（`seed = 0`）的经验 Fisher 敏感度，在稳定的层粒度分配 W4/W8 混合精度。
- **闭环步长/阶段保护与真量化 Triton 算子栈**：在关键去噪步/阶段保持 A8，同时在真量化推理路径上集成位打包 `packed_v4` 权重、融合激活量化 Triton 核（**E1**）、真打包 W4/W8 Triton GEMM（**E4**）、CUDA Graph 去噪循环（**E6**）与 CPU-First 零显存尖峰直载。

本仓库同时开源 **FastWAM**（[`fastwam/`](./fastwam)）与 **LingBot-VA**（[`lingbot_va/`](./lingbot_va)）两套独立发布包与 Triton 内核实现。

---

## 开源配置一览

| 模型 | 覆盖范围 |
| :--- | :--- |
| **[FastWAM](./fastwam/README_zh.md)** | 块内全部 600 个线性层 |
| **[LingBot-VA](./lingbot_va/README_zh.md)** | 块内全部 300 个线性层 |

---

## 预量化权重下载（HuggingFace）

[Hugging Face](https://huggingface.co/bitZhou/QuantWAMs) 统一提供 FastWAM 与 LingBot-VA 的 **Top-20%** 真量化（`packed_v4`）与伪量化（`packed_v2`）权重：

| 模型 | 基准 | 配置 | Real-Quant（`packed_v4`） | Fake-Quant（`packed_v2`） |
| :--- | :--- | :--- | :--- | :--- |
| **FastWAM** | RoboTwin 2.0 | `SUM Top-20%`（`120/600` W8），`rot=0`，`ATTN_SCHED=1` | `fastwam/realquant/robotwin_w8_20_v4.pt` (`4.5 GB`) | `fastwam/fakequant/robotwin_w8_20_v2.pt` (`12 GB`) |
| **FastWAM** | LIBERO 4-Suite | `SUM Top-20%`（`120/600` W8），`rot=360`，`ATTN_SCHED=1` | `fastwam/realquant/libero_w8_20_v4.pt` (`4.6 GB`) | `fastwam/fakequant/libero_w8_20_v2.pt` (`12 GB`) |
| **LingBot-VA** | LIBERO-Long | `MEAN Top-20%`（`60/300` W8），Plan C（`rot=300`） | `lingbot_va/realquant/libero_w8_mean_20_planc_v4.pt` (`3.5 GB`) | `lingbot_va/fakequant/libero_w8_mean_20_planc_v2.pt` (`9.7 GB`) |
| **LingBot-VA** | RoboTwin 2.0 | `MEAN Top-20%`（`60/300` W8），Plan C（`rot=300`） | `lingbot_va/realquant/robotwin_w8_mean_20_planc_v4.pt` (`3.2 GB`) | `lingbot_va/fakequant/robotwin_w8_mean_20_planc_v2.pt` (`9.7 GB`) |

使用 `huggingface-cli` 直接下载：

```bash
# 下载 FastWAM 真量化权重（Top-20%）
huggingface-cli download bitZhou/QuantWAMs \
  fastwam/realquant/robotwin_w8_20_v4.pt \
  fastwam/realquant/libero_w8_20_v4.pt \
  --local-dir ./downloads

# 下载 LingBot-VA 真量化权重（Top-20%）
huggingface-cli download bitZhou/QuantWAMs \
  lingbot_va/realquant/libero_w8_mean_20_planc_v4.pt \
  lingbot_va/realquant/robotwin_w8_mean_20_planc_v4.pt \
  --local-dir ./downloads
```

> 全部权重亦可使用上游基础权重与 32 条校准样本，通过 `fastwam/scripts/{run,run_libero}.sh --build-only` 或 `lingbot_va/scripts/build_{libero,robotwin}.sh` 从头复现。

---

## 快速开始

- **FastWAM 详细文档**：[`fastwam/README_zh.md`](./fastwam/README_zh.md)
- **LingBot-VA 详细文档**：[`lingbot_va/README_zh.md`](./lingbot_va/README_zh.md)

## 引用

如果本工作对你的研究有所帮助，欢迎引用：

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
