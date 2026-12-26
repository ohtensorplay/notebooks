# TensorPlay Academy Notebooks

Official interactive Jupyter, Google Colab, and ModelScope notebooks for **[TensorPlay Academy](https://www.tensorplay.cn/learn/)** — covering TensorPlay Core (P10 / TPX / Stax / NN), Stax Gen-3 Compiler & Triton/CuTe kernels, large-model training/inference/RL (`megaTrain`, `megaInfer`, `megaRL`), PrivateUse1 heterogeneous backends, and quantization/edge deployment.

**[TensorPlay 学院](https://www.tensorplay.cn/zh-CN/learn/)** 官方交互式实验手册仓库。每份 `.ipynb` 均遵循 nbformat 4.5 规范，包含原理速查、智能环境检测与自动安装单元、主实验代码、验证清单、延伸练习与课后自测题。

---

## Quick Start / 快速运行

### 1. Google Colab (1-Click / 一键直接打开)
Click any **Open in Colab** badge in the curriculum tables below to launch the lesson directly in Google Colab — no manual download or upload required.

点击下方课程目录中任意 **Open in Colab** 徽章，即可在 Google Colab 中一键打开并运行对应实验。

### 2. ModelScope Notebook / 魔搭社区一键导入（国内高速直达）
Click any **Open in ModelScope** badge in the curriculum tables below to import the lesson directly into [ModelScope Notebook](https://modelscope.cn/my/mynotebook) (choose a **Python 3.11+ / Ubuntu 22.04+** image). You can also pull lessons manually in a ModelScope Terminal:

点击下方课程目录中任意 **Open in ModelScope** 徽章，即可通过魔搭 Notebook 一键导入对应实验（请选择 **Python 3.11+ / Ubuntu 22.04+** 镜像）；也可在终端手动拉取：

```bash
# Fast single-lesson download via www.tensorplay.cn CDN (recommended in China)
wget -O /mnt/workspace/install-and-verify.ipynb https://www.tensorplay.cn/notebooks/install-and-verify.ipynb

# Or clone the entire repository at once
git clone https://github.com/ohtensorplay/notebooks.git
```

### 3. Local JupyterLab / VS Code
```bash
git clone https://github.com/ohtensorplay/notebooks.git
cd notebooks
jupyter lab academy/
```

> **Python & Wheel Support / 环境要求**: Prebuilt TensorPlay wheels target **Python 3.11–3.13** (`pip install --upgrade tensorplay` for CPU / Apple MPS; CUDA 13.0 GPUs use `--index-url https://download.tensorplay.cn/whl/cu130/ --extra-index-url https://pypi.org/simple`).

---

## Cloud Compatibility Tiers / 云端兼容分级说明

| Tier / 分级 | Meaning / 运行说明 |
| :--- | :--- |
| **云端 CPU 可直接运行 / Cloud CPU Ready** | Python 3.11–3.13 CPU 即可完整跑通，无需独立显卡；在魔搭 Notebook 中请选择 Python 3.11+（Ubuntu 22.04+）镜像。 |
| **支持云端 CPU 回退 / Cloud CPU Fallback** | 免费 Colab / 魔搭 CPU（Python 3.11–3.13）可验证功能逻辑；完整 CUDA 13.0 预编译轮子加速需 NVIDIA CUDA 13.0+ GPU。 |
| **含云端模拟 Notebook / Cloud Simulation Guide** | 下载的 Notebook 可在免费云端运行配置校验与参考实验；多卡并行、容器化服务或 TensorRT 引擎编译需专用 NVIDIA GPU 环境。 |
| **国产加速卡真机指南 / Domestic Silicon Guide** | Notebook 内置纯 CPU 精度基准与参考命令，可在云端安全运行；真机算子加速需对应国产加速卡与厂商驱动栈。 |

---

## Academy Curriculum Index / 学院课程手册目录

### 01 · 30 分钟快速上手 TensorPlay 核心框架 / 30-Minute TensorPlay Core Quickstart

从环境安装、张量内存与视图共享，到显式图自动微分、完整训练闭环与四层架构追踪。  
*Go from setup and zero-copy tensor views to explicit-DAG autograd, full training loops, and four-layer tracing.*

> **学习路径页 / Track Overview**: [中文](https://www.tensorplay.cn/zh-CN/learn/paths/core-quickstart/) · [English](https://www.tensorplay.cn/learn/paths/core-quickstart/) · **硬件建议 / Hardware**: 普通电脑即可（CPU / Apple Silicon）

| 编号 | 课程 Notebook / Course | 一键云端打开 / Cloud Launch | 在线实训页 / Studio | 硬件与云端兼容 / Hardware & Tier |
| :--- | :--- | :---: | :---: | :--- |
| `01.1` | [安装与首次运行验证](academy/install-and-verify.ipynb)<br/><sub>Installation & First-Run Verification</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/install-and-verify.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Finstall-and-verify.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/install-and-verify/) · [EN](https://www.tensorplay.cn/learn/courses/install-and-verify/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `01.2` | [张量内存模型与视图共享](academy/tensor-autograd-basics.ipynb)<br/><sub>Tensor Memory Model, Views & Autograd</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/tensor-autograd-basics.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ftensor-autograd-basics.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/tensor-autograd-basics/) · [EN](https://www.tensorplay.cn/learn/courses/tensor-autograd-basics/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `01.3` | [自定义自动微分与梯度校验](academy/autograd-custom-functions.ipynb)<br/><sub>Custom Autograd Functions & Gradient Checks</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/autograd-custom-functions.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fautograd-custom-functions.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/autograd-custom-functions/) · [EN](https://www.tensorplay.cn/learn/courses/autograd-custom-functions/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `01.4` | [完整训练循环：Dataset、Module、AdamW 与 Checkpoint](academy/first-training-loop.ipynb)<br/><sub>Complete Training Loop: Dataset, Module, AdamW & Checkpoints</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/first-training-loop.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ffirst-training-loop.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/first-training-loop/) · [EN](https://www.tensorplay.cn/learn/courses/first-training-loop/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `01.5` | [读懂四层解耦架构：从 Python 一路追到底层内核](academy/four-pillar-architecture.ipynb)<br/><sub>Four-Layer Architecture: Tracing Python Calls to Kernels</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/four-pillar-architecture.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ffour-pillar-architecture.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/four-pillar-architecture/) · [EN](https://www.tensorplay.cn/learn/courses/four-pillar-architecture/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |

### 02 · Stax Gen-3 编译器与算子底层进阶 / Stax Gen-3 Compiler & Kernel Internals

深入 GraphCore 捕获、PEP 523 零帧分发、AOT 最小割重计算、Triton / 持久协作巨核与自定义算子契约。  
*Master GraphCore capture, PEP 523 zero-frame dispatch, AOT min-cut rematerialization, Triton/persistent megakernels, and custom ops.*

> **学习路径页 / Track Overview**: [中文](https://www.tensorplay.cn/zh-CN/learn/paths/stax-compiler-kernels/) · [English](https://www.tensorplay.cn/learn/paths/stax-compiler-kernels/) · **硬件建议 / Hardware**: 前 3 课普通电脑即可运行；Triton / 巨核 / CUDA 性能实验需 NVIDIA 或 MetaX GPU

| 编号 | 课程 Notebook / Course | 一键云端打开 / Cloud Launch | 在线实训页 / Studio | 硬件与云端兼容 / Hardware & Tier |
| :--- | :--- | :---: | :---: | :--- |
| `02.1` | [tp.compile 上手：PEP 523 零帧分发、守卫与 Graph Break](academy/tp-compile-and-guards.ipynb)<br/><sub>tp.compile Essentials: PEP 523 Capture, Guards & Graph Breaks</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/tp-compile-and-guards.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ftp-compile-and-guards.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/tp-compile-and-guards/) · [EN](https://www.tensorplay.cn/learn/courses/tp-compile-and-guards/) | CPU / GPU 通用<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `02.2` | [AOT 自动微分、最小割重计算与 IR 降级](academy/aot-autograd-and-mincut.ipynb)<br/><sub>AOT Autograd, Min-Cut Rematerialization & IR Lowering</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/aot-autograd-and-mincut.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Faot-autograd-and-mincut.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/aot-autograd-and-mincut/) · [EN](https://www.tensorplay.cn/learn/courses/aot-autograd-and-mincut/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `02.3` | [算子融合调度、GPU / Triton 代码生成与动态形状](academy/fusion-and-triton-codegen.ipynb)<br/><sub>Fusion Scheduling, GPU/Triton Codegen & Dynamic Shapes</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/fusion-and-triton-codegen.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ffusion-and-triton-codegen.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/fusion-and-triton-codegen/) · [EN](https://www.tensorplay.cn/learn/courses/fusion-and-triton-codegen/) | NVIDIA / MetaX GPU<br/><sub>支持云端 CPU 回退 / Cloud CPU Fallback</sub> |
| `02.4` | [Stax Gen-3 持久协作巨核与编译后寄存器准入](academy/persistent-megakernels.ipynb)<br/><sub>Stax Gen-3 Persistent Cooperative Megakernels</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/persistent-megakernels.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fpersistent-megakernels.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/persistent-megakernels/) · [EN](https://www.tensorplay.cn/learn/courses/persistent-megakernels/) | NVIDIA / MetaX GPU<br/><sub>支持云端 CPU 回退 / Cloud CPU Fallback</sub> |
| `02.5` | [自定义算子全路径：custom_op、triton_op 与 C++ 扩展](academy/custom-ops-and-triton.ipynb)<br/><sub>Custom Operators End-to-End: custom_op, triton_op & C++ Extensions</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/custom-ops-and-triton.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fcustom-ops-and-triton.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/custom-ops-and-triton/) · [EN](https://www.tensorplay.cn/learn/courses/custom-ops-and-triton/) | CPU / GPU 通用<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `02.6` | [高性能 GPU 算子性能模型实战：以 fill_ 为例](academy/cuda-kernel-perf-model.ipynb)<br/><sub>GPU Kernel Performance Modeling: From fill_ to Roofline</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/cuda-kernel-perf-model.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fcuda-kernel-perf-model.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/cuda-kernel-perf-model/) · [EN](https://www.tensorplay.cn/learn/courses/cuda-kernel-perf-model/) | NVIDIA GPU<br/><sub>支持云端 CPU 回退 / Cloud CPU Fallback</sub> |

### 03 · 大模型训推与强化学习实战（Mega 生态） / LLM Training, Serving & Async RL (Mega Ecosystem)

一条龙实战现代大模型原语、megaTrain 5D 并行与 MoE、MegaInfer Day-0 与 VMM KV、megaRL 异步 GRPO。  
*End-to-end practice across LLM attention primitives, megaTrain 5D/MoE training, MegaInfer Day-0 VMM serving, and megaRL async GRPO.*

> **学习路径页 / Track Overview**: [中文](https://www.tensorplay.cn/zh-CN/learn/paths/mega-llm-train-infer-rl/) · [English](https://www.tensorplay.cn/learn/paths/mega-llm-train-infer-rl/) · **硬件建议 / Hardware**: 代码研读与轻量实验可在普通电脑完成；完整训推与异步 GRPO 实操建议 1–2× NVIDIA GPU

| 编号 | 课程 Notebook / Course | 一键云端打开 / Cloud Launch | 在线实训页 / Studio | 硬件与云端兼容 / Hardware & Tier |
| :--- | :--- | :---: | :---: | :--- |
| `03.1` | [现代大模型原语：RMSNorm、RoPE、GQA、MLA 与块稀疏注意力](academy/modern-llm-primitives.ipynb)<br/><sub>Modern LLM Primitives: RMSNorm, RoPE, GQA, MLA & Block-Sparse Attention</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/modern-llm-primitives.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmodern-llm-primitives.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/modern-llm-primitives/) · [EN](https://www.tensorplay.cn/learn/courses/modern-llm-primitives/) | CPU / GPU 通用<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `03.2` | [megaTrain 声明式预训练与 SFT：Token 打包与断点续跑](academy/megatrain-quickstart.ipynb)<br/><sub>megaTrain Declarative Pretraining & SFT: Token Packing & Checkpoints</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/megatrain-quickstart.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmegatrain-quickstart.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/megatrain-quickstart/) · [EN](https://www.tensorplay.cn/learn/courses/megatrain-quickstart/) | 单卡 GPU<br/><sub>支持云端 CPU 回退 / Cloud CPU Fallback</sub> |
| `03.3` | [5D 分布式并行与 MoE 训练优化（FSDP / TP / CP / EP）](academy/megatrain-5d-parallel-moe.ipynb)<br/><sub>5D Parallelism & MoE Training Optimization (FSDP / TP / CP / EP)</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/megatrain-5d-parallel-moe.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmegatrain-5d-parallel-moe.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/megatrain-5d-parallel-moe/) · [EN](https://www.tensorplay.cn/learn/courses/megatrain-5d-parallel-moe/) | 多卡 GPU<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |
| `03.4` | [MegaInfer 配置优先 Day-0 推理与 OpenAI / Anthropic 网关](academy/megainfer-day0-serving.ipynb)<br/><sub>MegaInfer Manifest-First Day-0 Serving & OpenAI / Anthropic Gateway</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/megainfer-day0-serving.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmegainfer-day0-serving.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/megainfer-day0-serving/) · [EN](https://www.tensorplay.cn/learn/courses/megainfer-day0-serving/) | 单/双卡 GPU<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |
| `03.5` | [VMM 虚拟显存分页与 Radix 前缀缓存深度解析](academy/megainfer-vmm-kv-cache.ipynb)<br/><sub>CUDA-Graph-Safe VMM Paged KV Cache & Radix Prefix Caching</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/megainfer-vmm-kv-cache.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmegainfer-vmm-kv-cache.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/megainfer-vmm-kv-cache/) · [EN](https://www.tensorplay.cn/learn/courses/megainfer-vmm-kv-cache/) | 专题精读 · CPU<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `03.6` | [megaRL 异步 GRPO 后训练：Rust 控制面与无副本增量同步](academy/megarl-async-grpo.ipynb)<br/><sub>megaRL Async GRPO Post-Training: Rust Control Plane & Delta Weight Sync</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/megarl-async-grpo.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmegarl-async-grpo.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/megarl-async-grpo/) · [EN](https://www.tensorplay.cn/learn/courses/megarl-async-grpo/) | 双卡 GPU<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |

### 04 · 国产异构算力与 C11 Stable ABI 实战 / Domestic Accelerators & C11 Stable ABI

吃透 128 位无锁分发器与 84 符号纯 C11 Stable ABI，实战 PrivateUse1 插件及 MetaX、昇腾、寒武纪、MUSA、GCU 接入。  
*Master 128-bit lock-free dispatch, the 84-symbol pure C11 Stable ABI, PrivateUse1 plugin development, and domestic accelerator deployment.*

> **学习路径页 / Track Overview**: [中文](https://www.tensorplay.cn/zh-CN/learn/paths/heterogeneous-c11-abi/) · [English](https://www.tensorplay.cn/learn/paths/heterogeneous-c11-abi/) · **硬件建议 / Hardware**: ABI 与 PrivateUse1 模拟实验可在普通电脑完成；真机验证需 MetaX / 昇腾 / 寒武纪 / MUSA / GCU

| 编号 | 课程 Notebook / Course | 一键云端打开 / Cloud Launch | 在线实训页 / Studio | 硬件与云端兼容 / Hardware & Tier |
| :--- | :--- | :---: | :---: | :--- |
| `04.1` | [128 位无锁分发器与 84 符号纯 C11 Stable ABI 架构](academy/dispatcher-and-c11-abi.ipynb)<br/><sub>128-Bit Lock-Free Dispatcher & 84-Symbol Pure C11 Stable ABI</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/dispatcher-and-c11-abi.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fdispatcher-and-c11-abi.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/dispatcher-and-c11-abi/) · [EN](https://www.tensorplay.cn/learn/courses/dispatcher-and-c11-abi/) | 普通电脑<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |
| `04.2` | [从零开发一个 PrivateUse1 树外硬件后端插件](academy/privateuse1-backend-dev.ipynb)<br/><sub>Build a PrivateUse1 Out-of-Tree Hardware Backend Plugin</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/privateuse1-backend-dev.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fprivateuse1-backend-dev.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/privateuse1-backend-dev/) · [EN](https://www.tensorplay.cn/learn/courses/privateuse1-backend-dev/) | 普通电脑 · 模拟环境<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |
| `04.3` | [沐曦 MetaX C550 实战：64 线程束巨核、批扩展与 27B 单卡落地](academy/metax-c550-practice.ipynb)<br/><sub>MetaX C550 Engineering: 64-Lane Megakernels, Batch Scaling & 27B Serving</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/metax-c550-practice.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmetax-c550-practice.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/metax-c550-practice/) · [EN](https://www.tensorplay.cn/learn/courses/metax-c550-practice/) | 国产算力 · MetaX C550<br/><sub>国产加速卡真机指南 / Domestic Silicon Guide</sub> |
| `04.4` | [华为昇腾 NPU（CANN）与寒武纪 MLU（CNNL）插件接入实战](academy/ascend-npu-and-mlu.ipynb)<br/><sub>Huawei Ascend NPU (CANN) & Cambricon MLU (CNNL) Plugin Guide</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/ascend-npu-and-mlu.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fascend-npu-and-mlu.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/ascend-npu-and-mlu/) · [EN](https://www.tensorplay.cn/learn/courses/ascend-npu-and-mlu/) | 国产算力 · 昇腾 NPU / 寒武纪 MLU<br/><sub>国产加速卡真机指南 / Domestic Silicon Guide</sub> |
| `04.5` | [摩尔线程 MUSA 与燧原 GCU 插件配置及跨硬件一致性校验](academy/musa-and-gcu-backends.ipynb)<br/><sub>Moore Threads MUSA & Enflame GCU Setup & Cross-Hardware Parity</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/musa-and-gcu-backends.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fmusa-and-gcu-backends.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/musa-and-gcu-backends/) · [EN](https://www.tensorplay.cn/learn/courses/musa-and-gcu-backends/) | 国产算力 · MUSA / GCU<br/><sub>国产加速卡真机指南 / Domestic Silicon Guide</sub> |

### 05 · 低比特量化与端侧 .play v2 部署实战 / Low-Bit Quantization & .play v2 Edge Deployment

覆盖 tensorplay.ao PTQ/QAT、W4A16/FP8/NVFP4 权重量化、Stax × TensorRT v0.4.0、零 Python .play v2 端侧与前沿领域套件。  
*Master tensorplay.ao PTQ/QAT, W4A16/FP8/NVFP4 quantization, Stax × TensorRT v0.4.0, zero-Python .play v2 edge binaries, and frontier suites.*

> **学习路径页 / Track Overview**: [中文](https://www.tensorplay.cn/zh-CN/learn/paths/quantization-edge-deploy/) · [English](https://www.tensorplay.cn/learn/paths/quantization-edge-deploy/) · **硬件建议 / Hardware**: PTQ/QAT、.play v2 与领域实验可在普通电脑运行；TensorRT / FP8 / NVFP4 需 NVIDIA GPU

| 编号 | 课程 Notebook / Course | 一键云端打开 / Cloud Launch | 在线实训页 / Studio | 硬件与云端兼容 / Hardware & Tier |
| :--- | :--- | :---: | :---: | :--- |
| `05.1` | [tensorplay.ao 量化三步法：动态量化、静态 PTQ 与 QAT](academy/ao-quantization-workflows.ipynb)<br/><sub>tensorplay.ao Quantization Workflows: Dynamic, Static PTQ & QAT</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/ao-quantization-workflows.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fao-quantization-workflows.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/ao-quantization-workflows/) · [EN](https://www.tensorplay.cn/learn/courses/ao-quantization-workflows/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `05.2` | [大模型低比特权重量化：AWQ INT4、FP8 与 Blackwell NVFP4](academy/w4a16-fp8-nvfp4-llm.ipynb)<br/><sub>LLM Low-Bit Weight Quantization: AWQ INT4, FP8 & Blackwell NVFP4</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/w4a16-fp8-nvfp4-llm.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fw4a16-fp8-nvfp4-llm.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/w4a16-fp8-nvfp4-llm/) · [EN](https://www.tensorplay.cn/learn/courses/w4a16-fp8-nvfp4-llm/) | NVIDIA GPU<br/><sub>支持云端 CPU 回退 / Cloud CPU Fallback</sub> |
| `05.3` | [Stax × TensorRT v0.4.0 混合编译与 RL 原地 Runner.refit](academy/tensorrt-v04-hybrid.ipynb)<br/><sub>Stax × TensorRT v0.4.0 Hybrid Co-Compilation & In-Place Runner.refit</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/tensorrt-v04-hybrid.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Ftensorrt-v04-hybrid.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/tensorrt-v04-hybrid/) · [EN](https://www.tensorplay.cn/learn/courses/tensorrt-v04-hybrid/) | NVIDIA GPU + TensorRT 10/11<br/><sub>含云端模拟 Notebook / Cloud Simulation Guide</sub> |
| `05.4` | [零 Python 端侧部署：.play v2 容器与 ARM64 NEON 推理](academy/play-v2-edge-deployment.ipynb)<br/><sub>Zero-Python Edge Deployment: .play v2 Archives & ARM64 NEON</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/play-v2-edge-deployment.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Fplay-v2-edge-deployment.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/play-v2-edge-deployment/) · [EN](https://www.tensorplay.cn/learn/courses/play-v2-edge-deployment/) | 端侧 CPU / ARM64 NEON<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |
| `05.5` | [延伸领域实验：可解释性 lumen、脉冲神经网络 SNN 与量子模拟](academy/lumen-and-frontier-suites.ipynb)<br/><sub>Frontier Domain Suites: lumen Interpretability, SNN & Quantum Simulation</sub> | [![Open in Colab](https://www.tensorplay.cn/assets/badges/open-in-colab.svg)](https://colab.research.google.com/github/ohtensorplay/notebooks/blob/main/academy/lumen-and-frontier-suites.ipynb) [![Open in ModelScope](https://www.tensorplay.cn/assets/badges/open-in-modelscope.svg)](https://modelscope.cn/notebook/share/import?url=https%3A%2F%2Fwww.tensorplay.cn%2Fnotebooks%2Flumen-and-frontier-suites.ipynb) | [中文](https://www.tensorplay.cn/zh-CN/learn/courses/lumen-and-frontier-suites/) · [EN](https://www.tensorplay.cn/learn/courses/lumen-and-frontier-suites/) | 普通电脑<br/><sub>云端 CPU 可直接运行 / Cloud CPU Ready</sub> |

---

## Community & Resources / 社区与延伸资源

- **TensorPlay Academy / 学院主页**: https://www.tensorplay.cn/learn/ ([中文](https://www.tensorplay.cn/zh-CN/learn/))
- **Documentation / 官方文档**: https://www.tensorplay.cn/docs/
- **Technical Whitepaper / 技术白皮书**: https://www.tensorplay.cn/whitepaper/
- **Community Forum / 社区论坛**: https://forum.tensorplay.org/

## License

Licensed under the [Apache License 2.0](LICENSE).
