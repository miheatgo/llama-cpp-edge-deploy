# Edge LLM Deployment: llama.cpp on RTX 4050 (6GB VRAM)

## 📖 项目简介
本项目旨在探索在边缘设备（Laptop with RTX 4050, 6GB VRAM）上进行大语言模型的极致部署与性能优化。
基于开源的 `llama.cpp` 源码，完成了从 C++ 源码编译、CUDA 硬件加速，到多并发 API 服务压测的全链路落地。

## 💻 硬件环境
- **GPU**: NVIDIA RTX 4050 Laptop (6GB VRAM)
- **CUDA Toolkit**: v12.6
- **系统**: Windows 10 / Visual Studio 2022 Build Tools
- **模型**: Qwen2-7B (4-bit 量化, 4.4GB GGUF格式)

## 🚀 核心工作流 (SOP)
1. 克服网络墙，拉取 `llama.cpp` 源码。
2. 解决 Windows 下 CUDA 工具集与 C++ 编译器绑定报错。
3. 使用 CMake 进行带 CUDA 加速的源码级编译。
4. 从 Ollama 的 blob 库中提取原始 `.gguf` 权重文件。
5. 使用 `llama-cli` 调参压榨单点性能极限。
6. 启动 `llama-server` 进行并发 API 压测。

## 📊 性能压测报告 (真实数据)

### 1. 算力与加速对比（单用户请求）
| 引擎/模式 | 读题速度 (Prompt) | 生成速度 (Generation) | 备注 |
| :--- | :--- | :--- | :--- |
| 纯 CPU 编译版 | 32.5 t/s | 11.6 t/s | 未开启 CUDA，全靠 CPU |
| **GPU 加速版 (极致调优)** | **607.9 t/s** | **39.2 t/s** | 使用 `-ngl 99` 全量加载至显存 |

### 2. 并发架构对比（3用户并发，生成长度 100 token）
| 推理引擎 | 调度机制 | 用户1耗时 | 用户2耗时 | 用户3耗时 | 平均速度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ollama (商业封装) | 静态批处理 (排队) | 13.71s | 19.50s | 7.91s | ~14.5 t/s (极度不均) |
| **llama-server (手搓底层)** | **连续批处理 (Continuous Batching)** | **3.75s** | **3.75s** | **3.75s** | **26.6 t/s (完美均衡)** |

### 3. 极限并发挑战（10用户并发，生成长度约 500 token）
| 推理引擎 | 调度机制 | 整体表现 | 单用户平均速度 | 系统总吞吐量 |
| :--- | :--- | :--- | :--- | :--- |
| Ollama | 静态排队 | 尾部用户超时(>112s) | 极度不均 | 低 |
| **llama-server** | **连续批处理** | **全部用户均在17s内完成** | **29.19 t/s** | **~291.9 t/s** |

## 🧠 底层优化思考 (Why it works?)
1. **`-ngl` 的威力**：将模型所有层强制塞入 GPU 显存，彻底消除了 CPU 与 GPU 之间的 PCIe 数据搬运瓶颈，读题速度暴涨 3 倍。
2. **连续批处理的降维打击**：相比于 Ollama 的排队机制，`llama-server` 的 `n_slots` 机制让 GPU 可以在多个用户的请求间来回穿插，极大地降低了长尾延迟。
3. ### 源码级原理解析 (Deep Dive into Source Code)
通过阅读 `llama.cpp` 源码的 `tools/server/server-context.cpp`，我找到了连续批处理（Continuous Batching）的核心实现：
- **槽位池化**：服务器通过 `std::vector<server_slot> slots` 管理并发用户的上下文，避免了频繁的内存申请与释放。
- **动态调度**：在 `pre_decode` 函数中，通过判断 `params.base.cont_batching`，调度器会遍历所有活跃的 slot，将不同用户最新生成的 token 拼装进同一个 `llama_batch` 中。
- **混合批次优化（Mixed Batch）**：源码中的 `use_mixed_batch()` 函数，允许将处于“读题（Prefill）”和“答题（Decode）”不同阶段的请求混合计算，进一步压榨了 GPU 的 Tensor Core 算力。

- ## 📉 模型量化实验 (Model Quantization)
在 6GB 边缘设备上，完成从 HuggingFace (FP16) 到 GGUF (INT4) 的全链路量化，并进行性能对比。

| 模型格式 | 文件大小 | Prompt 速度 | Generation 速度 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| BF16 (原版) | 942 MB | 110.3 t/s | 119.8 t/s | 基准线 |
| **Q4_0 (4-bit 量化)** | **330 MB** | **383.5 t/s** | **189.5 t/s** | 体积缩小 65%，速度提升 58% |
**结论**：量化不仅极大地缓解了端侧显存压力，更通过降低访存数据量，打破了 Memory-bound 瓶颈，实现了性能的全面超越。

## ⚡ Triton 算子融合实战 (Kernel Fusion with Triton)
在边缘设备上，针对 Transformer 中的 `Residual Add + LayerNorm` 手写了 Triton 融合算子，大幅降低了 HBM 访存带宽压力。

**性能对比 (在 1024x2048 矩阵上，运行 100 次)：**
- **PyTorch 原生多步实现**: 19.50 ms
- **手写 Triton 融合算子**: 4.63 ms
- **性能提升**: **4.21 倍** (精度误差 < 1e-6)


## ⚖️ 架构选型：原生部署 vs 全栈 Docker 容器化

在跑通单机原生与全栈 Docker 后，我进行了深度的性能压测与资源诊断，得出了以下真实工程结论：

| 部署架构 | 并发速度 (t/s) | 优点 | 缺点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **纯原生部署** | ~29.14 t/s | 极致性能，无中间层损耗 | 环境配置极其繁琐（踩坑极多），难以一键交付 | 内部研发、极限性能测试 |
| **全栈 Docker** | ~8.87 t/s | **一键启动、绝对隔离**、屏蔽底层环境差异 | 存在 WSL2 网络栈与 GPU 透传的性能折损 | 客户交付、SaaS 平台、生产环境 |

**💡 故障排查与优化分析：**
1. **资源诊断**：通过 `docker run python:3.9-slim` 诊断，发现 WSL2 默认限制资源（8GB RAM，未限制 CPU）。
2. **网络隔离排障**：遇到 `Network is unreachable`，通过 `docker-compose` 中的 `host.docker.internal:host-gateway` 打通容器与宿主通信。
3. **GPU 透传验证**：通过日志 `using device CUDA0 (NVIDIA GeForce RTX 4050)` 确认容器内成功调用物理显卡，性能折损主要源于虚拟化层网络转发与显存映射。

## 📊 容器化性能压测与底层调优 (Performance Tuning)

在实现全栈 Docker 容器化后，发现并发性能出现折损（~8.8 t/s）。通过底层排查与调优，成功实现性能反超：

| 阶段 | 部署方式 | 10并发速度 (t/s) | 表现与原因分析 |
| :--- | :--- | :--- | :--- |
| 阶段一 | 原生宿主机 (Windows) | ~29.1 t/s | 无虚拟化损耗，但环境配置痛苦 |
| 阶段二 | 全栈 Docker (默认) | ~8.8 t/s | WSL2 资源受限，网络栈开销大 |
| **阶段三** | **全栈 Docker (调优)** | **~46.0 t/s** | **配置 `.wslconfig` 解封 WSL 资源，配合短文本连续批处理，性能不降反升！** |

> **💡 架构思考**：容器化并不总是意味着性能妥协。通过合理分配虚拟机底层资源，并利用 `llama-server` 的 Continuous Batching 机制处理短请求，Docker 环境完全可以爆发出超越原生裸跑的吞吐极限。



## 📂 仓库文件
- `benchmark.py`: 基于 Python `requests` 的并发压测脚本（适配 OpenAI 标准 API）。
