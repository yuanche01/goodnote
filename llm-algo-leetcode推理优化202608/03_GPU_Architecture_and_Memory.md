# GPU Architecture and Memory｜GPU 物理架构与内存层级

原文链接：[03_GPU_Architecture_and_Memory.ipynb](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb)  

## 1. 核心主线

理解大模型的 GPU 性能，不能只看“峰值算力有多少 TFLOPS”，还要看数据能否及时送到计算单元：

```text
模型算子
  ↓
需要进行多少计算（FLOPs）？
  ↓
数据需要在 HBM、L2、SRAM 和寄存器之间搬运多少次？
  ↓
算术强度是否足够高？
  ├─ 高：更可能 Compute Bound（计算受限）
  └─ 低：更可能 Memory Bound（访存受限）
```

现代 GPU 的计算能力增长得非常快，但远端显存带宽没有同比增长。因此，大模型推理中的很多算子并不是“算不动”，而是“数据喂不饱计算单元”。

FlashAttention、算子融合和 Tiling 等优化都在解决同一个问题：**减少慢速内存访问，让数据尽量在靠近计算单元的高速存储中复用。**

---

## 2. NVIDIA GPU 架构演进

### 2.1 从 V100 到 Blackwell

| 架构 | 代表 GPU | 核心变化 | 对大模型的意义 |
| --- | --- | --- | --- |
| Volta（2017） | V100 | 首次引入 Tensor Core，支持 FP16 混合精度 MMA | GPU 开始用专用矩阵单元加速深度学习 |
| Ampere（2020） | A100 | TF32、BF16、更强 Tensor Core、HBM2e、更大 L2、结构化稀疏、MIG | 训练和推理吞吐、显存带宽与部署灵活性提升 |
| Hopper（2022） | H100 | FP8、Transformer Engine、TMA、Thread Block Cluster、HBM3 | 更适合 Transformer；计算精度和数据搬运得到硬件级优化 |
| Blackwell（2024） | B100/B200 | 第二代 Transformer Engine、FP4、第五代 NVLink | 进一步提高生成式 AI 推理吞吐和多卡扩展能力 |

原 Notebook 给出的代表性数量级：

- A100：FP16 Tensor Core 约 `312 TFLOPS`，HBM 带宽约 `1.5 TB/s`；
- H100：FP8 Tensor Core 约 `1,979 TFLOPS`，HBM3 带宽最高约 `3.35 TB/s`，NVLink 总双向带宽最高约 `900 GB/s`；
- Blackwell：NVLink 总双向带宽提升到约 `1.8 TB/s`，具体数值随产品和平台配置变化。

### 2.2 演进背后的三条路线

#### 路线一：更低的计算精度

```text
FP32 → TF32 / FP16 / BF16 → FP8 → FP4
```

位宽降低通常意味着：

- 同样的存储空间能容纳更多参数或激活；
- 从 HBM 搬运的数据字节数减少；
- Tensor Core 每周期能完成更多低精度运算；
- 但数值范围和精度更难控制，需要缩放、校准或混合精度策略。

Transformer Engine 的价值不仅是支持 FP8，还包括在适当阶段选择精度和缩放策略，在性能与数值稳定性之间取得平衡。

#### 路线二：更强的片上数据复用

L2、Shared Memory、异步拷贝和 TMA 的增强，都是为了让数据：

1. 从 HBM 搬进片上存储；
2. 在片上被重复使用多次；
3. 尽量少地写回 HBM。

#### 路线三：更快的多卡互连

当单卡放不下模型权重或 KV Cache 时，GPU 之间需要频繁进行 All-Reduce、All-Gather、Reduce-Scatter 等集合通信。NVLink 和 NVSwitch 的带宽、拓扑会直接影响分布式执行效率。

---

## 3. CUDA Core 与 Tensor Core

### 3.1 本质区别

CUDA Core 是较通用的运算单元，可执行加法、乘法、逻辑运算和地址计算等。简化来看，它可以执行标量 FMA：

$$
d=a\times b+c
$$

Tensor Core 是面向矩阵乘加设计的专用硬件，执行 MMA：

$$
D=A\times B+C
$$

它不是简单地“把一个标量乘加做得更快”，而是使用专用数据通路，批量完成小矩阵分块的乘加。实际指令形状会随 GPU 架构、数据类型和接口变化，不能把 `4 × 4` 当成所有代际固定不变的规格。

| 对比项 | CUDA Core | Tensor Core |
| --- | --- | --- |
| 计算粒度 | 标量或常规向量运算 | 矩阵块 MMA |
| 灵活性 | 高 | 主要针对矩阵乘加 |
| 常见精度 | FP32、INT32 等 | TF32、FP16、BF16、FP8、FP4 等 |
| 典型用途 | 通用计算、控制和辅助运算 | GEMM、卷积、Attention、MLP |
| 高吞吐条件 | 足够的线程并行 | 合适的矩阵形状、布局、对齐和数据类型 |

### 3.2 为什么 Transformer 适合 Tensor Core

Transformer 的主要计算都能归结为矩阵乘法：

- 线性投影：$XW_Q$、$XW_K$、$XW_V$；
- Attention：$QK^T$ 和 $PV$；
- MLP：上投影、门控投影和下投影；
- 训练中的梯度矩阵乘法。

这些 GEMM 规则、密集且高度并行，正好匹配 Tensor Core。

但使用半精度不等于一定能跑满 Tensor Core。矩阵太小、形状不合适、数据布局或对齐不理想，以及频繁启动小 Kernel，都会降低实际利用率。

---

## 4. GPU 内存层级

GPU 内存可以看成“越近越快、越快越小”的金字塔：

| 层级 | 位置与作用域 | 容量特征 | 速度特征 | 主要用途 |
| --- | --- | --- | --- | --- |
| Registers | 每个线程私有，位于 SM 内 | 最小 | 最快 | 操作数、中间变量和累加器 |
| Shared Memory / SRAM | Thread Block 共享，位于 SM 内 | 每个 SM 为几十到数百 KB 量级 | 很高 | 线程协作、Tile 缓存和数据复用 |
| L1 Cache | 靠近 SM | 较小 | 高 | 缓存局部访问；具体组织依架构而异 |
| L2 Cache | 所有 SM 共享 | 数十 MB 量级 | 低于局部片上存储 | 缓冲全局访问、跨 SM 复用 |
| HBM / Global Memory | GPU 芯片外的显存 | 数十至上百 GB | 容量大、带宽高，但相对片上存储慢 | 权重、激活、KV Cache、大张量 |
| Host Memory | CPU 内存 | 通常更大 | GPU 访问更慢 | 数据集、卸载内容、CPU-GPU 数据交换 |

### 4.1 Register Spilling

每个 SM 的寄存器总量有限。如果单个线程使用太多寄存器，可能导致：

1. 同一 SM 能同时驻留的线程块减少，Occupancy 下降；
2. 编译器把部分变量溢出到 Local Memory。

`Local Memory` 表示线程私有的地址空间，不表示它位于线程附近。其物理数据通常落在设备内存，并由缓存层级服务，访问成本远高于寄存器。

### 4.2 Shared Memory 的价值

Shared Memory 不是 HBM 的替代品，而是容量有限、由程序控制的高速“工作台”：

```text
HBM 中的大张量
    ↓ 每次搬一个 Tile
Shared Memory 中缓存
    ↓ 多个线程反复使用
Registers / Tensor Core 计算
    ↓
只把必要结果写回 HBM
```

优化重点不是把所有数据都塞进 SRAM，而是把高复用的局部块放进去。

### 4.3 带宽不等于延迟

原 Notebook 使用下式估算读取 1 KB 的时间：

$$
t=\frac{1024\ \text{Bytes}}{\text{Bandwidth}}
$$

在 `19 TB/s` 和 `1.5 TB/s` 下，理想传输时间分别约为 `0.054 ns` 和 `0.683 ns`。

这些只是满带宽连续传输条件下的**理论传输时间**，不是实际单次访问延迟。真实耗时还受到固定启动延迟、缓存命中、访问合并、Bank Conflict、排队与并发度影响。

---

## 5. Compute Bound 与 Memory Bound

### 5.1 算术强度

$$
\text{Arithmetic Intensity}=\frac{\text{FLOPs}}{\text{Bytes transferred}}
$$

- 算术强度高：每搬一个字节能做很多计算，更可能 **Compute Bound**；
- 算术强度低：搬很多数据却只做少量计算，更可能 **Memory Bound**。

Roofline 模型可写为：

$$
\text{Attainable Performance}
=\min(\text{Peak FLOPs},\ \text{Bandwidth}\times\text{Arithmetic Intensity})
$$

机器的平衡点为：

$$
\text{Ridge Point}=\frac{\text{Peak FLOPs}}{\text{Peak Bandwidth}}
$$

算术强度低于这个点时，性能更可能受带宽限制；高于它时，才更有机会受计算能力限制。

### 5.2 为什么 LLM 推理经常 Memory Bound

| 阶段 | 特点 | 常见瓶颈倾向 |
| --- | --- | --- |
| Prefill | 一次处理整段 Prompt，矩阵较大、并行度较高 | 更容易利用 Tensor Core；长序列 Attention 仍可能受 IO 限制 |
| Decode | 每步通常只生成一个 token，需要反复读取权重和 KV Cache | 小 Batch 下常为 Memory Bound |

Decode 阶段每生成一个 token 都要访问大量模型权重，但对每个权重执行的计算次数有限。若 Batch 很小，一次读取的权重不能服务很多 token，算术强度就较低。

常见优化包括：

- 增大 Batch，让一次权重读取服务更多请求；
- 权重量化和 KV Cache 量化，减少搬运字节数；
- 连续批处理，提高 GPU 利用率；
- 算子融合，减少中间结果写回 HBM；
- 优化 KV Cache 布局与分页管理；
- 使用 Tiling，让数据在 SRAM 和 Register 中复用。

---

## 6. 标准 Attention 的显存与访存问题

标准缩放点积 Attention：

$$
S=\frac{QK^T}{\sqrt d},\qquad
P=\operatorname{softmax}(S),\qquad
O=PV
$$

设 Batch Size 为 $B$，Head 数为 $H$，序列长度为 $N$，每个 Head 维度为 $D$，每个元素占 $s$ 字节：

$$
\text{QKV Bytes}=3BHNDs
$$

$$
\text{Attention Score Bytes}=BHN^2s
$$

$$
\text{Output Bytes}=BHNDs
$$

Score/Probability 矩阵包含 $N^2$ 项，序列长度翻倍，这部分空间会变成四倍。

### 6.1 数值示例

取 $B=1$、$H=32$、$D=128$、FP16/BF16 的 $s=2$ 字节：

| 序列长度 $N$ | Q/K/V | Score 矩阵（全部 Head） | 输出 | 合计 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 12 MiB | 16 MiB | 4 MiB | 32 MiB |
| 4,096 | 96 MiB | 1 GiB | 32 MiB | 1.125 GiB |
| 131,072 | 3 GiB | 1 TiB | 1 GiB | 约 1.004 TiB |

这还没有计入 Mask、Softmax 中间值、Dropout、反向传播保存内容和框架临时缓冲区。

> **原代码的简化点：** Notebook 使用 `attention_matrix_vram = seq_len * seq_len * dtype_bytes`，只计算了一张 $N\times N$ 矩阵，没有乘 `num_heads`。若 Q/K/V 使用全部 Head 的大小，严谨对比时 Score 矩阵也应乘 $H$；若有 Batch，还应乘 $B$。

---

## 7. FlashAttention 如何改变 IO 模式

### 7.1 朴素实现的问题

一种朴素实现会拆成多个 Kernel：

1. 计算 $S=QK^T$，把完整 $S$ 写入 HBM；
2. 从 HBM 读出 $S$，计算 Softmax，再把 $P$ 写回 HBM；
3. 从 HBM 读出 $P$ 和 $V$，计算输出 $O$。

完整的 $N\times N$ 中间矩阵在 HBM 中反复读写，即使 Tensor Core 很快，算子也可能被访存拖慢。

### 7.2 Tiling、Fusion 与 Online Softmax

FlashAttention 的核心步骤：

1. **Tiling**：把 $Q$、$K$、$V$ 切成能放进片上存储的小块；
2. **加载到 SRAM**：只搬入当前计算需要的 Tile；
3. **融合计算**：在片上完成局部 $QK^T$、Softmax 状态更新以及与 $V$ 的乘法；
4. **Online Softmax**：维护每行的运行最大值和归一化和，不保存完整 Score/Probability；
5. **写回最终结果**：只把必要输出和少量统计量写回 HBM。

若旧块状态为最大值 $m$、指数和 $l$，新块最大值为 $m_b$，则可合并为：

$$
m'=\max(m,m_b)
$$

$$
l'=e^{m-m'}l+\sum_j e^{x_j-m'}
$$

输出累加量使用相同缩放因子校正，因此无须一次看到整行，也能得到与标准 Softmax 等价的结果，允许存在浮点舍入差异。

### 7.3 Tile 的数量级

对 FP16 Score：

- 完整 `4096 × 4096` 矩阵：$4096^2\times2=32$ MiB（每个 Head）；
- 单个 `128 × 128` Tile：$128^2\times2=32$ KiB；
- 两者元素数之比为 `1024:1`。

这不表示总计算量减少 1024 倍，也不能直接当作端到端加速比。它说明局部块能够放入 SRAM，在片上完成计算，无须物化完整 Score 矩阵。

### 7.4 正确理解复杂度

- Attention 主要计算复杂度仍为 $O(N^2D)$；
- 不物化完整 $N^2$ 中间矩阵后，额外显存可由二次级降到线性级；
- HBM IO 的精确复杂度取决于 Tile、片上容量与算法版本，不能把所有 HBM 读写简单表述成严格的 $O(N)$。

> FlashAttention 没有消除 Attention 的二次计算，而是通过 IO-aware 的分块和融合，避免在 HBM 中保存并反复搬运完整的二次规模中间矩阵。

---

## 8. PCIe、NVLink 与 NVSwitch

| 对比项 | PCIe | NVLink |
| --- | --- | --- |
| 定位 | 通用外设互连 | NVIDIA 面向 GPU 的高速互连 |
| GPU-GPU 通信 | 可能经过 PCIe Switch，部分拓扑还可能绕经 CPU | 支持高带宽 GPU 直连 |
| 代表性总双向带宽 | PCIe 4.0 ×16 理论约 64 GB/s | A100 最高约 600 GB/s；H100 最高约 900 GB/s |
| 典型影响 | 多卡通信容易成为瓶颈 | 适合高频 All-Reduce、All-Gather 等通信 |

“双向带宽”通常是两个方向带宽之和。估算单方向传输时间时，要确认使用的是单向还是聚合带宽，并区分 `GB/s` 和 `Gb/s`。

NVLink 是 GPU 之间的高速链路，NVSwitch 提供交换结构，使多张 GPU 能形成高带宽、接近全互连的拓扑，对张量并行、专家并行和集合通信很重要。

但高速链路不会自动产生线性加速，实际效果还取决于：

- 并行策略和通信量；
- GPU/NVLink/PCIe 拓扑；
- NCCL 等通信库的算法选择；
- 通信能否与计算重叠；
- 消息大小和启动延迟；
- 是否存在更慢的跨节点链路。

### 8.1 传输时间估算

若数据单位为 `MB`、带宽单位为 `GB/s`，用十进制近似：

$$
t_{ms}\approx\frac{\text{payload}_{MB}}{\text{bandwidth}_{GB/s}}
$$

例如传输 `1024 MB`：

- 按 `64 GB/s`：约 `16 ms`；
- 按 `900 GB/s`：约 `1.14 ms`；
- 理论带宽比约 `14.1×`。

> **原代码的单位问题：** 函数参数名是 `pcie_gbps` / `nvlink_gbps`，但正文中的 `64` 和 `900` 实际表示 `GB/s`，公式又额外乘了 8。若带宽单位确为 `GB/s`，不应乘 8；只有使用 `Gb/s`（比特/秒）时才需要换算字节和比特。

---

## 9. 性能分析方法

面对一个慢算子，可以按以下顺序定位：

1. **确认阶段**：Prefill、Decode，还是训练的前向/反向？
2. **计算 FLOPs**：核心是 GEMM、Reduction，还是逐元素操作？
3. **估算字节数**：权重、激活、KV Cache 和中间结果读写多少字节？
4. **计算算术强度**：FLOPs/Bytes 是否低于硬件的 Ridge Point？
5. **查看实测指标**：Tensor Core 利用率、HBM 吞吐、L2 命中、SM Occupancy、Kernel Duration；
6. **判断瓶颈**：Compute、Memory、Launch、Synchronization 或 Communication Bound；
7. **选择优化方式**：
   - Compute Bound：低精度、Tensor Core、高效 GEMM、稀疏；
   - Memory Bound：融合、量化、Tiling、数据布局、缓存复用；
   - Launch Bound：合并小 Kernel、CUDA Graph；
   - Communication Bound：调整并行策略、通信重叠、拓扑和集合通信。

注意：**显存容量问题**和**显存带宽问题**是两个不同概念。前者决定模型能否装下，后者决定数据搬运是否足够快。

---

## 10. 常见误区

1. **GPU 标称 FLOPS 越高，所有模型都越快。**  
   错。若受 HBM、通信或 Kernel Launch 限制，新增算力可能闲置。

2. **HBM 已经有 TB/s 级带宽，不会成为瓶颈。**  
   错。计算峰值增长更快时，需要更高算术强度才能喂满计算单元。

3. **Shared Memory 很快，使用得越多越好。**  
   错。用量过大可能降低 Occupancy，还可能出现 Bank Conflict。它适合保存高复用 Tile。

4. **FlashAttention 降低了 Attention 的 $O(N^2)$ 计算复杂度。**  
   错。它主要降低 HBM IO 和中间张量显存，而非主要 FLOPs 的渐进复杂度。

5. **Local Memory 是位于 SM 附近的高速内存。**  
   错。Local 表示线程私有地址空间，不代表物理位置靠近线程。

6. **有 NVLink，多卡扩展就一定接近线性。**  
   错。并行策略、拓扑、通信库、消息粒度和计算通信重叠同样重要。

7. **数据量除以带宽就是访问延迟。**  
   错。它只是理想传输时间，真实延迟还有固定开销并受访问模式影响。

---

## 11. 面试与复习速记

### Tensor Core 为什么快？

Tensor Core 使用专用矩阵乘加数据通路，以较低精度批量执行 MMA，并用较高精度累加，特别适合 Transformer 中的大量 GEMM。

### 为什么 LLM 推理常常 Memory Bound？

特别是在小 Batch Decode 中，每生成一个 token 都要读取大量权重和 KV Cache，但对每个字节执行的计算有限，计算单元会等待数据。

### FlashAttention 优化了什么？

它通过分块、融合和 Online Softmax 在 SRAM 中完成局部 Attention，避免把完整 $N^2$ Score/Probability 矩阵写入并反复读取 HBM。

### PCIe 与 NVLink 有什么区别？

PCIe 是通用外设互连，NVLink 是面向 GPU-GPU 通信的高带宽互连；NVLink 更适合多卡训练和推理中的高频集合通信。

### 必记公式

$$
\text{Arithmetic Intensity}=\frac{\text{FLOPs}}{\text{Bytes}}
$$

$$
\text{Performance}\leq
\min(\text{Peak FLOPs},\ \text{Bandwidth}\times\text{Arithmetic Intensity})
$$

$$
\text{Attention Score Memory}=BHN^2s
$$

$$
\text{Transfer Time}=\frac{\text{Data Size}}{\text{Bandwidth}}
$$

## 12. 总结

1. GPU 通过 Tensor Core 和低精度不断提高矩阵计算吞吐。
2. GPU 内存越靠近计算单元越快，但容量越小，因此需要分块和复用。
3. LLM 推理经常受数据搬运限制，优化重点是提高算术强度并减少 HBM 流量。
4. FlashAttention 是典型的 IO-aware 算法：计算量没有消失，但数据移动方式发生了根本变化。
