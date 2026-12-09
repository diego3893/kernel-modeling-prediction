# TileSight：从第一性原理出发、以 tile 为中心的 GPU 分析式性能模型——从单核到集群

**Zhiwen Mo¹, Yu Cheng², Lei Wang², Zhengju Tang², Lei Xu³, Guoyu Li¹, Yuqi Dong², Lingxiao Ma⁴, Yuqing Xia⁴, Jilong Xue⁴, Fan Yang⁵, Luo Mai⁶, Zhi Yang², Wayne Luk¹, Hongxiang Fan¹**

¹帝国理工学院（Imperial College London），²北京大学，³上海交通大学，⁴Tile-AI，⁵微软研究院（Microsoft Research），⁶爱丁堡大学

> 原文：*TileSight: A First-Principles Tile-Centric Analytical GPU Performance Model from Cores to Clusters*，arXiv:2607.22432v1 [cs.DC]，2026 年 7 月 24 日。
>
> 【译者说明】文中图表编号、公式编号、算法编号与参考文献编号均与原文一致；参考文献条目保留英文原文；原文图表已按原位置嵌入。

---

## 目录

- 摘要
- 1 引言
- 2 背景与动机（2.1 GPU 性能建模；2.2 以 tile 为中心的程序的建模缺口）
- 3 层次化 tile 流水线模型（3.1 从工作负载到 tile 执行计划；3.2 tile 内；3.3 tile 间；3.4 流水线包络；3.5 经由 tile 复用距离的缓存流量；3.6 跨设备 tile；3.7 综合起来；3.8 可移植的硬件抽象）
- 4 实现
- 5 评估（5.1 实验设置；5.2 单算子预测精度；5.3 L2 缓存预测精度；5.4 分布式验证；5.5 vLLM 端到端解码；5.6 关键应用：诊断与代价模型）
- 6 相关工作
- 7 局限与未来工作
- 8 结论
- 参考文献

---

## 摘要

近期的 GPU 编程框架，如 Triton、TileLang 和 CUDA Tile，已经把 tile（瓦片）确立为一等语言原语，使得以 tile 为中心的编程成为编写高性能 GPU 内核的主流方式。然而，面向基于 tile 的程序的性能分析工具却没有同步跟上：程序员仍然只能借助粗粒度的 Roofline 上界、不透明的基于机器学习的预测器，或者事后的性能分析器，来推断自己的内核究竟是如何运行的。对于现代 AI 负载而言，这一鸿沟正变得愈发难以忍受——在这些负载中，内核融合与分布式推理都依赖于张量核（Tensor Core）、CUDA 核、缓存层次、存储流水线与 GPU 间网络的相互作用。我们以 TileSight 来弥合这一鸿沟。TileSight 是一个以 tile 为中心的性能建模工具，它把 tile 从一种*编程*原语提升为一种*分析*原语。在单个 GPU 核内，TileSight 对计算流水线与存储流水线的重叠进行建模；在同一芯片的多个核之间，TileSight 对缓存层次进行建模；在多块 GPU 之间，它对节点间通信进行建模。这三层共享同一套 tile 抽象：1）**tile 内层（intra-tile）**把每个 tile 的工作量表达为一个横跨网络、存储与计算流水线的资源向量；2）**tile 间层（inter-tile）**对有依赖、有顺序的 tile 动作进行调度，以暴露合法的重叠，并从 tile 复用距离推断多级缓存命中率；3）**跨设备层（cross-device）**把远程张量访问映射为放置（placement），并通过 α–β 阶段代价对其进行路由。在 A100、H200、B200 和 B6000 上的评测表明，TileSight 把单 GPU 内核时延的预测误差控制在合并后的 12.35% 平均绝对百分比误差（MAPE）以内，优于当前最先进的基线，并且在四种架构之间的可迁移性更好。在每一款 GPU 上，其 L2 缓存命中率预测值与实测值相差约一个百分点。在扩展到 32 块 GPU 的部署中，TileSight 在融合分布式内核上达到 16.18% 的加权 MAPE（wMAPE），在端到端 vLLM 推理服务上达到 13.52% 的 wMAPE。当被嵌入优化循环时，在我们报告的案例研究中，TileSight 选出的 tile 配置可与强劲的厂商基线和专家基线相竞争。TileSight 将在论文发表后开源。

---

## 1 引言

大语言模型（LLM）规模的持续扩张，不断把训练与推理系统推向硬件极限，这使得内核效率同时成为时延与成本的核心。为了榨取这部分性能，开发者越来越多地把多个 LLM 算子融合成大型 tile 程序，其瓶颈由分块（tiling）、数据搬移、流水线重叠以及波前调度（wavefront scheduling）共同决定。因此，我们需要准确而快速的白盒性能建模，以揭示性能边界并指导优化。

为了便于内核优化，GPU 编程社区已经汇聚到以 tile 为中心的编程这一共同范式上：Triton [44] 开创了 tile 级加载、存储与点积，这已成为 PyTorch 中自定义内核的事实标准；TileLang [10] 进一步在 tile 层面把数据流与调度解耦；NVIDIA 的 CUDA Tile [33]（CUDA 13.1，2025）被描述为约 20 年来最重要的 CUDA 进展 [15]，它正式把 tile 采纳为编程原语；而 CuteDSL [12] 则把 CUTLASS 的 tile 抽象暴露为 Python 领域特定语言（DSL）。其结果是，tile 已经成为现代 GPU 编程中的核心抽象。然而，**性能分析并没有跟上这一以 tile 为中心的抽象**：Triton 依赖在数千种配置上的黑盒自动调优 [44]；Roofline 模型 [48] 无法区分一次 L2 缓存缺失与一次共享内存 bank 冲突；基于机器学习的预测器 [17, 25] 需要针对每种架构重新训练，且本身是不透明的。像 Nsight Compute（NCU）这样的性能分析器以及基于剖析的工具 [18, 20] 都是事后的：它们会通过插桩和时钟调整扰动执行过程，而且其计数器报告并不能说明究竟是哪个 tile、哪种复用模式、哪个流水线阶段造成了观察到的瓶颈。表 1 总结了这种抽象层面的错配。随着以 tile 为中心的编程被越来越广泛地采用，我们迫切需要一种准确而高效的以 tile 为中心的性能模型，以便在不运行内核的前提下预测 tile 配置的改动会如何影响性能。

当我们考察一个分块内核主循环内部发生的事情时，对这种模型的需求就更加迫切。即便对于 GEMM，性能也取决于软件流水线深度、每 SM 上驻留的 tile 数以及加载与计算的重叠程度，而不仅仅取决于 FLOP 数和字节数。在融合内核中，问题更为尖锐：如图 1 所示，H100 上的 FlashAttention-3（FA-3）涉及十余种不同的操作，包括张量核上的两个 GEMM、CUDA 核上的归约与 softmax、以及特殊功能单元（SFU）上的特殊函数，并且存在细粒度的数据依赖。这些操作占用不同的硬件资源，因而有潜在的重叠可能，但重叠程度关键取决于它们的调度顺序与流水线深度。现有工具——包括 Roofline、性能分析器和自动调优器——在很大程度上对 tile 内部的这种调度结构是盲的。此外，这类复杂内核越来越多地需要在分布式环境中使用。例如，张量并行（TP）、专家并行（EP）和序列并行（SP）把工作负载划分到多块 GPU 上 [41]，从而引入了必须与计算重叠的集合通信。一个分布式内核的性能取决于全局 tile 网格如何划分、使用哪些通信原语、以及计算流水线与通信流水线如何交织。而目前这些决策都是凭直觉或者代价高昂的试错做出的。

![图 1](figs/fig1.png)

**图 1.** H100 上的 FlashAttention-3：(a) 跨越张量核、CUDA 核与 SFU 的 10 余种异构操作；(b) 它们的数据依赖 DAG；(c) 调度顺序如何决定计算流水线与存储流水线的重叠。

为应对这些挑战，我们观察到 tile 为 GPU 系统的性能建模提供了一种天然的一等抽象。这源自三条性质：

1. **确定性（Deterministic）**：给定一个 tile 配置（形状、流水线深度、内存布局），每个 tile 的资源用量就完全确定了，这使得我们无需仿真即可进行分析式建模。
2. **可组合性（Composable）**：tile 信息可以按层次组合。每个 tile 都携带自己的逐流水线资源分解（tile 内）；tile 之间通过依赖、并发发射和执行顺序相关联（tile 间）；而 tile 网格又通过放置扩展到跨设备（跨设备）。每一层都可以独立建模，然后再组合。
3. **可移植性（Portable）**：tile 抽象被各种 GPU 架构所采纳（本文中我们使用了 NVIDIA A100、H100、H200、B200、RTX PRO 6000 Blackwell（B6000）以及 AMD MI210），因为所有现代 GPU 都通过相似的层次化存储与计算结构来执行 tile 形状的工作负载。

基于这些洞见，我们提出了 **TileSight**，一个统一的、以 tile 为中心的分析式执行引擎。与把性能归因于单一瓶颈资源的 Roofline 模型不同，TileSight 以分析方式*模拟*一个 tile 执行计划如何在硬件上展开，从而刻画出决定真实内核性能的前导（prologue）、稳态重叠（steady-state overlap）与尾声（epilogue）结构。这一模拟用统一的基于 tile 的抽象组合了三个层次：

- **tile 内（Intra-tile）**：每个 tile 由一个操作、一个源/目的放置描述符以及一个足迹（footprint）来刻画；三者共同产生一个逐 tile 的资源向量，把工作量分解为在可独立调度的硬件流水线上（横跨网络、存储与计算）的时间。同一个放置描述符同时统一了融合（中间结果保留在寄存器或共享内存（SMEM）中）与跨设备搬移。
- **tile 间（Inter-tile）**：tile 之间通过生产者–消费者依赖、并发发射与执行顺序相关联。这些关系共同驱动了一次针对瓦片动作有向无环图（DAG）的拓扑序搜索，以在融合内核体内部挑选最佳的合法流水线重叠；同时也驱动了一次多级 tile 复用距离分析，配合基于随机距离的缓存建模（stochastic distance-based cache modeling, SDCM），从网格遍历过程中推导出隐式缓存命中率。
- **跨设备（Cross-device）**：跨设备执行是同一 tile 内抽象的一种放置情形——一个源或目的跨越设备的 tile，只是在其资源向量中多出一项 Net 条目，其值由底层远程张量访问经路由后的 α–β 代价算出，因此同一个包络框架依然适用。

关键在于，这三个层次是围绕共享的核心抽象协同设计的：作为逐流水线时间分解的 `HardwareUsage`、作为可组合调度单元的瓦片动作（tile action）、以及作为工作负载描述符的 `TileGrid`。总结而言，我们做出如下贡献：

**(1) 一个统一的、以 tile 为中心的分析式执行引擎**，它模拟 tile 执行计划如何在各硬件流水线上展开，包括逐 tile 的资源分解（tile 内）、依赖驱动的 DAG 排序与 tile 复用距离缓存建模（tile 间）、以及基于放置的跨设备 tile 访问——所有这些都在同一个框架下、共享同一套抽象（§3）。

**(2) tile 流水线重叠分析**，它既对规则的软件流水循环（例如 GEMM 的加载–计算重叠）建模，也对复杂的融合内核（例如 FlashAttention 与多头潜在注意力（MLA）解码）建模，把二者统一视为在受依赖约束的瓦片动作 DAG 上反复执行的 tile 流水线。通过结合流水线深度、驻留 tile 的交织以及合法的瓦片动作排序，TileSight 能够预测简单 Roofline 模型所忽略的前导、稳态与尾声代价（§3.4）。

**(3) tile 复用距离缓存建模**，它让缓存行为成为 tile 执行计划的自然结果，而不是一个独立的 trace 仿真问题。通过在 GPU 调度所处的同一粒度上推理复用，TileSight 使得快速、对调度敏感的多级缓存建模得以嵌入分析式性能模型内部，同时通过轻量近似与采样技术保持精度（§3.5）。

**(4) 通过 tile 放置实现的可组合分布式扩展**，其中跨设备执行是同一 tile 抽象的一种放置情形：远程张量访问由生产者–消费者放置关系推断出来，并被分解为逻辑交换的有序阶段；其经路由的 α–β 代价填入逐 tile 资源向量的网络条目，从而使跨设备搬移与本地计算通过同一个包络框架组合起来（§3.6）。

---

## 2 背景与动机

### 2.1 GPU 性能建模

现有的 GPU 性能工具可以归为三类。第一类是**学习型与混合型预测器** [25, 54]，它们针对每架构的 trace，拟合端到端运行时间或分析模型的残差，其论据是纯分析模型无法刻画现代 GPU 的交互复杂性；但二者都需要重新训练，而且可解释性有限。第二类是**分析模型** [35, 48, 55]，它们可移植、可解释，但通常把 GPU 执行坍缩为聚合的计算项与带宽项。第三类是**剖析与仿真工具** [3, 18, 20, 46]，它们能揭示执行之后的实测行为，却无法在重跑内核之前预测改变 tile 形状、流水线深度或 swizzle 后会得到什么性能。正如第 1 节所述，它们共同的局限是**抽象错配**：这些工具并不是在与现代 GPU 程序相同的 tile 粒度上对性能建模。特别地，在混合型预测器把这一复杂性交给学习组件的地方，TileSight 表明：一个第一性原理的、以 tile 为中心的模拟即可刻画它，同时保持完全的白盒特性。

### 2.2 以 tile 为中心的程序的建模缺口

缺失的抽象出现在三个层次上。**tile 内**：每个 tile 使用横跨计算、存储与网络的异构流水线，因此单一瓶颈标量会漏掉决定重叠的逐流水线结构（图 1）。**tile 间**：tile 依赖决定了融合体内合法的动作顺序，而整个网格上 tile 的执行顺序决定了缓存复用；在现代 GPU 上，一个扁平的带宽数字是不够的（图 2）。**跨设备**：被划分的 tile 网格通过通信流水线交换数据，这些流水线必须与计算重叠，而不是被当作独立的时间项相加。表 1 总结了现有工具是如何在一个或多个层次上缺失的。

![图 2](figs/fig2.png)

**图 2.** B200 与 B6000 上 L2 带宽随工作集大小的变化，揭示了多级缓存层次。B200（双 die）在约 22.5 TB/s 处暴露出一个 1.5 级（L1.5）/LRC 层级，并在约 83 MB 处有一个模糊的 L2 悬崖；B6000（单 die）则在约 130 MB 处呈现陡峭的悬崖。TileSight 使用这些扫描来标定每款 GPU 的有效缓存容量。

**表 1.** 与已有性能建模工具的比较。

| 特性 | Roofline [48] | NeuSight [25] | PipeWeave [54] | GenZ [6] | Vidur [3] | SimAI [46] | TileSight |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 无需内核剖析/训练¹ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ |
| 流水线感知² | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ |
| 缓存感知³ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| 显式融合程序⁴ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ | ✓ |
| 分布式⁵ | ✗ | ◐ | ◐ | ◐ | ✓ | ✓ | ✓ |
| 计算–通信重叠⁶ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ |
| 可解释⁷ | ✓ | ◐ | ◐ | ✓ | ✗ | ✗ | ✓ |

> ✓ 完全支持。◐ 部分支持。✗ 不支持。
>
> ¹**无需内核剖析/训练**：不需要内核执行 trace 或机器学习训练；TileSight 只使用一次性的每架构微基准（带宽/吞吐/时延扫描，约数分钟）。  
> ²**流水线感知**：tile 内 DAG 调度与计算–存储流水线重叠。  
> ³**缓存感知**：预测 L2/L1.5 命中率以及依赖调度的 tile 局部性效应。  
> ⁴**显式融合程序**：由用户描述的任意多算子 DAG 内核（例如 FA-3、MLA），不限于固定的受支持模式集合。  
> ⁵**分布式**：多 GPU 集合通信建模。  
> ⁶**计算–通信重叠**：融合的计算–通信内核（例如 AllGather+GEMM）。SimAI 接受用户指定的重叠率，但并不分析式地推导它们。  
> ⁷**可解释**：支持瓶颈诊断的白盒模型。  

---

## 3 层次化 tile 流水线模型

TileSight 把 tile 当作一等的建模单元，并采用“前导–稳态–尾声”的流水线包络，在程序的每一层递归地施加。一个 tile 携带 tile 内信息（操作、源/目的放置、足迹，以及它在每条可独立调度的硬件流水线上所占用的资源），并参与 tile 间关系（生产者–消费者依赖、并发发射，以及跨循环、tile 网格和波次的执行顺序）。因此，一个分块工作负载就是一个 **tile 执行计划**：一张带注了这两类信息的 tile 图。分布式执行共享同一套基于 tile 的抽象：一个源或目的跨越设备的 tile，只是在其资源向量中多出一项 Net 条目，同一个包络仍然适用。

### 3.1 从工作负载到 tile 执行计划

TileSight 的输入是一个高层工作负载，例如一个分块 GEMM、一个融合注意力内核、一个 all-gather 之后接 GEMM 的组合，或者跨 GPU 的专家混合（MoE）路由；该工作负载固定了张量及其放置，但把调度留作未指定。TileSight 把它提升为一个 tile 执行计划，从而显露出性能建模所需的、与调度相关的选择：tile 形状、循环与归约顺序、块 swizzle、软件流水线深度、每 SM 驻留块数、分布式划分以及集合通信实现方式。像 Triton 和 TileLang 这样的以 tile 为中心的 DSL 会直接暴露其中大部分信息；对于手写内核，同样的字段可从内核调度中人工提供。

该计划刻意回避线程级细节。它只保留 tile 程序员和分布式运行时真正会改动的那些选择，而这些选择恰恰会改变哪些 tile 进入流水线、它们占用什么资源、以及它们彼此如何依赖或并发执行。缓存流量、波次效应、通信阶段以及流水线重叠，随后都是*被推导出来*的，而不是被单独加进去的。

**表 2.** tile 执行计划按“所描述对象的性质”对字段分组：孤立地描述单个 tile（tile 内），或描述 tile 之间的关系（tile 间）。

| 字段 | 所属侧 | 在模型中的作用 |
|---|---|---|
| 张量访问 | 内 | 逐 tile 的足迹，以及一个放置描述符，记录张量 tile 在哪里被产生、以及驻留在哪里：寄存器、架构相关的张量内存（TMEM）、SMEM、本地缓存/DDR，或者某个 GPU 组上的分片/副本。复用维度馈入 tile 间缓存建模。 |
| 操作类型 | 内 | tile 所执行的动作：加载、存储、张量核或 CUDA 核矩阵乘、归约、指数、重缩放、远程传输，或者融合复合操作。 |
| 资源向量 | 内 | 逐 tile 在各可独立调度资源（张量核（TC）、CUDA 核、SFU、TMEM、SMEM、L1.5、L2、DDR、Net）上的时间；由操作、足迹、放置以及标定后的硬件速率推导得出。 |
| tile 网格 | 间 | 空间 tile 形状、发射顺序、swizzle、循环/归约深度以及分布式划分。决定 tile 执行顺序、波次以及每个设备的本地工作量。 |
| 生产者–消费者 DAG | 间 | 基于张量的产生与消费而建立的 tile 间边；与放置一起，固定了一次迭代内合法的顺序。 |
| 并发与深度 | 间 | 软件流水线级数、每 SM 的驻留块数，以及哪些 tile 可以一起发射。设定有效流水线深度。 |

### 3.2 tile 内：一个 tile 及其资源向量

一个 tile 由其**操作**（加载、存储、张量核或 CUDA 核矩阵乘、归约、指数、重缩放、远程传输，或融合复合操作）、其**足迹**（逐 tile 的字节数与 FLOP 数），以及其**源/目的放置描述符**来刻画；放置描述符记录了它的输入在哪里被产生、它的输出驻留在哪里——寄存器、架构相关的张量内存（TMEM）、共享内存暂存区、L1.5 或 L2 缓存、本地设备上的 DDR，或者某个 GPU 组上的分片或副本。放置是那个核心抽象：正是它让同一套 tile 内的表示既能描述融合，又能描述跨设备搬移——把一个中间输出标注为寄存器、TMEM 或 SMEM 作用域，就消除了对全局内存的存储（融合）；而把某个加载源标注为远程分片，就把这次加载变成了跨设备传输（分布）。

对每个 tile，TileSight 把这些属性转换为一个向量，其分量是在各可独立调度硬件资源上的时间：

$$
u(o) = \langle t_{\mathrm{TC}},\ t_{\mathrm{CUDA}},\ t_{\mathrm{SFU}},\ t_{\mathrm{TMEM}},\ t_{\mathrm{SMEM}},\ t_{\mathrm{L1.5}},\ t_{\mathrm{L2}},\ t_{\mathrm{DDR}},\ t_{\mathrm{Net}} \rangle , \tag{1}
$$

该向量由 tile 的操作、足迹、源/目的放置以及一次性微基准标定得到的速率计算而来。一个纯张量核矩阵乘 tile 只会填充 TC 条目；一个 Blackwell 注意力 tile 还会为 softmax 和修正（correction）的加载/存储显式计入 TMEM 流量；一个来自 DDR 的加载 tile 会填充 DDR 条目（如果这次访问命中缓存，则还会填充 L1.5/L2）；一个远程加载 tile 会填充 Net 条目。这个向量比 Roofline 标量更具表达力，因为位于不同流水线上的 tile 可以重叠，而争用同一流水线的 tile 会串行化，并且远程搬移通过同一套机制与本地计算组合。$u(o)$ 中有两个条目并不是由孤立的 tile 所固定的：一个存储 tile 的 L1.5/L2/DDR 划分取决于它的访问是否命中缓存，这由 §3.5 中的 tile 复用距离推导；一个远程 tile 的 Net 条目取决于底层通信阶段经路由后的代价，这在 §3.6 中推导。算法 1 勾勒了所有组件如何接入主循环；后续各小节详述每个部分。

### 3.3 tile 间：依赖、并发与顺序

tile 之间通过三类 tile 间信息相连接。

1）**生产者–消费者依赖**固定了一次迭代内合法的顺序：在 FlashAttention 中，$Q/K$ 的加载先于 gemm1（$Q@K$），gemm1 先于 softmax，softmax 先于 gemm2（$P@V$）。与放置和依赖一起，它决定了哪些中间结果留在寄存器/TMEM/SMEM 中，哪些溢出到全局内存。

2）**并发发射**让互不相关的 tile 在资源向量不冲突时一起运行，例如在计算当前块的同时加载下一个 $K$ 块，或者在同一个 $K$ 切片上同时发射 GEMM 的 A、B 加载。同一组 tile 可以用多种合法方式排序，从而在共享流水线上产生不同的重叠。

3）**跨循环迭代与 tile 网格的执行顺序**决定了哪些加载会发现其数据已经驻留在缓存中：行面板（row-panel）遍历为相邻的 $M$ 行保留了 B tile 的复用，块 swizzle 重排了这一序列，而持久化块调度把 tile 钉在固定的 SM 上。这三部分恰恰就是流水线包络所需的输入。

![图 3](figs/fig3.png)

**图 3.** TileSight 在 all-gather–GEMM（AG-GEMM）上的设计总览。(a) 一个工作负载仅由算子与张量放置来描述（$X$ 在 $N$ 块 GPU 上按列分片）。(b) TileSight 把它提升为一个 tile 调度，其 DAG 跨越存储层次 $L_0$–$L_4$。(c) 单一硬件抽象把寄存器、SMEM、L2、HBM 以及 GPU 间互连暴露为一个 5 级层次。(d) tile 内资源向量与 tile 间 DAG/并发分析共同馈入一个递归的前导–稳态–尾声包络。(e) 引擎把该包络渲染为时间线：软件流水的加载与计算重叠，AllGather 由放置关系在 Net 通道上推断得出。(f) 一份逐 tile 的性能报告，包含时延、利用率、缓存命中率和重叠率。

**算法 1：层次化 tile 流水线评估**

```text
输入 : 瓦片执行计划 P，硬件规格 H，可选的分布式映射 Π
输出 : 预测时延 T 与逐资源利用率
 1  G ← 由 P 得到的 tile 网格、发射顺序与 swizzle
 2  A ← 由 P 得到的张量访问、复用维度与放置描述符
 3  D ← 由 P 得到的瓦片动作 DAG
 4  S ← 由 P 得到的软件流水线参数
 5  if Π 非空 then
 6      G, A, D ← PartitionTilePlan(G, A, D, Π)      // 单设备即“仅本地”情形
 7      O_net ← InferRemoteTensorAccesses(G, A, D, Π)
 8      N ← 由 H 得到的网络拓扑与标定后的 α、β 参数
 9      foreach 远程张量访问序列 c ∈ O_net do
10          K_c ← DecomposeIntoStages(c)             // 例如 ring 的步或树的层级
11          foreach 阶段 k ∈ K_c do
12              E_k ← LogicalExchanges(k)             // 元组 (src, dst, bytes)
13              R_k ← Route(E_k, N)
14              T_k, U_k ← AlphaBetaStageTime(R_k, N)
15          在 D 中用 Σ_k T_k 标注对应传输 tile 的 Net 分量
16  C ← CacheTraffic(G, A, H)
17  用 C 中的 L1.5/L2/DDR 条目标注 D 中的存储 tile
18  p ← ResidentTilesPerSM(P, H)
19  d ← S.stages × p − 1
20  E_tile ← PipelineEnvelope(D, d, H, 活动 SM)
21  T, U ← WaveAggregate(G, E_tile, H)
22  return T, U
```

### 3.4 流水线包络：前导–稳态–尾声

给定一组携带资源向量与 tile 间关系的 tile，TileSight 把执行当作一条流水线来评估。对于一个具有 $N$ 次逻辑迭代、有效深度为 $d$ 的重复单元：

$$
T = T_{\mathrm{pro}} + \max(N-d,\ 0)\,T_{\mathrm{steady}} + T_{\mathrm{epi}}, \tag{2}
$$

其中 $T_{\mathrm{pro}}$ 是填充代价，$T_{\mathrm{steady}}$ 是每个重复单元在重叠之后的代价，$T_{\mathrm{epi}}$ 是排空代价。同一个包络在 tile 执行计划的每一层递归适用：外层包络（跨越 tile 块波次）的稳态体本身可以是一条流水线（跨越 $K$ 循环），而它的稳态体又可以是对内层动作序列的流水线。有效深度把显式的软件流水线级数与驻留 tile 的交织结合起来：

$$
d = \mathrm{stages} \times \mathrm{resident\_tiles\_per\_SM} - 1. \tag{3}
$$

因此，“每 SM 两个块”的调度并不是一个特例：它加深了流水线，因为当一个驻留 tile 块在等待内存时，SM 可以发射另一个驻留 tile 块的工作。

**稳态重叠。** 一个 tile 序列的稳态代价取决于选择了哪一种合法顺序，因为使用式 1 中同一硬件维度的 tile 会在该维度上累加，而相互独立的维度则重叠：

$$
T_{\mathrm{steady}}(\sigma) = \max_{r} \sum_{o \in \sigma} u_r(o), \tag{4}
$$

并受 DAG 中所有数据依赖边的约束。被选中的稳态就是最佳的合法顺序：

$$
T_{\mathrm{steady}} = \min_{\sigma \in \mathrm{Topo}(D)} T_{\mathrm{steady}}(\sigma). \tag{5}
$$

在实践中这是一次很小的搜索，因为真实融合内核的 DAG 受到很强的约束。对于 MLA 解码，11 个瓦片动作从 $11!$ 种无约束排列缩减到 132 种合法的拓扑序。该搜索并不是一次自动调优运行：它是在 tile 计划之上的一次分析式调度步骤，因此代价足够低，可以放在代价模型内部执行。

**边界代价。** 前导与尾声由同一批资源向量计算，但重叠更少。对于一个加载–计算流水线，前导主要由填充流水线的存储 tile 构成，而尾声由剩余的计算和最后的存储构成。融合的 tile 体还会对其一侧或两侧边界施加归约或归一化。这种区分很重要，因为当循环次数很少、或者只启动了少数几个波次时，两个稳态瓶颈相同的调度可以有很不一样的端到端时间。

**驻留 tile 与波次。** 占用率改变的是重叠结构，而不仅仅是利用率。如果有 $p$ 个 tile 块驻留在同一个 SM 上，模型把它们视为同一条 tile 流水线的交织实例；驻留数量受共享内存、寄存器、warp 上限以及架构相关的每 SM 最大块数所限制。同一套波次分解也处理尾部效应：尾波可能只使用一部分 SM，而这些活跃 SM 会分到更大份额的共享 L2/DDR 带宽，因此包络会以尾波的活跃 SM 数重新计算。算法 2 展开了这一评估过程，递归遍历 tile 循环结构并枚举依赖合法的顺序。

**算法 2：递归的流水线包络评估**

```text
 1  Function OverlapAnalysis(P, H):
 2      p ← ResidentTilesPerSM(P, H)
 3      (n_full, n_tail) ← WaveDecompose(P.grid, H.SMs, p)
 4      (T_full, U_full) ← AnalyzeLoop(P.root, p, H.SMs)
 5      if n_tail > 0 then
 6          (T_tail, U_tail) ← AnalyzeLoop(P.root, p, n_tail)
 7      else
 8          T_tail ← 0, U_tail ← ∅
 9      return n_full·T_full + T_tail, MergeMetrics(U_full, U_tail)
10  Function AnalyzeLoop(node, stage, active_SMs):
11      groups ← GetSubNodes(node)
12      if node 是内层循环 then
13          s ← GetPipelineStage(node)
14          d ← s × stage − 1                      // 软件级数 × 驻留 tile 数
15          return ModelOverlap(groups, d, active_SMs)
16      metrics ← []
17      foreach g ∈ groups do
18          if g 是循环 then
19              metrics.append(AnalyzeLoop(g, stage, active_SMs))
20          else
21              metrics.append(ModelOverlap([g], stage − 1, active_SMs))
22      return MergeMetrics(metrics)
23  Function ModelOverlap(groups, d, active_SMs):
24      N ← groups 所代表的重复迭代次数
25      best ← ∞
26      foreach σ ∈ Topo(groups) do
27          u_σ ← 在顺序 σ 与 active_SMs 下的资源向量累加
28          T_pro, T_steady, T_epi ← 由 u_σ 得到的边界代价与稳态代价
29          T ← T_pro + max(N − d, 0)·T_steady + T_epi
30          if T < best then
31              best ← T
32      return best 及相应的利用率
```

### 3.5 经由 tile 复用距离的缓存流量

对于一个存储 tile，其 L1.5/L2/DDR 的划分并不是该 tile 孤立的属性：同一个加载 tile 坐标可能命中缓存，也可能穿透到 DDR，这取决于 swizzle、波次占用率，以及哪些相邻 tile 共享张量数据。在 GEMM 的 $M$ 轴 tile 之间保留 B tile 的复用可以把 DDR 流量减少约 4 倍，而块 swizzle 在我们用于说明动机的案例中把 L2 命中率从 35% 推高到 72%；现代 GPU 还进一步加入了中间层级的 L1.5/LRC（H200、B200），使得单一扁平带宽项不足以描述。

复用距离分析在缓存建模方面已有成熟基础 [4, 5, 9, 24, 30, 31]，但传统的形式是基于缓存行 trace 运算的，层次太低，无法放进分析式调度搜索中。TileSight 则把复用距离提升到 tile 执行计划层面：以符号化的 tile 顺序作为被分析的序列，以 tile 尺寸的张量块作为复用宇宙——据我们所知，这是第一个通过 tile 粒度的复用距离抽象，使对调度敏感的多级缓存建模在实践中可行的分析式 GPU 性能模型。

![图 4](figs/fig4.png)

**图 4.** tile 复用距离与缓存行复用距离的对比。左：传统的缓存行复用距离会追踪数万条缓存行条目，并在缓存行粒度上求精确的 SDCM。右：TileSight 把复用距离提升到 tile 尺寸的块上，施加高斯 SDCM 近似，并沿归约轴采样，既保留了调度敏感性，又让缓存建模变得轻量。

#### 3.5.1 张量访问与 tile 复用距离

TileSight 为与 tile 网格相关联的每个张量引入一个**张量访问**：逐 tile 足迹、放置描述符、重复访问次数，以及同一数据块在其中被复用的网格维度。复用维度 `reuse_dims` 使得一条规则可以覆盖多种算子：一个张量的复用键（reuse key）就是其 tile 坐标在非复用维度上的投影。对于 GEMM 网格 $(M_t, N_t)$，A 的 tile 在 $N_t$ 上复用，B 的 tile 在 $M_t$ 上复用。对于 MLA 解码，键值（KV）缓存 tile 在同一批次元素的不同注意力头上复用。对于卷积，权重和激活在批、输出通道和空间轴上有不同的复用维度。这既避免了算子特定的缓存公式，又保留了决定复用的调度信息。

**tile 复用距离** $D_T$ 是指，在对同一个张量块的两次连续访问之间，所访问到的不同 tile 尺寸数据块的个数。传统复用距离问的是两次访问之间插入了多少条缓存行或多少次内存事务；tile 复用距离问的是同一个问题，只是换成了 GPU 内核调度所暴露的单元。对 8 KB 的 tile 而非 128 字节的缓存行建模，把被追踪的条目数减少了 64 倍，与以 tile 为中心的调度所暴露的粒度相匹配，让块 swizzle 和遍历顺序直接对缓存模型可见，并且避免了对 trace 级缓存的仿真。

对于一个具有 `reuse_dims` 的张量，TileSight 由该 tile 的非复用坐标计算复用键：

$$
\mathrm{key}(x, R) = \mathrm{Linearize}\left(x_d \mid d \notin R\right), \tag{6}
$$

其中 $x$ 是 tile 坐标，$R$ 是复用维度的集合。对于 GEMM 的 A 矩阵，$R = \{N_t\}$，同一 M 行中的所有 tile 共享同一个 A 键；对于 B，同一 N 列中的所有 tile 共享同一个 B 键。具体的 tile 执行顺序——包括 swizzle 与行面板遍历——决定了这些键出现的顺序，从而决定了它们的复用距离。

#### 3.5.2 命中概率与快速求值

给定复用距离 $D_T$、相联度 $A$，以及以 tile 为单位度量的缓存容量 $B_T$，随机距离缓存模型（SDCM）估计一个类 LRU（最近最少使用）缓存的命中概率。精确的 SDCM 命中概率可以写成二项形式：

$$
P(h \mid D_T) = \sum_{a=0}^{A-1} \binom{D_T}{a} \left(\frac{A}{B_T}\right)^{a} \left(\frac{B_T - A}{B_T}\right)^{D_T - a}, \tag{7}
$$

其中 $A$ 是缓存相联度，$B_T$ 是以 tile 为单位度量的缓存容量。虽然精确，但对大 tile 网格中的每个张量键都计算这个二项形式是很昂贵的。

因此 TileSight 采用高斯近似来高效求值：

$$
P(h \mid D_T)_{\mathrm{approx}} = 1 - Q\!\left(\frac{|A - 1 - \mu|}{\sqrt{\sigma^2}}\right), \tag{8}
$$

其中

$$
\mu = D_T \cdot \frac{A}{B_T}, \qquad \sigma^2 = D_T \cdot \frac{A}{B_T} \cdot \left(1 - \frac{A}{B_T}\right). \tag{9}
$$

$Q(x)$ 表示标准正态分布的互补累积分布函数（CCDF）。为进一步降低开销，我们对累积分布函数 $\Phi(x)$ 采用 Zelen–Severo 近似 [1]：

$$
\Phi(x) \approx 1 - \left(a_1 t - a_2 t^2 + a_3 t^3\right)\frac{e^{-x^2/2}}{\sqrt{2\pi}}, \tag{10}
$$

其中 $t = (1 + 0.33267x)^{-1}$，$a_1, a_2, a_3$ 为常数。

**沿归约轴采样。** tile 执行计划会暴露归约轴（例如 GEMM 中的 $K$ 轴）。TileSight 在这一粒度上对复用事件采样，而不是重放每一次内层循环访问（一个 $K=8192$、$\mathrm{tile}_K=32$ 的 GEMM 可把检查次数减少 256 倍，精度损失可忽略）。结合 tile 级复用距离与高斯近似，这使缓存模型求值的开销降低约五个数量级，从而让缓存建模能够位于分析循环内部，而不是作为离线的 trace 分析。

#### 3.5.3 两级级联、swizzle 与波次

在具有中间 L1.5/LRC 层级的 GPU 上，TileSight 把 SDCM 作为级联来施加——每个物理 SM 组内的 L1.5、全局的 L2，以及承载残余缺失流量的 DDR；若没有这一设计，L1.5 的命中概率将恒为零，模型就退化为单次 L2 求值。块 swizzle、行面板、Z 序或持久化块调度，都只是喂给复用距离仿真的一串具体 tile 坐标序列。在一个波次内部，TileSight 会为硬件非确定性、顺序张量加载以及跨张量的缓存老化而对 $D_T$ 施加扰动，这些全部由 tile 执行计划与硬件分组推导而来，无需任何内核特定剖析。尾波只使用一部分 SM，因而获得更大份额的共享带宽，所以包络会针对尾部重新计算。由此得到的 L1.5/L2/DDR 字节数填入式 1 的对应条目，因此缓存行为改变的是流水线包络本身，而不仅仅是最终时延。

### 3.6 跨设备 tile

跨设备执行是同一 tile 内抽象的放置扩展：一个 tile 的源或目的可以指向另一块 GPU 上的分片或副本，其资源向量随之获得一个非零的 Net 条目。张量并行、专家并行、序列并行或数据并行的映射会同时划分 tile 网格及其张量 tile，产生 GPU 组上的放置描述符。划分之后，一个本地 tile 波次可能需要由另一台设备产生的张量 tile、一份被复制的激活，或者一个必须归约之后才能被后续 tile 消费的部分结果。TileSight 把这些视为**远程张量访问**：所需的集合通信或点对点传输直接由生产者–消费者的放置关系推断得出，每一次都成为一个新 tile，带有源/目的设备、字节量和 Net 资源用量。

**逻辑交换与拓扑。** 对每一个推断出的远程张量访问，TileSight 把所需的张量 tile 搬移分解为有序的阶段。一个阶段由若干逻辑的源–目的交换 $(s, d, b)$ 表示，其中 $s$ 是拥有或产生该张量 tile 的设备，$d$ 表示其 tile 波次消费该 tile 的设备，$b$ 表示由张量访问推导出的 tile 或分片的字节量。集合算法只是提供了不同的阶段分解方式：ring all-reduce 使用 reduce-scatter 与 all-gather 步骤，树形算法使用归约与广播层级，而不规则路由仍然保持点对点。这一表示是 tile 级的，而非分组级的（packet-level）：它保留了推理通信量所需的张量放置信息，同时把“哪条片上网络（NoC）或互连链路承载每一次交换”交给硬件拓扑决定。

**逐阶段的路由代价。** 在一个阶段中的交换被路由之后，TileSight 用一个 α–β 通信模型 [43] 估计该阶段的耗时；该模型把分解匹配为跳数时延与瓶颈链路串行化：

$$
T_k = \underbrace{\sum_{l \in P_{sd}} \alpha_l}_{\text{路由跳数时延}} + \underbrace{\max_{l \in L} \beta_l B_{l,k}}_{\text{瓶颈链路串行化}}, \tag{11}
$$

其中 $E_k$ 是阶段 $k$ 中的逻辑交换集合，$P_{sd}$ 是 $(s,d,b)$ 的物理路由，$B_{l,k}$ 是经链路 $l$ 路由的字节数，$\alpha_l, \beta_l$ 是链路 $l$ 标定后的启动时延与带宽倒数。一个推断出的通信序列的代价是其各阶段之和：$T_c = \sum_{k \in K_c} T_k$。对于具有重复相同阶段的算法（例如 ring 集合通信），TileSight 只评估一个阶段再乘以阶段数。结果进入式 1 的 Net 维度，因此跨设备搬移被表示为一项 tile 内资源需求，并与其他一切一样通过同一套稳态机制与本地计算重叠。

### 3.7 综合起来

各部分就位之后，算法 1 便恢复了完整含义：缓存分析（§3.5）依据 tile 间执行顺序填充 $u(o)$ 的 L1.5/L2/DDR 条目；远程张量访问（§3.6）依据经路由的 α–β 阶段代价填充 Net 条目；随后包络（§3.4）消费这些已完成的资源向量以及依赖/并发边（§3.3），并在嵌套循环、波次与网络阶段之间递归地施加。这些都不是事后的修正项——每一部分要么填充、要么消费那个同一条逐 tile 资源向量，而该向量自始至终流经包络。

### 3.8 可移植的硬件抽象

TileSight 只需要那些会影响 tile 执行计划及其放置描述符的参数。该抽象与张量放置层次相对应：本地放置映射到寄存器/TMEM/SMEM/缓存/DDR 资源，远程放置映射到一套标定过的、跨越 GPU 与节点的网络层次（表 3）。取值来自厂商规格说明以及轻量微基准，用于得到实际带宽、利用率的实际上限以及网络参数。

**表 3.** 硬件规格：本文评估的 GPU 架构的理论峰值（spec）/微基准标定值（meas.）。

| GPU | SM 数 | VEC FP32（T）<br>spec / meas. | TC FP16（T）<br>spec / meas. | SFU（T）<br>spec / meas. | L2（TB/s）<br>meas. | DDR（TB/s）<br>spec / meas. |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| A100 | 108 | 19.5 / 19.0 | 312 / 299 | 2.4 / 2.4 | 3.2 | 1.9 / 1.7 |
| H200* | 132 | 61.8 / 49.5 | 989 / 928 | 3.9 / 4.1 | 9.2 | 4.8 / 4.2 |
| B6000 | 188 | 117 / 88.6 | 468 / 433 | 7.3 / 6.7 | 7.6 | 1.8 / 1.4 |
| B200 | 148 | 74.5 / 57.7 | 2382 / 2185 | 4.7 / 4.5 | 20.5 | 8.0 / 7.0 |
| MI210 | 104 | 45.3 / 34.4 | 181 / 167 | 2.8 / 1.1 | 4.8 | 1.6 / 1.4 |

> 注：TileSight 的硬件抽象还包括缓存层次、架构相关的 TMEM 带宽、SMEM/占用率上限，以及跨 GPU 组的网络层次，此处为简明起见未列出。*H200 的最高时钟为 1980 MHz，默认时钟为 1830 MHz。

TileSight 不建模 warp 级的指令发射、编译器的寄存器分配、指令粒度上的硬件调度，也不建模分组级的网络效应。相反，它建模的是那些对调度可见、且由 tile 级程序员与分布式运行时所掌控的效应：tile 形状、张量放置、复用模式、swizzle 顺序、流水线深度、每 SM 驻留块数、分布式划分、集合算法以及拓扑感知路由。正是这一点使该模型既能在不同 GPU 世代之间可移植，又快到足以用在调度搜索内部。

---

## 4 实现

TileSight 以 Python 实现（约 6 千行），支持 NVIDIA 与 AMD GPU。用户以基于 tile 的程序来描述内核——可以从 Triton 或 TileLang 代码中提取，也可以针对非 DSL 内核手写——随后 TileSight 在不运行内核的情况下产出一份完整的性能分解。

**描述任意融合程序。** 为表示任意内核，TileSight 把每个 tile 内所执行的操作描述为一个瓦片动作 DAG（§3.1）。每个瓦片动作都注有 `HardwareUsage` 资源向量（§3.1）以及两个额外属性：(1) 动作之间显式的数据依赖；(2) 中间结果所驻留的暂存存储层级——寄存器堆、共享内存，或 Blackwell 上架构相关的张量内存（TMEM）。暂存标注决定了动作之间每次数据搬移所要计入的带宽层级，以及占用了多少片上容量，进而约束占用率。数据依赖在瓦片动作节点之间声明。TileSight 会自动枚举所有与这些依赖一致的有效拓扑序，并选择使 tile 时延最小的调度。

**软件流水线与占用率。** 对于流水化内核，用户提供流水线深度，它对应 Triton 中的 `num_stages` 或 TileLang 中显式的级数。给定内核资源用量（例如每个 tile 的共享内存与寄存器数量），TileSight 以资源受限的最小值计算每 SM 的驻留 tile 数。这决定了有效流水线深度与每 SM 的带宽分配。TileSight 分别对头波和尾波建模：尾波的活跃 SM 更少，因此每个 SM 分到更大份额的 L2 与 DDR 带宽，这一点会反映在逐 tile 的时延计算中。

**从单 GPU 到集群。** 在单 GPU 层面，整个 tile 网格在一块设备上调度。在节点层面，一个 `DistributedTileMap` 把网格划分到多块 GPU 上，一个 `NetworkHierarchy` 刻画节点内互连（包括 NVLink 或 PCIe）。TileSight 依据消息大小与设备数量选择集合算法，例如 ring、recursive-doubling、Rabenseifner。对于多节点集群，同一个 `NetworkHierarchy` 会扩展出节点间链路，例如 InfiniBand 或 NVLink Bridge。用户可以通过给出任意链路的逐跳带宽与时延来指定自定义拓扑。给定一个 `DistributedTileMap`，TileSight 从被划分的 tile 网格的生产者–消费者放置中推断所需的远程张量访问，把每一个分解为 $(s,d,b)$ 逻辑交换的有序阶段，并在 `NetworkHierarchy` 上施加 α–β 阶段代价，产生一个逐 tile 的 Net 资源时间；该时间与本地计算和存储一起流经同一条流水线包络。

**组合与标定。** 建模链自底向上运行：我们的缓存模型依据 tile 调度与复用距离计算 L1.5/L2/DDR 的流量占比。这些流量数据馈入逐 tile 的流水线重叠模型。波次模型把逐 tile 结果聚合为逐设备时间，而分布式模型加入通信并计算重叠。存储/TMEM 带宽、单位计算吞吐以及其他硬件参数，每种架构只需用小型微基准标定一次。这包括如图 2 所示的、针对工作集大小的带宽扫描，以及仅需数秒的短矩阵乘探针。

---

## 5 评估

为证明一个统一的 tile 级抽象可以在无需逐目标重新训练或剖析的情况下，对单算子时延、缓存行为、分布式内核以及端到端推理服务建模，我们在 A100、H200、B200、B6000、H200-NVL 以及 B200×32 系统上，从单 GPU 内核到多 GPU LLM 推理服务对 TileSight 进行评估。

我们首先在 §5.1 描述实验设置，包括硬件与框架配置、工作负载以及基线。随后在 §5.2 于单 GPU 算子上验证核心的 tile 级模型，接着在 §5.3 对持久化内核的 L2 缓存预测做更深入的分析。§5.4 与 §5.5 把评估扩展到分布式场景，涵盖集合通信/融合的计算–通信内核以及端到端 vLLM 推理服务。最后，§5.6 展示如何把 TileSight 用于性能诊断以及由代价模型引导的调度剪枝。

### 5.1 实验设置

**硬件与框架。** 为确保广泛的硬件覆盖，我们评估了 A100×1、H200-SXM×8、B200×8、一个通过 InfiniBand 连接的 B200×32 集群、B6000×2 以及 H200-NVL×8 系统，覆盖 SXM、PCIe、NVLink4/5 与多节点配置。在 Hopper 与 Ampere 机器上使用 CUDA 12.9，在 Blackwell 机器上使用 CUDA 13.1。我们还在 ROCm 6.2 上评估了 AMD MI210（CDNA2），以获得跨厂商覆盖。GEMM 测量在 NVIDIA GPU 上使用 `cutlass_profiler`，在 MI210 上使用 Composable Kernel（CK）；分布式内核使用 Parallel Kittens [40]；端到端推理服务使用 vLLM 0.19.0。

**工作负载。** 内核级实验覆盖 BF16/FP16 GEMM、持久化内核缓存扫描、集合通信以及融合的计算–通信内核。端到端 vLLM 实验包含 Qwen、Llama 与 DeepSeek 系列中的稠密模型与 MoE 模型，从单 GPU 推理服务一直到最多 32 块 GPU 上的张量并行、专家并行与数据并行推理服务。总体而言，我们评估了 703 个 GEMM 形状、4,680 个用于缓存建模的持久化内核案例，以及 166 个 vLLM 解码配置。

**基线。** 对于单算子预测，我们与 Roofline [48]、NeuSight [25]¹、PipeWeave [54] 以及 GenZ [6] 比较。NeuSight 在来自六款 PipeWeave GPU（包括 A100）的 BF16/FP16 GEMM 数据上训练。PipeWeave 数据集覆盖 A100 与 Hopper 级机器，因此 PipeWeave 在这些架构上并非零样本基线。对于分布式内核与端到端推理服务，我们与 PipeWeave 和 GenZ 比较。PipeWeave 的集合通信模型是一个逐 GPU 的随机森林，没有可配置的 α–β 或拓扑参数；在我们的目标中，A100 与 B6000（RTX PRO 6000 Blackwell）拥有原生的 PipeWeave 集合通信数据集，而 H200-NVL 与 B200 不受支持，于是我们使用其 H800 数据集作为最接近的可用替代。对于端到端推理服务，我们向 PipeWeave 提供了所需的厂商硬件规格。

> ¹ 原始的 NeuSight 只在 FP32 GEMM 上训练；为公平比较，我们用 PipeWeave 的 FP16 数据集重新训练了它。  

### 5.2 单算子预测精度

图 5 在 A100、B200、B6000 和 H200 上评估了 703 个 BF16/FP16 张量核 GEMM 形状，以 `cutlass_profiler` 测量值作为真值，并在过滤掉 stream-K 与单指令多线程（SIMT）回落路径之后进行。TileSight 达到 12.35% 的合并 MAPE，而 PipeWeave 为 21.97%、重新训练的 NeuSight 为 32.95%、Roofline 为 33.85%、GenZ 为 34.89%。在较新的 B200、B6000 与 H200 目标上，TileSight 表现最佳。NeuSight 在 A100 上略微领先，因为 A100 出现在其训练分布中，但这一优势并不能迁移到更新的 GPU 上，这说明了架构特定学习型预测器的过拟合风险。在 MI210 上，由于 CK 并未像 `cutlass_profiler` 那样提供显式的光栅化（沿 $M$/沿 $N$）或 swizzle 控制，TileSight 运行在其默认缓存模式下，但仍以 23.4% 的 MAPE 领先，优于 PipeWeave（25.5%）、NeuSight（26.4%）、Roofline（38.8%）与 GenZ（40.4%）。非 GEMM 的融合算子在下文的分布式与端到端工作负载中评估。

![图 5](figs/fig5.png)

**图 5.** 在 A100、B200、B6000、H200 与 MI210 上 GEMM 时延预测值与实测值的对比。每个点是一个 BF16/FP16 张量核 GEMM 形状；对角线表示完全准确的预测。

**表 4.** 在 H100 上 FlashAttention-3 建模与 NCU 的对比（Qwen 配置：batch 1，64 个头，head-dim 128）。NCU 为真值。

| | 时间 (ms) | L2 命中率 (%) | L2 利用率 (%) | SMEM (%) | TC (%) | SFU (%) |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| NCU | 5.58 | 96.50 | 38.66 | 51.14 | 74.78 | 38.58 |
| TileSight | 5.73 | 95.26 | 35.72 | 43.13 | 70.30 | 35.42 |

表 4 在一个融合的 FA-3 内核上把 TileSight 与 NCU 做了对比。最终模型把时延预测误差控制在 2.7% 以内，并且跟踪上了主要的资源利用率分量，为 tile 流水线模型在非 GEMM 融合执行上提供了一个简洁的合理性检查。

### 5.3 L2 缓存预测精度

图 6 在 4,680 个 GEMM 持久化内核案例上，把 tile 复用距离缓存建模与 NCU 做了对比。在由图 2 的带宽扫描标定有效缓存容量之后，L2 命中率的平均绝对误差在每款 GPU 上都保持在约一个百分点附近：A100 上为 1.46 个百分点，H200 上为 0.88 个百分点，B200 上为 1.05 个百分点，B6000 上为 0.78 个百分点。这些结果展示了 tile 复用距离缓存建模的有效性。

**SM 间执行偏斜的影响。** 复用距离模型假设各 tile 以均匀速率推进，但各个 SM 会失去同步、同时工作在不同的 $K$ 切片上，从而把并发访问的 tile 散布到 L2 之外；对于深 $K$ 的 GEMM，这会把实测命中率压到低于 TileSight 的锁步（lockstep）预测（例如 H200 上 $M=N=8192$、$K=28672$ 的 GEMM：预测 82%，实测 43%）。这类配置较为罕见，因此总体误差仍保持在一个百分点附近，但模型在该区间系统性偏乐观；我们将在 §7 再次讨论这一点。

![图 6](figs/fig6.png)

**图 6.** 在 4,680 个 GEMM 持久化内核案例上，TileSight 的 L2 命中率预测与 NCU 真值的对比。

### 5.4 分布式验证

图 7 与图 8 在 H200×8 与 B200×8 上验证了 304 个分布式案例：152 个纯集合通信与 152 个融合的计算–通信内核。TileSight 提取逻辑的源–目的交换，把它们路由到标定过的 NVLink 拓扑上，并用 §3.6 的 α–β 模型评估每个阶段。在纯集合通信上，TileSight 达到 12.22% 的 wMAPE，而 GenZ 为 20.82%，PipeWeave 在受支持的行上为 65.72%。PipeWeave 对这些集合通信没有原生的可配置 H200/B200 后端，会回落到一个 H800 随机森林模型，因此无法反映我们机器上 NVLink4/5 的带宽差异。对于 B200 上的 Ulysses Attention，其本地计算阶段使用与源实现对齐的 SM100 128×128 FA4 tile 流水线（含 TMEM 流量、packed 网格以及分段的 LPT 映射），并与四个 all-to-all 阶段组合。在两种基线都不受支持的融合内核上，TileSight 达到 14.83% 的 wMAPE。

![图 7](figs/fig7.png)

**图 7.** 在 H200×8 与 B200×8 上对 AllGather、AllReduce、ReduceScatter 与 All-to-All 的纯集合通信预测。

![图 8](figs/fig8.png)

**图 8.** 在 H200×8 与 B200×8 上的融合计算–通信内核预测（AllGather+GEMM、GEMM+ReduceScatter、Ulysses Attention）。

### 5.5 vLLM 端到端解码

图 9 与图 10 在 166 个健康配置上评估端到端 vLLM 解码吞吐，覆盖稠密、MoE、单节点与多节点推理服务。被评估的系统从 A100×1 与 B6000×2 一直到 B200×32 与 H200-NVL×8，同时锻炼了本地 tile 执行与经路由的分布式阶段。总体而言，TileSight 达到 13.52% 的 wMAPE，而带 B200 扩展的 PipeWeave 在 114/117 个稠密配置上达到 31.84% 的 wMAPE。PipeWeave 不支持 MoE。PipeWeave 对 A100 与 B6000 使用原生集合通信数据集，但对 H200-NVL 与 B200 回落到 H800。对于 B200，我们通过提供 B200 硬件规格、同时为其 GEMM 配置查找使用最接近的 H800 样本、并使用其 Hopper 计算器，来扩展 PipeWeave。该 B200 扩展对 19/22 个稠密配置产生了有效预测。在剩余三个大批次案例中，预填充阶段的 RMSNorm 序列长度超过了 PipeWeave 的 131K token MLP 训练上限。尽管 PipeWeave 用 sigmoid 把其学习到的利用率因子约束在 [0, 1] 内，这些超范围输入仍把它驱动到零，触发除零，从而无法对这些案例给出稳健的端到端预测。这凸显了基于机器学习的预测器在向未见案例外推时的稳健性局限。TileSight 达到 7.5–18.0% 的逐机器 wMAPE，在 MoE 配置上为 10.35% 的 wMAPE。

![图 9](figs/fig9.png)

**图 9.** 稠密 LLM、MoE 模型与多节点配置上的 vLLM 解码吞吐预测。稠密行覆盖 A100×1、B6000×2、B200×8 与 H200-NVL；MoE 行覆盖 B200×8、B200×32 与 H200-NVL×8。柱状图对比了实测 vLLM 每秒 token 数，以及在受支持处 TileSight 与 PipeWeave 的预测值。PipeWeave 不支持 MoE。

![图 10](figs/fig10.png)

**图 10.** 在所有健康配置上预测值与实测值的解码吞吐对比。TileSight：总体 13.52% wMAPE。PipeWeave：在受支持的稠密行上 31.84% wMAPE。

### 5.6 关键应用：诊断与代价模型

得益于其可解释性，TileSight 可以作为一种白盒优化辅助工具使用。图 11 显示，在 H100 与 MI210 上，TileSight 所选的 tile 配置在注意力、MLA、GEMM 以及反量化矩阵乘内核上可以匹配甚至超过强劲的厂商与专家基线。图 12 展示了把同一模型用作 TileLang 代价模型的效果：保留预测排名前 5% 的调度，可以剪掉 95% 的候选，而平均仍能达到穷举搜索最优性能的 99.66%。这在受支持较弱的目标上尤其有用——那里学习型或厂商调优的代价模型提供的指引很弱，而分析模型仍能给出高质量的调度候选。

这些诊断案例归属于四类反复出现的瓶颈：间接寻址、流水线重叠不足、L2 局部性差，以及架构相关的内存布局问题。在每一类中，TileSight 都把瓶颈映射到具体的 tile 级改动，例如地址展开（unrolling）、调整 tile 尺寸、提高驻留块占用率，或者修复共享内存/寄存器布局。表 5 总结了 TileSight 识别出间接寻址、流水线停顿与 L2 局部性瓶颈的诊断案例，带来了 1.07–8.97 倍的提升。

**表 5.** 经 TileSight 诊断的内核所获得的性能提升

| 内核 | 框架 | 设备 | 基线 | 问题 | 解决方案 | 优化后 | 加速比 |
|---|---|---|---|:--|:--|:--:|:--:|
| ReLU | Triton | MI210 | 1.40ms | 间接寻址 | 地址展开 | 1.10ms | 1.27× |
| Avg_Pool | Triton | MI210 | 0.20ms | 间接寻址 + 未重叠 | 地址展开 + 小 tile | 0.10ms | 2.00× |
| Avg_Pool | Torch | MI210 | 0.15ms | 未重叠 | 小 tile | 0.10ms | 1.50× |
| GEMM(M128) | CK | MI210 | 3.68ms | 未重叠 | 每 SM 多线程块 | 2.68ms | 1.37× |
| GEMM(K57344) | CK | MI210 | 55.63ms | 大 K 导致 L2 命中率问题 | 增大 tile_k（每个 CU 处理 1 TB） | 51.90ms | 1.07× |
| RMS_Norm | Torch.Compile | H100 | 0.21ms | 未重叠 | 每 SM 多线程块 | 0.18ms | 1.17× |
| MLA(kv8192, b128, h128) | Triton | MI210 | 66.38ms | 分块、内存分配、SMEM 冲突 | 寄存器分配、更大 tile、消除冲突 | 7.40ms | 8.97× |

![图 11](figs/fig11.png)

**图 11.** 当 TileSight 在 Triton 与 TileLang 中指导 tile 配置选择、替代穷举自动调优时，内核在 H100 与 MI210 上的性能。参考线为：多头注意力/分组查询注意力（MHA/GQA）用 FlashAttention-3，MLA 用 FlashMLA，矩阵乘用 cuBLAS/rocBLAS，反量化矩阵乘用厂商库。

![图 12](figs/fig12.png)

**图 12.** 把 TileSight 作为 TileLang 中的代价模型：剪掉 95% 的候选调度、仅保留预测排名前 5% 的调度，在 10 个源自 LLaMA 的 GEMM-FP16 工作负载上平均达到穷举搜索最优性能的 99.66%。

---

## 6 相关工作

**以 tile 为中心的编程框架。** Triton [44]、TileLang [10]、TileLink [56]、CUTLASS/CUTE [11]、CuteDSL [12]、ThunderKittens [38]、FractalTensor [28] 以及 NVIDIA 的 CUDA Tile [33] 已经把 GPU 编程推向以 tile 为中心的抽象。然而它们都没有附带一个以 tile 为中心的性能模型：Triton 依赖黑盒自动调优，TileLang 依赖启发式规则，而 tritonBLAS [42] 依赖 GEMM 特定的分析式选择。TileSight 作为这些框架的统一以 tile 为中心代价模型与诊断后端，填补了这一空白。

**性能建模与预测。** Roofline [48] 及其变体（例如 GenZ [6]，以及 [13, 29, 36, 52]）为 LLM 推理提供有用的一阶上界，但无法区分在相同 FLOP/字节数下调度不同的内核，也无法刻画诸如不同 tile 顺序下 L2 复用这类依赖调度的效应。Karami 等人 [21] 进一步指出，非 GEMM 算子可占推理时延的多达 74%，这对以 GEMM 为中心的假设构成挑战。数据流探索框架 [7, 16, 23, 35, 50, 55] 为空间加速器建模循环嵌套与数据复用，但它们依赖简化的硬件假设，限制了其在 GPU 上的适用性。混合型与基于机器学习的方法——PipeWeave [54]、NeuSight [25]、CDMPP [19]、TAO [34]、Omniwise [47]，以及其他工作 [17, 26]——通过学习模型预测运行时间（或端到端，或作为分析式估计之上的残差），通常相当准确，但只是黑盒，不会揭示某个内核为何慢。TileSight 的不同之处在于它是完全第一性原理的、不含任何学习组件，却匹配或超过了这些预测器的精度，同时提供调度感知、tile 粒度的诊断，把性能分解为可操作的组成部分。

**GPU 剖析与插桩。** 厂商剖析器（Nsight Compute [32]、OmniPerf [2]）只报告指标，却几乎不提供根因指引。KPerfIR [18] 与 Neutrino [20] 推进了基于编译器与探针的 GPU 插桩，而二进制级工具 [37, 53, 58, 59] 提供了低层可见性。所有这些都是事后的，需要实际执行，且无法预测未见的配置。TileSight 在执行之前预测性能，并把瓶颈映射到 tile 级的调度决策。

**分布式多 GPU 性能建模。** Vidur [3]、Lumos [27]、SimAI [46]、TokenSim [49]、Maya [51] 与 Echo [14] 使用基于剖析的内核估计器，在大规模上仿真分布式训练或推理；而 DistServe [57]、CrossPipe [8]、Sailor [39]、Metis [45] 与 RAPID-LLM [22] 以各种通信与调度模型优化并行策略。它们都把单 GPU 内核执行当作黑盒。TileSight 工作在互补的内核内层面，提供白盒的 tile 级代价估计，可以插入这些分布式仿真器；同时它自身的分布式扩展在同一套 tile 抽象下，把 tile 级预测与通信模型组合起来。

---

## 7 局限与未来工作

TileSight 面向规则的、以 tile 为结构、其运行时间由资源利用率主导的程序。它不建模数据相关的控制流、高度不规则的访存、指令级的编译器决策、未公开的 warp/协作线程阵列（CTA）调度，也不建模闭源运行时的行为。该硬件抽象以吞吐为核心。诸如小批量解码注意力这样受时延约束的场景，以及像 B200 上 SM 到 HBM 亲和性这样的多 die 效应，需要更细粒度的时延与拓扑参数。TileSight 还假设各 tile 在 SM 之间以均匀速率执行；而现实中各个 SM 会失去同步，这使得对大 $K$ 的 GEMM，L2 命中率预测略偏乐观（§5.3）。最后，尽管 TileSight 已在选定的 GEMM 工作负载上作为 TileLang 代价模型得到验证，但更广泛的编译器集成与非 GEMM 的调度搜索仍属未来工作。

---

## 8 结论

TileSight 表明，tile 这一已在 Triton、TileLang、CUDA Tile 与 CuteDSL 中通用的 GPU 编程单元，同样可以统一性能推理。通过对资源使用、依赖、缓存复用以及跨设备放置进行 tile 级建模，TileSight 能够在无需逐架构训练或剖析的情况下，准确预测从单个内核到多节点集群的性能。更广义的启示属于第一性原理式的：从一小组有物理依据的机制出发，让它们的组合去解释复杂的执行行为。对于规则的、以 tile 为结构的工作负载，这一途径可以给出准确、可解释且能跨架构迁移的预测。

---

## 参考文献

> 以下条目原样保留英文原文与编号（[1]–[59]），以便对照原文查证。

1. Milton Abramowitz and Irene A Stegun. 1965. *Handbook of mathematical functions: with formulas, graphs, and mathematical tables*. Vol. 55. Courier Corporation.
2. Advanced Micro Devices, Inc. 2025. Omniperf Documentation. https://rocm.docs.amd.com/projects/omniperf/en/docs-6.2.1/what-is-omniperf.html (Accessed: 2025-04-15).
3. Amey Agrawal, Nitin Kedia, Jayashree Mohan, Ashish Panwar, Nipun Kwatra, Bhargav S Gulavani, Ramachandran Ramjee, and Alexey Tumanov. 2024. Vidur: A large-scale simulation framework for llm inference. *Proceedings of Machine Learning and Systems* 6 (2024), 351–366.
4. Yehia Arafa, Abdel-Hameed Badawy, Gopinath Chennupati, Atanu Barai, Nandakishore Santhi, and Stephan Eidenbenz. 2020. Fast, accurate, and scalable memory modeling of GPGPUs using reuse profiles. In *Proceedings of the 34th ACM International Conference on Supercomputing*. 1–12.
5. Yehia Arafa, Gopinath Chennupati, Atanu Barai, Abdel-Hameed A Badawy, Nandakishore Santhi, and Stephan Eidenbenz. 2019. GPUs cache performance estimation using reuse distance analysis. In *2019 IEEE 38th International Performance Computing and Communications Conference (IPCCC)*. IEEE, 1–8.
6. Abhimanyu Bambhaniya, Ritik Raj, Geonhwa Jeong, Souvik Kundu, Sudarshan Srinivasan, Suvinay Subramanian, Midhilesh Elavazhagan, Madhu Kumar, and Tushar Krishna. 2024. Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models. *arXiv preprint* arXiv:2406.01698 (2024).
7. Jingwei Cai, Yuchen Wei, Zuotong Wu, Sen Peng, and Kaisheng Ma. 2023. Inter-layer scheduling space definition and exploration for tiled accelerators. In *Proceedings of the 50th Annual International Symposium on Computer Architecture*. 1–17.
8. Tiancheng Chen, Aleš Kubíček, Langwen Huang, and Torsten Hoefler. 2025. CrossPipe: Towards Optimal Pipeline Schedules for Cross-Datacenter Training. In *USENIX Annual Technical Conference*.
9. Thomas M. Conte, Mary Ann Hirsch, and W-MW Hwu. 1998. Combining trace sampling with single pass methods for efficient cache simulation. *IEEE Trans. Comput.* 47, 6 (1998), 714–720.
10. Tile-AI Contributors. 2025. TileLang: A Domain-Specific Language for High-Performance GPU/CPU Kernels. https://github.com/tile-ai/tilelang.
11. NVIDIA Corporation. 2024. CUTLASS: CUDA Templates for Linear Algebra Subroutines. https://github.com/NVIDIA/cutlass.
12. CUTLASS acce. NVIDIA CUTLASS. https://github.com/NVIDIA/cutlass.
13. Michael Davies, Neal Crago, Karthikeyan Sankaralingam, and Christos Kozyrakis. 2025. LIMINAL: Exploring The Frontiers of LLM Decode Performance. *arXiv preprint* arXiv:2507.14397 (2025).
14. Yicheng Feng, Yuetao Chen, Kaiwen Chen, Jingzong Li, Tianyuan Wu, Peng Cheng, Chuan Wu, Wei Wang, Tsung-Yi Ho, and Hong Xu. 2024. Echo: Simulating Distributed Training At Scale. *ArXiv* abs/2412.12487 (2024).
15. Futu News. 2026. NVIDIA launches CUDA 13.1 and CUDA Tile; Jensen Huang calls it the most significant advancement since CUDA's introduction ∼20 years ago. Online news brief. https://news.futunn.com/en/post/65885271/futu-morning-brief-the-most-critical-week-of-the-year (Accessed: 2026-05-19).
16. Mingyu Gao, Xuan Yang, Jing Pu, Mark Horowitz, and Christos Kozyrakis. 2019. Tangram: Optimized coarse-grained dataflow for scalable nn accelerators. In *Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems*. 807–820.
17. X Yu Geoffrey, Yubo Gao, Pavel Golikov, and Gennady Pekhimenko. 2021. Habitat: A Runtime-Based computational performance predictor for deep neural network training. In *2021 USENIX Annual Technical Conference (USENIX ATC 21)*. 503–521.
18. Yue Guan, Yuanwei Fang, Keren Zhou, Corbin Robeck, Manman Ren, Zhongkai Yu, Yufei Ding, and Adnan Aziz. 2025. KPerfIR: Towards an Open and Compiler-centric Ecosystem for GPU Kernel Performance Tooling on Modern AI Workloads. *arXiv preprint* arXiv:2505.21661 (2025).
19. Hanpeng Hu, Junwei Su, Juntao Zhao, Yanghua Peng, Yibo Zhu, Haibin Lin, and Chuan Wu. 2024. CDMPP: A device-model agnostic framework for latency prediction of tensor programs. In *Proceedings of the Nineteenth European Conference on Computer Systems*. 1054–1074.
20. Songlin Huang and Chenshu Wu. 2025. Neutrino: Fine-grained GPU Kernel Profiling via Programmable Probing. In *19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)*. 331–355.
21. Rachid Karami, Sheng-Chun Kao, and Hyoukjun Kwon. 2025. Understanding the Performance Horizon of the Latest ML Workloads with NonGEMM Workloads. In *2025 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*. IEEE, 1–14.
22. George Karfakis, Faraz Tahmasebi, Bin Chen, Lime Yao, Saptarshi Mitra, Tian Pan, Hyoukjun Kwon, and Puneet Gupta. 2025. RAPID-LLM: Resilience-Aware Performance analysis of Infrastructure for Distributed LLM Training and Inference. *ArXiv* abs/2512.19606 (2025).
23. Hyoukjun Kwon, Prasanth Chatarasi, Vivek Sarkar, Tushar Krishna, Michael Pellauer, and Angshuman Parashar. 2020. Maestro: A data-centric approach to understand reuse, performance, and hardware cost of dnn mappings. *IEEE Micro* 40, 3 (2020), 20–29.
24. Monica D Lam, Edward E Rothberg, and Michael E Wolf. 1991. The cache performance and optimizations of blocked algorithms. *ACM SIGOPS Operating Systems Review* 25, Special Issue (1991), 63–74.
25. Seonho Lee, Amar Phanishayee, and Divya Mahajan. 2025. Forecasting GPU Performance for Deep Learning Training and Inference. In *Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1*. 493–508.
26. Ying Li, Yifan Sun, and Adwait Jog. 2023. Path Forward Beyond Simulators: Fast and Accurate GPU Execution Time Prediction for DNN Workloads. In *Proceedings of the 56th Annual IEEE/ACM International Symposium on Microarchitecture*. 380–394.
27. Mingyu Liang, Hiwot Tadese Kassa, Wenyin Fu, Brian Coutinho, Louis Feng, and Christina Delimitrou. 2025. Lumos: Efficient Performance Modeling and Estimation for Large-scale LLM Training. *ArXiv* abs/2504.09307 (2025).
28. Siran Liu, Chengxiang Qi, Ying Cao, Chao Yang, Weifang Hu, Xuanhua Shi, Fan Yang, and Mao Yang. 2024. Uncovering nested data parallelism and data reuse in dnn computation with fractaltensor. In *Proceedings of the ACM SIGOPS 30th Symposium on Operating Systems Principles*. 160–177.
29. José Morgado, Leonel Sousa, and Aleksandar Ilic. 2024. CARM tool: cache-aware roofline model automatic benchmarking and application analysis. In *2024 IEEE International Symposium on Workload Characterization (IISWC)*. IEEE, 68–81.
30. Qingpeng Niu, James Dinan, Qingda Lu, and Ponnuswamy Sadayappan. 2012. PARDA: A fast parallel reuse distance analysis algorithm. In *2012 IEEE 26th International Parallel and Distributed Processing Symposium*. IEEE, 1284–1294.
31. Cedric Nugteren, Gert-Jan Van den Braak, Henk Corporaal, and Henri Bal. 2014. A detailed GPU cache model based on reuse distance theory. In *2014 IEEE 20th International Symposium on High Performance Computer Architecture (HPCA)*. IEEE, 37–48.
32. NVIDIA Corporation. 2025. NVIDIA Nsight Compute. https://developer.nvidia.com/nsight-compute (Accessed: 2025-04-15).
33. NVIDIA Corporation. 2026. CUDA Tile | NVIDIA Developer. https://developer.nvidia.com/cuda/tile (Accessed: 2026-04-13).
34. Santosh Pandey, Amir Yazdanbakhsh, and Hang Liu. 2024. Tao: rethinking DL-based microarchitecture simulation. *Proceedings of the ACM on Measurement and Analysis of Computing Systems* 8, 2 (2024), 1–25.
35. Angshuman Parashar, Priyanka Raina, Yakun Sophia Shao, Yu-Hsin Chen, Victor A Ying, Anurag Mukkara, Rangharajan Venkatesan, Brucek Khailany, Stephen W Keckler, and Joel Emer. 2019. Timeloop: A systematic approach to dnn accelerator evaluation. In *2019 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)*. IEEE, 304–315.
36. Rajeev Patwari, Ashish Sirasao, and Devleena Das. 2025. Forecasting LLM inference performance via hardware-agnostic analytical modeling. *arXiv preprint* arXiv:2508.00904 (2025).
37. Du Shen, Shuaiwen Leon Song, Ang Li, and Xu Liu. 2018. Cudaadvisor: Llvm-based runtime profiling for modern gpus. In *Proceedings of the 2018 International Symposium on Code Generation and Optimization*. 214–227.
38. Benjamin F Spector, Simran Arora, Aaryan Singhal, Daniel Y Fu, and Christopher Ré. 2024. ThunderKittens: Simple, Fast, and Adorable AI Kernels. *arXiv preprint* arXiv:2410.20399 (2024).
39. Foteini Strati, Zhendong Zhang, George Manos, Ixeia Sánchez Périz, Qinghao Hu, Tiancheng Chen, Berk Buzcu, Song Han, Pamela Delgado, and Ana Klimovic. 2025. Sailor: Automating distributed training over dynamic, heterogeneous, and geo-distributed clusters. In *Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles*. 204–220.
40. Stuart H Sul, Simran Arora, Benjamin F Spector, and Christopher Ré. 2025. ParallelKittens: Systematic and Practical Simplification of Multi-GPU AI Kernels. *arXiv preprint* arXiv:2511.13940 (2025).
41. Jonas Svedas, Hannah Watson, Nathan Laubeuf, Diksha Moolchandani, Abubakr Nada, Arjun Singh, Dwaipayan Biswas, James Myers, and Debjyoti Bhattacharjee. 2025. A survey of end-to-end modeling for distributed DNN training: Workloads, simulators, and TCO. *arXiv preprint* arXiv:2506.09275 (2025).
42. Ryan Swann, Muhammad Osama, Xiaohu Guo, Bryant Nelson, Lixun Zhang, Alex Brown, Yen Ong, Ali Yazdani, Sean Siddens, Ganesh Dasika, et al. 2025. tritonBLAS: Triton-based Analytical Approach for GEMM Kernel Parameter Selection. *arXiv preprint* arXiv:2512.04226 (2025).
43. Rajeev Thakur, Rolf Rabenseifner, and William Gropp. 2005. Optimization of collective communication operations in MPICH. *The International Journal of High Performance Computing Applications* 19, 1 (2005), 49–66.
44. Philippe Tillet, Hsiang-Tsung Kung, and David Cox. 2019. Triton: an intermediate language and compiler for tiled neural network computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages*. 10–19.
45. Taegeon Um, Byungsoo Oh, Minyoung Kang, Woo-Yeon Lee, Goeun Kim, Dongseob Kim, Youngtaek Kim, Mohd Muzzammil, and Myeongjae Jeon. 2024. Metis: Fast automatic distributed training on heterogeneous GPUs. In *2024 USENIX Annual Technical Conference (USENIX ATC 24)*. 563–578.
46. Xizheng Wang, Qingxu Li, Yichi Xu, Gang Lu, Dan Li, Li Chen, Heyang Zhou, Linkang Zheng, Sen Zhang, Yikai Zhu, Yang Liu, Pengcheng Zhang, Kun Qian, Kunling He, Jiaqi Gao, Ennan Zhai, Dennis Cai, and Binzhang Fu. 2025. SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision. In *Symposium on Networked Systems Design and Implementation*.
47. Zixian Wang, Cole Ramos, Muhammad A Awad, and Keith Lowery. 2025. Omniwise: Predicting GPU Kernels Performance with LLMs. *arXiv preprint* arXiv:2506.20886 (2025).
48. Samuel Williams, Andrew Waterman, and David Patterson. 2009. Roofline: an insightful visual performance model for multicore architectures. *Commun. ACM* 52, 4 (2009), 65–76.
49. Feiyang Wu, Zhuohang Bian, Guoyang Duan, Tianle Xu, Junchi Wu, Teng Ma, Yongqiang Yao, Ruihao Gong, and Youwei Zhuo. 2025. TokenSim: Enabling Hardware and Software Exploration for Large Language Model Inference Systems. In *Advanced Parallel Programming Technologies*.
50. Yannan Nellie Wu, Po-An Tsai, Angshuman Parashar, Vivienne Sze, and Joel S Emer. 2022. Sparseloop: An analytical approach to sparse tensor accelerator modeling. In *2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)*. IEEE, 1377–1395.
51. Srihas Yarlagadda, Amey Agrawal, Elton Pinto, Hakesh Darapaneni, Mitali Meratwal, Shivam Mittal, Pranavi Bajjuri, Srinivas Sridharan, and Alexey Tumanov. 2025. Maya: Optimizing Deep Learning Training Workloads using GPU Runtime Emulation. *arXiv preprint* arXiv:2503.20191 (2025).
52. Zhihang Yuan, Yuzhang Shang, Yang Zhou, Zhen Dong, Zhe Zhou, Chenhao Xue, Bingzhe Wu, Zhikai Li, Qingyi Gu, Yong Jae Lee, et al. 2024. LLM inference unveiled: Survey and roofline model insights. *arXiv preprint* arXiv:2402.16363 (2024).
53. Alberto Zeni, Emanuele Del Sozzo, Eleonora D'Arnese, Davide Conficconi, and Marco D Santambrogio. 2024. Starlight: A kernel optimizer for GPU processing. *J. Parallel and Distrib. Comput.* 187 (2024), 104832.
54. Kaixuan Zhang, Yunfan Cui, Shuhao Zhang, Chutong Ding, Shiyou Qian, Luping Wang, Jian Cao, Guangtao Xue, Cheng Huang, Guodong Yang, and Liping Zhang. 2026. PipeWeave: Synergizing Analytical and Learning Models for Unified GPU Performance Prediction. *arXiv preprint* (2026). https://arxiv.org/abs/2601.14910
55. Size Zheng, Siyuan Chen, Siyuan Gao, Liancheng Jia, Guangyu Sun, Runsheng Wang, and Yun Liang. 2023. TileFlow: A Framework for Modeling Fusion Dataflow via Tree-based Analysis. In *Proceedings of the 56th Annual IEEE/ACM International Symposium on Microarchitecture*. 1271–1288.
56. Size Zheng, Jin Fang, Xuegui Zheng, Qi Hou, Wenlei Bao, Ningxin Zheng, Ziheng Jiang, Dongyang Wang, Jianxi Ye, Haibin Lin, et al. 2025. Tilelink: Generating efficient compute-communication overlapping kernels using tile-centric primitives. *arXiv preprint* arXiv:2503.20313 (2025).
57. Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)*. 193–210.
58. Keren Zhou, Xiaozhu Meng, Ryuichi Sai, Dejan Grubisic, and John Mellor-Crummey. 2021. An automated tool for analysis and tuning of gpu-accelerated code in hpc applications. *IEEE Transactions on Parallel and Distributed Systems* 33, 4 (2021), 854–865.
59. Keren Zhou, Xiaozhu Meng, Ryuichi Sai, and John Mellor-Crummey. 2021. GPA: A GPU Performance Advisor Based on Instruction Sampling. In *2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)*. 115–125.
