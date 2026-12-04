# GLM-5.3-Flash、CUDA生态与分布式训练入门

> 适用对象：做过FlashAttention算子融合、初步了解Attention、C/C++强于Python、即将参与大模型训练的初学者。
>
> 资料核查日期：2026年10月27日。本周按10月27日周二至11月1日周日安排，每天约2–3小时，共12–18小时。时间不足时，优先完成各日标为“必须”的内容。
>
> 阅读目标：能看懂训练工程里的主要模块和配置，知道模型为什么这样算、显存为什么不够、多张GPU怎样协作，并能向导师说明自己的理解。这里的“掌握”不等于一周内独立复现320B模型训练。

## 1 先明确本周要学到什么

你已有的FlashAttention经验很有用：你已经接触过张量、访存、算子融合和GPU执行。现在要向上补齐模型结构和训练流程，再向外理解多卡通信与模型切分。

本周结束时，你应能独立回答四个问题：

1. GLM-5.3-Flash的整体数据流是什么？MoE、混合注意力和mHC各解决什么问题？
2. 一个Python训练脚本怎样调用到GPU上的计算和通信？CUDA生态里的主要组件分别在哪一层？
3. DeepSpeed怎样通过训练引擎与ZeRO管理训练状态？
4. Megatron怎样把一个大模型的计算分配给多张GPU？它与DeepSpeed是什么关系？

**内容边界：**只补充理解上述问题必需的PyTorch、训练状态和并行基础。不展开CNN/RNN课程、数据治理、强化学习算法、推理服务搭建或完整GLM训练配方。

### 1.1 文档里的三类内容

| 标记 | 含义 | 阅读时怎么用 |
|---|---|---|
| 公开事实 | 从官方模型卡、配置、源码或文档核实的内容 | 可用于介绍当前公开实现，注意版本和适用范围 |
| 教学示意 | 为理解机制而简化的公式、图、配置和小模型 | 不可当作GLM精确实现或官方训练方案 |
| 工程判断 | 根据计算、显存和通信机制给出的分析方法 | 用实际日志、profile和团队代码进一步验证 |

本文讨论的模型是**GLM-5.3-Flash**。不要把GLM-5、GLM-5.3或其他带Flash名称的模型配置混用。官方模型卡链接的GLM-5技术报告可以提供背景，但不能替代本型号的配置和实现。[官方模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash)

### 1.2 建议阅读顺序

第一次按第2章总图→第3章模型→第4章CUDA→第5章训练循环→第6章并行→第7章DeepSpeed→第8章Megatron阅读。第9章是本周执行安排，第10章用于自测，第11章是官方资料入口。

读到陌生缩写时，先看它操作的是**token、张量、层、专家还是训练状态**，再记名字。

## 2 用一张图串起全部内容

下面是教学用的职责图。DeepSpeed和Megatron是可能的训练组织方案，图中的位置不表示GLM官方使用了某一个方案。

```mermaid
flowchart TD
    A[文本或视觉输入] --> B[分词或视觉编码与特征对接]
    B --> C[GLM模型计算图：混合注意力、FFN或MoE、mHC]
    C --> D[PyTorch：张量、模块、自动求导]
    E[训练组织：DeepSpeed或Megatron等方案] --> C
    E --> F[进程组、模型切分、梯度同步、状态管理]
    D --> G[计算后端：cuBLAS、cuDNN、TE、自定义kernel等]
    F --> H[通信后端：NCCL等]
    G --> I[CUDA执行环境与驱动]
    H --> I
    I --> J[GPU计算、显存与互联硬件]
```

可以用你熟悉的C/C++工程作类比：模型描述计算任务，PyTorch负责组织张量操作并建立求导图，底层库提供经过优化的实现，训练框架处理多进程协作与状态管理。实际系统常有交叉和融合，不能把它理解成每次调用都严格逐层经过的流水线。

| 名称 | 主要回答的问题 | 本周要达到的程度 |
|---|---|---|
| GLM-5.3-Flash | 模型有哪些模块、数据怎样流动 | 能画结构图并解释关键设计 |
| CUDA及相关库 | 单卡计算怎样执行、怎样实现高效算子 | 能区分驱动、运行时、库、编译器和分析工具 |
| NCCL | GPU之间怎样交换、汇总数据 | 会解释常见collective及其训练用途 |
| DeepSpeed | 怎样组织训练并减少训练状态冗余 | 看懂engine调用与ZeRO配置 |
| Megatron-LM/Megatron Core | 怎样切分大模型、安排多卡计算 | 看懂DP、TP、PP、CP、EP及配置含义 |

后面各章会逐项给出上述职责的官方依据。

## 3 GLM-5.3-Flash：先看整体，再看关键模块

### 3.1 先记住这句话

**GLM-5.3-Flash是原生多模态MoE模型，公开说明为总参数320B、每token激活约18B，采用稀疏注意力与线性注意力混合的结构，并引入mHC。**其中B表示十亿。这几个标签分别涉及输入形式、参数使用方式、序列建模方式和层间连接方式。[官方介绍](https://z.ai/blog/glm-5.3-flash)、[官方模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash)

不要先背评测分数。对你后续参与训练来说，更有价值的是把模型的每个模块对应到张量、显存、计算和通信。

### 3.2 从公开配置确认结构

以下取自核查时的官方`config.json`，以文本主干为主；这些字段是公开checkpoint的结构信息，不是完整预训练配置。

| 项目 | 公开配置/说明 | 初学者的理解 |
|---|---|---|
| 顶层实现类 | `Glm5NextForConditionalGeneration` | 包含多模态输入处理与语言输出的顶层接口 |
| 模型类型 | `glm5_next` | 不要按其他GLM型号寻找同名实现 |
| 文本层数 | 45 | 指主干，不把MTP辅助层重复计入 |
| 文本隐藏维度 | 4096 | token表示的主干宽度 |
| 注意力分布 | 34层线性注意力、11层稀疏注意力 | 层与层之间并非同一种Attention |
| 层排列 | 先3层线性，再1层稀疏，重复后末尾再有1层线性 | 按0起始索引，稀疏层为3、7、…、43 |
| FFN分布 | 前3层dense，其余42层sparse/MoE | 不是所有层的FFN都是MoE |
| 路由专家数 | 288 | 每个MoE层的可选择专家数量 |
| 每token路由选择 | 8 | top-8，另外还有1个共享专家 |
| mHC | `mhc=true`、`hc_mult=4` | 有多路残差流连接结构 |
| MTP辅助层数 | 1 | 与额外的token预测任务有关 |
| 最大位置配置 | 1,048,576 | 不能据此推断全部预训练都使用该长度 |

来源：[官方配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)。其中`layer_types`与`mlp_layer_types`应分别阅读：前者指定注意力类型，后者指定FFN类型。

- 稀疏注意力：注意力计算只关注近处局部的token，而不是全局因果
- 线性注意力：序列计算复杂度是线性的，把历史信息归纳为一个状态进行读取，并用该状态参与当前query的计算
- mHC：多路残差流连接，添加约束
- MoE：混合专家，用不同专家网络处理数据，单个token只会激活少数网络进行运算，GLM采用top-8，每个token选取8个网络，加权计算结果

### 3.3 一次前向的大致路线

下面是结构阅读示意，省略精确的位置处理、归一化位置和mHC内部映射：

```text
文本 → tokenizer → token ID → token embedding ─────┐
                                                 ├→ 对齐后的序列表示
图像/视频 → 视觉编码 → 特征对接/插入 ────────────────┘
    → 45层文本主干
        每层：注意力模块 + FFN模块，由mHC组织层间信息流
        注意力：按层选择线性注意力或稀疏注意力
        FFN：前3层dense，之后为MoE
    → 最终表示处理 → LM head → 词表logits
    → 训练时与目标token计算loss
```

“多模态”意味着视觉输入会经过额外处理，转换为语言主干可以使用的表示。你本周只需认出视觉编码器、特征对接和文本主干之间的接口，不需要另外学习视觉模型训练课程。具体特征替换和序列拼接应沿顶层`forward`阅读。[Transformers模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py)

- tokenizer：分词，将语句划分为token，这一步得到的是一个ID
- embedding：根据上一步的ID，查向量矩阵，得到token向量

### 3.4 混合注意力与FlashAttention有什么关系

先回忆常规因果softmax注意力的教学公式：

\[
O=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}+M\right)V
\]

其中`M`屏蔽未来位置。标准dense Attention在长序列上存在大量token对之间的计算。

**FlashAttention主要优化这一类注意力的执行方式。**它通过分块、融合和减少HBM读写避免显式存储完整注意力矩阵；它本身不把标准dense注意力的所有token对计算改成线性数量。数学意义上的exact attention也允许浮点计算顺序带来的数值差异。[FlashAttention官方仓库](https://github.com/Dao-AILab/flash-attention)

GLM-5.3-Flash的混合注意力则涉及模型结构的选择：

| 机制 | 核心变化 | 你应关注的工程问题 |
|---|---|---|
| 线性注意力/KDA | 通过递归状态与门控等机制建模历史，而非逐项保留完整注意力关系 | 状态更新、chunk计算、反向传播与状态精度 |
| 稀疏注意力 | 选择部分历史位置参与主要注意力计算 | 索引选择、数据访问、稀疏kernel及长序列通信 |
| MLA | 对KV表示作潜在空间压缩 | 投影、表示维度、缓存和计算实现 |
| FlashAttention | 对支持的注意力形式优化执行 | 数据布局、tile、融合、访存和反向重计算 |

配置中的KDA层列表与稀疏层列表表明它交替使用不同机制；KDA的原始论文把它描述为带细粒度门控的线性注意力模块。**这里借KDA论文解释机制，不引用该论文模型的参数规模或提速比例来替代GLM结果。**[KDA原始论文](https://arxiv.org/abs/2510.26692)、[GLM配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)

一个帮助理解线性状态的**教学示意**是：

\[
S_t=\operatorname{Update}(S_{t-1},k_t,v_t,g_t),\qquad
o_t=\operatorname{Read}(S_t,q_t)
\]

`S_t`是历史状态，`g_t`表示更新控制。这个抽象式不等于GLM中KDA的完整方程。实际训练可以使用分块并行算法，并不必然像普通RNN一样逐token串行执行。线性层状态的特点也不能推出整个混合模型都没有随序列增长的缓存。

**与你已有经验的连接：**以前你问“怎样更高效地执行这一注意力公式”，现在还要问“这一层究竟采用哪一种注意力机制”。不能把普通FlashAttention kernel直接视为整个混合注意力主干的替代实现。

### 3.5 MoE：参数很多，为什么每次只激活一部分

普通dense FFN可以抽象为：每个token都使用同一套前馈网络。MoE则增加路由器，让不同token选择不同专家。

用简化公式表示：

\[
y(x)=E_{\mathrm{shared}}(x)+
\sum_{i\in\operatorname{TopK}(r(x))}w_i(x)E_i(x)
\]

`r(x)`产生路由分数，`E_i`是专家FFN，`w_i`是组合权重。这是功能示意，具体分数变换、权重归一化、缩放和共享专家细节要读实现；不要默认所有MoE都使用同一种softmax路由。GLM公开配置中路由打分字段为`sigmoid`。[GLM配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)

理解MoE必须分开看三件事：

1. **总参数量：**整个模型包含多少可训练权重，决定整体权重和训练状态的规模。
2. **激活参数量：**处理一个token时实际使用的参数规模，与该token的计算量相关；18B不是简单的`320B×8/288`，还有共享与非专家模块。
3. **专家所在位置：**专家若分布在不同GPU，需要先把token送过去，计算后再把结果送回来。

例如某个token被路由到8个专家，不表示整批数据只用这8个专家。不同token可以选择不同专家，整个batch可能覆盖很多甚至全部专家。因此不能仅凭18B激活参数估算全部训练显存。

MoE会带来新的训练问题：某些专家过忙、其他专家空闲；token交换占用网络；每个专家的token数量不同，使GEMM形状与效率变化。你后续读日志时，应寻找专家负载、token分布和dispatch/combine通信时间。框架提供哪些负载均衡与dispatcher选项，见[Megatron MoE文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)。

### 3.6 mHC：改变的是层间信息通路

普通残差连接可以写成`x_next=x+F(x)`。Hyper-Connections扩展为多路残差流，学习它们与计算模块之间的读入、写回和混合关系。mHC进一步约束其中的残差混合，目标是在扩大连接表达能力时改善深层传播的稳定性。[mHC原始论文](https://arxiv.org/abs/2512.24880)

本周只需理解它的层级：

- Attention负责跨token的信息建模。
- FFN/MoE负责token表示的非线性变换。
- mHC组织这些计算前后及层间的信息流。

这三者不能互相替代。读GLM代码时，也不能看到`hidden_size=4096`就断定所有中间张量都是`[B, S, 4096]`：mHC可能引入额外的流维度，MoE还会改变token排列。



- 单路变为多路，更加灵活的组织信息
- 添加约束，通过双随机矩阵进行混合（矩阵各行各列向量和为1，即混合之后的新向量各分量之和不变），类似加权求和，避免不控制导致的向量异常放大或者缩小
- e.g. ![image-20261111215524203](C:/Users/30130/AppData/Roaming/Typora/typora-user-images/image-20261111215524203.png)

### 3.7 MTP与训练资料的边界

MTP是Multi-Token Prediction，即增加对后续多个token的预测学习任务。训练中可作为额外监督；推理中相关预测模块可以用于辅助投机解码。公开配置存在1个MTP层，并不充分说明原始训练中所有损失权重、训练阶段和调用细节。[GLM配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)、[Megatron MTP文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/multi_token_prediction.html)

同理，公开权重、配置和推理实现不等于完整训练复现包。本文没有核实到本型号的完整原始训练代码、集群并行布局及全部超参数，因此后面的DeepSpeed与Megatron内容是训练工程入门，不宣称它们就是GLM-5.3-Flash的官方训练方案。

**本章检查：**不用看原文，画出文本/视觉输入、混合注意力、MoE、mHC和输出的关系；再解释为什么“Flash”这个模型名不能直接等同于FlashAttention算子。

## 4 当前CUDA相关生态：按职责理解

### 4.1 先拆开“CUDA”这个词

训练工程里说“CUDA出了问题”，可能涉及驱动、运行时、编译工具、数学库、自定义扩展或具体GPU架构。排查时先定位层级。

| 层级 | 组件 | 职责 | 你要会做什么 |
|---|---|---|---|
| 硬件 | SM、Tensor Core、HBM、共享内存、互联 | 执行指令、保存数据、传输数据 | 区分计算、访存、通信瓶颈 |
| 驱动 | NVIDIA Driver | 支持GPU设备与CUDA程序执行 | 看驱动信息和框架要求 |
| 执行接口 | CUDA Runtime/Driver API | 内存、stream、event、kernel启动等 | 理解异步执行和依赖 |
| 工具链 | CUDA Toolkit、`nvcc` | 编译CUDA C++并提供开发工具与库 | 知道何时需要本地编译工具 |

CUDA既是平台也是编程模型；官方编程指南也面向通过框架或DSL使用GPU的人。[CUDA编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/)

### 4.2 训练中常见的软件组件

| 组件 | 主要做什么 | 与你本周任务的关系 |
|---|---|---|
| cuBLAS/cuBLASLt | 优化矩阵运算，Lt提供更灵活的GEMM布局与融合接口 | Attention投影、FFN等大量依赖GEMM；[官方说明](https://developer.nvidia.com/cublas) |
| cuDNN | 深度学习计算原语，覆盖卷积、Attention、matmul、归一化等 | 不只服务CNN；知道它也可能是Attention后端；[官方说明](https://developer.nvidia.com/cuda/cuda-x-libraries/cudnn) |
| NCCL | GPU间collective和点对点通信 | 多卡梯度同步与张量交换的重要基础；[官方说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) |
| Transformer Engine，简称TE | Transformer计算与低精度训练支持 | 认识精度配方、缩放及硬件限制；[官方入口](https://nvidia.github.io/TransformerEngine/index.html) |
| CUTLASS/CuTe | 高性能线性代数的模板和DSL构件 | 适合以后衔接你的C++与kernel能力；本周只认定位；[官方仓库](https://github.com/NVIDIA/cutlass) |
| Triton | 面向GPU自定义计算的语言和编译器 | Python风格语法不意味着用CPU解释循环计算；[官方文档](https://triton-lang.org/main/index.html) |
| FlashAttention | 优化支持的Attention计算 | 是你的已有切入点；[官方仓库](https://github.com/Dao-AILab/flash-attention) |
| PyTorch与`torch.compile` | 张量、自动求导、图捕获与编译优化 | 上层代码与底层kernel之间的主要连接；[编译接口](https://docs.pytorch.org/docs/stable/generated/torch.compile) |
| Nsight Systems | 观察CPU/GPU活动和通信、计算的时间关系 | 先找整个训练step在等什么；[官方指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) |
| Nsight Compute | 分析具体kernel的硬件指标 | 再研究热点算子的访存、吞吐与资源使用；[官方指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |

**当前生态的学习重点是分层和兼容，而不是追着版本号安装。**核查时官方CUDA在线发布说明显示13.4 Update 2；这并不构成训练项目升级依据。实际环境要由GPU、驱动、PyTorch构建、TE、DeepSpeed扩展和项目锁定版本共同决定。[CUDA发布说明](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)、[兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)

本周不需要另开TensorRT或推理服务学习路线，也不需要把上述组件全部安装一遍。

### 4.3 三种“CUDA版本”要分开

在目标训练环境逐项执行下面的查询；命令之间互相独立：

```bash
nvidia-smi
nvcc --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

| 查询结果 | 实际说明什么 | 不能据此得出的结论 |
|---|---|---|
| `nvidia-smi`中的CUDA Version或CUDA UMD Version | 驱动支持的CUDA用户态驱动版本信息 | 不证明机器安装了同版本Toolkit |
| `nvcc --version` | 当前命令路径选择的CUDA编译器版本 | 不代表当前Python环境必然使用它 |
| `torch.version.cuda` | 该PyTorch构建对应的CUDA版本 | 不证明所有第三方扩展都兼容 |
| `torch.cuda.is_available()` | 当前进程能否使用CUDA | 不证明多卡通信或GLM训练已经可用 |

新版本`nvidia-smi`文档使用CUDA UMD Version并标记旧名称弃用；应理解字段含义，不依赖某个固定显示格式。[NVIDIA查询说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

使用预编译PyTorch运行常规GPU算子时，通常由发行包及其依赖提供相应用户态库；编译自定义CUDA扩展则还要匹配本地开发工具链。遇到问题先查实际构建和加载关系，不要通过反复安装不同Toolkit碰运气。[PyTorch CUDA说明](https://docs.pytorch.org/docs/main/notes/cuda.html)、[CUDA兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)

### 4.4 用训练任务理解三个性能问题

**第一，为什么Python可以驱动很快的训练？**大矩阵计算通常在GPU kernel中完成，Python主要组织模块和执行流程。但小算子很多、CPU供数慢或频繁同步时，Python与主机调度仍可能成为瓶颈。不能把“用了Python”和“每个乘加都由Python解释器执行”等同起来。

**第二，为什么kernel快了一倍，训练只快一点？**做一个教学估算：某kernel原本占step时间20%，若它缩短到一半，忽略其他变化，总耗时从`1`变成`0.8+0.2/2=0.9`，整体只快约`1/0.9=1.11`倍。因此先用Systems看占比，再用Compute研究热点，与你已有算子融合经验衔接。

**第三，为什么加GPU后吞吐没有线性增长？**总时间还受通信、等待、负载不均、pipeline bubble和数据供给影响。增加GPU也可能让每卡计算变小，通信占比反而升高。这是分析起点，要用时间线验证，不能只凭GPU利用率猜结论。

CUDA执行通常具有异步性。若要测GPU耗时，需正确处理stream、event或测量区间的同步；不要只用CPU计时器测一次kernel提交，也不要为了方便在每个算子后都加全局同步，破坏原有重叠。[PyTorch CUDA语义](https://docs.pytorch.org/docs/main/notes/cuda.html)

**本章检查：**如果`nvidia-smi`正常、`nvcc`不存在、PyTorch仍能用GPU，你能解释为什么这三件事可以同时成立吗？

### 4.5 训练精度：先分清存储格式与计算配方

| 名称 | 本周要理解的特点 | 实际训练要注意什么 |
|---|---|---|
| FP32 | 常用的32位浮点格式 | 一些优化器状态、归约或敏感计算仍可能保留FP32 |
| FP16 | 16位存储，指数范围较小 | 容易遇到溢出/下溢，训练中常配合loss scaling |
| BF16 | 16位存储，指数位数与FP32相同、有效精度更低 | 常用于训练，但需要合适硬件与算子支持，不能保证数值问题消失 |
| FP8 | 8位格式体系，具体指数/尾数分配和缩放方案很关键 | 依赖硬件、kernel及缩放配方，不能简单全模型强制cast |

**混合精度**意味着不同操作或状态使用不同精度，不等于所有权重、梯度、激活和优化器状态都用同一种格式。`autocast`选择适合操作的执行精度，也不等于直接把整个模型和所有状态永久变成低精度。[PyTorch AMP文档](https://docs.pytorch.org/docs/stable/amp.html)、[TE精度指南](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html)

还要区分**发布权重的量化格式**与**原始训练的精度配方**：GLM当前配置含FP8量化相关字段，但这不足以证明全部原始训练状态都使用FP8，也不能单凭checkpoint格式复现训练。[GLM配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)

### 4.6 融合、编译与CUDA Graphs分别减少什么

- **算子融合：**把若干操作合并执行，可能减少中间张量读写和kernel启动；你的FlashAttention经历就在这一侧。
- **`torch.compile`：**捕获和编译可支持的计算图，可能进行融合与代码生成；不保证任意Python控制流、动态shape和通信都能获得收益。
- **CUDA Graphs：**捕获可重放的GPU工作流程，减少重复提交的主机开销；它本身不意味着把多个kernel的数学计算融合成一个kernel。

看到一个训练优化开关时，先判断它降低的是访存、计算、启动、通信还是等待，再验证实际收益。[PyTorch编译接口](https://docs.pytorch.org/docs/stable/generated/torch.compile)、[CUDA Graphs官方指南入口](https://docs.nvidia.com/cuda/cuda-programming-guide/)

## 5 训练工作的最小闭环：只补必需的Python与PyTorch

### 5.1 一步训练到底发生什么

```text
准备batch与目标标签
    → forward：参数参与计算，产生logits
    → loss：比较预测与目标
    → backward：按计算图求参数梯度
    → 必要的跨卡梯度归约/状态通信
    → optimizer step：更新参数和优化器状态
    → 清理或准备下一步梯度
```

真实分布式系统会把部分计算与通信重叠。这里按逻辑依赖列出，方便第一次理解。

以自回归语言模型为例，输入`[A, B, C]`对应目标`[B, C, D]`。训练时可以同时计算这些位置，但因果mask防止位置A利用未来的B、C来预测B。**所有位置并行训练与禁止访问未来信息并不矛盾。**

| 张量/状态 | 教学形状或含义 | 容易混淆的地方 |
|---|---|---|
| `input_ids` | `[B, S]`整数 | 是token编号，不是浮点embedding |
| hidden states | 简化为`[B, S, H]` | GLM内部可能有额外维度或重排 |
| logits | `[B, S, V]` | 是词表上的未归一化分数 |
| labels | `[B, S]`整数 | 必须核对由数据侧还是模型内部做shift |
| loss | 通常为标量 | padding与不参与监督的位置应被正确屏蔽 |
| parameters | 模型学习的权重 | 不等于激活值 |
| gradients | loss对参数的导数 | 默认会累加，何时清零很关键 |
| optimizer states | 如Adam的一阶、二阶矩 | 训练需要，普通推理通常不需要 |

`B`是micro-batch样本数，`S`是序列长度，`H`是隐藏宽度，`V`是词表大小。

### 5.2 你只需要先认出这些Python写法

| 写法 | 对C++程序员的解释 |
|---|---|
| `class TinyLM(nn.Module)` | 继承模块基类，组织参数与子模块 |
| `__init__(self, ...)` | 初始化对象；`self`近似显式的`this` |
| `forward(self, tokens)` | 定义模块的前向计算 |
| `model(tokens)` | 通过模块调用机制进入`forward`，并保留框架hook等行为 |
| `model.parameters()` | 迭代已注册参数，交给优化器 |
| `tensor.to(device)` | 返回位于指定设备/类型的张量，注意返回值 |
| `loss.backward()` | 自动求导并累加梯度 |
| `with ...:` | 进入并退出上下文，如精度控制或关闭梯度记录 |
| 字典和JSON | 训练超参数的常见配置载体 |

先学会跟踪张量的**shape、dtype、device**。不必先读完Python语言教程。

### 5.3 配套练习：一个可以阅读的小型因果语言模型

文件：[train_tiny_lm.py](D:/GLM/examples/train_tiny_lm.py)。它只有32个token的词表、2层自注意力、隐藏维度64，学习固定的整数循环序列，不下载GLM权重。它是训练闭环示例，不包含GLM的MoE、KDA、mHC或多模态模块。

在本文所在目录、已有PyTorch的环境执行：

```bash
python examples/train_tiny_lm.py --device cpu
```

若有CUDA版PyTorch和可用GPU，可选执行：

```bash
python examples/train_tiny_lm.py --device cuda
```

普通PyTorch路径只支持单进程，不要用`torchrun`启动它来假装完成DDP训练。

阅读时只沿五个位置走：

1. `TinyLM.__init__`：embedding、两层block和输出头怎样注册。
2. `TinyLM.forward`：因果mask怎样屏蔽未来位置。
3. `sequence[:, :-1]`与`sequence[:, 1:]`：标签如何右移对齐。
4. `F.cross_entropy`：把logits与整数标签比较。
5. `zero_grad → backward → step`：一次参数更新如何完成。

代码使用带因果mask的`TransformerEncoderLayer`作为教学用自注意力block。虽然API名字含Encoder，这里没有双向可见性，也没有encoder-decoder交叉注意力。这个选择仅为减少示例代码。

特别注意：本例`TransformerEncoder`的布尔mask中`True`表示禁止关注；不同Attention接口可能使用不同mask约定，不要把布尔mask不加检查地移植到另一个接口。

**练习产出：**给`inputs`、embedding输出、block输出、logits各标一次shape；解释为什么不断重复同一小批次的loss下降只证明可以拟合这批数据，不证明真实语言能力。

### 5.4 训练显存为什么远大于权重文件

教学分解：

\[
M_{\mathrm{peak}}\approx
M_{\mathrm{parameters}}+M_{\mathrm{gradients}}+
M_{\mathrm{optimizer}}+M_{\mathrm{activations}}+
M_{\mathrm{temporary/communication}}
\]

以一种简化的混合精度Adam方案举例：低精度参数2字节、梯度2字节、FP32主参数4字节、一阶与二阶矩各4字节，合计约16字节/参数，尚未计入激活和临时空间。这个估算依赖实际实现；例如梯度累积精度和额外buffer会改变结果。

由此作量级演算，`320×10^9×16≈5.12×10^12`字节，即约5.12TB十进制总训练状态；这既不是单卡需求，也不是GLM真实训练显存测量，更不能当作GPU数量配置。目的是理解为什么大模型需要状态分片和模型并行。

Megatron当前distributed optimizer文档列出的每参数开销在不同参数/梯度精度下也不同，说明“每参数固定16字节”不是普适定律。[官方显存表](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/dist_optimizer.html)

区分两种同名checkpoint：

- **Activation checkpointing：**少保存一部分前向中间结果，反向时重新计算，以计算换激活显存。
- **Training checkpoint：**把参数、优化器、调度器、步数、随机数和必要的数据进度等保存下来，用于恢复训练；仅导出模型权重通常不等于可无缝续训。

ZeRO主要针对模型训练状态的冗余，activation checkpointing针对激活保存，FlashAttention减少特定Attention实现的中间数据及访存开销。先认清显存来源，再选择工具。

## 6 多张GPU如何合作：理解DeepSpeed与Megatron的共同语言

### 6.1 一个进程不等于整个模型

多GPU训练常采用一张GPU对应一个进程。`rank`是进程在全局的编号，`local_rank`是在当前节点上的编号，`world_size`是总进程数。进程组是一起参与某种通信的一组rank。

同一rank可以属于多个进程组：它可能在TP组里与别人共同算一层，在DP组里与相同模型分片的其他副本同步梯度，在PP组里传递激活。理解“哪些rank交换什么数据”比只记并行缩写更重要。[Megatron进程组实现](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py)

### 6.2 五种并行方式

| 方式 | 切分对象 | 两卡教学例子 | 主要代价 |
|---|---|---|---|
| DP，数据并行 | batch中的样本 | 每卡有相同模型，各处理不同样本 | 梯度同步；普通DDP仍保留完整模型副本 |
| TP，张量并行 | 层内权重与计算 | 两卡分别计算一个线性层的不同输出列 | 层内频繁通信，对互联敏感 |
| PP，流水线并行 | 模型深度 | 前半层放卡0，后半层放卡1 | 传递激活/梯度、stage不均与bubble |
| CP，上下文并行 | 序列维度 | 一条长序列的不同位置分给两卡 | Attention或状态计算需要跨分片信息 |
| EP，专家并行 | MoE专家 | 不同专家放在不同卡上 | token dispatch/combine及专家负载不均 |

这些是职责示意，实际切分粒度与组合约束取决于框架。[Megatron并行策略](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)

以TP中的线性层作一个具体例子：`Y=XW`。按输出列把`W`切成`W0`和`W1`，两卡分别计算`XW0`与`XW1`，概念上拼起来得到`Y`。实际实现常把下一层一起安排，避免立刻收集全部结果；所以不能把TP理解成每个算子后都无条件AllGather。

### 6.3 SP与CP不能混为一谈

在Megatron常用语境中，SP即Sequence Parallelism，主要配合TP，分片部分如LayerNorm/Dropout的序列维激活；CP则更广泛地把网络输入与激活沿序列维度切分，并处理跨分片依赖。两者都提到sequence，但作用范围不同。[官方CP说明](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html)

对GLM这类混合注意力模型，还需逐层确认：稀疏注意力需要什么远端信息，线性状态怎样跨序列分片传递，框架是否支持相应kernel与反向路径。某框架支持CP这个概念，不等于它已经支持这个具体模型的所有模块。

### 6.4 最常见的四类通信

假设两个rank的数据分别为`[1, 2]`和`[3, 4]`：

| 通信 | 教学结果 | 训练用途 |
|---|---|---|
| AllReduce，按sum | 两边都得到`[4, 6]` | DP梯度归约等；是否再除以组大小看算法 |
| ReduceScatter，按sum | 归约后各留一段，如分别得到`[4]`和`[6]` | 分片梯度/优化器路径 |
| AllGather | 两边都得到拼接后的`[1, 2, 3, 4]` | 收集参数或激活分片 |
| All-to-All | 各rank按目的地互换各自数据片段 | EP中的token交换等 |

PP还常需要相邻stage之间的send/recv。NCCL提供这些通信原语，但怎样分组、何时发起及交换什么由上层训练系统决定。[NCCL概览](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html)

### 6.5 会算global batch，比会背GPU总数更重要

对普通、固定micro-batch的训练：

\[
B_{\mathrm{global}}=B_{\mathrm{micro}}\times
N_{\mathrm{accumulation}}\times D_{\mathrm{data}}
\]

其中`D_data`是独立处理不同样本的DP副本数。

教学例子：8张卡，`TP=2`、`PP=2`、`CP=1`，对应`DP=2`。若每个micro-batch为4条序列，累积8次，则global batch为`4×8×2=64`条序列。TP、PP、CP协作处理同一批样本的不同部分，不能再次乘进独立样本数。

固定每条有效长度为1024且无padding时，一次更新约涉及`64×1024=65,536`个token。变长、packing或loss mask存在时，还应区分处理token数与真正参与loss的token数。

不含EP且采用常规正交布局时，可以先用`world_size=TP×PP×CP×DP`检查配置。**引入EP后不要机械再乘一次EP。**Megatron源码对dense路径与expert路径分别构造布局，并分别计算数据并行规模；要检查所用版本与具体进程组定义。[并行状态源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py)

## 7 DeepSpeed：训练引擎与ZeRO

### 7.1 它是什么

DeepSpeed提供基于PyTorch模型的训练引擎及分布式、精度与显存优化能力。典型接入点是`deepspeed.initialize`，之后由engine承担相应的前向、反向、更新和checkpoint管理。[官方入门](https://www.deepspeed.ai/getting-started/)

对本周学习来说，先抓住两条线：**engine如何接管训练循环，ZeRO如何分片训练状态。**它还有其他并行、offload及优化功能，这里只在解释边界时提及。

### 7.2 ZeRO的三个阶段

ZeRO即Zero Redundancy Optimizer。它在数据并行相关组内分摊训练状态，降低每卡重复存储的开销。

| 方案 | 参数 | 梯度 | 优化器状态 | 需要记住的区别 |
|---|---|---|---|---|
| 普通DDP，作对照 | 副本 | 副本 | 副本 | 每卡完整模型，各卡处理不同样本 |
| ZeRO-1 | 副本 | 副本 | 分片 | 先减少优化器状态冗余 |
| ZeRO-2 | 副本 | 分片 | 分片 | 进一步减少梯度冗余 |
| ZeRO-3 | 分片 | 分片 | 分片 | 参数按需要收集用于计算 |

表格描述的是主要持久状态布局。计算过程中仍有临时参数、梯度及通信buffer，并非只分片存储而完全没有额外峰值。[ZeRO官方教程](https://www.deepspeed.ai/tutorials/zero/)

**ZeRO-3与TP的区别：**ZeRO-3围绕状态分片及按需收集组织执行；TP直接把某层的计算与权重张量分给多张卡。两者可能组合，但不能因为都“切了参数”就当作同一件事。

### 7.3 用数字理解分片，不背口号

使用第5章的16字节/参数教学假设，令`P`为参数数目，`D`为状态分片组大小；忽略临时峰值和激活：

| 状态布局 | 每卡粗略字节数 |
|---|---|
| 普通副本 | `16P` |
| ZeRO-1 | `4P+12P/D` |
| ZeRO-2 | `2P+14P/D` |
| ZeRO-3 | `16P/D` |

例如`D=4`时，相应为每参数16、7、5.5、4字节的粗略状态存储。这是根据阶段定义自行推导的理想账本，不是运行时显存保证。精度、参数收集时机、预取、bucket和模块大小都会改变峰值。

ZeRO阶段越高通常能减少更多状态冗余，但通信与调度也会变化；“阶段3必然更快”没有依据。若OOM来自长序列激活，也不能只靠升级ZeRO阶段解决。

Offload把某些状态放到CPU内存或NVMe等设备，减轻GPU存储压力，同时引入数据移动和带宽代价。本周认清这个取舍即可。[ZeRO与offload说明](https://www.deepspeed.ai/tutorials/zero/)

- 分片保存数据，计算时可以通过通信获取全部参数，计算完成后释放临时参数

### 7.4 从普通训练循环读到engine循环

普通PyTorch的核心：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(inputs)
loss = compute_loss(logits, targets)
loss.backward()
optimizer.step()
```

DeepSpeed的核心示意：

```python
engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    optimizer=optimizer,
    model_parameters=model.parameters(),
    config="ds_zero2.json",
)
logits = engine(inputs)
loss = compute_loss(logits, targets)
engine.backward(loss)
engine.step()
```

第二段不是单独可运行的完整脚本；完整路径已写在配套`train_tiny_lm.py`的`--engine deepspeed`分支。标准engine管理梯度累积时，每个micro-batch都调用`backward/step`，由engine判断更新边界；不要同时在外层重复调用原优化器更新或重复缩放loss。[engine训练接口](https://www.deepspeed.ai/getting-started/)、[梯度累积配置](https://www.deepspeed.ai/docs/config-json/)

### 7.5 阅读配套ZeRO-2配置

文件：[ds_zero2.json](D:/GLM/examples/ds_zero2.json)。重点字段如下：

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 2,
  "zero_optimization": {"stage": 2},
  "zero_allow_untested_optimizer": true,
  "bf16": {"enabled": false},
  "fp16": {"enabled": false},
  "steps_per_print": 1000
}
```

这个教学配置默认FP32，目的是先观察状态管理和梯度累积，避免把混合精度问题同时引入。`zero_allow_untested_optimizer`允许示例传入的外部优化器通过兼容性检查，不代表框架已经验证任意优化器；真实项目应采用其已验证的优化器路径。

在**已有DeepSpeed的Linux CUDA训练环境**中，可选执行：

```bash
deepspeed --num_gpus=2 examples/train_tiny_lm.py --engine deepspeed
```

本例只有DP/ZeRO，没有TP、PP或EP。两张卡时global batch为`4×2×2=16`。默认40个micro-step应对应20次优化器更新；日志中的`local_loss`仅为rank0本地loss，不是已归约的全局指标。不同rank使用不同偏移的教学序列。

普通PyTorch路径每个micro-step都更新，DeepSpeed路径每2个micro-step更新；两者默认40步的更新数和global batch不同，不适合直接据此比较收敛或吞吐。小模型通信占比也很高，这个练习用来理解接口，不用来证明ZeRO加速。

没有多卡也能完成本节：手算global batch，对照两段循环，解释谁负责清梯度、同步梯度和更新边界。本文未在交付机器上运行DeepSpeed路径，不把命令视作已通过的环境验收。

### 7.6 你应该能解释哪些配置与现象

- micro-batch很小仍OOM：检查参数、激活、临时收集buffer和具体报错位置。
- 增大梯度累积：可以增大有效batch而不同比例增加单次前向的激活峰值，但不会自动消除参数存储。
- 改BF16：先确认硬件、算子和训练配方支持；不能同时随意开启BF16和FP16两套配置。
- 保存checkpoint：遵守engine对各rank参与保存/恢复的要求，不能默认只有rank0需要调用。

配置项的精确定义以[DeepSpeed配置文档](https://www.deepspeed.ai/docs/config-json/)为准。先解释每个字段改变哪类状态，再修改数值。

## 8 Megatron：把大模型计算拆开

### 8.1 Megatron-LM与Megatron Core的关系

| 名称 | 主要角色 | 你会在哪里遇到它 |
|---|---|---|
| Megatron-LM | 大规模Transformer训练工程与研究代码仓库 | 预训练入口、训练循环、数据处理与示例脚本 |
| Megatron Core | 可组合的训练组件库 | 并行层、调度、优化器、通信与checkpoint组件 |

二者联系紧密；Megatron-LM使用Megatron Core组件搭建训练。看到“Megatron”时，先看对方指仓库、组件库，还是团队在其基础上改造的训练栈。[Megatron-LM仓库](https://github.com/NVIDIA/Megatron-LM)、[Megatron Core介绍](https://developer.nvidia.com/cuda/cuda-x-libraries/megatron-core)

### 8.2 从入口读代码，不要从所有文件开始

第一次阅读可以按以下顺序：

| 阅读位置 | 想回答的问题 |
|---|---|
| `pretrain_gpt.py`及调用的模型构建入口 | 模型怎样创建？数据和loss函数怎样接入训练？ |
| `get_batch` | token、labels、position和mask怎样准备并分发？ |
| `forward_step` | 一次模型调用返回什么，loss怎样处理？ |
| `megatron/training/` | 谁组织迭代、反向、更新、日志与保存？ |
| `megatron/core/parallel_state.py` | 当前rank属于哪些进程组？ |
| `megatron/core/tensor_parallel/` | 一个层内张量怎样切分与通信？ |
| `megatron/core/pipeline_parallel/` | micro-batch的前后向怎样调度？ |

入口可能随版本重构。核查时`pretrain_gpt.py`会导入外部`model_provider`等构建函数，因此不要假定所有逻辑都定义在入口文件中。[当前训练入口源码](https://github.com/NVIDIA/Megatron-LM/blob/main/pretrain_gpt.py)

本周阅读深度以“跟完一个batch”为准：从数据到forward、loss，再到调度与更新。暂时不追每个底层kernel。

### 8.3 TP：让一个大层分布执行

TP把Attention/FFN等层内计算分片。你的关注点应从单个GEMM扩展到**一组相邻GEMM与通信的布局**：输入是否复制、权重按什么轴切、输出是分片还是部分和、后面是否需要归约。

如果以后替换一个融合kernel，需要额外核对：输入是否已经是TP分片，输出能否满足后续并行层约定，反向和collective的位置是否仍正确。单卡数值正确只是第一步。

### 8.4 PP：让不同深度的层协作

把模型前半层放stage0、后半层放stage1。只让一个batch从头跑到底，会导致某个stage等待另一个。把batch拆成多个micro-batch并调度前后向，可以让stage间形成流水线，但仍有填充、排空和负载不均带来的bubble。

你本周需要会解释：为什么micro-batch数量影响pipeline效率，为什么“每个stage层数相等”不一定意味着耗时相等。GLM各层注意力类型不同，且视觉入口、输出头或MTP也可能增加不均衡；具体布局必须profile。

### 8.5 EP：MoE训练中特别重要的一条线

典型逻辑是：`router选专家 → token重排 → dispatch → 专家计算 → combine → 恢复顺序`。若专家跨卡分布，dispatch/combine通常涉及跨卡交换。Megatron支持不同dispatcher和专家计算优化，不能假设所有配置都走同一种通信实现。[MoE官方说明](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)

与你的算子经验相接：专家计算可能需要grouped GEMM与token排列融合，但如果瓶颈是跨节点交换或专家负载不均，只优化某个GEMM还不够。

### 8.6 Megatron也有自己的状态优化

Megatron Core包含distributed optimizer等能力，并不要求先接入DeepSpeed才具有分布式优化器。其典型路径包含梯度ReduceScatter、分片更新和参数AllGather；当前还提供其他状态分片方案。相似的目标不代表接口、buffer布局或支持组合完全相同。[Distributed Optimizer文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/dist_optimizer.html)

读到`--use-distributed-optimizer`时，应想到“状态与更新怎样分摊”，而不是把它自动翻译成“启用了DeepSpeed的某个ZeRO阶段”。

### 8.7 先会读配置，再尝试运行

以下只是**参数片段，不是完整可执行的GLM训练命令**：

```bash
--tensor-model-parallel-size 2
--pipeline-model-parallel-size 2
--context-parallel-size 1
--micro-batch-size 4
--global-batch-size 64
--sequence-parallel
--use-distributed-optimizer
--bf16
```

若使用8张卡，且采用第6章的常规布局，可以推得`DP=2`、梯度累积micro-batch数为`64/(4×2)=8`。每个参数的含义应先能口述；能写出这些参数不代表已补齐模型结构、tokenizer、数据、kernel和checkpoint转换。

如果已有匹配版本和依赖的Linux多卡环境，官方quickstart给出的最小Core训练入口为：

```bash
torchrun --nproc_per_node=2 examples/run_simple_mcore_train_loop.py
```

该命令应在**对应版本Megatron-LM仓库根目录**运行，不是在本文目录运行；先阅读该示例的模型大小和资源要求。这是框架入门示例，不训练GLM-5.3-Flash。[官方首次训练指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html)

### 8.8 DeepSpeed与Megatron如何比较

| 维度 | DeepSpeed的本周理解重点 | Megatron的本周理解重点 |
|---|---|---|
| 主要入口 | 包装PyTorch模型的engine与配置 | 训练入口及Core组件 |
| 显存问题 | ZeRO分片、offload等 | 模型并行、distributed optimizer及状态分片 |
| 模型切分 | 也有多种并行与MoE等能力 | TP、PP、CP、EP等模型训练组织是核心阅读内容 |
| 接入现有代码 | 从初始化和训练循环调用入手 | 从模型构建、并行层和调度约定入手 |
| 二者能否一起使用 | 特定集成项目可以组合 | 不是任意版本自动兼容，也不是必须组合 |

这是学习路线的侧重，不是互斥能力表。不要记成“DeepSpeed只做数据并行，Megatron只做模型并行”。DeepSpeed官方还提供与Megatron相关的教程；实际项目应先辨认所用分支和版本，而不是照搬历史集成命令。[DeepSpeed教程入口](https://www.deepspeed.ai/getting-started/)、[Megatron Core用户指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/index.html)

## 9 本周六天安排

每天建议分成约60分钟阅读、45–60分钟画图/读代码/练习、15–30分钟闭卷复述。产出比“看完了多少网页”更能反映理解程度。

| 日期 | 主题与必须完成项 | 无GPU也可完成的产出 | 有合适训练环境时的可选实践 |
|---|---|---|---|
| 周二10月27日 | 第2、3章；分清模型模块和公开事实 | 一页模型结构图，注明MoE、混合注意力、mHC的职责 | 只读配置，不下载权重 |
| 周三10月28日 | 第4章；解释生态组件与版本层级 | 一张CUDA组件职责表；分析一次20%热点加速算例 | 查询环境版本；已有profile则读时间线 |
| 周四10月29日 | 第5章；跟完一次forward/backward/update | 给小模型脚本标shape；手算训练显存来源 | 在CPU或单GPU跑小模型，保存自己的日志 |
| 周五10月30日 | 第6、7章；理解DP、collective和ZeRO | 画ZeRO三阶段状态分布，算global batch | 在现成Linux两卡环境跑DeepSpeed路径 |
| 周六10月31日 | 第8章；理解TP、PP、CP、EP与入口 | 跟读Megatron的一个batch；解释并行参数片段 | 在对应仓库跑官方最小示例 |
| 周日11月1日 | 第10章自测与整合 | 准备5–8分钟导师汇报，完成四项核心问题 | 对照日志核实更新次数，不额外开大模型训练任务 |

如果导师在周五前就要听汇报，周二至周五先完成必须项；第8章优先读8.1、8.2、8.7、8.8，周末再补TP/PP/EP细节。

### 9.1 每天怎样判断是否学会

- 第一天：能说出结构，而不是只报320B和18B。
- 第二天：能把报错分到驱动、构建、扩展或通信等层级，而不是统称“CUDA版本不对”。
- 第三天：能指出参数在哪里、梯度如何产生、什么时候发生更新。
- 第四天：能解释ZeRO到底切了什么，以及为什么不能解决所有OOM。
- 第五天：能指出每种并行切什么，以及新增了哪些通信。
- 第六天：能把GLM模型特点与训练系统需求对应起来，同时保留公开资料的边界。

### 9.2 进入训练组时，用这几项连接实际工程

拿到团队代码后，先记录：模型实现入口和版本、启动脚本、GPU与节点拓扑、并行布局、micro/global batch、序列长度、精度、优化器和checkpoint入口。随后用本周学到的概念解释这些配置为何存在。

先沿团队已验证的小规模配置读代码和日志。本文提供的教学配置不能直接扩成320B训练方案，尤其不能仅修改层数与专家数就认为完成了GLM适配。

## 10 自测题与答案要点

先遮住答案口述，每题控制在30–60秒；答不出就回到对应章节。

| 问题 | 答案要点 |
|---|---|
| 1. GLM-5.3-Flash的四个核心结构标签是什么？ | 多模态、MoE、线性与稀疏混合注意力、mHC；逐项说清职责 |
| 2. 为什么18B激活参数不等于只存18B？ | 不同token路由不同；全模型参数与训练状态仍需保存、分布或按策略调入 |
| 3. FlashAttention把dense Attention变成线性复杂度了吗？ | 没有；主要优化执行和中间存储，不能等同于KDA或稀疏结构 |
| 4. GLM主干每层都是MoE、每层都是相同Attention吗？ | 不是；前3层dense FFN，注意力类型按配置混合 |
| 5. Python训练为什么可以很快？ | 大部分重计算由底层GPU kernel执行，但主机调度仍可能成为瓶颈 |
| 6. cuBLAS、NCCL、DeepSpeed分别负责什么？ | 矩阵计算库、GPU通信库、训练引擎与优化框架，层级不同 |
| 7. `nvidia-smi`与`nvcc`显示不同版本一定错吗？ | 不一定，驱动能力信息与所选编译工具链不同，还需看PyTorch构建与扩展 |
| 8. 为什么训练显存比权重文件大？ | 梯度、优化器、主参数、激活、临时与通信buffer都需要空间 |
| 9. ZeRO-1/2/3分别分片什么？ | 优化器；再加梯度；再加参数，注意临时收集峰值 |
| 10. ZeRO-3等于TP吗？ | 不等于；状态分片/收集与层内计算切分不同 |
| 11. TP、PP、CP、EP各切什么？ | 张量、深度、序列、专家 |
| 12. SP等于CP吗？ | 不等于；Megatron中SP通常配合TP分部分激活，CP范围更广 |
| 13. 8卡TP=2、PP=2，每micro-batch=4，累积8次，global batch多少？ | 无其他并行且常规布局下DP=2，因此64，而非256 |
| 14. 为什么优化一个kernel不保证训练同比加速？ | 取决于它原先占比及其他计算、通信和等待，需看整体时间线 |
| 15. 有公开推理实现就证明完整训练可复现吗？ | 不能，还缺训练数据、配方、分布式适配、优化器与恢复等证据 |
| 16. 为什么训练checkpoint不能只保存权重？ | 续训还依赖优化器、调度、随机状态、步数及数据进度等 |

### 10.1 给导师汇报的建议结构

用自己的话组织以下四段，不能把未做的实验说成已完成：

1. **模型，约2分钟：**说明GLM的整体结构，以及MoE、混合注意力和mHC各自的作用。
2. **执行栈，约1分钟：**从PyTorch张量操作讲到GPU计算库、CUDA和NCCL，连接自己的FlashAttention经历。
3. **训练系统，约2分钟：**用训练显存账本解释ZeRO，再用切分对象解释Megatron并行方式。
4. **实际准备，约1分钟：**展示自己读过的入口、画过的图、运行过的小例子；说明尚未验证的框架/服务器配置。

本周最有价值的交付物是一张模型结构图、一张执行栈图、一份显存与batch算例，以及一次能跟踪到参数更新的训练阅读记录。

## 11 官方资料与阅读优先级

不用按顺序读完所有文档。每条资料只解决当前问题。

| 优先级 | 资料 | 本周只读什么 |
|---|---|---|
| 必读 | [GLM-5.3-Flash模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash) | 确认型号和总体结构，不展开部署命令 |
| 必读 | [GLM配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) | `text_config`、层类型、专家和mHC相关字段 |
| 按需 | [GLM实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py) | 顶层forward、decoder layer及对应模块；不要求通读 |
| 按需 | [KDA论文](https://arxiv.org/abs/2510.26692)与[mHC论文](https://arxiv.org/abs/2512.24880) | 摘要与结构图，用于解释机制，暂不推完整公式 |
| 必读 | [CUDA编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/) | 编程模型、异步执行、工具链定位 |
| 必读 | [NCCL概览](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) | 四类collective和点对点通信 |
| 必读 | [DeepSpeed入门](https://www.deepspeed.ai/getting-started/)与[ZeRO教程](https://www.deepspeed.ai/tutorials/zero/) | initialize、训练循环、三个阶段 |
| 按需 | [DeepSpeed配置](https://www.deepspeed.ai/docs/config-json/) | batch、梯度累积、ZeRO与精度字段 |
| 必读 | [Megatron首次训练](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html) | 环境边界和最小示例定位 |
| 必读 | [Megatron并行策略](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) | DP/TP/PP/CP/EP，进程数量结合源码判断 |
| 按需 | [Megatron训练入口](https://github.com/NVIDIA/Megatron-LM/blob/main/pretrain_gpt.py) | 一个batch从数据到forward和loss的路线 |
| 按需 | [TE精度指南](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html) | 缩放与数值格式概念；本周不要求开启FP8训练 |

这里的`main`与`latest`链接会变化。进入实际项目时，记录团队使用的commit、容器或包版本，再对照相应版本资料；不要用一份在线文档暗中改变项目依赖。

## 12 配套文件与验证边界

| 文件 | 用途 |
|---|---|
| [PROJECT_CONTEXT.md](D:/GLM/PROJECT_CONTEXT.md) | 保存任务范围、决策、进度和验证状态，供后续继续学习时恢复上下文 |
| [examples/train_tiny_lm.py](D:/GLM/examples/train_tiny_lm.py) | 可阅读、可在已有PyTorch环境运行的小模型训练闭环 |
| [examples/ds_zero2.json](D:/GLM/examples/ds_zero2.json) | 可选DeepSpeed路径的教学配置 |

文档中的GLM结构与框架职责基于公开官方资料核对。本地Python为3.12.5，PyTorch为2.10.0+cu126。已完成以下教学脚本验证：

- CPU路径运行40次参数更新，72,096个参数，固定小批次loss由3.536984降至0.015396。
- 单GPU CUDA路径同样完成40次参数更新，本次打印的起止loss与CPU路径一致；没有进行性能计时或加速比比较。
- 输出shape检查通过；只修改序列后半段时，前半段logits的最大差异为0，验证了本例的因果屏蔽。
- Python语法、JSON解析、文档代码围栏及本地链接检查通过。

未安装DeepSpeed依赖，未运行其分布式路径；没有进行GLM训练复现、Megatron训练或分布式性能基准。最新验证状态同时保存在项目上下文中。
