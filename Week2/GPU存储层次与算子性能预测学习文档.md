# GPU存储层次学习文档：从CUDA MatMul到算子性能预测

同样是计算矩阵乘法，朴素版和共享内存分块版的有效FLOPs相同，耗时却可能差很多。沿着一次矩阵元素加载往下追，你会遇到三个可以用于预测的问题：一个warp的访存指令触及多少个sector？有多少数据被L1或L2命中？节省的外存流量能否抵消片上搬运和同步的开销？

本文接续已有的CUDA MatMul教程，用其中的 `matmulNaive` 和 `matmulTiled` 对应项目介绍第4–5页的“算子特征 → 设备特征 → 性能预测 → 实测验证”。先限定为单张NVIDIA GPU上的单个FP32 kernel，延迟指数据已在设备上时的GPU执行时间。 [CUDA MatMul入门教程](<./CUDA MatMul 入门教程.md>) · [项目介绍](./1120项目介绍.pptx)

| 学习顺序 | 做完后应能交出的结果 |
| --- | --- |
| 第1次，约1小时，第1–2节 | 画出读写路径，手算连续、错位和跨步访问的sector数 |
| 第2次，约1–2小时，第3–4节 | 手算两版MatMul的流量和计算强度，说明每个数字的口径 |
| 第3次，约1–2小时，第5–6节 | 写下对两个shape的流量和耗时假设，记录计时及profiling结果，再解释偏差 |

## 1 先看数据放哪里，再看指令走哪条路

SM（Streaming Multiprocessor）是GPU执行thread block的基本硬件单元。一个block驻留在一个SM上，里面的线程按warp分组。跟踪一次数据访问时，先辨认CUDA的内存空间和可见范围，再辨认实际承接请求的硬件。 [CUDA编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) · [CUDA内存空间与线程层次](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)

| 空间或硬件 | 位置与共享范围 | 在算子预测中看什么 |
| --- | --- | --- |
| 寄存器（register） | 寄存器文件在SM内，普通CUDA变量可由编译器分配到线程私有寄存器 | 累加器和临时值，每线程寄存器数，寄存器压力 |
| 共享内存（shared memory） | 在SM内，普通 `__shared__` 对象由同一block的线程协作使用 | 每block分配量，tile复用，bank conflict和同步 |
| L1/TEX | 每个SM的缓存与访存处理路径，L1数据缓存与共享内存可共享片上硬件容量，具体配置取决于架构 | 请求数、sector数、命中、下发到L2的流量 |
| L2 cache | 芯片级缓存，可供多个SM发出的请求使用 | 跨block数据复用，L2流量、命中、下发到外存的流量 |
| Global memory与设备DRAM | Global是CUDA地址空间，本文的设备分配由GPU侧DRAM支持。DRAM的实现可能是HBM或GDDR | 张量容量、设备外存读写字节、有效带宽 |
| Local memory | CUDA线程私有地址空间，通常由设备内存支持，可经缓存访问 | register spill或编译器放入local的数组，关注local load/store |

同一个global地址可以反复由不同线程请求。已在缓存中的数据可以在L1或L2被命中。普通global load把数据交给寄存器，显式分块再通过指令把数据写入shared。某些架构还支持从global到shared的异步搬运，后续可用来学习搬运与计算重叠。这里的两版示例采用普通加载和同步。 [Nsight Compute硬件模型](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [CUDA最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

```text
普通全局读取的服务路径      GPU侧DRAM ⇄ L2 ⇄ SM内L1/TEX路径 → 寄存器 → 计算
共享内存分块的额外路径      寄存器 → shared tile → 寄存器 → 计算
结果的全局写入              寄存器 → 全局写入路径 → L2 → 设备内存
```

图示省略缓存策略和写回细节。L1或L2可就近提供命中数据，某些全局读策略可以绕过L1缓存。一次全局写入被程序发出后，外存接口在计数窗口内实际承担的写流量要看写回和测量口径。host与device之间的拷贝是另一个边界，这组MatMul实验把它放到计时区间外。 [Nsight Compute存储模型与指标](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

教材先读第三版《计算机体系结构基础》第5章的存储层次与局部性，再看第9章§9.5.4的Cache命中和缺失。第11章的Fermi案例适合理解GPU层次结构的历史来源。当前GPU容量、带宽和访存规则按目标设备资料核对。 [第5章](https://foxsen.github.io/archbase/计算机组成原理和结构.html) · [第9章](https://foxsen.github.io/archbase/指令流水线.html) · [第11章](https://foxsen.github.io/archbase/多核处理结构.html)

## 2 跟着一个warp计算实际请求

### 2.1 合并访存、对齐与广播

设32个活跃lane执行同一条32位global load，基地址按32 B对齐。以Nsight Compute常用的32 B sector口径，先把每个lane的字节地址换成sector编号，再数不同的编号。 [CUDA合并访存指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#coalesced-access-to-global-memory) · [Nsight Compute访存分析](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

| lane访问的FP32元素 | 触及sector数 | sector覆盖字节 |
| --- | ---: | ---: |
| `x[lane]` | 4 | 128 B |
| `x[lane+1]` | 5 | 160 B |
| `x[8*lane]` | 32 | 1024 B |
| 所有lane读取 `x[0]` | 1 | 32 B |

广播一行里有32个lane请求，但只有4 B不同的有效数据。表里的sector数属于观察这条指令的访存层，同一地址稍后还可能命中缓存。用 `Sectors/Req` 诊断时，先对齐活跃lane数、每lane访问宽度和是否存在广播，再比较。 [Nsight Compute指标参考](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

套到教程的 `16×16` block，第一个warp横跨两行，每行16个线程。固定一个 `k` 时，朴素版对 `A[row*K+k]` 访问两个标量，每个标量被同一行的16个线程读取。对 `B[k*N+col]` 访问16个连续标量，两组lane读取相同的16个地址。若是内部warp且B访问起点对齐，B这条32位加载只触及2个sector。改变 `N` 或切到边界block时，行首对齐和活跃lane数都要重新检查。

### 2.2 Shared memory的bank与SM资源

以32个bank、相邻32位字轮流映射到相邻bank为教学例。warp中的lane读取 `tile[lane][0]` ，若行跨度为32个FP32字，32个不同地址落在同一个bank，硬件需分批服务。行跨度改为33个字时，这32个地址分别落入32个bank。如果多个lane读同一个shared地址，硬件可做广播。这个例子针对32个lane沿列访问的布局，计算教程中的 `16×16` tile时要重新代入其warp映射。 [CUDA shared memory与bank](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks)

分块提高了block内的数据复用，也占用shared容量，可能增加寄存器和同步开销。SM上可同时驻留的block数受寄存器、shared、线程和架构上限共同约束，实际分配还有粒度限制。可驻留warp太少时，warp等待访存期间可接替发射的warp也可能更少。看occupancy时把它和执行时间、可发射warp数及stall原因一起读。 [Nsight Compute Launch Statistics与Occupancy](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 3 用MatMul把访存字节算一遍

### 3.1 从一个输出tile开始

假设 `A[M,K]` 、 `B[K,N]` 、 `C[M,N]` 都为行主序FP32，计算 `C = A @ B` ，每个线程负责一个C元素。一个block计算 `16×16` 输出tile，沿K每轮处理16项。这里先考虑完整tile。项目里计FLOPs时，一次乘加按2 FLOPs计。

| 一个block的一轮K分块 | 朴素版 | 共享内存分块版 |
| --- | ---: | ---: |
| 有效计算 | 8192 FLOPs | 8192 FLOPs |
| 逻辑global读字节，按线程请求累计 | 32 KiB | 2 KiB |
| block显式分配shared | 0 B | 2 KiB |
| 每轮同步 | 0次block barrier | 2次block barrier |

朴素版有256个输出，每个输出一轮做16次乘加，每次逻辑读取两个FP32。分块版协作装入两个 `16×16` 输入tile，共512个FP32，每个元素可供16个输出线程使用。两次barrier分别保证输入tile写完后才能开始读取，以及旧tile读完后才能覆盖。一个完整输出tile在整个K归约结束时写256个FP32，即1 KiB。这里算出的16倍差距只对应逻辑global读字节。缓存、warp内广播和访存合并都会改变下游流量。 [CUDA MatMul入门教程](<./CUDA MatMul 入门教程.md>) · [CUDA矩阵乘法中的shared memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-in-matrix-multiplication-c-ab)

### 3.2 放大到整个kernel

| 口径 | 计算方式 |
| --- | --- |
| 算法有效工作量 $F$ | $2MNK$ FLOPs。带边界的tiled实现还会执行部分零填充乘加 |
| 唯一张量足迹 $B_{\mathrm{unique}}$ | $4(MK+KN+MN)$ B，A和B各计一次读，C计一次写 |
| 朴素版逻辑global读写 | $4(2MNK+MN)$ B，按活跃线程累计 |
| 分块版逻辑global读写 | $4\left(MK\lceil N/16\rceil+KN\lceil M/16\rceil+MN\right)$ B，每个输入元素按使用它的输出block数累计 |
| L1、L2、DRAM流量 | 各自观察边界上的请求或硬件统计字节。按同一kernel实例、读写方向和范围取数 |

以 `M=N=K=1024` 为例， $F=2.147$ GFLOPs，唯一张量足迹为12 MiB，朴素版逻辑global读写为8196 MiB，分块版为516 MiB。如果拿唯一张量足迹做分母，计算强度约为170.7 FLOP/B。这个数描述算法有多少复用潜力。实际DRAM计算强度要改用实测DRAM字节，预测时则用估计的DRAM字节。暖缓存、写回时机和测量边界会影响实测值。

可以用以下三步整理流量账本。

1. **代码里的请求。** 从shape、tile、线程映射、边界谓词算逻辑global载荷。
2. **硬件里的请求。** 从每条warp访存指令的地址集合估算覆盖sector，并考虑缓存命中如何改变下一级的需求。
3. **计数器里的流量。** 用L1/TEX、L2和DRAM的指标逐层核对，先看哪个边界的预测出现偏差。

## 4 把流量换成时间预测

### 4.1 从带宽上限开始

延迟回答“一次依赖读取要等多久”，带宽回答“许多请求并发时，每秒能搬多少字节”。当可发射warp不足或加载形成长依赖链时，kernel可能在外存带宽还低时就已被访存延迟限制。估算时，计算吞吐用对应指令路径的单位，本文FP32 CUDA core算例用FP32吞吐。每级带宽都要与该级字节数配对。 [Nsight Compute Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [NVIDIA Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

$$
I_i = \frac{F}{B_i},\qquad
T_{\mathrm{bound}} = \max\!\left(
\frac{F}{P_{\mathrm{peak}}},
\frac{B_{\mathrm{L2}}}{BW_{\mathrm{L2}}},
\frac{B_{\mathrm{DRAM}}}{BW_{\mathrm{DRAM}}}
\right)
$$

这里 $I_i$ 是第 $i$ 个观察边界的算术强度。使用峰值吞吐和带宽时，各时间项都是对应资源的理想下界。取最大值相当于允许计算与搬运完全重叠，仍至少需要这么久。对于单个边界，当 $I_i<P_{\mathrm{peak}}/BW_i$ 时，该边界带宽项大于计算项。预测实际耗时，可先用独立微基准标定可持续吞吐与带宽，再用同样的 `max` 做基线。偏差明显时，按证据逐项检查同步、访存依赖、shared吞吐、并发不足和尾部波次。

手算例使用假设参数。若一个kernel有2 GFLOPs、64 MB的DRAM流量，设备峰值为10 TFLOP/s和200 GB/s，则计算项为0.20 ms，DRAM项为0.32 ms。若另估计L2流量为128 MB、L2带宽为800 GB/s，L2项为0.16 ms，三项形成0.32 ms的理想下界。若DRAM流量降到32 MB，其他条件保持同一设定，下界变为0.20 ms。这样可以在改代码前估计减少外存流量还有多少收益空间。这个算例使用十进制MB和GB。

### 4.2 用TileSight解释缓存命中率从哪里来

对GEMM的输出tile $C_{i,j}$ ，计算它的同一个K分块 $p$ 时会用到 $A_{i,p}$ 和 $B_{p,j}$ 。以 `C00 → C01 → C10 → C11` 为例， `A0p` 在前两个输出tile中紧邻复用， `B0p` 的两次使用之间隔了一个输出tile。改成 `C00 → C10 → C01 → C11` 时，B的这对使用变得更近。这里的顺序用于手算。实际thread block也称CTA，它们在多个SM上调度，复用窗口由并发、调度和tile访问顺序共同决定。

TileSight第3.5节把张量tile访问及其复用距离转成缓存命中概率和各级流量，第3.4节则处理阶段依赖、流水填充、稳态和排空。对项目的第一版预测器，可先做“给定同口径的L2读sector数和L2读命中率，推算L2读缺失”的读路径基线，再逐步把命中率替换成由访问顺序与硬件容量推得的预测值。若同类读请求到L2合计1000个sector，命中率70%，则300个读sector缺失，对应9.6 kB的sector载荷需求。将它与接口实测读字节对照时，还要核对往设备内存的路由、合并、计量口径等差异，并单独考虑写入。 [TileSight原文§3.4–3.5、§5.3](https://arxiv.org/html/2607.22432v1) · [工作区译文](./TileSight_中文全文翻译.md)

## 5 用现有MatMul做第一轮实验

### 5.1 先测kernel时间，再采计数器

1. 按CUDA教程组合 `matmul.cu` ，保留两个kernel，先以 `(M,N,K)=(33,50,19)` 和CPU参考结果校验边界。对 `(1024,1024,1024)` 与 `(2048,2048,2048)` 重复校验，可使用独立的矩阵乘实现作参考。继续使用教程的小整数输入时，便于做精确比较。
2. 保持输入、FP32、编译选项、同一GPU、block大小和计时方式一致。分配、H2D、D2H及CPU校验放在计时区间外。两版各预热至少10次，使用CUDA event在同一个stream里记录20次连续launch的总时间，除以20。交替测试两版，做至少7组，报告每组均值的中位数和波动范围。先把实验定义为复用同一组设备缓冲区的稳态计时。
3. 单独运行Nsight Compute收集每版的同一个shape与同类launch。记录GPU、驱动、编译及ncu版本、GPU时钟策略、缓存控制和replay设置。默认采集可能在replay轮次间清缓存，也可能应用与独立计时不同的时钟策略。分析缓存预热时，令应用在相同运行中重现预热，查阅application replay及cache control说明。
4. 加一个边界shape，例如 `(1031,1001,1019)` ，观察对齐、尾块和零填充共同影响的误差。隔离单一机制时，从两组只改一个因子的对照做起，例如保持shape、线程映射和基址对齐，只改行步长。 [CUDA Event API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html) · [Nsight Compute采集机制](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

用下面的计时代码替换教程 `main()` 中从kernel启动到设备同步的三行。先用它测一版，换两处调用语句测另一版，并将整个计时区间重复取样。示例沿用教程的默认stream和 `checkCuda` 。

```cpp
for(int i=0; i<10; ++i){
    matmulNaive<<<grid, block>>>(dA, dB, dC, M, N, K);
    checkCuda(cudaGetLastError(), "warmup launch");
}

cudaEvent_t start, stop;
checkCuda(cudaEventCreate(&start), "create start event");
checkCuda(cudaEventCreate(&stop), "create stop event");
checkCuda(cudaEventRecord(start), "record start");
for(int i=0; i<20; ++i){
    matmulNaive<<<grid, block>>>(dA, dB, dC, M, N, K);
    checkCuda(cudaGetLastError(), "timed launch");
}
checkCuda(cudaEventRecord(stop), "record stop");
checkCuda(cudaEventSynchronize(stop), "wait for stop");
float totalMs = 0.0f;
checkCuda(cudaEventElapsedTime(&totalMs, start, stop), "elapsed time");
std::printf("mean kernel time: %.3f us\n", totalMs*1000.0f/20.0f);
checkCuda(cudaEventDestroy(start), "destroy start event");
checkCuda(cudaEventDestroy(stop), "destroy stop event");
```

Windows示例沿用教程的RTX 4060 Laptop GPU（ `sm_89` ）。如果换设备，使用对应的编译目标。先将M、N、K设为1024，用对应kernel的调用编译并运行第一条采集命令，再切换到另一个kernel重新编译和采集。若程序一次运行就能启动两个kernel，两条命令可以共用同一个可执行文件。若要筛选第11次匹配的launch，可加 `--launch-skip 10` 。 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)

```powershell
nvcc -O2 -lineinfo -Xptxas=-v -arch=sm_89 .\matmul.cu -o .\matmul.exe
ncu --list-sections
ncu --kernel-name matmulNaive --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis_Tables -o naive_1024 .\matmul.exe
ncu --kernel-name matmulTiled --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis_Tables -o tiled_1024 .\matmul.exe
```

### 5.2 读报告时先比较哪些列

| 指标 | 读法 |
| --- | --- |
| L1/TEX Global Load Requests、Sectors、Sectors/Req | Requests和Sectors看总量，Sectors/Req看平均每次请求覆盖。比较时对齐活跃lane、访问宽度及广播 |
| L2读写sector或字节、L2读命中率 | 先看L2实际接到多少，再看其中多少命中。两版的命中率即使接近，缺失总量也可能相差很大 |
| DRAM read/write bytes和吞吐 | 按读写方向记录绝对字节，再结合带宽、时间及缓存入口流量判断瓶颈 |
| Shared load/store、bank conflicts、wavefront | 看shared是否承担了预期的复用，有多少额外分批服务 |
| Registers/thread、local流量、shared/block、occupancy | 检查分块是否推高资源占用，进而改变驻留warp和延迟隐藏能力 |

不同GPU和ncu版本的列名与可采事件可能不同。优先按界面中的表与单位对齐，用 `ncu --query-metrics` 确认具体指标。硬件计数器需要相应的采集权限。定义稳态计时、冷缓存采集或预热态采集后，记录到同一条实验记录里。 [Nsight Compute指标参考](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)

### 5.3 本机实测与待验证的假设

在RTX 4060 Laptop GPU上，用CUDA 12.6 NVRTC编译教程中的两个kernel并由CUDA Driver JIT执行。输入沿用教程的小整数填充，输出与独立的FP32矩阵乘结果逐元素一致，覆盖两个方阵和两个边界shape。计时用同一组输入与输出缓冲区，预热后交替取样，按5.1节的7组、每组20次计算中位数和范围。本轮使用默认GPU时钟策略。寄存器和shared分配由加载后的kernel属性查询得到，L2容量由设备属性查询得到。

| Shape / kernel | 逻辑global读写 MiB | 寄存器/线程 | Shared B/block | CUDA event ms，中位数［最小值–最大值］ |
| --- | ---: | ---: | ---: | ---: |
| 1024³ / naive | 8196 | 40 | 0 | 3.787［3.537–3.984］ |
| 1024³ / tiled | 516 | 38 | 2048 | 2.774［2.672–2.999］ |
| 2048³ / naive | 65552 | 40 | 0 | 30.243［27.701–32.366］ |
| 2048³ / tiled | 4112 | 38 | 2048 | 21.508［19.705–22.414］ |

分块版在这里快约1.37倍和1.41倍。本机L2标称容量为32 MiB，两组方阵的唯一张量足迹为12 MiB和48 MiB，但实际活跃工作集还受tile顺序、并发和缓存策略影响。本轮未采集硬件计数器，仍需实测来解释速度差。可先验证一个具体假设：分块版降低L2读流量，且降低幅度随shape变化。若两版的DRAM读量接近，再检查L1/TEX请求、L2读带宽、shared开销和访存依赖。

复测时，可按每个shape与kernel各填一行，直接补上这些列。

| Shape / kernel | L1 global load sectors | L2读 B / 读命中率 | DRAM读 B / 写 B | Shared bank conflicts |
| --- | ---: | --- | --- | ---: |
| 1024³ / naive | 待测 | 待测 | 待测 | 待测 |
| 1024³ / tiled | 待测 | 待测 | 待测 | 待测 |

## 6 把学习结果接进算子预测项目

用同一批记录做三个逐步加深的实验。

| 步骤 | 输入与输出 | 检验什么 |
| --- | --- | --- |
| 1. 流量基线 | shape、dtype、stride、访问表达式、tile与block配置 → FLOPs、逻辑请求、sector估计 | 和小shape手算结果、L1 global load计数对齐 |
| 2. 延迟基线及误差定位 | 同口径的实测L2和DRAM字节、独立测得的有效带宽、计算吞吐 → 延迟估计 | 暂用计数器给出流量，定位时间模型的偏差 |
| 3. 用静态特征预测 | 用访问形状、复用距离、目标设备容量等预测流量 → 延迟 | 把profiling留作标定、诊断与对照，测试时避免使用该样本实测计数器作为输入 |

第一轮把两个方阵用作调试样本，后续加不同长宽比、边界shape及tile配置，把完整shape或实现族分组后留出测试，避免同一个配置的多次计时落进两边。每个样本记录带符号相对误差 $e=(T_{\mathrm{pred}}-T_{\mathrm{meas}})/T_{\mathrm{meas}}$ ，汇总绝对相对误差的中位数与第90百分位数，并在有多个tile候选时检查能否选出快的实现。跨设备时保留FLOPs、布局、tile访问区域等工作负载描述，按设备重新建立存储边界和参数。项目介绍第1页的应用级平均响应时间目标，后续由其对应的应用级实验检验。 [项目介绍](./1120项目介绍.pptx) · [TileSight硬件抽象与实验](https://arxiv.org/html/2607.22432v1)

### 6.1 自测与参考答案

1. **同一个warp读连续FP32，首地址相对32 B边界偏移4 B，会多读多少？** 从4个sector变为5个，请求覆盖多32 B。观察外存时还要考虑是否命中缓存。
2. **朴素和分块版的逻辑global读差16倍，为什么实际耗时还未知？** 朴素版已有warp内合并与缓存复用。分块版引入shared访问和barrier。要把两版各级流量、指令和资源限制换成对应时间再比较。
3. **两版L2读命中率都是80%，L2接到的读sector分别是1000和200。** 同口径下，读缺失分别是200和40个sector。命中率应与分母一起读。
4. **算子预测器的DRAM字节预测准确，但时间明显偏小，先查什么？** 先核对计时和采集条件，再看设备带宽是否已达到模型假设，检查可发射warp、访存依赖、同步及执行波次。结合对应计数器挑一个因素做对照。

向导师汇报时，用一张SM到外存的读写路径图、一张两个MatMul版本的流量及时间对照表，以及一段误差解释。最好在表里给出一条独立验证过的结论，例如“逻辑global读量下降后，L2实际收到多少请求，DRAM流量变化是否足以解释观察到的加速”。
