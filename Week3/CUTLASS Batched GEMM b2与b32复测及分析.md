# CUTLASS Batched GEMM b2与b32复测及分析

2026年12月11日，在ICT185的 **NVIDIA A100-PCIE-40GB** 上复测同一个FP16 Batched GEMM内核。batch从2增到32，有效算量增加16倍，整批延迟中位数为8.351和8.504 µs，有效吞吐从0.502升至7.891 TFLOP/s。计数器显示，实际启动的线程块从2增到32， **全卡平均SM活跃度由1.44%升至22.79%** 。这组证据支持小矩阵的吞吐收益主要来自更多独立线程块并行执行。

## 1 配置与测量方法

- **设备与软件。** ICT185物理0号NVIDIA A100-PCIE-40GB，驱动575.64.03。使用CUDA 12.6在本机编译CUTLASS v3.9.2，提交 `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e` ，目标架构 `sm_80` 。计数器工具为Nsight Compute 2025.1.0。
- **算子。** $M/N/K=64/128/128$ ，CTA tile为128×128×32，两组都使用 `cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8` 。A行主序，B列主序，FP16输入，FP32累加，D为列主序FP32。 $\alpha=1$ ， $\beta=0$ 。测试变量是batch数。
- **独立计时。** 运行两轮，每轮b2和b32各5批，并交替先后顺序。每批预热50次，随后用CUDA Graph对100次调用计时，记录单次平均耗时。20批全部通过 `reference_device` 校验。开测前检查卡况， `pmon` 覆盖整轮采样，目标卡上未采到其他活跃作业。
- **计数器。** 两种配置分别采集3份Nsight Compute报告，每次由应用预热50次后捕获目标GEMM内核，使用应用重放，保留预热后的缓存状态并沿用服务器的频率设置。采集走直接kernel launch。Roofline使用这份报告内的时间和流量，独立延迟采用上一项的CUDA Graph计时。 [CUTLASS v3.9.2源码](https://github.com/NVIDIA/cutlass/tree/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e) · [Nsight Compute重放与缓存说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#reproducibility)

## 2 b32在相近时间内完成16倍算量

| 配置 | 第一轮5批均值（µs） | 第二轮5批均值（µs） | 10批中位数（µs） | 有效吞吐（TFLOP/s） |
| --- | --- | --- | ---: | ---: |
| b2 | 10.404、9.144、9.134、8.151、8.550 | 10.394、7.793、7.793、6.707、6.717 | 8.351 | 0.502 |
| b32 | 10.588、10.598、8.294、8.305、8.704 | 10.588、9.810、7.107、7.107、6.840 | 8.504 | 7.891 |

单次调用的有效算量为 $2QMNK$ ，其中 $Q$ 为batch数。b2处理4,194,304 FLOP，b32处理67,108,864 FLOP。吞吐按算量除以各自的10批中位数计算，b32约为b2的 **15.71倍** 。折算到每个矩阵，整批耗时分别摊到4.175和0.266 µs。应用等待整个b32完成的时间仍约为8.504 µs。

配对的b32/b2延迟比中位数为1.019，范围为0.908–1.259。第二轮同期SM频率采样为210–1185 MHz，其中包含各批之间的空闲时段。批间波动明显大于两组中位数的约1.8%差距，因此整批延迟宜解读为同一量级。

## 3 线程块与访存计数器

下表为每种配置3份报告的中位数。SM活跃度为全卡平均活跃周期除以平均总周期，反映参与工作的SM范围和各SM持续工作的时间。

| 指标 | b2 | b32 |
| --- | ---: | ---: |
| 实际grid（x, y, z） | 1, 1, 2 | 1, 1, 32 |
| 每块线程数 | 128 | 128 |
| 每线程寄存器 / 每块分配的共享内存 | 228 / 49 KiB | 228 / 49 KiB |
| 全卡平均SM活跃度 | 1.44% | 22.79% |
| Tensor Core流水线使用率，按全卡经过周期计 | 0.37% | 5.86% |
| Tensor流水线执行指令数 | 2,048 | 32,768 |
| L2读 / 写sector数 | 10,209 / 3,221 | 56,452 / 49,350 |
| L2吞吐率，占工具估算峰值 | 0.72% | 6.23% |
| DRAM读 / 写字节 | 0 / 38,016 | 0 / 196,224 |
| DRAM吞吐率，占工具估算峰值 | 0.18% | 1.15% |
| Nsight Compute内核时长（µs） | 13.536 | 12.000 |

- **批量增加扩大了全卡并行度。** 每组64×128的输出只需一个逻辑tile，实际grid确认batch映射到 `grid.z` 。每块资源用量一致，线程块和Tensor流水线指令数都增加16倍，全卡SM活跃度约增至15.8倍。
- **访存量增加，带宽利用率仍低。** 以32字节每sector折算，L2读写请求量约为0.430 MB和3.386 MB。预热后的采集窗口里，两组DRAM读计数均为0，同时L2仍有读请求，符合缓存复用输入的预期。DRAM写计数只覆盖当前内核采集窗口。 [Nsight Compute访存指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)

## 4 DRAM Roofline

对每次计数器采集，以有效算量除以实测DRAM读写字节数得到横坐标，以同份报告时长计算纵坐标。图中实心菱形是每种配置3次采集的坐标中位数，浅色圆点是单次采集结果。屋顶采用A100 40GB PCIe的规格上限，即1,555 GB/s DRAM带宽和312 TFLOP/s稠密FP16 Tensor Core算力。当前时钟与短任务可用并行度都会影响距离屋顶的余量。 [A100 40GB PCIe规格](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/A100-PCIE-Prduct-Brief.pdf#page=8) · [A100 FP16输入、FP32累加峰值](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

![A100 40GB PCIe上b2和b32的DRAM Roofline](./figs/cutlass-a100-pcie-40gb-b2-b32-roofline.png)

b2约为110.33 FLOP/byte、0.310 TFLOP/s，b32约为342.00 FLOP/byte、5.592 TFLOP/s。下面用同一批报告的指标检验基础Roofline，再把A100的线程块并行度引入模型。

## 5 加入线程块并行度的性能模型

### 5.1 基础Roofline的上限与实测差距

设 $F=2QMNK$ 为有效算量， $D$ 为实测DRAM读写字节， $I=F/D$ 为算术强度。基础Roofline用全卡算力 $P_{\mathrm{peak}}$ 和DRAM带宽 $B_{\mathrm{DRAM}}$ 给出吞吐上限。按这个上限完成该算量所需的时间，是模型的理想时间下界。

$$
P_{\mathrm{roof}}=\min\!\left(P_{\mathrm{peak}}, B_{\mathrm{DRAM}}I\right),
\qquad T_{\mathrm{lb}}=\frac{F}{P_{\mathrm{roof}}}
$$

| 配置 | 基础Roofline吞吐上限（TFLOP/s） | 理想时间下界（µs） | Nsight Compute实测时长（µs） | 实测速率 / 基础上限 |
| --- | ---: | ---: | ---: | ---: |
| b2 | 171.56 | 0.024 | 13.536 | 0.18% |
| b32 | 312.00 | 0.215 | 12.000 | 1.79% |

b2的横坐标位于斜线一侧，说明对这个算术强度，理想吞吐上限由带宽线给出。实际点距离该线很远，DRAM吞吐率中位数只有0.18%。b32的L2和DRAM吞吐率也分别只有6.23%和1.15%。这两组数据都缺少带宽饱和的证据。结合实际grid和较低的全卡SM活跃度，优先检查 **有多少SM能领到工作** 。这里用实测流量诊断已有结果。预测新用例时，DRAM流量需要由形状、tile、布局和缓存状态估算。 [NVIDIA Roofline解读](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)

### 5.2 用可参与的SM数修正算力上限

论文在昇腾上用组件活跃时间和执行效率排查低利用率。借鉴这个思路，在A100上先数独立输出tile，再检查活跃的SM有没有把计算流水线用满。这里每组矩阵只需一个输出tile，实际grid也确认一组对应一个线程块。A100共有108个SM，一个线程块只能在一个SM上执行，所以b2和b32任意时刻最多分别有2个和32个SM参与这次kernel。 [昇腾组件级Roofline论文，第4节](https://njuzyh.github.io/files/paper/ASPLOS25_Roofline.pdf#page=6) · [A100架构与SM数量](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

对本实验的普通分块和批量调度，用 $G$ 表示逻辑线程块数， $S=108$ 表示SM总数， $T_M,T_N$ 表示tile的输出尺寸。用线程块覆盖的SM比例缩放全卡算力，再与带宽上限取较小值。

$$
G=Q\left\lceil\frac{M}{T_M}\right\rceil
    \left\lceil\frac{N}{T_N}\right\rceil,\qquad
P_{\mathrm{CTA}}=P_{\mathrm{peak}}\frac{\min(G,S)}{S},\qquad
P_{\mathrm{adj}}=\min\!\left(P_{\mathrm{CTA}},B_{\mathrm{DRAM}}I\right)
$$

| 配置 | 线程块最多覆盖的SM比例 | 修正后的吞吐上限（TFLOP/s） | 修正后的时间下界（µs） | 实测速率 / 修正上限 |
| --- | ---: | ---: | ---: | ---: |
| b2 | 1.85% | 5.78 | 0.726 | 5.36% |
| b32 | 29.63% | 92.44 | 0.726 | 6.05% |

修正后，两组的理论吞吐上限相差16倍，理想时间下界相同。原因是batch扩大同时增加了有效算量和可用计算资源，每块的工作量相同。实测提供了对应证据： **每块的Tensor指令数都为1,024，全卡SM活跃度提高约15.8倍，独立计时的有效吞吐提高约15.7倍。** 修正上限仍采用规格峰值，实际时长还受频率、单块执行效率、片上访存等待以及启动和收尾影响。当前指标支持并行度增加的解释，量化各项耗时需要进一步采集调度与等待指标。

### 5.3 用b2估计b32的单轮延迟

对于这两个配置， $G\le S$ ，在理想调度下所有块可以放进同一轮，且每块执行相同数量的Tensor指令。一个简单的局部延迟模型是：在输入形状、tile和预热方式固定时，用b2的CUDA Graph延迟中位数8.351 µs作为单轮经验时间，由此估计b32也为8.351 µs。b32实测8.504 µs，预测低约1.8%，这一差别小于第2节观察到的批间波动。该检验只覆盖一个验证点，适合说明低并行度区间内 **吞吐随batch增长，整批延迟近似持平** 的现象。

若要检验模型在更多batch下的适用范围，可以固定形状和tile补测b8、b64及b128。b128的线程块数超过108，有机会观察SM覆盖饱和后延迟如何增长。再结合每个SM可同时驻留的线程块数、时钟和L2/DRAM流量，判断是否需要引入多轮调度和访存项。

## 6 原始记录与复现入口

ICT185上的目录是 `~/cutlass-b2-b32-a10040-20261211.yOIry8/` 。 `cases.json` 保留两个用例参数， `build.sh` 和 `capture.sh` 记录构建及采集命令， `timing/` 与 `timing-confirm/` 保存两轮逐批结果和原始日志， `profile/` 保存6份 `.ncu-rep` 、CSV和计数器汇总。 `gpu-processes.log` 、 `confirm-pmon.log` 和 `confirm-clocks.csv` 记录测量窗口的进程活动与采样频率。

