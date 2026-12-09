# CUDA与寒武纪MLU开源算子库及Benchmark选型

本周任务是在NVIDIA A100和寒武纪MLU580-X4上实测已有的开源算子，为后续算子性能预测建立延迟参照。 **首批覆盖CUTLASS、MLU-OPS和FlagGems三个仓库。** CUTLASS在A100上测GEMM和Batched GEMM，MLU-OPS在MLU580-X4上测四个BANG C算子，FlagGems在两张卡上测匹配输入的矩阵乘。统一使用设备侧延迟作为主指标，按各算子的输入和实现选择实验变量。本文为选型和测试安排，本次整理只查阅公开源码、文档和结果。

## 1 CUDA开源算子库

A100的计算能力为8.0，编译目标为 `sm_80` 。首批测FP16、BF16和FP32，并区分FP32 SIMT与使用TF32的Tensor Core路径。 [NVIDIA A100架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

| GitHub仓库 | 许可证 | 对应的算子实现与源码入口 | A100上的本周安排 |
| --- | --- | --- | --- |
| [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | BSD-3-Clause | CUDA C++模板实现，覆盖普通GEMM、Batched GEMM和Grouped GEMM，含SIMT与Tensor Core路径。 [GEMM源码](https://github.com/NVIDIA/cutlass/tree/main/include/cutlass/gemm) · [Profiler文档](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/profiler.md) | **首批。** 用 `cutlass_profiler` 扫描普通GEMM和同形状的批量GEMM，保留实现名称、正确性和CSV结果。 |
| [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | MIT | CUDA Tensor Core实现，包含FP8、FP4、BF16 GEMM和MoE用的Grouped GEMM。 [算子源码](https://github.com/deepseek-ai/DeepGEMM/tree/main/deep_gemm/include/deep_gemm/impls) · [硬件要求](https://github.com/deepseek-ai/DeepGEMM#requirements) | 暂缓。仓库要求SM90或SM100，A100是SM80。 |
| [meta-pytorch/MSLK](https://github.com/meta-pytorch/MSLK) | BSD-3-Clause | PyTorch GPU算子库。CUDA源码包含FP8逐行缩放的普通、Batched和Grouped GEMM，以及BF16、INT4等实现。 [CUDA GEMM源码](https://github.com/meta-pytorch/MSLK/tree/main/csrc/gemm/cutlass) · [兼容表](https://github.com/meta-pytorch/MSLK#release-compatibility-table) | 暂缓。软件包支持SM80，具体实现仍需逐个核对。 [BF16 Grouped GEMM调度源码](https://github.com/meta-pytorch/MSLK/blob/main/csrc/gemm/cutlass/bf16bf16bf16_grouped.cu) |
| [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) | MIT | FP32 SGEMM的多版CUDA实现，从朴素版逐步加入合并访存、共享内存分块、向量化访存、Warp分块和双缓冲。 [算子源码](https://github.com/siboehm/SGEMM_CUDA/tree/master/src/kernels) | 补充。同一个形状下采集多个SGEMM实现的延迟。 |
| [leimao/CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization) | MIT | FP32和FP16 GEMM的多版CUDA实现，包括不同分块和访存方案，以及FP16 WMMA实现。 [算子源码](https://github.com/leimao/CUDA-GEMM-Optimization/tree/main/src) · [计时入口](https://github.com/leimao/CUDA-GEMM-Optimization#run-cuda-kernels) | 补充。用仓库现成的FP32、FP16计时入口采集不同实现，计时范围与主测试统一。 |
| [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) | Apache-2.0 | 面向LLM推理的FP16激活 × INT4权重矩阵乘。 [CUDA内核](https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu) · [Benchmark脚本](https://github.com/IST-DASLab/marlin/blob/master/bench.py) | 可选扩展。首批完成后，用自带脚本补充A100量化矩阵乘样本。 |
| [tgale96/grouped_gemm](https://github.com/tgale96/grouped_gemm) | Apache-2.0 | 轻量PyTorch扩展，提供基于CUTLASS的Grouped GEMM，仓库benchmark使用BF16输入。默认cuBLAS路径逐项启动GEMM。 [CUDA实现](https://github.com/tgale96/grouped_gemm/blob/main/csrc/grouped_gemm.cu) · [Benchmark脚本](https://github.com/tgale96/grouped_gemm/blob/main/benchmark.py) | 可选扩展。测MoE式不同组大小的BF16 GEMM，启用并核对CUTLASS路径。 [构建说明](https://github.com/tgale96/grouped_gemm#compiling-from-source) |

## 2 寒武纪MLU开源算子库与公开教程

寒武纪的CNNL版本说明列出了MLU580支持。MLU580-X4在现有环境中可用的CNCC编译目标仍待核对。实际测试前记录板卡型号、驱动、CNToolkit和CNNL版本，并用小规模测例确认所选MLU-OPS版本能完成编译、正确性检查和计时。 [CNNL版本说明](https://sdk.cambricon.com/static/independent/CNNL/1.23.2/releasenote/1.23.2/build/html/cnnl.html) · [MLU-OPS版本说明](https://github.com/Cambricon/mlu-ops/blob/master/docs/release_notes/mlu_ops.rst) · [默认编译目标](https://github.com/Cambricon/mlu-ops/blob/master/CMakeLists.txt)

| GitHub仓库 | 许可证 | 对应的算子实现与源码入口 | MLU580-X4上的本周安排 |
| --- | --- | --- | --- |
| [Cambricon/mlu-ops](https://github.com/Cambricon/mlu-ops) | MIT | 官方BANG C算子库。源码算子包括 `abs` 、 `sqrt` 、 `nms_rotated` 、 `voxelization` 、多尺度可变形注意力和MoE Dispatch。算子清单的 `MLU Source Op` 列标明公开设备侧实现的条目。 [算子清单](https://github.com/Cambricon/mlu-ops/blob/master/docs/MLU-OPS-OpList.md) · [BANG C源码](https://github.com/Cambricon/mlu-ops/tree/master/kernels) | **首批。** 先用 `abs` 和 `sqrt` 验证环境，再测旋转NMS和多尺度可变形注意力前向。优先复用GTest测例，读取 `hardware_time_mlu` 。 [性能验收说明](https://github.com/Cambricon/mlu-ops/blob/master/docs/MLU-OPS-Performance-Acceptance-Standard.md) · [计时输出字段](https://github.com/Cambricon/mlu-ops/blob/master/tools/perf_analyse/analysis_suite/cfg/config.py) |
| [flagos-ai/FlagGems](https://github.com/flagos-ai/FlagGems) | Apache-2.0 | 寒武纪后端有Triton实现的普通矩阵乘 `mm` 、批量矩阵乘 `bmm` 和逐元素乘 `mul` 。 [寒武纪后端源码](https://github.com/flagos-ai/FlagGems/tree/master/src/flag_gems/runtime/backend/_cambricon/ops) · [依赖配置](https://github.com/flagos-ai/FlagGems/blob/master/pyproject.toml) | **首批。** 在A100和MLU580-X4上测同一组FP16 `mm` 和 `bmm` ，确认实际分派到各自的FlagGems实现。 |
| [Cambricon/torch_mlu](https://github.com/Cambricon/torch_mlu) | BSD-3-Clause条款 | PyTorch的MLU后端。公开的BANG C内核包括Fused Adam和Fused L2 Norm。框架 `mm` 和 `bmm` 也可提供库接口基线，测量时记录实际分派路径。 [BANG C源码](https://github.com/Cambricon/torch_mlu/tree/r1.22_pt2.1.0/torch_mlu/csrc/aten/operators/bang) · [许可证原文](https://github.com/Cambricon/torch_mlu/blob/r1.22_pt2.1.0/LICENSE) | 备选。补充融合算子样本，或在已配套的PyTorch环境中记录框架基线。 |
| [CambriconECO/BANGC_Gemm_Tutorial](https://github.com/CambriconECO/BANGC_Gemm_Tutorial) | 待核实 | 公开的BANG C GEMM教学实例，按GDRAM、NRAM、卷积指令、多核并行、SRAM和流水线逐步优化。README记录的验证环境为Neuware 1.6.1。 [教学步骤](https://github.com/CambriconECO/BANGC_Gemm_Tutorial#readme) · [示例源码](https://github.com/CambriconECO/BANGC_Gemm_Tutorial/blob/master/3_gemm_CONV/gemm_CONV.mlu) | 本周暂缓，待核实许可证和当前SDK兼容性。 |

## 3 本周算子选取

| 顺序 | 设备 | 仓库和算子 | 首批实验变量与测量重点 |
| --- | --- | --- | --- |
| 1 | A100 | CUTLASS，普通GEMM和Batched GEMM | 普通GEMM先选定内核与tile，扫描 `(M, N, K)` ，覆盖方阵、小M长矩形和边界尺寸，按FP32、FP16和BF16分别采样。再取3个代表形状，每个比较2–3个可用的线程块tile `(tile_M, tile_N, tile_K)` 。Batched GEMM先选FP16和BF16，在选定形状下扫描批量数。 |
| 2 | MLU580-X4 | MLU-OPS， `abs` 、 `sqrt` | 改变输入元素数，先用小规模测例验证工具链、正确性和设备计时，再扩大输入规模。 |
| 3 | A100、MLU580-X4 | FlagGems， `mm` 、 `bmm` | 两端复用同一套FP16输入、布局和形状清单。 `mm` 扫 `(M, N, K)` ， `bmm` 再选几组批量数。沿用各后端的默认选核策略，核对实际分派，能获取时记录tile。 |
| 4 | MLU580-X4 | MLU-OPS， `nms_rotated` 、 `ms_deform_attn_forward` | 旋转NMS先扫候选框数，再用同一候选框数量对照不同重叠程度，并记录分数与阈值。可变形注意力前向分别改变查询数或采样点数，并记录各层空间尺寸。 |
| 补充 | A100 | SGEMM_CUDA、CUDA-GEMM-Optimization | 对同一个FP32形状采集朴素、分块和分块优化版等多个实现。优先复用本周已有的FP32方阵规模。 |
| 可选 | A100 | grouped_gemm、Marlin | 若首批进度允许，再扩展BF16 Grouped GEMM以及FP16 × INT4量化GEMM。 |

Tile对照采用相同的问题形状、精度和布局。若更换tile时流水级数、Warp配置或Split-K一并变化，每条测例记录完整内核配置，结果用于比较配置整体的影响。 [CUTLASS Profiler参数](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/profiler.md#gemm)

本周已有FP32且 $M=N=K=1024$ 的CUDA朴素版和共享内存分块版实测，可作为相同形状下的本地实现对照。沿用该规模时，继续记录缓冲区复用和预热条件。 [MatMul三版实现性能实测与访存分析](./MatMul三版实现性能实测与访存分析.md)

## 4 首批仓库已有的Benchmark及复用方式

已查到三个仓库各自的单算子测试入口。目前尚未查到同时覆盖上述实现、并在A100和MLU580-X4上按同一口径测量的公开数据集。

| 仓库和算子 | 已有Benchmark | 本周复用方式 |
| --- | --- | --- |
| CUTLASS的GEMM、Batched GEMM | 官方 `cutlass_profiler` 支持按 `M/N/K` 、批量数、精度和kernel扫描，可用cuBLAS校验并导出CSV。 | 直接用Profiler测A100。维护本项目的形状清单并保留每条结果对应的kernel名称、配置和校验状态。 [Profiler文档](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/profiler.md) |
| MLU-OPS的 `abs` 、 `sqrt` 、 `nms_rotated` 、 `ms_deform_attn_forward` | 四项都有官方GTest执行器。框架读取 `pb/prototxt` 测例，输出设备时间和接口时间。 `perf_analyse` 支持汇总重复测试并对比两份XML。 | 复用执行器、参考结果校验和计时。仓内主要提供少量示例测例，按本次规模扫描补齐输入，尤其是旋转NMS的候选框和可变形注意力的采样配置。提取 `hardware_time_mlu` 作为延迟来源。 [测试源码](https://github.com/Cambricon/mlu-ops/tree/master/test/mlu_op_gtest/pb_gtest/src/zoo) · [GTest指南](https://github.com/Cambricon/mlu-ops/blob/master/docs/GTest-User-Guide-zh.md) · [性能分析工具](https://github.com/Cambricon/mlu-ops/tree/master/tools/perf_analyse) |
| FlagGems的 `mm` 、 `bmm` | 两项均有FP16/BF16 benchmark，支持不同矩阵布局，以PyTorch路径作为对照。 | 两张卡用同一份FP16形状清单，核对实际分派的内核，记录两端的绝对延迟。相对PyTorch的加速比可作各端的补充指标。 [mm benchmark](https://github.com/flagos-ai/FlagGems/blob/master/benchmark/test_mm.py) · [bmm benchmark](https://github.com/flagos-ai/FlagGems/blob/master/benchmark/test_bmm.py) |

项目脚本主要负责统一测例、记录实际实现并汇总结果，计时和校验复用上游入口。 **正式预测标签来自A100和MLU580-X4上的设备侧实测延迟。** 公开数据用于参考字段和核对量级。

## 5 纳入预测测试集的记录要求

- **主标签** 采用预热后的设备侧延迟中位数，单位统一为µs。若工具只提供均值，可重复执行计时批次，记录各批次的平均延迟，再计算批次中位数，并注明统计口径。分配、主机与设备间传输、JIT和自动调优移到计时区间外。一次算子调用包含多个kernel时，记录设备端完整算子路径的测量范围。
- **每条样本** 记录设备型号、工具链版本、仓库commit、实际使用的kernel或库路径、可获取的tile及内核配置、输入和输出形状、数据类型与累加精度、布局、预热和重复次数、输入复用方式、延迟及正确性结果。保留Profiler CSV、GTest XML或FlagGems原始日志，以便核对汇总结果。计时有效且通过校验后再进入测试集。
- **后续划分** 若评估对未见过的实现的预测能力，按内核实现分组留出，同一实现对应的不同形状作为一组。跨平台配对样本沿用相同的输入、形状和计时口径，同时保留各设备的实现标识。
