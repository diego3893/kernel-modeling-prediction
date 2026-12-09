# Week3 Benchmark 实测结果汇总

截至2026年12月9日，三个开源算子库在A100和MLU580-X4上共取得 **344条正式延迟标签、1720批计时记录** 。其中A100有94条，MLU580-X4有250条。正式数据于12月7日采集，全部通过各自的参考输出校验，且均关联实际内核。Week3还包含12月4日的CPU与CUDA MatMul三版实验，见第5节。 [统一仓库与复现说明](../../kernel-benchmark/README.md) · [本周选型文档](./CUDA与寒武纪MLU开源算子库及Benchmark选型.md)

## 1 正式结果总表

**一个测试用例在一张物理卡上对应一条正式延迟标签。** 每批100次，先求单次平均耗时，再取这个用例在这张卡上的5批均值的中位数。下表按算子展示标签数量和组内最小、最大延迟。具体用例的延迟和配置见逐标签CSV。

| 设备与实现 | 算子及正式索引 | 用例数 | 标签 / 批次 | 组内标签最小–最大（µs） | 逐标签数据 |
| --- | --- | ---: | ---: | ---: | --- |
| A100 1号卡，CUTLASS v3.9.2 | [GEMM](../../kernel-benchmark/cuda/A100/CUTLASS/gemm/results/official.json) | 42 | 42 / 210 | 6.011–1197.560 | [CSV](../../kernel-benchmark/cuda/A100/CUTLASS/gemm/results/a100-gemm-20261207/labels.csv) |
| A100 1号卡，CUTLASS v3.9.2 | [Batched GEMM](../../kernel-benchmark/cuda/A100/CUTLASS/batched_gemm/results/official.json) | 18 | 18 / 90 | 5.652–13.660 | [CSV](../../kernel-benchmark/cuda/A100/CUTLASS/batched_gemm/results/a100-gemm-20261207/labels.csv) |
| A100 1号卡，FlagGems | [mm](../../kernel-benchmark/cuda/A100/FlagGems/mm/results/official.json) | 16 | 16 / 80 | 4.608–99.912 | [CSV](../../kernel-benchmark/cuda/A100/FlagGems/mm/results/a100-gemm-20261207/labels.csv) |
| A100 1号卡，FlagGems | [bmm](../../kernel-benchmark/cuda/A100/FlagGems/bmm/results/official.json) | 18 | 18 / 90 | 2.437–19.251 | [CSV](../../kernel-benchmark/cuda/A100/FlagGems/bmm/results/a100-gemm-20261207/labels.csv) |
| MLU580-X4 4–7号卡，MLU-OPS v1.8.1 | `abs` | 15 | 60 / 300 | 1.130–29.890 | MLU-OPS共用CSV |
| MLU580-X4 4–7号卡，MLU-OPS v1.8.1 | `sqrt` | 16 | 64 / 320 | 1.250–30.980 | MLU-OPS共用CSV |
| MLU580-X4 4–7号卡，MLU-OPS v1.8.1 | `nms_rotated` | 12 | 48 / 240 | 635.000–59465.070 | MLU-OPS共用CSV |
| MLU580-X4 4–7号卡，MLU-OPS v1.8.1 | `ms_deform_attn_forward` | 11 | 44 / 220 | 66.770–4660.630 | MLU-OPS共用CSV |
| MLU580-X4 4号卡，FlagGems | [mm](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/mm/results/official.json) | 16 | 16 / 80 | 2.660–179.580 | [CSV](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/mm/results/mlu580x4-20261207-final/labels.csv) |
| MLU580-X4 5号卡，FlagGems | [bmm](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/bmm/results/official.json) | 18 | 18 / 90 | 3.230–30.170 | [CSV](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/bmm/results/mlu580x4-20261207-final/labels.csv) |
| **合计** | | | **344 / 1720** | | |

MLU-OPS四个算子共用一个CSV，按 `operator` 筛选。同一用例在4–7号卡上各有一行，按 `(case_id, physical_card)` 找到对应标签。正式索引提供逐批记录的路径。 [MLU-OPS逐标签CSV](../../kernel-benchmark/Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/mlu580-v181-idle-4567-20261207/labels.csv) · [MLU-OPS正式索引](../../kernel-benchmark/Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/official.json)

例如，A100 1号卡上FP16、 `M=N=K=1024` 、tile为128×128×32的CUTLASS GEMM，五批均值依次为17.1725、17.1827、17.2134、17.2032、17.2032 µs。这一条的正式标签是 **17.2032 µs** 。换一个tile，就有另一条标签。 [GEMM逐批记录](../../kernel-benchmark/cuda/A100/CUTLASS/gemm/results/a100-gemm-20261207/observations.csv)

## 2 A100 CUTLASS

- 普通GEMM覆盖8种 `M/N/K` 和三种计算路径，每种精度14条。FP32用SIMT，FP16和BF16用Tensor Core。三种代表形状各比较3种tile。Batched GEMM覆盖3种形状、FP16/BF16和批量2、8、32。
- FP16方阵 `M=N=K=1024` 的3种tile耗时分别为128×128×32的17.203 µs、256×128×32的31.078 µs、128×256×32的31.590 µs。同一形状下，最慢配置的延迟为最快配置的1.84倍。
- 按有效矩阵乘工作量计算，已采样用例中的最高吞吐为普通GEMM的191.37 TFLOP/s（FP16，2048³）和Batched GEMM的78.66 TFLOP/s（BF16， `M/N/K=128/512/256` ，batch 32）。
- 使用CUDA 12.6、 `sm_80` 和 `cutlass_profiler` 。每批预热50次，通过CUDA Graph计时，300批均通过 `reference_device` 校验。A行主序、B列主序、输出列主序FP32，FP32累加， `alpha=1` 、 `beta=0` 。本周没有独立的cuBLAS延迟数据。FlagGems使用行主序输出且输出精度与输入相同，比较它与CUTLASS的延迟时需同时注明输出规格。 [CUTLASS测量与复现说明](../../kernel-benchmark/cuda/A100/CUTLASS/README.md)

## 3 MLU-OPS与空闲卡复测

MLU-OPS v1.8.1使用CNToolkit 4.7.2、CNNL 2.1.829和官方GTest。GTest用CNRT notifier测设备侧时间，单独保留接口耗时。4–7号卡各自独立完成全套用例，合计通过24次空闲检查。算子使用该版本默认调度，正式标签保留内核名。

| 算子 | 主要变量 | 首轮批次相对极差中位数 | 正式空闲轮批次相对极差中位数 |
| --- | --- | ---: | ---: |
| `abs` | FP32/FP16元素数，含非对齐边界 | 20.1314% | 0.4409% |
| `sqrt` | FP32/FP16元素数，最大4194304 | 28.2165% | 0.8830% |
| `nms_rotated` | 候选框32–1024，互不相交与高重叠 | 0.0406% | 0.0009% |
| `ms_deform_attn_forward` | 查询数1–1024，每层采样点数1–16 | 16.9967% | 0.0522% |

批次相对极差为5批均值的最大值减最小值，再除以中位数。正式数据中仍有9条逐元素标签的相对极差超过10%。首轮0–2号卡有约21 GiB显存占用，后来在空闲2号卡上用相同输入短跑，三个原本高波动的用例降至0.25%或以下。短跑与整轮的执行顺序和规模有差别，现有记录无法确定各因素对波动的贡献。首轮、空闲短跑以及因占用中止的记录均保留在历史目录。 [MLU-OPS空闲检查、波动及历史归档](../../kernel-benchmark/Cambricon/MLU580-X4/MLU-ops-v1.8.1/README.md)

候选框数量相同时，输入内容也会影响旋转NMS耗时。以4号卡的1024框为例，互不相交和高重叠分别为59.465 ms、20.278 ms。同一卡上，可变形注意力固定每层4个采样点时，查询数从1增至1024，耗时从66.92 µs增至4660.63 µs。FP16 `abs` 的4194304元素规格在空闲3号卡复测时仍报设备地址越界，本周无有效延迟标签。 [正式延迟标签](../../kernel-benchmark/Cambricon/MLU580-X4/MLU-ops-v1.8.1/results/mlu580-v181-idle-4567-20261207/labels.csv)

## 4 FlagGems跨平台结果

两边复用同一套清单，覆盖FP16/BF16、A行主序、B列主序和行主序输出。 `mm` 有8种形状， `bmm` 有3种形状与批量2、8、32。两边各预热50次，用各自的设备事件和Graph计时，校验输出后另行追踪内核。A100分派到 `mm_kernel_general` 和 `bmm_kernel` ，MLU分派到 `mm_kernel` 和 `bmm_kernel` 。tile由上游自动选择，MLU在 `tuned_config` 中记录实际配置。 [A100配置与复现](../../kernel-benchmark/cuda/A100/FlagGems/README.md) · [MLU配置与复现](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/README.md)

| 算子 | 配对用例数 | MLU/A100延迟比范围 | 配对延迟比中位数 | MLU延迟更低的用例数 |
| --- | ---: | ---: | ---: | ---: |
| `mm` | 16 | 0.39–1.92 | 1.02 | 8 |
| `bmm` | 18 | 1.24–3.50 | 1.57 | 0 |

按 `case_id` 配对后逐项相除，再汇总比值。FP16 `mm` 的128³用例在A100和MLU上分别为4.608、2.870 µs，2048³用例分别为99.912、179.580 µs。FP16 `bmm` 的 `M/N/K=128/512/256` 、batch 32用例分别为19.159、30.170 µs。对比反映两套软硬件组合的实际延迟，当前结果无法单独量化芯片差异。 [A100正式数据](../../kernel-benchmark/cuda/A100/FlagGems/README.md) · [MLU正式数据](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/README.md)

**本次MLU bmm的版本差异。** A100两项和MLU `mm` 使用提交 `2f40eaf6` 。该提交的寒武纪 `bmm` 传入 `task_type="block"` ，现有Triton `3.2.0+mlu1.7.2` 在JIT阶段不识别该参数。因此18条MLU `bmm` 标签使用未修改的兼容上游提交 `b684fbc7` 。两版的FP16/BF16均沿用分块和FP32累加，较新的版本还改变了自动调优的接入方式，并增加FP64累加分支。标签和正式索引记录了实际源码提交。 [版本差异与上游变更入口](../../kernel-benchmark/Cambricon/MLU580-X4/FlagGems/README.md#本次-bmm-的版本差异)

## 5 Week3 MatMul三版实验

12月4日在ICT107服务器上测试FP32、 `M=N=K=1024` 、两个输入均为行主序的MatMul，GPU两版输出均与单线程CPU参考逐元素一致。本实验使用7个样本的算术均值，下面三项独立于344条正式标签。

| 实现 | 平均计算耗时（ms） | 有效吞吐（GFLOP/s） |
| --- | ---: | ---: |
| Xeon Gold 6430单线程三重循环 | 6289.53 | 0.341 |
| A100 CUDA朴素版 | 0.6883 | 3120 |
| A100 CUDA共享内存分块版 | 0.4624 | 4644 |

共享内存分块使kernel快1.49倍。Nsight Compute记录的L1/TEX全局读sector数从134217527降到16685548，L2读sector数只下降约2.57%。输入输出经主机传输时，按拷入、计算、拷回的独立均值估算，整体约快1.14倍。CPU对照先转置B，计算阶段为765.74 ms，转置单次为8.66 ms。 [三版实验记录、硬件计数器与原始文件位置](./MatMul三版实现性能实测与访存分析.md)

## 6 预测数据使用口径

- CUDA主标签列为 `latency_us` ，MLU为 `device_latency_us` ，统一用µs。保留设备、物理卡、源码提交、实际内核、形状、精度、布局和可获得的tile。CUTLASS记录指定的tile，MLU FlagGems记录实测选中的tile，MLU-OPS沿用默认切分。
- MLU-OPS用 `(case_id, physical_card)` 唯一定位标签。同一用例在多张卡上的结果可按 `case_id` 一起划入训练集或测试集，防止同一输入配置跨集合。FlagGems的跨平台分析也可按同一 `case_id` 成对保留。
- 优先从各正式索引取标签。验证异常和重复波动时回到逐批及原始记录。MLU-OPS的旧轮对照和MatMul学习实验各自保留测量口径。 [仓库总索引](../../kernel-benchmark/README.md)
