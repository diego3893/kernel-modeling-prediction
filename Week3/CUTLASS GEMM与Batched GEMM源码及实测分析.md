# CUTLASS GEMM与Batched GEMM源码及实测分析

把Week3的共享内存分块MatMul看成一个起点。普通GEMM让CUDA线程块各算一块输出矩阵。Batched GEMM把这套分块计算应用到多组独立输入，每个线程块还要知道自己在算哪一组。对照代码时，先追踪矩阵地址，再看线程块如何分工，最后用A100的实测数据判断分批执行带来了多少吞吐。 [Week3 MatMul三版实验](./MatMul三版实现性能实测与访存分析.md) · [Week3 Benchmark实测汇总](<./Week3 Benchmark 实测结果汇总.md>)

## 1 计算公式与地址

普通GEMM计算 $D=\alpha AB+\beta C$ 。A是 $M\times K$ ，B是 $K\times N$ ，C和D是 $M\times N$ 。每个输出元素沿K维做一次长度为K的点积。12月7日的实测设置 $\alpha=1$ 、 $\beta=0$ ，因此计算语义是 $D=AB$ 。性能分析按一次乘加计2 FLOP，普通GEMM的有效工作量为 $2MNK$ 。

用 $Q$ 表示批量大小，避免与矩阵B混淆。第 $q$ 组计算 $D_q=\alpha A_qB_q+\beta C_q$ ，共做 $2QMNK$ FLOP。每组使用相同的 $M,N,K$ ，输出之间没有数学依赖。Strided Batched GEMM的地址由 **组间偏移 + 矩阵内偏移** 组成。 `ld` 是矩阵内相邻两行或两列的跨度， `s` 是相邻两组矩阵首元素的距离，单位都是元素。

| 矩阵与布局 | 元素下标，含组号 `q` | 单组紧密存储的 `ld` | 紧密堆叠的组间距 |
| --- | --- | ---: | ---: |
| A行主序 | `q*sA+m*lda+k` | `K` | `M*K` |
| B列主序 | `q*sB+n*ldb+k` | `K` | `K*N` |
| C或D列主序 | `q*sC+n*ldc+m` 或 `q*sD+n*ldd+m` | `M` | `M*N` |

以实测中的 $M/N/K=64/128/128$ 为例，假设各组紧密堆叠，A和B的 `ld` 都是128，D的 `ld` 是64。第3组（从0计数）中 `D[5, 11]` 的线性下标是 `3*8192+11*64+5 = 25285` 。指针表达式 `d+25285` 会按 `float` 元素大小换算为字节位移。有填充或交错存储时，应从真实布局取得 `ld` 和 `s` 。

## 2 从一个CPU参考函数读懂两种实现

参考实现中， `gemm_reference()` 只计算一组。 `batched_gemm_reference()` 的外层循环只负责定位每组矩阵，再调用同一个函数。这里C和D都是列主序，分别保留各自的leading dimension和组间距。调用者提供有效缓冲区，D各组占用的地址区间互不重叠。

```cpp
#include <cstdint>

void gemm_reference(int m, int n, int k, float alpha, const float* a, int lda,
                    const float* b, int ldb, float beta, const float* c, int ldc,
                    float* d, int ldd){
    for(int col=0; col<n; ++col){
        for(int row=0; row<m; ++row){
            float accum = 0.0f;
            for(int depth=0; depth<k; ++depth){
                accum += a[std::int64_t{row}*lda+depth]*b[std::int64_t{col}*ldb+depth];
            }
            const float source = beta!=0.0f ? c[std::int64_t{col}*ldc+row] : 0.0f;
            d[std::int64_t{col}*ldd+row] = alpha*accum+beta*source;
        }
    }
}

void batched_gemm_reference(int m, int n, int k, int batch_count, float alpha,
                            const float* a, int lda, std::int64_t stride_a,
                            const float* b, int ldb, std::int64_t stride_b,
                            float beta, const float* c, int ldc, std::int64_t stride_c,
                            float* d, int ldd, std::int64_t stride_d){
    for(int batch=0; batch<batch_count; ++batch){
        gemm_reference(m, n, k, alpha, a+batch*stride_a, lda, b+batch*stride_b, ldb,
                       beta, c+batch*stride_c, ldc, d+batch*stride_d, ldd);
    }
}
```

读GPU代码时，仍然能看到这两部分的对应关系。坐标 `row` 和 `col` 扩展成CTA（CUDA线程块）的输出tile及tile内部的线程分工， `depth` 循环变成沿K方向推进的分块MMA主循环，最后一行的缩放与写回交给 **epilogue** 。不同batch的地址偏移可以由不同CTA同时计算。

## 3 对照CUTLASS示例与实际Profiler路径

### 3.1 主机侧如何传参

从本地两个示例开始。普通示例构造 `device::Gemm::Arguments` ，提交矩阵尺寸、四个矩阵的 `TensorRef` 以及 `alpha/beta` 。批量示例使用 `device::GemmBatched` ，在每个 `TensorRef` 后多传一个组间距，最后传 `batch_count` 。以下是教学调用片段。 `a/b/c/d` 是已经分配的设备指针， `lda/ldb/ldc/ldd` 和 `stride_a/b/c/d` 由调用者按真实布局设置。模板选FP32以便阅读，布局选为实测所用的A行主序、B和输出列主序。 [本地普通示例](../../../cutlass-gemm/examples/00_basic_gemm/basic_gemm.cu) · [本地批量示例](../../../cutlass-gemm/examples/05_batched_gemm/batched_gemm.cu)

```cpp
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_batched.h"

using RowMajor = cutlass::layout::RowMajor;
using ColumnMajor = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, RowMajor, float, ColumnMajor,
                                         float, ColumnMajor>;
using BatchedGemm = cutlass::gemm::device::GemmBatched<float, RowMajor, float, ColumnMajor,
                                                        float, ColumnMajor>;

// 调用片段分别放在自己的主机函数内。
Gemm::Arguments gemm_args({m, n, k}, {a, lda}, {b, ldb}, {c, ldc}, {d, ldd}, {alpha, beta});
cutlass::Status gemm_status = Gemm{}(gemm_args);

BatchedGemm::Arguments batched_args(
    {m, n, k}, {a, lda}, stride_a, {b, ldb}, stride_b,
    {c, ldc}, stride_c, {d, ldd}, stride_d, {alpha, beta}, batch_count);
cutlass::Status batched_status = BatchedGemm{}(batched_args);
```

官方批量示例把A、B、C都声明为列主序，并把各组B的同一列相邻存放。因此B在组内跨一列要走 `ldb=K*Q` 个元素，跨一组却只走 `batch_stride_B=K` 个元素。这能用同一条地址公式解释。示例还有一个 `GemmArray` 分支，传设备上的指针数组来指定每组首地址，适合首地址间距不固定但形状相同的情况。各组的 $M,N,K$ 也不同时，可继续阅读Grouped GEMM。 [v3.9.2批量示例](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/examples/05_batched_gemm/batched_gemm.cu#L245) · [本地Grouped GEMM示例](../../../cutlass-gemm/examples/24_gemm_grouped)

### 3.2 线程块拿到组号后做什么

在示例对应的 `kernel/gemm_batched.h` 中，先搜索 `get_batch_idx()` ，再顺着四处 `add_pointer_offset()` 阅读。swizzle从 `blockIdx.z` 取得起始组号，tile坐标决定当前CTA计算输出矩阵的哪一块。迭代器在矩阵内tile地址上再叠加 `batch_idx*stride_X` 。接下来 `mma()` 沿K维累加，epilogue按对应组的C和D地址处理结果。源码的外层循环用 `gridDim.z` 步进组号，所以同一CTA还可以处理后续组。本次讨论的批量2、8、32可以直接从每组一套输出tile来理解。 [批量内核的组号与A/B偏移](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/include/cutlass/gemm/kernel/gemm_batched.h#L140-L214) · [批量swizzle](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/include/cutlass/gemm/threadblock/threadblock_swizzle.h#L241-L296)

| 阅读维度 | 普通GEMM | Strided Batched GEMM |
| --- | --- | --- |
| 输出区分 | 一个 $M\times N$ 矩阵中的tile | 先选组号，再选该组的输出tile |
| A/B搬运与计算 | 在块内沿K加载tile，执行MMA并累加 | 每组复用相同的分块和MMA方式，读取各组对应地址 |
| Epilogue | 处理一个输出矩阵的C和D | 以同样的公式处理当前组的C和D |
| 可并行任务 | 同一输出矩阵的多个tile | 多组独立矩阵的输出tile可一起调度 |

### 3.3 Week3测的是哪段代码

工作区根目录的 `cutlass-gemm/` 来自后来拉取的 `main` 提交 `53cf432ba915` 。12月7日正式测试固定在 **v3.9.2** 的 `ad7b2f5e84fc` ，由 `measure_cutlass.py` 调用 `cutlass_profiler --operation=Gemm` ，传入 `--batch-count` 及内核名过滤器。Profiler使用通用GEMM实现，普通用例走 `kGemm` ，批量大于1时切到 `kBatched` 。 `GemmUniversalOperation` 将模式和四个batch stride传给算子， `kernel/gemm_universal.h` 的 `kBatched` 分支用tile坐标的第三维选组，再分别修正A/B和C/D的指针。阅读实测路径时可直接沿这三个入口跟踪。 [本地测量脚本](../../kernel-benchmark/CUDA/A100/measure_cutlass.py) · [v3.9.2 Profiler配置](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/tools/profiler/src/gemm_operation_profiler.cu#L220-L252) · [通用算子封装](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/tools/library/src/gemm_operation.h#L555-L639) · [通用内核的批量分支](https://github.com/NVIDIA/cutlass/blob/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e/include/cutlass/gemm/kernel/gemm_universal.h#L471-L628)

## 4 用Week3数据解释性能

### 4.1 先固定形状，再观察批量

在物理1号A100上，普通GEMM有42条正式标签，覆盖FP32 SIMT、FP16与BF16 Tensor Core。Batched GEMM有18条，覆盖FP16和BF16 Tensor Core。每批预热50次，用CUDA Graph计时100次，取5批单次平均耗时的中位数。每次Batched GEMM调用处理整个批次，所以其设备侧延迟是 $T(Q)$ ， $T(Q)/Q$ 是把总时间平摊到每个矩阵的成本。有效吞吐是 $2QMNK/T(Q)$ 。 [CUTLASS测量说明](../../kernel-benchmark/CUDA/A100/CUTLASS/README.md)

下表固定FP16输入、FP32累加和输出、128×128×32 CTA tile，读取同一个 `cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8` 内核的正式结果。为解释并行度，逻辑输出tile数按 $Q\lceil M/128\rceil\lceil N/128\rceil$ 计算。它计数的是输出分块任务，实际调度还要经过swizzle并受每个CTA的资源占用约束。 [Batched GEMM正式标签](../../kernel-benchmark/CUDA/A100/CUTLASS/batched_gemm/results/a100-gemm-20261207/labels.csv)

| $M/N/K$ | 逻辑tile数，批量2 / 8 / 32 | $T(2)$（µs） | $T(8)$（µs） | $T(32)$（µs） | $T(32)/32$（µs/矩阵） |
| --- | --- | ---: | ---: | ---: | ---: |
| 64/128/128 | 2 / 8 / 32 | 5.652 | 5.673 | 5.755 | 0.180 |
| 256/256/128 | 8 / 32 / 128 | 6.113 | 6.205 | 10.086 | 0.315 |
| 128/512/256 | 8 / 32 / 128 | 7.793 | 7.895 | 13.660 | 0.427 |

- **小矩阵可以摊薄每组成本。** 64/128/128每组只有1个输出tile。批量从2增到32，计算量增加16倍，整批延迟只从5.652增到5.755 µs，有效吞吐从0.742升到11.661 TFLOP/s。这和新增独立tile填补GPU闲置并行空间、共同分摊固定开销的机制一致。0.180 µs是32组的平摊值，此时应用等待整批完成约需5.755 µs。
- **tile数量相同，单个tile的工作也可能不同。** 后两种形状每组都有4个输出tile，按K方向每步32计算，K=128需4步，K=256需8步。批量32时，两者分别耗时10.086和13.660 µs。更长的K循环意味着更多乘加和A/B数据搬运。现有记录以设备侧计时为主，具体的SM占用率、缓存流量和流水线停顿还需硬件计数器来解释。

### 4.2 普通GEMM也能靠形状和tile改变并行度

固定同一个FP16内核和批量1，128³只有1个逻辑输出tile，实测 **6.011 µs、0.698 TFLOP/s** 。1024³有64个逻辑输出tile，实测 **17.203 µs、124.830 TFLOP/s** 。同一形状也能改变tile配置。1024³用128×128×32、256×128×32、128×256×32时，分别得到17.203、31.078、31.590 µs。两个大tile把逻辑tile数从64降到32，还会改变块内工作量及资源使用。由此可见，普通GEMM靠形状和tile选择提供并行工作，Batched GEMM还多了组数这个维度。 [普通GEMM正式标签](../../kernel-benchmark/CUDA/A100/CUTLASS/gemm/results/a100-gemm-20261207/labels.csv)

两张正式清单的 $M/N/K$ 形状没有交集，18个批量用例也没有同形状的批量1基线。因此可以从表中计算固定形状的批量吞吐变化，目前无法量化“一次Batched GEMM相对逐组调用GEMM”的实测加速。要测这个量，可取64/128/128、FP16、32组输入，固定tile、布局、数据、预热和计时方式，分别计同一CUDA Graph中32次逐组GEMM的总时间及一次 `batch_count=32` 的总时间。两种方式校验同一批输出后，用两个总时间相除。 [普通GEMM测例清单](../../kernel-benchmark/CUDA/A100/CUTLASS/gemm/cases.json) · [Batched GEMM测例清单](../../kernel-benchmark/CUDA/A100/CUTLASS/batched_gemm/cases.json)

## 5 把代码和数据对应起来

对一条标签，先从 `case_id` 读出 `M/N/K` 、 `batch_count` 和tile，再用 `kernel_names` 确定实现。对地址计算，追踪 `ld` 、 `batch_stride` 和布局。对并行度，先数逻辑输出tile，再算每个tile沿K要推进几步。对延迟，区分整批完成时间 $T(Q)$ 和吞吐口径 $T(Q)/Q$ 。这样就能把Week3实验里用过的“分块、访存、算量”分析方法带到Batched GEMM上。 [正式索引与复现入口](../../kernel-benchmark/CUDA/A100/CUTLASS/README.md)
