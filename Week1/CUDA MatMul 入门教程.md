# CUDA MatMul 入门教程

这份教程对应项目介绍第5页的前两项上手任务。先在 NVIDIA GPU 上跑通一个朴素的矩阵乘法，再用共享内存改写它，理解 thread、warp、block、grid 和 tile 的关系。

## 1 在 NVIDIA GPU 上跑通一个算子

### 1.1 从 C++ 三重循环到 CUDA kernel

计算矩阵乘法 `C = A × B`。设 `A` 为 `M×K`、`B` 为 `K×N`，那么 `C` 为 `M×N`。输出元素 `C[row, col]` 等于 `A` 的第 `row` 行和 `B` 的第 `col` 列的点积。例如，行向量 `[1, 2, 3]` 和列向量 `[7, 9, 11]` 的点积是 `1×7 + 2×9 + 3×11 = 58`。

程序把二维矩阵按行存到一维数组。用 `a[row*K+k]` 访问 `A[row, k]`，用 `b[k*N+col]` 访问 `B[k, col]`，用 `c[row*N+col]` 写入 `C[row, col]`。

- **CPU 版** 用外面两层循环选定输出位置，用最里层的 `k` 循环算点积。
- **CUDA 版** 用线程坐标选定输出位置。每个有效线程计算一个输出，保留自己的 `k` 循环。

### 1.2 跟踪 host 和 device 的分工

```text
CPU 初始化 A、B，用三重循环计算参考结果
        ↓
cudaMalloc 在 GPU 上分配 A、B、C 的空间
        ↓
cudaMemcpy 把 A、B 从 CPU 内存复制到 GPU 显存
        ↓
CPU 用 <<<grid, block>>> 启动 kernel
        ↓
GPU 线程各算一个 C[row, col]，将结果写入显存
        ↓
CPU 等待 kernel 完成，将 C 复制回来并逐元素对比
```

`main()` 和 `matmulCpu()` 在 host（CPU）上执行。函数前的 `__global__` 声明一个能通过 `<<<grid, block>>>` 启动的 kernel。这里由 CPU 发起启动，GPU 上的每个线程执行一次 kernel 函数体。函数前的 `__device__` 声明一个在 GPU 上调用和执行的函数，例如 kernel 内部的 `multiplyAdd()`。 [NVIDIA CUDA C++ 入门](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)

Kernel 启动对调用它的 CPU 线程是异步的。示例在启动后调用 `cudaGetLastError()` 检查启动错误，再用 `cudaDeviceSynchronize()` 等待 GPU 完成并检查执行错误。同步成功后，CPU 把结果复制回来。 [NVIDIA CUDA C++ 入门](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#synchronizing-cpu-and-gpu)

### 1.3 完整代码

将下面代码保存为 `matmul.cu`。这里选用 `M=33`、`N=50`、`K=19`，使输出行、输出列和归约维度都能覆盖后续的边界情况。

```cpp
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int Tile = 16;

void checkCuda(cudaError_t status, const char* operation){
    if(status != cudaSuccess){
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void matmulCpu(const float* a, const float* b, float* c, int M, int N, int K){
    for(int row=0; row<M; ++row){
        for(int col=0; col<N; ++col){
            float acc = 0.0f;
            for(int k=0; k<K; ++k){
                acc = acc+a[row*K+k]*b[k*N+col];
            }
            c[row*N+col] = acc;
        }
    }
}

__device__ float multiplyAdd(float acc, float x, float y){
    return acc+x*y;
}

__global__ void matmulNaive(const float* a, const float* b, float* c, int M, int N, int K){
    const int row = blockIdx.y*blockDim.y+threadIdx.y;
    const int col = blockIdx.x*blockDim.x+threadIdx.x;

    if(row>=M || col>=N){
        return;
    }

    float acc = 0.0f;
    for(int k=0; k<K; ++k){
        acc = multiplyAdd(acc, a[row*K+k], b[k*N+col]);
    }
    c[row*N+col] = acc;
}

int main(){
    constexpr int M = 33;
    constexpr int N = 50;
    constexpr int K = 19;

    std::vector<float> a(M*K), b(K*N), cpu(M*N), gpu(M*N);

    for(int i=0; i<M*K; ++i){
        a[i] = static_cast<float>(i%7-3);
    }
    for(int i=0; i<K*N; ++i){
        b[i] = static_cast<float>(i%5-2);
    }

    matmulCpu(a.data(), b.data(), cpu.data(), M, N, K);

    const auto bytesA = a.size()*sizeof(float);
    const auto bytesB = b.size()*sizeof(float);
    const auto bytesC = gpu.size()*sizeof(float);
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;

    checkCuda(cudaMalloc(&dA, bytesA), "cudaMalloc A");
    checkCuda(cudaMalloc(&dB, bytesB), "cudaMalloc B");
    checkCuda(cudaMalloc(&dC, bytesC), "cudaMalloc C");

    checkCuda(cudaMemcpy(dA, a.data(), bytesA, cudaMemcpyHostToDevice), "copy A to GPU");
    checkCuda(cudaMemcpy(dB, b.data(), bytesB, cudaMemcpyHostToDevice), "copy B to GPU");

    const dim3 block(Tile, Tile);
    const dim3 grid((N+Tile-1)/Tile, (M+Tile-1)/Tile);
    matmulNaive<<<grid, block>>>(dA, dB, dC, M, N, K);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "kernel execution");

    checkCuda(cudaMemcpy(gpu.data(), dC, bytesC, cudaMemcpyDeviceToHost), "copy C to CPU");
    checkCuda(cudaFree(dA), "cudaFree A");
    checkCuda(cudaFree(dB), "cudaFree B");
    checkCuda(cudaFree(dC), "cudaFree C");

    for(int i=0; i<M*N; ++i){
        if(cpu[i] != gpu[i]){
            std::fprintf(stderr, "C[%d,%d]: CPU=%g GPU=%g\n", i/N, i%N, cpu[i], gpu[i]);
            return EXIT_FAILURE;
        }
    }

    std::printf("PASS: %d elements match, C[0,0]=%g\n", M*N, gpu[0]);
    return EXIT_SUCCESS;
}
```

本例用小整数初始化输入。乘积和中间累加值都能用 `float` 精确表示，所以可以直接比较。换成一般浮点输入时，按绝对误差和相对误差校验。

### 1.4 在 Windows 上编译和运行

打开 Visual Studio 的 Developer PowerShell，进入 `matmul.cu` 所在目录。这里的 `sm_89` 对应当前机器的 RTX 4060 Laptop GPU。编译需要 CUDA Toolkit 和与其版本兼容的 MSVC C++ 编译工具。 [NVIDIA CUDA Windows 安装指南](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/)

```powershell
nvidia-smi
nvcc --version
Get-Command cl
nvcc -O2 -arch=sm_89 .\matmul.cu -o .\matmul.exe
.\matmul.exe
```

预期输出如下。

```text
PASS: 1650 elements match, C[0,0]=10
```

### 1.5 自测

1. 在代码里找出分配显存、输入传输、启动 kernel、结果传输各发生在哪几行。
2. 选一个 `C[row, col]`，写出 CPU 三重循环会读哪些 `A`、`B` 元素，再找出负责这个输出的 GPU 线程。
3. 编译运行，验证1650个输出都与 CPU 参考结果一致。

## 2 用同一个 MatMul 理解 thread、warp、block、grid 和 tile

### 2.1 手算线程与输出元素的映射

| 概念 | 在这个 MatMul 里的含义 |
| --- | --- |
| Thread | 一个 CUDA 线程。本实现中，每个有效线程负责一个 `C[row, col]`。 |
| Warp | NVIDIA GPU 上由32个线程组成的执行分组。一个 `16×16` 的 block 有8个 warp。 |
| Block | 可以协作的一组线程。同一个 block 的线程可使用共享内存，并通过 `__syncthreads()` 同步。 |
| Grid | 一次 kernel 启动包含的所有 block。本例需要4列、3行，共12个 block。 |
| Tile | 算法切出来的一小块数据。本例让一个 block 计算一个名义大小为 `16×16` 的输出 tile。 |
| SM | GPU 上运行 block 的硬件单元。每个 block 在一个 SM 上执行，它的 warp 由该 SM 调度。 |

二维 block 内，`threadIdx.x` 变化最快。对 `16×16` 的 block，第一个 warp 包含 `ty=0` 和 `ty=1` 两行，每行的 `tx` 都从0到15。Grid 在两个方向上各自向上取整，因为边界 block 只覆盖部分有效输出。 [NVIDIA CUDA SIMT 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)

以 `blockIdx=(1, 0)`、`threadIdx=(3, 2)` 为例，按 x、y 的顺序读取坐标。

```text
row = blockIdx.y × blockDim.y + threadIdx.y = 0 × 16 + 2 = 2
col = blockIdx.x × blockDim.x + threadIdx.x = 1 × 16 + 3 = 19
```

这个线程负责 `C[2, 19]`。再看右下角的 `blockIdx=(3, 2)`，它从第32行、第48列开始覆盖输出。由于 `C` 只有33行、50列，这个 block 里只有 `C[32, 48]` 和 `C[32, 49]` 两个输出位置有效。

### 2.2 把输入分块放进共享内存

朴素版里，同一输出行上的不同线程会读取相同的 `A` 元素，同一输出列上的不同线程会读取相同的 `B` 元素。共享内存版让一个 block 的线程协作加载输入 tile，再在 block 内复用这些数据。 [NVIDIA 共享内存矩阵乘法示例](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab)

对同一个输出 tile，沿 `K` 维每16个元素分一轮。由于 `K=19`，本例有两轮。

| 轮次 | 加载到 `tileA` | 加载到 `tileB` |
| --- | --- | --- |
| 第一轮 | 取当前输出行对应的 `A` 行的第0～15列 | 取当前输出列对应的 `B` 列的第0～15行 |
| 第二轮 | 取同一批 `A` 行的第16～18列，其余位置补零 | 取同一批 `B` 列的第16～18行，其余位置补零 |

每一轮执行四步。

1. 每个线程向共享内存各写一个 `A` 和 `B` 的元素。输入坐标越界时写零。
2. 第一次 `__syncthreads()` 等整个 block 完成加载。
3. 每个线程从共享内存读取点积需要的元素，把结果累加进自己的 `acc`。
4. 第二次 `__syncthreads()` 等整个 block 读完，下一轮才可覆盖同一块共享内存。

边界线程也参加加载和同步。例如，位于矩阵右边界外的线程虽然没有有效的 `C` 元素可写，但它仍可能负责加载本 block 需要的 `A` 元素。将输出边界检查放在同步循环之后，所有线程就能执行相同次数的 block 内同步。 [NVIDIA CUDA 线程同步说明](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)

### 2.3 实现共享内存 kernel

把下面函数加到第一篇的 `matmul.cu` 中，放在 `main()` 前。它复用 `Tile` 和 `multiplyAdd()`，用与原程序相同的 `16×16` block 启动。

```cpp
__global__ void matmulTiled(const float* a, const float* b, float* c, int M, int N, int K){
    __shared__ float tileA[Tile][Tile];
    __shared__ float tileB[Tile][Tile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y*Tile+ty;
    const int col = blockIdx.x*Tile+tx;

    float acc = 0.0f;
    for(int start=0; start<K; start+=Tile){
        const int aCol = start+tx;
        const int bRow = start+ty;
        tileA[ty][tx] = (row<M && aCol<K) ? a[row*K+aCol] : 0.0f;
        tileB[ty][tx] = (bRow<K && col<N) ? b[bRow*N+col] : 0.0f;
        __syncthreads();

        for(int k=0; k<Tile; ++k){
            acc = multiplyAdd(acc, tileA[ty][k], tileB[k][tx]);
        }
        __syncthreads();
    }

    if(row<M && col<N){
        c[row*N+col] = acc;
    }
}
```

把 `main()` 里的 kernel 启动语句替换成下面这行，再用第一篇的命令重新编译运行。

```cpp
matmulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
```

### 2.4 自测

1. **手算线程坐标。** `blockIdx=(2, 1)`、`threadIdx=(7, 4)` 的线程负责哪个元素？算出后和答案 `C[20, 39]` 核对。
2. **验证边界。** 依次测试 `(M, N, K) = (16, 16, 16)`、`(17, 17, 17)`、`(33, 50, 19)`。它们覆盖恰好一个整块、三个维度都跨过分块边界，以及三个维度大小不同的情况。两个 GPU 版本都应通过 CPU 校验。
3. **解释一次数据复用。** 在一个完整 tile 内，`tileA[ty][k]` 会被同一输出行的16个线程使用，`tileB[k][tx]` 会被同一输出列的16个线程使用。在代码中指出相应的读取语句，并解释两次同步各保护什么。

## 本机验证

在 RTX 4060 Laptop GPU 上使用 NVRTC 编译并执行了朴素 kernel 和共享内存 kernel。对 `(33, 50, 19)`、`(16, 16, 16)`、`(1, 1, 1)`、`(17, 17, 17)` 四组输入，两个 kernel 的输出均与 CPU 参考结果逐元素一致。当时在 `PATH` 和常用安装目录里未找到 `nvcc`，完整的 Windows 命令行构建尚待验证。

