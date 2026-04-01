# hipBLAS 技术分析报告

> 作者：张亚杰  
> 日期：2025-10-10  
> 标签：ROCm / hipBLAS / BLAS / GPU 计算库  
> 来源：ROCm/hipBLAS 源码学习

---

## 1. 什么是 hipBLAS？

hipBLAS（HIP Basic Linear Algebra Subprograms）是一个**BLAS marshalling 库**，不是真正的计算实现。它的核心价值在于：

> **一套 API，兼容两个后端**

| 后端 | 底层调用 |
|------|---------|
| AMD GPU (ROCm) | rocBLAS |
| NVIDIA GPU (CUDA) | cuBLAS |

用户写的 hipBLAS 代码，在 AMD 卡上跑就走 rocBLAS，在 NVIDIA 卡上走 cuBLAS，**无需修改源代码**。这就是 AMD 官方提供的 CUDA → ROCm 迁移路径。

---

## 2. 架构分层

```
┌─────────────────────────────────┐
│       User Application          │
├─────────────────────────────────┤
│         hipBLAS API             │  ← 统一封装层（本文重点）
│  hipblasSgemm / hipblasGemmEx  │
├─────────────────────────────────┤
│  rocBLAS (AMD)  │  cuBLAS (NVIDIA) │
├─────────────────────────────────┤
│     HIP Runtime ( AMD GPU )      │
└─────────────────────────────────┘
```

---

## 3. API 一览

### 3.1 GEMM 系列（矩阵乘）

**固定类型版本：**

```c
hipblasStatus_t hipblasSgemm(hipblasHandle_t    handle,   // 上下文句柄
                             hipblasOperation_t transA,    // A 是否转置
                             hipblasOperation_t transB,    // B 是否转置
                             int                m,         //C 行数
                             int                n,         // C 列数
                             int                k,         // 内部维度
                             const float*       alpha,     // 标量系数
                             const float*       A,         // GPU 内存指针
                             int                lda,       // A 的leading dimension
                             const float*       B,
                             int                ldb,
                             const float*       beta,
                             float*             C,
                             int                ldc);
```

支持的精度：

| 前缀 | 数据类型 |
|------|---------|
| S | float (fp32) |
| D | double (fp64) |
| C | hipComplex (单精度复数) |
| Z | hipDoubleComplex (双精度复数) |
| H | hipblasHalf (fp16) |

**通用版本（最灵活）：**

```c
hipblasStatus_t hipblasGemmEx(
    hipblasHandle_t      handle,
    hipblasOperation_t   transA,
    hipblasOperation_t   transB,
    int                  m, n, k,
    const void*          alpha,    // 通用指针
    const void*          A,
    hipDataType          aType,    // 指定 A 的数据类型
    int                  lda,
    const void*          B,
    hipDataType          bType,
    int                  ldb,
    const void*          beta,
    void*                C,
    hipDataType          cType,
    int                  ldc,
    hipblasComputeType_t computeType, // 指定计算精度
    hipblasGemmAlgo_t    algo);
```

### 3.2 GEMV 系列（矩阵-向量乘）

```c
hipblasStatus_t hipblasSgemv(hipblasHandle_t    handle,
                             hipblasOperation_t trans,
                             int                m,
                             int                n,
                             const float*       alpha,
                             const float*       A,
                             int                lda,
                             const float*       x,
                             int                incx,
                             const float*       beta,
                             float*             y,
                             int                incy);
```

### 3.3 Batched / Strided Batched

普通 GEMM 处理一个矩阵对；Batched 版本处理**多个矩阵对**：

```c
// Batched：AP 是指针数组，每个元素指向一个矩阵
hipblasStatus_t hipblasSgemmBatched(
    hipblasHandle_t    handle,
    hipblasOperation_t transA,
    hipblasOperation_t transB,
    int m, int n, int k,
    const float* alpha,
    const float* const AP[],   // 指针数组！
    int lda,
    const float* const BP[],
    int ldb,
    const float* beta,
    float* const CP[],
    int ldc,
    int batchCount);            // 矩阵对数量

// Strided Batched：用 stride 代替指针数组，更紧凑
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle,
    hipblasOperation_t transA, transB,
    int m, int n, int k,
    const float* alpha,
    const float* A,  int lda,  long long bsa,   // bsa = stride
    const float* B,  int ldb,  long long bsb,
    const float* beta,
    float* C,       int ldc,  long long bsc,
    int batchCount);
```

### 3.4 64位接口

支持超大矩阵（超过 `int` 范围）：

```c
hipblasStatus_t hipblasSgemm_64(...);  // m, n, k, lda, ldb, ldc 都是 int64_t
```

---

## 4. 核心枚举

```c
// 矩阵操作
typedef enum {
    HIPBLAS_OP_N,  // 不转置 (C = A * B)
    HIPBLAS_OP_T,  // 转置
    HIPBLAS_OP_C   // 共轭转置
} hipblasOperation_t;

// 填充模式（对称/三角矩阵）
typedef enum {
    HIPBLAS_FILL_MODE_UPPER,  // 上三角
    HIPBLAS_FILL_MODE_LOWER,  // 下三角
    HIPBLAS_FILL_MODE_FULL    // 满矩阵
} hipblasFillMode_t;

// 指针模式（标量在 Host 还是 Device）
typedef enum {
    HIPBLAS_POINTER_MODE_HOST,
    HIPBLAS_POINTER_MODE_DEVICE
} hipblasPointerMode_t;

// 计算精度
typedef enum {
    HIPBLAS_COMPUTE_32F,           // FP32
    HIPBLAS_COMPUTE_64F,           // FP64
    HIPBLAS_COMPUTE_32F_FAST_TF32, // TF32 加速
} hipblasComputeType_t;
```

---

## 5. 典型使用流程

```c
#include <hipblas/hipblas.h>

int main() {
    // Step 1: 分配 GPU 内存
    float *dA, *dB, *dC;
    hipMalloc(&dA, M*K * sizeof(float));
    hipMalloc(&dB, K*N * sizeof(float));
    hipMalloc(&dC, M*N * sizeof(float));

    // Step 2: 拷贝数据到 GPU
    hipMemcpy(dA, hA, M*K * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, K*N * sizeof(float), hipMemcpyHostToDevice);

    // Step 3: 创建 hipBLAS 句柄
    hipblasHandle_t handle;
    hipblasCreate(&handle);

    // Step 4: 调用 GEMM
    float alpha = 1.0f, beta = 0.0f;
    hipblasSgemm(handle,
                 HIPBLAS_OP_N, HIPBLAS_OP_N,
                 M, N, K,
                 &alpha,
                 dA, M,     // 注意 lda = M（行优先矩阵）
                 dB, K,
                 &beta,
                 dC, M);

    // Step 5: 拷贝结果回 Host
    hipMemcpy(hC, dC, M*N * sizeof(float), hipMemcpyDeviceToHost);

    // Step 6: 清理
    hipblasDestroy(handle);
    hipFree(dA); hipFree(dB); hipFree(dC);

    return 0;
}
```

---

## 6. 源码结构

```
hipBLAS/
├── library/
│   ├── include/
│   │   └── hipblas.h          ← 主头文件，所有 API 声明
│   └── src/
│       ├── amd_detail/
│       │   └── hipblas.cpp    ← AMD 后端实现（调用 rocBLAS）
│       ├── nvidia_detail/
│       │   └── hipblas.cpp    ← NVIDIA 后端实现（调用 cuBLAS）
│       ├── hipblas_auxiliary.cpp ← 辅助函数（状态转字符串等）
│       └── include/
│           └── exceptions.hpp ← C++ 异常 → hipblasStatus_t 转换
├── clients/
│   └── samples/               ← 官方示例代码
│       ├── example_sgemm.cpp
│       ├── example_gemm_ex.cpp
│       └── example_hgemm.cpp
└── CMakeLists.txt
```

**AMD 后端实现核心逻辑（hipblas.cpp 第 31784 行）：**

```cpp
hipblasStatus_t hipblasSgemm(hipblasHandle_t    handle,
                             hipblasOperation_t transa,
                             hipblasOperation_t transb,
                             int m, int n, int k,
                             const float* alpha,
                             const float* A, int lda,
                             const float* B, int ldb,
                             const float* beta,
                             float* C, int ldc)
try {
    return hipblasConvertStatus(
        rocblas_sgemm((rocblas_handle)handle,    // ← 直接透传给 rocBLAS
                      hipblasConvertOperation(transa),
                      hipblasConvertOperation(transb),
                      m, n, k, alpha, A, lda, B, ldb, beta, C, ldc));
} catch(...) {
    return hipblas_exception_to_status();
}
```

这层封装极其薄：参数校验 + 类型转换 → 直接调用 rocBLAS。

---

## 7. 关键发现

1. **hipBLAS 是marshalling层，不是计算库**  
   真正算力在 rocBLAS/cuBLAS，hipBLAS 只负责接口统一和后端路由。

2. **`hipblasGemmEx` 是最通用的接口**  
   数据类型（`aType`/`bType`/`cType`）和计算类型（`computeType`）可以独立指定，实现混合精度计算。

3. **Batched vs StridedBatched**  
   Batched 用指针数组（`A[]`），内存不连续；StridedBatched 用 stride 偏移（`bsa`），更适合连续存储的大批量场景。

4. **异常处理机制**  
   `exceptions.hpp` 实现了 C++ 异常 → `hipblasStatus_t` 错误码的转换，使 rocBLAS 的 C++ 异常能被上层 C 接口捕获。

5. **迁移成本极低**  
   将 `cublasSgemm` 改成 `hipblasSgemm`，将 `cudaMalloc` 改成 `hipMalloc`，代码基本就能在 AMD GPU 上跑起来。

---

## 8. 与周报工作的关联

周报中提到的 **hipBLAS 调用（Week 1-2）** 和 **HIP kernel 优化（Week 3-4）** 正好对应：
- 使用层：调用 `hipblasSgemm` 做矩阵乘
- 实现层：若 hipBLAS 性能不满足需求，需要自己写 HIP kernel（如周报中 element-wise operator 的开发流程）

---

*本报告基于 ROCm/hipBLAS 仓库源码生成，仅供内部学习使用。*
