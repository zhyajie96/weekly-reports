# rocFFT 技术分析报告

> 作者：张亚杰  
> 日期：2025-10-10  
> 标签：ROCm / rocFFT / FFT / GPU 高性能计算  
> 来源：ROCm/rocFFT 源码学习

---

## 1. 什么是 rocFFT？

rocFFT 是 AMD ROCm 平台上的 **FFT（快速傅里叶变换）计算库**，类似于 NVIDIA 的 cuFFT。它负责在 AMD GPU 上高效执行一维/多维 FFT 计算。

---

## 2. 源码结构

```
rocFFT/
├── library/src/
│   ├── transform.cpp       ← FFT 变换主入口
│   ├── plan.cpp            ← FFT 执行计划（类似 cuFFT plan）
│   ├── repo.cpp            ← FFT 库缓存管理
│   ├── tree_node.cpp       ← FFT 计算图节点基类
│   ├── tree_node_1D.cpp    ← 1D FFT 节点
│   ├── tree_node_2D.cpp    ← 2D FFT 节点
│   ├── tree_node_3D.cpp    ← 3D FFT 节点
│   ├── tree_node_real.cpp  ← 实数 FFT 特殊处理
│   ├── tree_node_bluestein.cpp ← Bluestein 算法（大素数长度 FFT）
│   ├── chirp.cpp           ← Chirp-Z FFT 辅助
│   ├── twiddles.cpp        ← FFT 旋转因子预计算
│   ├── fft_generator.cpp   ← FFT kernel 生成器
│   ├── device/
│   │   ├── kernels/        ← 实际 GPU kernel
│   │   │   ├── common.h    ← 通用工具、向量类型、复数运算
│   │   │   ├── callback.h  ← 负载/存储回调机制
│   │   │   ├── real2complex_device.h ← 实数→复数后处理 kernel
│   │   │   ├── array_format.h ← 数组内存格式转换
│   │   │   └── memory_gfx.h  ← GPU 内存访问 helper
│   │   └── generator/      ← FFT kernel 代码生成器
│   │       ├── stockham_gen*.cpp ← Stockham 自行傅里叶变换生成器
│   │       ├── fftgenerator.cpp ← 主生成器
│   │       ├── bluestein_generator.h
│   │       └── rtc_radix_functions/ ← 运行时编译的基数分解函数
│   └── rtc/                ← 运行时编译（RTC）相关
│       ├── rtc_kernel.cpp
│       ├── rtc_compile.cpp
│       └── rtc_test_harness.cpp
└── clients/
    └── gtest/              ← GoogleTest 单元测试
```

---

## 3. 核心概念

### 3.1 Plan（执行计划）

类似 cuFFT，rocFFT 也使用 **Plan 模式**：

```c
rocfft_setup();                    // 初始化库
rocfft_plan plan;                  // 声明计划
rocfft_plan_create(&plan,         // 创建计划
    rocfft_oplantype_complex_promote,
    rocfft_placement_notinplace,
    rocfft_transform_type_complex_forward,
    1024, 1, 1,    // 长度 1024，batch=1
    NULL);         // 工作缓冲区（可NULL自动分配）

rocfft_execute(plan, ...);         // 执行
rocfft_plan_destroy(plan);        // 销毁
rocfft_cleanup();
```

### 3.2 Tree Node（计算图）

FFT 被分解为计算图，每个节点是一种计算模式：

| 节点类型 | 用途 |
|---------|------|
| `tree_node_1D` | 1D 傅里叶变换 |
| `tree_node_2D` | 2D FFT |
| `tree_node_3D` | 3D FFT |
| `tree_node_real` | 实数 FFT（R2C/C2R）特殊处理 |
| `tree_node_bluestein` | Bluestein 算法（处理任意长度） |
| `tree_node_callback` | 含回调函数的节点 |

### 3.3 Stockham FFT

Stockham 算法是 rocFFT 的核心自行傅里叶变换算法，通过 `stockham_gen*.cpp` 动态生成 kernel 代码。

关键文件：`stockham_gen_rr.h`（实数-实数版本）

```cpp
struct StockhamKernelRR : public StockhamKernel
{
    // Thread layout: (transforms_per_block, threads_per_transform)
    // 每个 block 处理多个 transform，共享 LDS
    // 每个 thread 处理一个或多个元素

    StatementList calculate_offsets() override {
        // transform = block_id * transforms_per_block + thread_id / threads_per_transform
        // batch = transform % nbatch
        // 计算每个 thread 负责的数据偏移
    }

    StatementList load_from_global(bool load_registers) override {
        // 从 global memory 加载数据到 LDS
        // 使用 float4 向量化加载提升带宽
    }
};
```

### 3.4 回调机制（Callback）

rocFFT 支持在 kernel 的 global memory 读写前后插入用户自定义回调：

```cpp
// 回调类型
enum CallbackType {
    Callback_load_preprocess,  // 读前处理
    Callback_load_postprocess, // 读后处理
    Callback_store_preprocess, // 写前处理
    Callback_store_postprocess // 写后处理
};
```

这允许实现：
- 数据格式转换（行优先 ↔ 列优先）
- 自动填充/裁剪
- 自定义数据类型包装

### 3.5 实数 FFT（R2C / C2R）

实数 FFT 有特殊优化路径：

```cpp
// post_process_interleaved — 实数 FFT 后处理 kernel
// 将复数结果打包为 half-size 复数数组
// 利用 Hermitian 对称性节省一半存储

if(idx_p == 0) {
    // 特殊情况：DC 和 Nyquist 频率
    outval.x = input[0].x - input[0].y;
    outval.y = 0;
} else {
    // 利用对称性：X(N-p) = conj(X(p))
    const Tcomplex u = 0.5 * (p + q);
    const Tcomplex v = 0.5 * (p - q);
    // twiddles 旋转处理
}
```

### 3.6 向量化加载（float4/int4）

kernel 使用 `float4` 向量化指令减少内存事务数：

```cpp
// float4 一次读 4 个 float = 16 bytes
float4* vec_ptr = (float4*)(&buf[offset]);
lds_complex[offset_lds + idx] = vec_ptr[thread];
```

### 3.7 Grid-Stride Loop 模式

每个 thread 处理多个数据点，通过 stride 遍历全部数据：

```cpp
for(size_t idx = block_id * block_dim + thread_id;
    idx < total_elements;
    idx += grid_size * block_dim) {
    // 处理元素 idx
}
```

---

## 4. 关键技术点

### 4.1 Radix-2/4/8 分解

大 FFT 被递归分解为小基数 FFT：

```
N = 1024 = 2^10
→ Radix-4 分解: 4^5
→ Radix-2 分解: 2^10
```

分解越小，可复用的计算越多，但 kernel 调度开销越大。

### 4.2 LDS（Local Data Share）共享内存

FFT kernel 将数据先加载到 LDS（AMD GPU 共享内存），利用：
- **共享读写**（同 block thread 通信）
- **广播**（twiddle 因子只需读一次）

### 4.3 Bluestein 算法

处理任意长度 FFT（不只是 2^n），通过卷积实现：
1. 将 x[n] 映射到 chirp 信号
2. 做 N-point FFT
3. 做 convolution
4. 做逆 FFT

### 4.4 RTC（Runtime Compilation）

部分 kernel 支持运行时编译：
- 根据具体长度/配置动态生成最优代码
- 避免不同长度共用同一 kernel 的性能损失

---

## 5. 与周报工作的关联

周报中元素级算子（element-wise operator）开发流程：
- **设计文档（ADG）** → 参考 rocFFT 的 tree_node 设计模式
- **Grid-stride loop** → rocFFT kernel 通用模式
- **性能优化** → rocFFT 中 float4 向量化 + LDS 优化策略
- **测试框架** → rocFFT 使用 GoogleTest 批量测试不同长度/数据类型

---

## 6. 与 hipBLAS 的关系

| | hipBLAS | rocFFT |
|---|---|---|
| 功能 | 线性代数（GEMM, GEMV等） | 傅里叶变换 |
| 后端 | rocBLAS | 独立实现 |
| API 风格 | 一次性调用（无 plan） | Plan + Execute 两阶段 |
| 优化重点 | Tensor Core 利用 | Radix 分解 + LDS + 向量化 |

两者共同构成 AMD GPU 高性能计算的基础库。

---

*本报告基于 ROCm/rocFFT 仓库源码生成，仅供内部学习使用。*
