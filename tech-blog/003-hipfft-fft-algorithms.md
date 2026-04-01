# hipFFT 技术分析报告 — FFT 算法体系

> 作者：张亚杰  
> 日期：2025-10-10  
> 标签：ROCm / hipFFT / rocFFT / FFT 算法 / 计算图  
> 来源：ROCm/hipFFT + rocFFT 源码学习

---

## 1. hipFFT 定位

hipFFT 和 hipBLAS 一样，**是 marshalling 层，不是计算库**：

```
用户代码 → hipFFT API → rocFFT (AMD) / cuFFT (NVIDIA)
```

hipFFT 将用户的 FFT 调用路由到对应后端，实现"一份代码，两端运行"。

---

## 2. FFT 算法体系（ComputeScheme 全览）

rocFFT 的计算节点类型极其丰富，核心算法分为以下几类：

### 2.1 基础 FFT Kernel

| 算法 | 说明 | 适用场景 |
|------|------|---------|
| `CS_KERNEL_STOCKHAM` | 标准 Stockham 自行傅里叶变换 | 中等长度 FFT（2^n） |
| `CS_KERNEL_STOCKHAM_PP` | Stockham Pass-Pass（两次小基数） | 更大规模 FFT |
| `CS_KERNEL_STOCKHAM_BLOCK_CC` | 分块复数-复数 Stockham | 大数据量 |
| `CS_KERNEL_STOCKHAM_PP_BLOCK_CC` | PP + 分块组合 | 超大 FFT |

### 2.2 矩阵转置

| 算法 | 说明 |
|------|------|
| `CS_KERNEL_TRANSPOSE` | 普通矩阵转置（行列互换） |
| `CS_KERNEL_TRANSPOSE_XY_Z` | XY → Z 维度转置 |
| `CS_KERNEL_TRANSPOSE_Z_XY` | Z → XY 维度转置 |

### 2.3 1D 大FFT 分解算法

当 FFT 长度很大时，无法一次放入 GPU，需要分解：

**TRTRT（Transpose-RowFFT-Transpose-RowFFT-Transpose）：**
```
输入矩阵 → 转置(0) → 行FFT → 转置(1) → 行FFT → 转置(2) → 输出
```
5步完成大矩阵 FFT，用3次转置 + 2次行 FFT 代替直接做长 FFT。

**L1D_TRTRT：** 1D Length 的 TRTRT 分解

**L1D_CC：** 1D Length 的 Column-Column（两列 FFT）分解

**L1D_CRT：** 1D Length 的 Column-Row-Transpose 分解

### 2.4 实数 FFT（R2C / C2R）

| 算法 | 说明 |
|------|------|
| `CS_KERNEL_R_TO_CMPLX` | 实数→复数（正向） |
| `CS_KERNEL_CMPLX_TO_R` | 复数→实数（逆向） |
| `CS_KERNEL_R_TO_CMPLX_TRANSPOSE` | 实数→复数带转置 |
| `CS_KERNEL_TRANSPOSE_CMPLX_TO_R` | 转置+复数→实数 |
| `CS_KERNEL_COPY_R_TO_CMPLX` | 拷贝格式转换（R 到 CMPLX） |
| `CS_KERNEL_COPY_CMPLX_TO_R` | 拷贝格式转换（CMPLX 到 R） |

实数 FFT 利用 Hermitian 对称性：N 点实数 FFT 的输出只有 N/2+1 个独立复数。

### 2.5 2D / 3D FFT

**2D 算法：**
- `CS_2D_RTRT`：两行 FFT + 两列 FFT
- `CS_2D_RC`：Row-Column 分解

**3D 算法：**
- `CS_3D_TRTRTR`：三维三次转置（各维度分别 FFT）
- `CS_3D_RTRT`：转置+FFT+转置+FFT
- `CS_3D_RC`：Row-Column（先两行再第三维）
- `CS_3D_BLOCK_RC` / `CS_3D_BLOCK_CR`：分块版

### 2.6 Bluestein 算法

用于**任意长度 FFT**（不只是 2^n）：
- `CS_BLUESTEIN`：大素数长度 FFT
- `CS_KERNEL_CHIRP`：Chirp 信号生成
- `CS_KERNEL_PAD_MUL`：填充乘法
- `CS_KERNEL_FFT_MUL`：FFT 乘法
- `CS_KERNEL_RES_MUL`：结果乘法

---

## 3. FFT 计算图（Tree Node）架构

rocFFT 将 FFT 分解为**计算图**，每个节点是一种 `ComputeScheme`：

```
Plan
 └── TreeNode（基类）
      ├── LeafNode（叶子节点，实际执行 kernel）
      └── InternalNode（内部节点，组合多个子节点）
```

**节点继承结构：**
```
TreeNode
 ├── LeafNode（叶子，实际 kernel）
 │    ├── Stockham1DNode
 │    ├── StockhamPP1DNode
 │    ├── SBCCNode（Self-recursive Butterfly Commutative）
 │    ├── SBCCPPNode
 │    ├── SBRCNode（Self-recursive Butterfly Reverse）
 │    ├── SBCRNode（Self-recursive Butterfly Col-Row）
 │    ├── TransposeNode
 │    ├── PrePostKernelNode（实数 FFT 前后处理）
 │    └── RealTransDataCopyNode
 │
 └── InternalNode（组合节点）
      ├── 1D分解节点
      │    ├── TRTRT1DNode
      │    ├── L1DCCNode
      │    └── L1DCRTNode
      ├── 2D分解节点
      └── 3D分解节点
```

### 3.1 TRTRT 分解详解

以 `TRTRT1DNode::BuildTree_internal` 为例，大 FFT N = lenFactor0 × lenFactor1 分解为：

```cpp
// 输入: [lenFactor0, lenFactor1, ...other_dims]
// Step 1: 转置 → [lenFactor1, lenFactor0, ...]
Transpose1Plan

// Step 2: Row FFT (lenFactor1 点)
Row1Plan (Stockham)

// Step 3: 转置 → [lenFactor1, lenFactor0, ...]，large1D 设置用于 twiddle
Transpose2Plan

// Step 4: Row FFT (lenFactor0 点)
Row2Plan (Stockham)

// Step 5: 转置回原始顺序
Transpose3Plan

// Fuse 优化：Transpose+FFT 可以合并执行
TR = FuseShim(FT_TRANS_WITH_STOCKHAM, {Transpose1, Row1})
RT = FuseShim(FT_STOCKHAM_WITH_TRANS, {Row2, Transpose3})
```

### 3.2 NodeFactory 模式

所有节点通过 `NodeFactory::CreateNodeFromScheme()` 创建：

```cpp
auto plan = NodeFactory::CreateNodeFromScheme(CS_KERNEL_STOCKHAM, parent);
plan->length.push_back(len);
plan->dimension = 1;
plan->RecursiveBuildTree(nullptr); // 递归分解
```

---

## 4. FFT Kernel 生成器（DSL 模式）

rocFFT 使用 **C++ DSL（领域特定语言）** 动态生成 HIP kernel 代码，而非手工编写。

### 4.1 StockhamGeneratorSpecs（规格基类）

```cpp
struct StockhamGeneratorSpecs {
    unsigned int length;           // FFT 长度（如 1024）
    unsigned int workgroup_size;   // GPU workgroup 大小（如 256）
    unsigned int threads_per_transform;  // 每个 transform 用多少线程
    std::vector<unsigned int> factors;  // 分解因子，如 [4, 4, 8, 8]
    bool half_lds;                // 是否用一半 LDS
    ...
};
```

### 4.2 StockhamKernel（主体生成器）

通过重载虚函数生成不同 tiling 策略的 kernel：

```cpp
struct StockhamKernel : public StockhamGeneratorSpecs {
    // 核心虚函数
    virtual std::string tiling_name() = 0;                    // tiling 策略名
    virtual StatementList load_from_global(...) = 0;           // 全局内存加载
    virtual StatementList store_to_global(...) = 0;            // 全局内存存储
    virtual StatementList calculate_offsets() = 0;              // 偏移计算

    // 生成 device function（核心 FFT 计算）
    Function generate_device_function() {
        // 对每个 factor（基数分解）执行：
        for(npass = 0; npass < factors.size(); ++npass) {
            // 1. 从 LDS 加载到寄存器
            if(npass > 0) { Load LDS → Reg }
            // 2. 应用 twiddle 因子旋转
            ApplyTwiddle(R[w], W[twiddle]);
            // 3. 执行 Butterfly（核心蝶形运算）
            Butterfly(R[0], R[1], ..., R[width-1]);
            // 4. 存回 LDS
            Store Reg → LDS
        }
    }

    // 生成 global function（GPU kernel 入口）
    Function generate_global_function() {
        // 1. 分配 LDS
        // 2. 计算偏移量
        // 3. 全局内存 → LDS
        // 4. 调用 device_function 执行 FFT
        // 5. LDS → 全局内存
    }
};
```

### 4.3 三类 Butterfly 核

| 文件 | 类型 | 说明 |
|------|------|------|
| `stockham_gen_rr.h` | RR（实数→实数） | 纯实数 FFT |
| `stockham_gen_rc.h` | RC（实数→复数） | R2C 变换 |
| `stockham_gen_cr.h` | CR（复数→实数） | C2R 变换 |
| `stockham_gen_cc.h` | CC（复数→复数） | 标准复数 FFT |
| `stockham_gen.h` | 主模板 | 通用 Stockham |
| `stockham_pp_gen_cc.h` | PP-CC | Pass-Pass 版 |

### 4.4 Radix-2/4/8 分解

每个 FFT pass 使用基数分解。例如 N=1024 = 2^10：

```
10 个 Radix-2 passes
或
5 个 Radix-4 passes + ...
或
1 个 Radix-8 pass + ...
```

```cpp
// Butterfly 操作（Radix-2 为例）
// 交换 R[0] 和 R[1]，应用 twiddle
temp = R[0] + W * R[1];   // R[0] = P + W·Q
R[1] = R[0] - W * R[1];   // R[1] = P - W·Q
R[0] = temp;
```

### 4.5 寄存器分配与 LDS 复用

```cpp
// 每个 thread 处理多个数据点
unsigned int nregisters = compute_nregister(length, factors, threads_per_transform);
// nregisters = ceil(length / width / threads_per_transform) * width

// LDS 总大小受限（~64KB per CU）
transforms_per_block = lds_byte_limit / (length * bytes_per_element);
// 尽量填满 LDS 以提高并行度
```

---

## 5. 回调机制（Callback）

支持在 global memory 读写时插入自定义回调：

```cpp
// 用户可注册4种回调：
Callback_load_preprocess   // 读前处理
Callback_load_postprocess  // 读后处理
Callback_store_preprocess  // 写前处理
Callback_store_postprocess // 写后处理

// 应用场景：
// - 数据格式转换（行优先 ↔ 列优先）
// - 自动填充/裁剪
// - 自定义数据类型包装（如 half → float）
```

---

## 6. 实际执行流程（hipFFT → rocFFT）

```c
// 用户调用 hipFFT
hipfftPlanMany(&plan, ...);

// hipFFT AMD 后端实现（hipfft.cpp）
hipfftStatus_t hipfftPlan1d(...) {
    // 将 hipfft 参数转换为 rocfft 参数
    rocfft_plan_create(&rocfft_plan, ...);
    // 返回 rocfft plan 指针给用户
}

// 用户执行
hipfftExec(plan, input, output);

// hipFFT → rocFFT 执行（实际调用）
rocfft_execute(rocfft_plan, ...);
```

---

## 7. 与周报工作的关联

| 周报内容 | 对应技术点 |
|---------|----------|
| 元素级算子（element-wise）开发 | 类似 FFT 的 leaf node 设计 |
| HIP kernel 向量化优化 | Stockham 的 float4 向量化加载 |
| Grid-stride loop | rocFFT kernel 通用模式 |
| 测试框架 | rocFFT GoogleTest 批量测试 |
| 性能基准 | rocprofiler 测量 LDS/Tensor 利用率 |

---

## 8. 关键技术关键词

- **Stockham FFT**：自行傅里叶变换，GPU 高效 FFT 标准算法
- **Radix-2/4/8 分解**：将长 FFT 递归拆分为短 FFT
- **LDS（Local Data Share）**：GPU 共享内存，用于 FFT 数据暂存
- **Twiddle 因子**：FFT 旋转因子，Nth root of unity
- **TRTRT 分解**：大 FFT 的转置-FFT-转置分解策略
- **Bluestein 算法**：任意长度（非 2^n）FFT 算法
- **Hermitian 对称性**：实数 FFT 只需 N/2+1 复数点
- **Fuse-Shim**：将相邻节点（转置+FFT）合并执行
- **Pass-Pass（PP）**：两次小基数 pass 代替一次大基数
- **Grid-Stride Loop**：每个 thread 处理多个数据点

---

*本报告基于 ROCm/hipFFT + rocFFT 源码生成，仅供内部学习使用。*
