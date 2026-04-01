# FFT Butterfly 运算与 Radix 分解 — 深入 ROCm FFT 内核

> 作者：张亚杰  
> 日期：2025-10-10  
> 标签：ROCm / FFT / Butterfly / Radix / GPU Kernel / 旋转因子  
> 来源：ROCm/rocFFT 源码学习

---

## 1. Butterfly 运算 — FFT 的原子操作

FFT 的核心是 **Butterfly（蝶形）运算**，每一步将两个输入 `(x0, x1)` 通过旋转因子 `W` 组合成两个输出：

```
x0_out = x0 + W · x1
x1_out = x0 - W · x1
```

这就是 Cooley-Tukey 算法的基础。rocFFT 实现了从 Radix-2 到 Radix-17 的各种 butterfly 实现。

---

## 2. 复数乘法 — TwiddleMultiply

FFT 中最核心的数学运算是**复数乘法**。设 `a = (ax, ay)`、`b = (bx, by)` 为两个复数：

**普通乘法（正向 FFT）：**
```
result = a × b
       = (ax·bx - ay·by) + j(ay·bx + ax·by)
```

**共轭乘法（逆向 FFT）：**
```
result = conj(a) × b
       = (ax·bx + ay·by) + j(ay·bx - ax·by)
```

在 rocFFT 的 DSL 生成器中，这渲染为直接的实部/虚部计算（避免调用 `std::complex` 开销）：

```cpp
// TwiddleMultiply 渲染结果
real = a.x * b.x - a.y * b.y;
imag = a.y * b.x + a.x * b.y;

// TwiddleMultiplyConjugate 渲染结果
real = a.x * b.x + a.y * b.y;
imag = a.y * b.x - a.x * b.y;
```

---

## 3. Radix-2 Butterfly

最基础的蝶形运算，width = 2：

```cpp
template <typename T>
__device__ void FwdRad2B1(T* R0, T* R1)
{
    (*R1) = (*R0) - (*R1);
    (*R0) = 2.0 * (*R0) - (*R1);
}
```

数学上：
- `R1_out = R0_in - R1_in·W = R0 - W·R1`
- `R0_out = R1_out + 2·R1_in = (R0 - W·R1) + 2·R1 = R0 + W·R1`

先算 R1，再用 R1 计算 R0，避免了临时变量。

---

## 4. Radix-3 Butterfly

```cpp
// Twiddle factors: C3QA = cos(2π/3) = -0.5, C3QB = sin(2π/3) = √3/2
template <typename T>
__device__ void FwdRad3B1(T* R0, T* R1, T* R2)
{
    TR0 = R0.x + R1.x + R2.x;
    TR1 = (R0.x - C3QA·(R1.x+R2.x)) + C3QB·(R1.y - R2.y);
    TR2 = (R0.x - C3QA·(R1.x+R2.x)) - C3QB·(R1.y - R2.y);

    TI0 = R0.y + R1.y + R2.y;
    TI1 = (R0.y - C3QA·(R1.y+R2.y)) - C3QB·(R1.x - R2.x);
    TI2 = (R0.y - C3QA·(R1.y+R2.y)) + C3QB·(R1.x - R2.x);
}
```

三个输入 `(R0, R1, R2)` 合并为一个 3-point DFT：
```
R0_out = R0 + R1 + R2
R1_out = R0 + ω·R1 + ω²·R2   (ω = e^(-2πi/3))
R2_out = R0 + ω²·R1 + ω·R2
```

利用 `ω = -1/2 + j·√3/2`，替换实部虚部分别计算。

---

## 5. Radix-4 Butterfly

```cpp
// Twiddle factors: C4 = cos(π/2) = 0, S4 = sin(π/2) = 1 (简化版)
// 标准 Radix-4 直接计算：
// t0 = R0 + R2, t1 = R0 - R2
// t2 = R1 + R3, t3 = (R1 - R3)·(-j)
// R0 = t0 + t2, R2 = t0 - t2
// R1 = t1 + t3, R3 = t1 - t3
```

Radix-4 每次处理 4 个点，等效于 2 次 Radix-2，但减少乘法次数。

---

## 6. Radix-5 Butterfly

Radix-5 使用 5 个预计算常数 `C5QA ~ C5QE`（来自 e^(-2πi/5) 的实部虚部）：

```cpp
// DFT-5 矩阵：
// W^k = e^(-2πi·k/5)
// C5QA = cos(2π/5) ≈ 0.309, C5QB = sin(2π/5) ≈ 0.951
// C5QC = cos(4π/5) = -0.5, C5QD = sin(4π/5) ≈ 0.588
// C5QE = cos(6π/5) = -0.809
```

5 个输入的线性组合，计算代价较高，但 Radix-5 可以减少递归深度。

---

## 7. Radix-7/8/9/11/13/16/17

rocFFT 支持高达 Radix-17 的分解，每个 radix 都有预计算的旋转因子常量：

| Radix | 常量 | 来源 |
|-------|------|------|
| 3 | `C3QA = cos(2π/3)`, `C3QB = sin(2π/3)` | 三次单位根 |
| 5 | `C5QA~C5QE` | 五次单位根 |
| 7 | `C7Q1~C7Q8` | 七次单位根 |
| 8 | `C8Q = √2/2` | cos(π/4) |
| 9 | `C9QA~C9QH` | 九次单位根 |
| 11 | `Q11i*R/I` | 11次单位根矩阵元素 |
| 13 | `Q13i*R/I` | 13次单位根矩阵元素 |
| 16 | `C16A, C16B` | cos/sin(π/8) |
| 17 | `Q17i*R/I` | 17次单位根矩阵元素 |

### Radix-8 特别简单

```cpp
// C8Q = √2/2 ≈ 0.7071
R3 = R1 - R3;   // 中间步
R1 = R0 - R1;   // 旋转
R0 = R0 - R1;   // 合并
```

### Radix-11/13/17 — 全 DFT 矩阵查表

```cpp
// Q11i2j5R = Re(exp(-2πi·2·5/11)) ≈ 0.841
TR3 = R0.x + Q11i3j1R·R1.x + Q11i3j2R·R2.x + ... + Q11i3j5R·R5.x
     - Q11i3j1I·R1.y - Q11i3j2I·R2.y - ... - Q11i3j5I·R5.y
```

直接查表做复数旋转，无需运行时计算三角函数。

---

## 8. 为什么需要这么多 Radix？

**大 FFT 分解为小 FFT 的组合：**

```
N = 65536 = 2^16
→ 16个 Radix-2 passes
→ 8个 Radix-4 passes
→ 4个 Radix-8 passes (减少调度开销)
→ 2个 Radix-16 passes (最少pass数)

N = 1728 = 2^6 × 3^3
→ 需要 Radix-2 + Radix-3 组合
→ 无法只用一种 radix 完美分解
```

**选择策略：**
- 固定长度 → 选择最优 radix 组合
- LDS 限制 → radix 越小，寄存器/LDS 需求越低
- GPU 调度 → pass 越少，kernel 启动开销越小

---

## 9. TW_NSteps — 多级 Twiddle 旋转

对于大 FFT，twiddle 因子需要多次旋转：

```cpp
// TW_NSteps: 连续应用多级 Base-bit 旋转
template <typename T, size_t Base, size_t Steps>
__device__ T TW_NSteps(const T* twiddles, size_t u) {
    size_t j = u & ((1<<Base) - 1);  // 取低位 Base bits
    T result = twiddles[j];
    u >>= Base;
    // 重复 Steps 次
}
```

这用于需要多级 twiddle 旋转的场合，避免重复计算。

---

## 10. 实际 Kernel 执行流（以 Stockham 为例）

```
GPU Kernel Entry
├── LDS 分配
├── 计算 thread → 数据元素映射
│   (block_id, thread_id → batch, element offset)
├── Global Memory → LDS（向量化 float4 加载）
├── for each FFT pass:
│   ├── 寄存器 ← LDS
│   ├── TwiddleMultiply (旋转因子)
│   ├── Butterfly (Radix-N 蝶形)
│   └── LDS ← 寄存器
├── Sync threads
├── LDS → Global Memory（存储）
└── Return
```

每个 pass 之间有 thread sync，保证 LDS 数据一致。

---

## 11. 关键预计算常量表

```cpp
// butterfly_constant.h 中的常量（部分）
C3QA =  0.50000000000000000000000000000000  // cos(2π/3)
C3QB =  0.86602540378443864676372317075294  // sin(2π/3)

C5QA =  0.30901699437494742410229341718282  // cos(2π/5)
C5QB =  0.95105651629515357211643933337938  // sin(2π/5)
C5QC =  0.50000000000000000000000000000000  // cos(4π/5)
C5QD =  0.58778525229247312916870595463907  // sin(4π/5)
C5QE =  0.80901699437494742410229341718282  // cos(6π/5)

C8Q  =  0.70710678118654752440084436210485  // √2/2 = cos(π/4)

C16A =  0.923879532511286738               // cos(π/8)
C16B =  0.382683432365089837               // sin(π/8)
```

---

## 12. 与周报工作的关联

| 周报内容 | 对应技术点 |
|---------|----------|
| HIP kernel 向量化 | float4 向量化加载（Global→LDS） |
| 性能优化 | 减少寄存器溢出、优化 LDS 使用 |
| 正确性验证 | GoogleTest 对比参考实现 |
| PR 提交 | 详细的算法选择理由文档 |

---

## 13. 核心技术关键词

- **Twiddle Factor**：FFT 旋转因子 W^k = e^(-2πki/N)
- **Butterfly**：蝶形运算，FFT 的基本计算单元
- **Radix-N**：N-point DFT 分解，N 可为 2/3/4/5/7/8/9/11/13/16/17
- **Cooley-Tukey**：经典 FFT 递归分解算法
- **Stockham**：自行（self-sorting）FFT，避免输出重排
- **LDS**：Local Data Share，GPU 共享内存用于 FFT 数据暂存
- **TwiddleMultiply**：复数乘法操作（DSL 节点）
- **Fuse-Shim**：合并相邻节点减少 kernel 启动开销

---

*本报告基于 ROCm/rocFFT 源码生成，仅供内部学习使用。*
