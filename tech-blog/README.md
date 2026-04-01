# 技术 Blog

> 张亚杰的技术学习笔记，记录 ROCm/GPU 相关的源码研究与分析。

---

## 目录

| # | 标题 | 标签 | 日期 |
|---|------|------|------|
| 001 | [hipBLAS 技术分析报告](./001-hipblas-overview.md) | ROCm / hipBLAS / BLAS | 2025-10-10 |
| 002 | [rocFFT 技术分析报告](./002-rocfft-overview.md) | ROCm / rocFFT / FFT | 2025-10-10 |
| 003 | [hipFFT + FFT 算法体系](./003-hipfft-fft-algorithms.md) | ROCm / hipFFT / FFT / ComputeScheme | 2025-10-10 |
| 004 | [FFT Butterfly 与 Radix 分解](./004-fft-butterfly-radix.md) | FFT / Butterfly / Radix / GPU Kernel | 2025-10-10 |

---

## 学习方向

- [x] **hipBLAS** — 薄封装层，API + 双后端路由
- [x] **rocFFT** — 计算图架构、算法体系
- [x] **FFT 算法** — ComputeScheme 枚举体系、Tree Node 设计
- [x] **FFT Kernel** — Butterfly、Twiddle、Radix 分解、DSL 生成
- [ ] **hipFFT** — hipFFT → rocFFT 路由机制
- [ ] **rocBLAS** — 真正的 GEMM 计算后端
- [ ] **ROCm 工具链** — HIP 编译器、rocprofiler、rocdebug
- [ ] **算子开发** — 从周报实践出发，研究 element-wise / reduction kernel
- [ ] **性能优化** — 向量化、内存访问优化、occupancy 分析

---

*持续更新中...*
