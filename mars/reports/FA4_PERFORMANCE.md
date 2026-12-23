# FA4-on-Mars 性能实测

> `flash_attn_4_mars` 前向 TFLOPS 真机实测。测量脚本
> `mars/tests/bench_fa4_mars.py`（中位数口径：warmup 3 + 10 次重复取中位；
> 共享机器 run-to-run 波动，单次运行仅供量级判断）。
> FLOPs 口径：非 causal `4·B·H·S²·D`，causal `2·B·H·S²·D`（两 kernel 均跳过
> 全掩码 KV 块，causal 时间反映实际工作量）。

## 0. 参考点（同机历史实测，见仓库 docs / 相关技能）

| 参考 | 条件 | 数值 |
|---|---|---|
| MMA 循环峰值 | bf16/fp16 指令峰值（mma_perf 参考） | 239 TFLOPS |
| hcBLAS | 4096³ bf16 | 192–195 TFLOPS |
| HCFLASH（厂商库，**非本包路径**） | d=128 | ~145 TFLOPS |
| FA2-Mars（flash-attention-mars，**非本包路径**） | d=128 | ~102 TFLOPS |
| 早期 DSL 原型 attention（标量装载 + 单级 + P smem 往返） | D=64 | 3.5–3.6 TFLOPS |
| FA3-Mars（路由 FA2 的 API 层，**非 kernel 实现**） | — | 同 FA2 |

本包（fa4）为**独立 kernel 实现**（hctlass/cute + htcc），不路由 FA2/厂商库。

## 1. fa4 实测（真机 2026-12-23，优化后）

测量环境：Mars GPU（ht-smi 确认空闲卡）、SDK 3.10.2.6 工具链、Mars 版 torch 2.13。
tile 配置：BM=64 / BN=64（D=64）/ BN=32（D≥128，2-stage）/ 4 warps，stages 自动。

**优化前后对照**（B1 H8，fp16，TFLOPS）：

| shape | 优化前 (v1) | 优化后 | 提升 | 同次 FA2 |
|---|---|---|---|---|
| S4096 D64 dense | 8.71 | **21.16** | 2.43× | 79.09 |
| S4096 D64 causal | 6.00 | **15.36** | 2.56× | 66.58 |
| S4096 D128 dense | 8.07 | **20.31** | 2.52× | 72.22 |
| S4096 D128 causal | 5.75 | **14.78** | 2.57× | 55.99 |
| S2048 D64 dense | 5.88 | **15.94** | 2.71× | 56.29 |
| S1024 D64 dense | 3.47 | **10.20** | 2.94× | 27.66 |
| S2048 D128 dense | 6.03 | **14.16** | 2.35× | 51.47 |
| S1024 D128 dense | 3.42 | **8.73** | 2.55× | 40.10 |

**完整网格**（优化后，fp16）：

| shape | fa4 TFLOPS | FA2 TFLOPS | fa4/FA2 |
|---|---|---|---|
| B1 H8 S1024 D64 dense | 10.20 | 27.66 | 0.37 |
| B1 H8 S1024 D64 causal | 4.77 | 17.39 | 0.27 |
| B1 H8 S2048 D64 dense | 15.94 | 56.29 | 0.28 |
| B1 H8 S2048 D64 causal | 10.80 | 42.31 | 0.26 |
| B1 H8 S4096 D64 dense | **21.16** | 79.09 | 0.27 |
| B1 H8 S4096 D64 causal | 15.36 | 66.58 | 0.23 |
| B1 H8 S1024 D128 dense | 8.73 | 40.10 | 0.22 |
| B1 H8 S1024 D128 causal | 6.28 | 26.46 | 0.24 |
| B1 H8 S2048 D128 dense | 14.16 | 51.47 | 0.28 |
| B1 H8 S2048 D128 causal | 9.91 | 58.90 | 0.17 |
| B1 H8 S4096 D128 dense | **20.31** | 72.22 | 0.28 |
| B1 H8 S4096 D128 causal | 14.78 | 55.99 | 0.26 |

> 口径：`bench_fa4_mars.py`（warmup 3 + 10 次中位），共享机器单次运行；FA2 列为同次
> 运行中 `flash_attn` 的实测值。fa4/FA2 ≈ **0.17–0.37**（优化前 0.07–0.18）。
> 最佳 **21.16 TFLOPS**（S4096 D64 dense）——为 MMA 峰值 239 的 **8.9%**，
> 为同栈 FA2（79 TFLOPS 同形状）的 **0.27×**。

**本轮优化（按收益排序，均真卡 A/B + 全矩阵回归通过）**：

1. **smem swizzle 布局**（`Swizzle<3,3,3>` 组合到 Q/K/Vᵀ 布局 + 对应存储地址
   `off ^ ((off & 0x1C0) >> 3)`；与 cute `Swizzle<3,3,3>` 逐元素 0 mismatch 验证）：
   **8.71 → 16.54 TFLOPS（+90%）**——消融显示 `no both smem-copy` 从 7.82 到 17.37，
   根因是 row-major smem 的 LDS bank conflict。
2. **LDS 软件预取**（QK/PV 的 gemm 循环提前一拍发射下一个 smem→reg copy，双路径都改）：
   **16.54 → 21.13 TFLOPS（+28%）**。
3. **D=128 默认 BN=32 + 2-stage 环**（BN=64 时 64KB smem 预算放不下 2-stage，
   自动降 1-stage；BN=32 使 2-stage 可行）：D=128 从 16.58（BN=64/1-stage 同形状）
   提升到 **20.31 TFLOPS**（S4096）。

**剩余开销（诚实记录，roadmap）**：
- 无隐藏维异步 copy（cp.async 硬件缺失）；V 转置仍用标量 16-bit smem 存储
  （`__builtin_htc_byte_perm` 不可用）。
- `__syncthreads` 每 KV 块 1 次；无 warp specialization（硬件限制）。
- 操作数复用/寄存器压力：`gemm` 目前只到峰值 ~9%（FA2 为 ~33%）。
- 同栈 FA2（102 TFLOPS d=128 峰值）是现实上限参照；FA3 HCFLASH 145 TFLOPS 为
  厂商深度优化内核（非本包路径）。

## 2. 正确性（vs fp32 参考，`test_fa4_mars.py`）

**47/47 PASS**（Mars GPU，2026-12-23）。覆盖：fp16/bf16 × D64/D128 × causal/非 causal ×
尾块（S=100/192）× LSE（maxdiff ~1e-6）× sliding window（含 (0,0)/(−1,0)）× softcap
（15/30/50）× GQA × 交叉注意力（Sq≠Sk）× qkvpacked × varlen（含 LSE/GQA/softcap）×
combine（3 splits）× 7 项门禁拒绝 + deterministic（接受）。
`max|diff O|`：fp16 ≤1e-3；bf16 ≤6e-3；LSE ≤1e-6。

## 3. 性能结构分析（kernel 设计 ↔ 开销项）

相对 v1 基线（3.5 TFLOPS）的改进项（均已实现）：
1. **P→A 寄存器重解释**：消除每 KV 块的 P smem 写 + 读往返（v1 的主要开销）。
2. **Q fragment 寄存器常驻**：Q 的 smem→reg 拷贝移出 KV 循环。
3. **向量化 KV 装载**（128-bit ldg，行守卫）：v1 为标量 guarded 装载
   （8× 装载指令数）。
4. **2-stage KV 环 + 寄存器预取**（D≤64）：gmem 延迟与上一块计算重叠；
   `__syncthreads` 每块 1 次（v1 为 4 次/块）。
5. **causal 块跳过**：causal 计算量减半。

剩余开销（诚实记录，均为 roadmap 优化目标）：
- **V 转置 smem 存储的 bank conflict**：`__builtin_htc_byte_perm` 在本工具链
  不可靠（探针实证输出垃圾值），V 转置用标量 16-bit smem 存储；swizzle 布局
  或 LDS_TRANS atom 为后续优化。
- **无 warp specialization / 无异步 copy**：硬件限制（FA2 级天花板，
  AGENTS.md 能力边界）；同栈 FA2 ~102 TFLOPS (d=128) 是现实上限参照。
- **D=128 为 1-stage**（smem 预算）：gmem 延迟部分暴露；BN=32/2-stage 变体
  待基准对比。
- 标量尾块守卫分支（S 非 tile 整数倍时）。