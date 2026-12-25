# 算子覆盖清单（摘要）— flash-attn-4-mars

> 五类覆盖之**算子**类（本项目涉及：独立 kernel 实现族；函数 API 类见
> [api-coverage.md](api-coverage.md)；CLI/服务 API/Web 不涉及，整行不写）。
> 逐项明细见 [FA4_API_COVERAGE.md](FA4_API_COVERAGE.md)（支持项签名约束/不支持项
> 门禁行为）；测试代码 [../tests/](../tests/)（runner：`run_all.sh`）；真机数据
> 见根目录 AGENTS.md §6 与 [FA4_PERFORMANCE.md](FA4_PERFORMANCE.md)。

## 分母口径（头部声明）

算子面 = FA4 前向 kernel 功能族（实现 + 门禁拒绝面）。执行模型背景：Mars 无
wgmma/TMA/mbarrier/cluster/cp.async → FA2 级执行模型（P→A 寄存器重解释、Q 常驻、
128-bit KV 装载、两级 KV 环、causal 块跳过、64-lane quad 行归约）。

## 覆盖率结论（2026-12-25 真机复跑，runner ALL PASS）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 11 | — |
| 不支持 ❌ | 6 | — |
| 初判不支持 ⏳ | 0 | — |
| **覆盖率 = 11/(11+6)** | — | **64.7%** |

## 支持（✅，11 项）

dense 前向 / varlen 前向（含 LSE/GQA/softcap）/ qkvpacked 前向（5d + 4d GQA-packed）/
`flash_attn_combine`（3 splits，O 3.6e-7 / LSE 4.8e-7）/ causal 块跳过 /
sliding window / softcap（15/30/50，tanh-cap 语义）/ GQA / 交叉注意力（Dq≠Dk 布局）/
LSE（≤1e-6）/ deterministic。精度：fp16 max|diff| ≤1e-3、bf16 ≤6e-3。

## 不支持（❌，6 项，原因具体）

| 项 | 原因 |
|---|---|
| paged_kv | 未实现（门禁拒绝并附原因；FA4 上游该面为独立路径） |
| dropout | 未实现（门禁拒绝） |
| pack_gqa | 未实现（门禁拒绝） |
| split_kv | 未实现（门禁拒绝；num_splits>1 同拒） |
| backward | 未实现（门禁拒绝；前向-only 交付） |
| fp8 内核 | 硬件门控：htcore1000/1500 无 fp8 MMA atom（scales 门禁拒绝） |

## 性能定位（如实）

最佳 **21.16 TFLOPS**（S4096 D64 dense fp16，MMA 峰值 8.9%）；性能上限为 FA2 级
（同栈 FA2 ~102 TFLOPS d=128 峰值是现实参照）；剩余优化方向见 AGENTS §7.1。
