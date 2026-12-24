# PERF — flash-attn-4-mars 性能基准与平台特性优化台账

> 规范 §6A.15：记录对照口径、SDK 自带算子库基线、真实绝对值、平台特性优化台账与「基线不是上限」评估。

## 1. 对照口径与绝对值

- 网格：head_dim 64/128、hidden=2048、batch=16384/seqlen、causal 开/关、fp16；FA4 独立 kernel 支持 S=512..8192（20 形状点）。
- 计时：预热 3 次 + 10 次中位，不含首次一次性 `htcc` 编译（每配置首次数十秒，`FA4_MARS_CACHE` 缓存）。
- 原始数据与脚本：`mars/benchmarks/`（`bench_fa4_family.py` 与 `fa4_family_*.jsonl`），完整报告
  `mars/reports/FA4_FAMILY_COMPARISON.md`、分阶段报告 `mars/reports/FA4_PERFORMANCE.md`。

## 2. 平台基线与实测（2026-12-24 同机同轮）

| 实现 | 定位 | 峰值 TFLOPS | 均值 TFLOPS（20 点） |
|---|---|---|---|
| FA2 原生（厂商 wheel） | 成熟原生平台基线（含 SDK 级调度优化） | 136.8 | 97.8 |
| FA3 原生（厂商二进制） | 厂商原生二进制参照 | 131.1 | 74.4 |
| **FA4-Mars（本仓）** | 独立 codegen kernel（前向） | **22.0** | **17.0** |
| FA4 API 原型（基线） | `mars-hctlass-dsl` `fa4/` 基线实现 | 10.1 | 7.8 |

> 说明：FA4 上游在 Mars 上无官方 SDK 实现；因此以平台成熟原生注意力库（原生 FA2/FA3）作为现实吞吐基线参照，并以早期 FA4 API 原型作为同路线基线。

## 3. 平台特性优化台账

| 优化项 | 平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 版本 |
|---|---|---|---|---|---|---|
| smem `Swizzle<3,3,3>` | htcore 64KiB smem 访问无 bank conflict | 8.71 TFLOPS（v1 同形状） | 约 2× 局部提升（swizzle 阶段实测 +90% 中的一部分） | 显著减少 bank conflict | env/代码退回无 swizzle 布局 | v0.2.0 |
| LDS 软件预取（QK/PV 循环） | 64-lane warp 寄存器调度 | — | LDS 阶段 +28% | 隐藏 smem 读延迟 | 关闭预取流水 | v0.2.0 |
| D=128 BN=32 + 2-stage KV 环 | 64KB smem 预算内双缓冲 | D=128 原 1-stage | 20.3–22.0 TFLOPS | D128 吞吐提升且 S8192 可达 | `FA4_BN`/`FA4_STAGES` env 覆盖 | v0.2.0 |
| 整体（相对早期 FA4 API 原型） | codegen 流水组合优化 | 原型 20 点均值 7.8 / 峰值 10.1 | 均值 **17.0** / 峰值 **22.0** | **2.17×** | 使用 tag `v0.1.0` 基线 | v0.2.0 |

## 4. 基线不是上限——剩余空间评估

本仓距成熟原生 FA2（均值 97.8）仍有约 4–5 倍差距，**优化空间明确且巨大**：
- **V 转置装载向量化**：当前受 `__builtin_htc_byte_perm` 不可靠限制采用标量 16-bit smem 写，bank conflict 高；
  可改用寄存器交错重排或 `shfl` 转置替代；
- **warp specialization / 双缓冲流水深化**：当前为同步流水，QK 与 PV 的 MMA 串行等待明显，可引入 named-barrier 生产者-消费者分工；
- **Q/K/V smem 布局与更大的 BM/BN 配置自动调优**：按形状建立 tile 配置表（类似 FA2 host 调优经验）；
- 回退条件：新增特性须保留 `test_fa4_mars.py` 47/47 PASS 门禁，不达标回退默认 BM64/BN64 或 D128 BN32 档。
