# FA4 优化「实测 vs 预测」对照表

> 老板要求（实现令·预测对照纪律）：每项实现完成后更新本表。预测基线 = 方案
> `FA4_KERNEL_OPT_PLAN_2026-12-28.md` §L1.1/L1.2/L1.4 区间。桌面阶段可对照 =
> 编译产物级指标（regs/spill/occupancy）；真机 A/B 数据出来后对照性能区间。
> **二次调研触发条件**（item 48 回复口径）：L1.1 真机 <+30% / PM4 平台墙 /
> 阶段一网格均值 <50 —— 任一项命中立即上报。
> 更新记录：2026-12-28 初版（L1.1/PM3 桌面阶段）。

## 1. 对照表

| 项 | 预测（方案区间） | 桌面实测（编译产物级） | 真机实测 | 判定 |
|---|---|---|---|---|
| L1.1 FA2 同构档生成 | m128n64w4/m128n32w4/m128n128w4 可生成可编译（§L1.1 设计） | 3 档 + causal/vt 对照共 7 配置编译全过；fragment 静态实证 m128n64w4→(4,2,4)（2 M-band × 4 N-tile/warp）、m128n32w4→(4,2,2)；VAL 惰性源码级+编译级双证 | 待 PM1（数值门禁）+ PM8（性能扫） | 桌面达成；数值/性能待真机 |
| L1.1 性能区间 | 网格 +30–80%（D64 33→45–60 量级；基线 = 同轮 base） | 编译级 caution：FA2 4w 档 occupancy 低于现 8w 默认（256–512 vs 1024 thr/SM）+ regs 压力（VX 150–224/256）；结构收益（K smem 流量/输出 8B→4B、MMA 密度/warp ~4×）与 occupancy 损失对冲——FA2-Mars 同结构 110+ 实证支持结构侧 | 待 PM8（同轮 A/B，2 轮 round-major） | 待真机；**<+30% 触发二次调研** |
| L1.1 per-shape m128n128w4 档 | FA2 per-shape 表候选（d=64 非 causal S≥8192） | **spill 420B（VX=256 顶格）——按生成码不可行**；须先降 regs（KV 预取 live range / acc 分半）再入扫描 | — | 桌面判负（生成码级）；降 regs 后复评 |
| L1.2 occupancy/regs 图 | 全档图 + spill 清单（§L1.2） | PM3 表 13 档全过编译；spill 清单 3 条（m128n128w4d64 420B / d128 现默认 56B / d128 FA2 440B）；thr/SM 图 256–1024 | 待 PM8 对照列 | **桌面达成** |
| L1.2 性能区间 | +10–30% | 桌面判读：D64 现默认已 1024 thr/SM（线程 occupancy 满档）→ D64 增量只能来自结构/流水轴；D128 新候选 2-block 档 m64n16w4s2（32KB/512thr/VX134 无 spill）已定位 | 待真机 | 待真机 |
| L1.3 流水深度 | 0–20%（归因驱动；FA2 d64 单级 smem 即赢 → 非先验收益） | 未启动（等 PM4 归因；桌面不可归因） | — | 待 PM4 |
| L1.4 elementwise 微削减 | +3–8% | 未启动（等实现令后续批次；整 warp rescale 跳过候选已设计） | — | 待实现 |
| §8 增补：gmem V 预转置 | 潜在 V 侧最大剩余收益（消 B3 两难） | 未启动（探针门禁：PM2 对照组） | — | 待 PM2 |
| §8 增补：整 warp rescale 跳过 | 数值精确、低风险、跳过率 ~90% 量级 | 未启动 | — | 待实现 |
| L2.1 config 表 host 框架 | 一次发射 N config + (head_dim, causal, S 桶) 查表（仿 FA2-Mars host dispatch；框架先行） | 框架落地：emit_fa4_fwd_bundle_cu（kernel 模板单次 + N traits 实例 + fa4_fwd_c<i> 启动器）+ Fa4BundleSpec/Handle（select_index 桶查表，空表=默认档全桶）；D64 4 档 / D128 5 档 bundle 本地 htcc 真编译+加载通过（42s/55s，单 TU）；env 覆盖检测→单 config 回退路径保留；坏 config 几何门禁经 bundle 生效 | 待真机（首调编译时长 + 选择正确性由 PM1/测试套覆盖） | **桌面达成** |
| PM2 bank 矩阵探针源 | 存储×swizzle×装载模式矩阵源码 + 编译验证（执行留真机） | pm2_bank_probe.cu 落地：3 存储模式（rm 向量/vt 标量转置/vtvec 预转置向量）× 4 swizzle（none/sw333/dimgrp16/fa2 Sw<2,4,2>）× 2 装载模式（rm 标量跨步/vt 64-bit 连续）+ oracle 自检；本地 htcc 编译+链接通过（40 kernel 实例，6.8s） | 待真机执行（复工测试令后） | **桌面达成（源码+编译）** |
| PM1 探针 runner | 小形状数值探针 runner（执行留真机） | pm1_probe.sh 落地：8 配置（2 对照 + 2 现默认 + 4 FA2 候选）× test_fa4_mars.py --smoke/全量，PASS 门禁语义（任一 config 数值失败即阻断其入 PM8）；bash -n 过 | 待真机执行 | **桌面达成（runner）** |

## 2. 触发器状态

| 触发条件 | 状态 |
|---|---|
| L1.1 真机 <+30% | 未触发（真机未跑） |
| PM4 平台墙 | 未触发（PM4 未跑） |
| 阶段一网格均值 <50 | 未触发（桌面最高编译档候选：m128n32w4s2 512thr/SM 无 spill；性能待测） |

## 3. 数据卫生

- 原始编译数据：/tmp/pm3_matrix.json（本地会话级，不入仓；表已固化入
  FA4_PM3_OCCUPANCY_2026-12-28.md）。
- 真机数据出来后续行：bench jsonl 路径 + 卡号/负载态/轮次（同窗 A/B 口径）。
