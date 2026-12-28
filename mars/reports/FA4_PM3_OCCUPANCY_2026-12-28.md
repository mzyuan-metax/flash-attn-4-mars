# PM3 编译期 occupancy/regs 图（桌面阶段产出）

> 日期：2026-12-28。方法：本地 htcc（桌面机 /opt/hpcc，无 GPU）`-resource-usage`
> 报告 + 解析式 occupancy 计算。零真机操作；数值/性能结论留真机（PM1/PM8）。
> 复现：`python3` + `emit_fa4_fwd_cu` 全档编译（脚本模式同 mars/benchmarks/
> prewarm_fa4.py；本表 13 档全过编译）。

## 1. 指标口径

| 指标 | 来源 | 说明 |
|---|---|---|
| VX / SX registers | htcc `-resource-usage`（`Used N VXregisters, M SXregisters`） | 每线程向量/标量寄存器数；VX 上限观测值 256 |
| stack frame | 同上（`N bytes stack frame`） | >0 = 寄存器溢出（spill）信号 |
| shared mem | 同上 | 与 `fa4_smem_bytes` 一致（交叉验证通过） |
| staticMaxWarps/PEU | 同上 | 编译器提示值；**PEU 语义无文档**（原样记录，不外推） |
| blk_smem | 解析 | floor(65536 / smem)（64KB/SM 硬限） |
| blk_thr | 解析 | floor(2048 / thr_per_block)（maxThreadsPerSM） |
| blk_reg_est | 解析（估算） | floor(131072 / (VX × thr_per_block))；**VX/SX 池分配无文档**，估算口径 |
| blk_min / thr_per_sm | 解析 | min(上三者)；thr_per_sm = blk_min × thr_per_block |

## 2. 编译矩阵（fp16，dense，全 13 档编译通过）

| 档 | tile | D | VX | SX | stack | smem | maxW/PEU | blk(smem/thr/reg) | **thr/SM** |
|---|---|---|---|---|---|---|---|---|---|
| d64_legacy（v0.2.0 旧默认） | m64n64w4s2 vt | 64 | 123 | 68 | 0 | 40960 | 1 | 1/8/4 | 256 |
| **d64 现默认** | m128n32w8s2 rm+mf | 64 | 112 | 68 | 0 | 32768 | 4 | 2/4/2 | **1024** |
| d64 FA2 同构 | m128n64w4s2 rm+mf | 64 | **224** | 68 | 0 | 49152 | 1 | 1/8/2 | 256 |
| d64 FA2 同构 | m128n32w4s2 rm+mf | 64 | 150 | 68 | 0 | 32768 | 2 | 2/8/3 | 512 |
| d64 FA2 per-shape | m128n128w4s1 rm+mf | 64 | **256** | 68 | **420** | 49152 | 1 | 1/8/2 | 256 |
| d64 | m128n64w8s2 rm+mf | 64 | 156 | 68 | 0 | 49152 | 2 | 1/4/1 | 512 |
| d64 | m64n32w4s2 rm+mf | 64 | 112 | 68 | 0 | 24576 | 2 | 2/8/4 | 512 |
| d128_legacy | m64n32w4s2 vt | 128 | 138 | 68 | 0 | 49152 | 1 | 1/8/3 | 256 |
| **d128 现默认** | m128n64w8s1 rm+mf | 128 | **256** | 68 | **56** | 65536 | 2 | 1/4/1 | 512 |
| d128 FA2 同构 | m128n64w4s1 rm+mf | 128 | **256** | 68 | **440** | 65536 | 1 | 1/8/2 | 256 |
| d128 | m128n32w8s2 rm+mf | 128 | 166 | 68 | 0 | 65536 | 2 | 1/4/1 | 512 |
| d128 2-block 候选 | m64n16w4s2 rm+mf | 128 | 134 | 68 | 0 | 32768 | 2 | 2/8/3 | 512 |
| d128 2-block 候选 | m32n16w2s2 rm+mf | 128 | 150 | 68 | 0 | 24576 | 2 | 2/16/6 | 256 |

## 3. spill 清单（stack > 0）

| 档 | VX | stack | 判读 |
|---|---|---|---|
| d64 m128n128w4s1 rm+mf | 256（顶格） | 420 B | FA2 per-shape 档（d=64 非 causal S≥8192 候选）**按生成码不可行**——VX 顶格 + spill；真机扫描若含此档须先降寄存器压力（KV 预取 live range / acc 分半） |
| **d128 现默认 m128n64w8s1 rm+mf** | 256（顶格） | 56 | 当前 D128 默认档有**轻微 spill**——已实测可用（47/47 + 27.6 网格均值），但存在小优化空间（不在本次范围，记录在案） |
| d128 FA2 m128n64w4s1 rm+mf | 256（顶格） | 440 | FA2 同构 D128 档 spill 更重 + 256 thr/SM 低 occupancy——真机 A/B 须带此对照（结构收益 vs occupancy/regs 代价） |

其余 10 档 stack=0（无 spill 信号）。

## 4. 关键发现（对照方案 §L1.1/§L1.2 预期）

1. **现 D64 默认（m128n32w8s2 rm）= 1024 thr/SM（2 block/SM）已是线程 occupancy 上限档**
   （2048/SM 打满），VX=112 无 spill——与其真机实测优势（网格均值 33.2）自洽。
2. **FA2 同构 4-warp 档的 occupancy 代价实证**：m128n64w4s2 = 256 thr/SM（1 block，
   VX=224）、m128n32w4s2 = 512 thr/SM（2 block，VX=150）——均低于现默认 1024。
   FA2-Mars 同结构跑到 110+ TFLOPS 说明结构收益可压过 occupancy 损失，但**其 kernel
   的 regs/smem 剖面与我们生成码不同**（候选差异：FA2-Mars 有 Share_Q_K_smem 选项
   ——Q/K 共享 smem 可把 m128n64 D64 的 smem 从 48KB 降到 ~32KB → 2 block/SM；
   此为本仓 smem 预算重排候选，记录不实现）。**L1.1 真机 A/B 必须带 occupancy 对照列**。
3. **VX=256 顶格线**：acc_S+acc_O 双 32-float/thread（m128n64 4w）+ Q fragment + KV
   预取缓冲 → 224-256 VX；D=128 全档顶格（acc_O 翻倍）。regs 压力与 tile 面积成正比、
   与 warp 数成反比（同 tile 下 8w 档 VX 112-166 vs 4w 档 150-256）——**L1.2 的
   regs/occupancy 平衡轴实证存在**，扫描轴 = (thr, BN, stages) 三维（本表即基线图）。
4. **D128 2-block 候选存在**：m64n16w4s2（32KB，512 thr/SM，VX=134 无 spill）——
   现 D128 默认（64KB，1 block，512 thr/SM + 56B spill）之外的 occupancy 备选，
   入真机扫描清单。
5. staticMaxWarps/PEU 与解析 blk_min 多数一致但不完全相关（如 d64 现默认 smem 限
   2 block 而提示值 4）——PEU 语义无文档，仅作编译器提示记录，不作 occupancy 判据。

## 5. 预测对照（桌面阶段口径）

| 项 | 方案预期（§） | 桌面编译产物级对照 | 判定 |
|---|---|---|---|
| L1.1 结构可行性 | FA2 同构档可生成（§L1.1） | m128n64w4/m128n32w4 编译通过 + fragment (4,2,4)/(4,2,2) 静态实证；m128n128w4 编译通过但 **spill 420B** | 结构项达标；per-shape m128n128 档标记「生成码 spill，须降regs后再扫」 |
| L1.2 occupancy 图 | (thr,val)×BN×stages 全档图 + spill 清单（§L1.2） | 本表 13 档全过 + spill 清单 3 条 | **达成** |
| L1.2 预期收益 +10-30% | 真机区间 | 桌面不可测；候选轴已定位（d128 2-block m64n16w4s2、现默认已 1024thr/SM 无进一步线程空间 → D64 收益只能来自结构/流水轴） | 待真机 |

> 纪律：本表全部为编译产物级指标；性能区间对照待真机 A/B（PM8）后填入
> mars/reports/FA4_PREDICTIONS.md。