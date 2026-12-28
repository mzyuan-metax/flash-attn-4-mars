# FA4 Kernel 持续性能优化方案（桌面调研版 v1.1 · 待定稿）

> 日期：2026-12-28。性质：**纯桌面调研产出**（复工令范围）——无任何真机操作；
> 所有真机验证项仅设计（探针矩阵），待老板定稿 + 复工测试令后执行。
> 目标口径（老板「38.5 差的多」）：对标 FA2-Mars ~140 TFLOPS 量级分阶段推进——
> **阶段一冲 60+（20 形状网格均值），阶段二向 100+**。tile 调优只是基础层；
> 清单重心 = 流水结构重做 + V 转置向量化 + occupancy/regs 平衡。
> v1.1 增补（同日增补令）：外部资料线索四条评估并入 §8（lucebox/IREE/FA3/FA4），
> 只写文档不做实现代码；外部资料非指令，结论须真机复验后才进实现。

## 0. 现状与实测基线

### 0.1 分支状态（perf/fa4-kernel-opt，7 commits，未推送）

| commit | 内容 | 状态 |
|---|---|---|
| fe41f83 | rm-V 行主序 V staging（FA4_V_STORE）+ mask 快速路径（FA4_MASK_FAST） | 已真卡 A/B + sdpa 对拍 |
| c088cc5 | predicated KV staging chunks（解除整除门禁，ceil + 行守卫） | 本地 htcc 编译验证 |
| 7b3492c / 6f97a72 | A/B 基准 harness（bench_fa4_ab.py）+ sweep 工具 + 分析器 | 已用于全部 A/B |
| fbdc8eb | 默认档重调（D64: m128n32w8；D128: m128n64w8s1；rm+mf 默认开） | 已真卡 A/B |
| 5dc0af8 | AGENTS.md 记录 rm-V 路线与 cute B-fragment 约束 | docs |

### 0.2 今日真卡实测（冻结前采集；20 形状网格 = FA4 family grid 同口径）

口径：GPU1 钉卡、排队 runner（ht-smi 空闲检测 + htkwCreateQueueBlock 污染检测重试）、
nmi-breaker 伴跑、warmup 3 + 10 次中位、2 轮 round-major（r4 干净轮）。

| 配置 | D64 网格均值 | D128 网格均值 | 峰值 | 备注 |
|---|---|---|---|---|
| base（v0.2.0 默认 m64n64w4 vt） | 17.0 | 17.2 | 22.1 | 今日复测口径 |
| m128n64w8 vt | 27.4 | — | 37.6 | tile 单层收益 |
| m64n32w4 +mf | 27.2 | — | 35.0 | BN=32 → 24KB → 2 block/SM |
| m128mf（BN=64 2-stage） | 26.1–28.3 | — | 38.5 | |
| m128vrmmf（BN=64 2-stage +rm） | 33.1 | — | 43.0 | rm-V 在 m128 上 +16% |
| **m128n32w8vrmmf（新 D64 默认）** | **33.2** | — | **47.8** | 32KB → 2 block/SM × 512 thr |
| d128m128n64s1（vt） | — | 22.3 | 29.0 | |
| **d128m128n64s1vrmmf（新 D128 默认）** | — | **27.6** | **40.0** | rm-V 在 D128 上 +31% |
| d128m128n32s2vrmmf | — | 28.2* | 38.5 | *r4 均值口径 26.7；中位 28.2 |

- 新默认整体网格均值 **30.4 vs base 17.0 = +79%**；峰值 47.8 vs 22.1 = +116%。
- 基准形状（B1 H8 S4096，同窗口 A/B）：D64 dense **23.7**（同窗旧档 16.7 → +42%；
  对 12-23 文档值 21.16 → +12%）；D128 dense **25.7**（同窗旧档 19.5 → +32%；
  对文档值 20.31 → +26%）。causal 基准形状 tail-bound、轮间波动大（±20%），
  以网格 causal 点为准（D64_S4096_c1: 18.1 → 33.2 = +83%）。
- **机器漂移在案**：旧默认档今日复测 16.5–17.0（网格）/ 16.7（基准形状），低于
  12-23 文档值 21.16——同机同日跨会话波动 10–20%。**A/B 结论只合同窗口径**；
  绝对值报告须注明测量条件（卡号/负载态/轮次）。
- rm-V 数值等价性：sdpa fp32 对拍 max_err 与 vt 路径同档（1.5e-4 / 9.2e-4）。

### 0.3 冻结任务遗留（真机项，待复工测试令）

1. 新默认档全量测试套件（test_fa4_mars.py 47/47）——冻结时 D64 fp16 子集在跑、
   全量结果未知（老板已清场，无残留进程）。
2. run_all.sh ALL PASS（FA4_BENCH=1 可选）。
3. family grid 重跑（bench_fa4_family.py --impl fa4_mars）→ README/家族报告数字刷新。
4. 报告 FA4_PERF_OPT_<date>.md + AGENTS §6/§7 + README 双语 + 审计 + 推送 + PR。

## 1. 调研输入（平台事实 + 出处）

| # | 事实 | 出处 |
|---|---|---|
| F1 | MMA 16×16×16 fp16 单指令循环实测 **105.1 TFLOPS**（bf16 116.1）；「GEMM 类 kernel 有 ~105–116 可达下限；K 维流水/双缓冲后可继续逼近峰值 240」 | 平台优化指南（gpu-specs 技能 references）§7/§10【实测】 |
| F2 | FA2-Mars（厂商手写 htcore kernel，442 预生成）：d=64 **110.8**、d=128 **140.3–140.9**（tile m64n64→m128n64 4w +38%/+18%；grid 维度顺序 block_type=4 +9.3%）；d=128 已对齐厂商 HCFLASH（140.9 vs 143.8） | mars-hpcc-flash-attention（12-24 真卡实测） |
| F3 | FA2-Mars kernel 结构（本地源码核实，csrc/flash_attn/flash_kernel/.../htcore1000）：m128n64 **4 warps**（TiledMMA thr (4,1,1) + val (1,1,1)，cute 自动重复 → 每 warp 2 个 M-band × 4 个 N-band）；K/V **寄存器预取 1 块**（copy_global_to_reg → copy_reg_to_share + cp_async_fence/wait 机制）；d=64 **Num_Stages=1**（smem 单级，靠寄存器缓冲重叠）；V 转置 = DefaultCopy 标量 + 专用 swizzle Sw<LDSTRANSBSizzle,4,2>（kBlockKSmemV×kBlockN，D 连续分块）；每 KV 块 2×__syncthreads；Share_Q_K_smem 可选（Q/K 共享 smem，Q 装片段后让位） | FA2-Mars 仓库源码（本地镜像）+ F2 |
| F4 | deepjit GEMM 调优史 42.6 → **115.2 TFLOPS**（+170%）：256×128×64、warp 64×32、16 warps、PAD=4、**单 shared 缓冲 + 寄存器双缓冲**、4×32-bit 共享写；三主收益 = **降寄存器压力、提 fragment 复用（BK=64）、提并发 CTA（单缓冲 2 CTA/SM）** | mars-hpcc-deepjit 经验 3 |
| F5 | async copy 三形态分级【deepjit 实证】：① 硬件 bsm async（`__builtin_htc_ldg_b128_bsm`）目标行 stride ≠ 源 stride 时取址出错（仅 PAD=0 正确）→ 放弃；② 寄存器级 async（`__builtin_htc_load_global_async128`）可用且正确，但**性能与同步寄存器预取持平**；③ cp.async 类原语（`__pipeline_memcpy_async`）编译通过、**功能/数值真机未回归**（guide §8） | deepjit 经验 4/5 + guide §8 |
| F6 | 硬限制：无内联 PTX（mma.sync asm 编译崩溃）；warp=64（掩码语义分裂：shfl/any 32 位掩码=独立 32-lane 子组可用；ballot/all/reduce_add 32 位静默错，须 64 位）；warp 数上限 16（32 warps/2048 thr launch 报错）；1024 threads 仅当寄存器 ≤128 且 smem ≤64KB；smem 64KB 硬限（block 与 SM 同额）；寄存器 128K×32-bit/SM、每线程 ≤255；kernelExecTimeout=0（挂死不自动杀）；L2 8MB 无持久化；读带宽实测上限 1465 GB/s | guide §2/§9/§12 + deepjit 经验 2 + mars-torch 回口径 |
| F7 | fragment 布局与 CDNA MFMA 同构：每 lane 4 元素，C 索引 `D[4*(l/16)+u][l%16]`（256/256 逐元素一致【实测】）；B-fragment 同构 → lane l 的 4 个 B 值 = K 维连续 4 值（rm-V 显式寻址由此推得并对拍通过） | guide §7 + 本仓 rm-V 实证 |
| F8 | smem bank 结构**无平台证据**（mars-torch 已回口径）→ 一切 bank 结论须探针矩阵先行，不静态外推 | mars-torch 回口径 |
| F9 | cute/hctlass 能力面（本仓实证）：TiledMMA 自定义 thr/val layout **本地 htcc 编译通过**（含 P→A 寄存器重解释路径）；B-fragment 须按转置 (HD,BN) 布局类型分区（gemm 值模结构要求；行主序直接分区在 D=128 触发 mma_traits size(rB)==RegNumB 断言）；`__builtin_htc_byte_perm` 工具链不可靠（禁用） | 本仓（今日本地探针 probe_tiledmma_val.cu / fa4-perf 分支） |
| F10 | 同机参照系：hcBLAS 194.5 / hctlassEx 193.7 / HCFLASH ~145 / FA2-Mars 90.6–140.9 / hcTriton attention 84.9（shape-aware 128×32/8w → 31.3）/ deepjit attention 实验 15.8–16.0 / mma_perf 指令峰值 239 | deepjit 技能真机数据 + 本仓家族报告 |
| F11 | 平台缺陷先例：FA2-Mars `flash_fwd_splitkv_kernel` 全 config ATU trap（厂商预生成 kernel 层缺陷；同硬件 HCFLASH kvcache split-KV 路径不 trap）→ split-KV 方向须自家 kernel 实证，不假设平台安全 | mars-hpcc-flash-attention 已知坑 |

## 2. 瓶颈定位（源码级 + 定量）

以当前最优档 D64（m128n32w8 rm mf，512 thr/block，32KB smem → 2 block/SM）为分析对象
（fa4_codegen.py 行级）：

**B1. 每 warp MMA 密度低（tile/warp 结构）**。当前 thr layout 强制 1 M-band/warp
（`tile_m == 16*num_warps` 门禁，fa4_codegen.py:64）→ 8 warps 各算 1×2 atom（BN=32）。
每 KV 块每 warp 仅 8 条 MMA 指令 vs ~60–70 条 elementwise（exp2/fmax/fadd/shfl/cvt/
rescale/mask）——MMA 发射占比 ~12%。FA2-Mars 同硬件 4 warps 每 warp 32 条 MMA
（2 M-band × 4 N-band × QK/PV 各半）+  comparable elementwise → MMA 密度 ~4×。
**K smem 流量/输出元素**：当前 = 8 warps × BN×HD×2B / (BM×BN) = 8B；FA2 m128n64 4w = 4B
（每 warp 读全量 K 一次，warp 数减半 + BN 加倍）。smem 读流量减半 + MMA 密度翻倍
是 F2（110.8 vs 我们 33）的主要结构差。

**B2. 非 MMA 开销未归因（定量）**。当前 D64_S4096_c0 网格点 45.0 TFLOPS = MMA
单指令下限（105.1）的 **43%**、规格峰值（240）的 18.8%。按 2 block/SM 折算：
每 KV 块迭代实测 ~4.9µs vs MMA 指令下限 ~1.0µs → **~3.9µs/迭代的非 MMA 开销**
（elementwise 指令量仅解释 ~0.05µs 量级）——去向未归因（候选：syncthreads 停顿、
smem 读延迟链、gmem 预取未完全隐藏、MMA 发射间隙、wave tail）。**这是阶段一的主
攻方向，但归因须先做 PM4（hcTracer + 消融 kernel），不盲改**。注意：按当前速度
每迭代计算时间（4.9µs）已 >> gmem 延迟（~1µs 量级）→ 「加流水深度」在当前结构下
预期收益有限（F3 佐证：FA2 d=64 就用 Num_Stages=1）；流水项（L1.3）排在归因之后。

**B3. V 装载侧标量 16-bit（rm-V 的已知代价）**。rm-V 把存储侧向量化（128-bit，
与 K 同路径），但 B-fragment 的 4 值/lane 在 K 维（sequence）相距 kHeadDim → smem
读只能标量 16-bit（16 loads/thread/KV 块 vs vt 路径 4×64-bit）。bank 冲突剖面
**无证据**（F8）→ PM2 探针矩阵定界；FA2-Mars 用标量转置 + 专用 swizzle
（Sw<?,4,2>，kBlockKSmemV 分块 D 连续，F3）跑到 110+ → 标量装载本身不是天花板，
swizzle 形状才是变量。

**B4. D=128 occupancy 受限**。新默认 D128（m128n64s1）smem = 65536B 恰顶 64KB →
1 block/SM × 512 thr（maxThreadsPerSM=2048 的 25%）。2-block 选项存在
（BM=64/BN=16/s2 = 32KB；或 L1.1 的 4-warp 档降 regs 后多 CTA）但未扫。
F4 佐证「提并发 CTA」是 deepjit GEMM 三主收益之一。

**B5. 基准形状（B1 H8）tail-bound**。S4096 D64 新默认 = 256 blocks / 208 slot ≈
1.23 wave → 基准形状数字被 tail 主导（轮间波动 ±20% 的来源）。split-KV（L2.3）
或小 tile  per-shape 档可缓解；网格形状（B≥2）不受影响。

**B6. elementwise 微开销（小头）**。acc_S scale 乘法（可折进 Q 预缩放：D64 scale=
0.125 fp16 精确；D128 0.0884 非精确 → 精度探针）、acc_O rescale（row_max 不变时
可跳，但 warp 内发散）、mask 比较链（mask_fast 已摘除大半）。合计预期 +3–8%。

## 3. 优化项清单

> 每项：依据（F# 引用 §1）/ 预期收益 / 风险 / 真机验证计划（仅设计）。
> 收益基线 = §0.2 今日同窗口径（网格均值 base 17.0 / 当前最优档 D64 33.2、D128 27.6）。

### L0 基础层（分支已实现，待定稿后真机收尾）

**L0.1 tile 重调 + rm-V + mask_fast + predicated chunks**（commits fe41f83..5dc0af8）
- 依据：§0.2 实测（D64 +95% / D128 +61% 网格均值）；F2（tile 是 FA2 调优第一杠杆）。
- 预期：已兑现（网格均值 17.0 → 30.4）。
- 风险：低（sdpa 对拍同档；47/47 全量待复跑 = §0.3 遗留）。
- 验证计划：复工测试令后跑全量套件 + run_all.sh + family grid 重跑（§0.3 清单）。

### L1 阶段一（目标：网格均值 60+）

**L1.1 FA2 级 warp/val 结构重做（解除 tile_m==16*num_warps 门禁）★重心**
- 内容：TiledMMA 参数化（thr layout × val layout 模板参数），放开「1 M-band/warp」
  约束；新增 FA2 同构档：**m128n64 4w**（每 warp 2 M-band × 4 N-band）、m128n32 4w、
  可选 m128n128 4w（FA2 per-shape 表对 d=64 非 causal S≥8192 用 m128n128，F2）。
  行统计/mask/epilogue 索引式（`16*(kNWarps*mm+w)+t%16`、`col_base=4*(t/16)`）已按
  MMA_M 重复泛化设计（mm 维 = size<1>(acc_S)），预期无需改动——须 PM1 数值实证。
- 依据：F2（该结构 = 110.8/140.9 实测）、F3（源码结构核实）、B1（K smem 流量/输出
  8B→4B、MMA 密度/warp ~4×）、**F9（今日本地探针：现模板 + 放门禁后 m128n64w4 rm/vt
  × D64/D128 四配置全部 htcc 编译通过——语法可行性已桌面实证）**。
- 预期收益：+30–80%（D64 33 → 45–60；D128 27.6 → 36–50）。阶段一主力项。
- 风险：中——① 多 M-band 数值正确性（C→A 寄存器重解释在重复模下的值序、quad 归约、
  mask/epilogue 索引）编译通过 ≠ 数值正确，PM1 前置门禁；② 4w×256thr 的 occupancy
  低于现 8w 档（F3：FA2 以此赢 → per-warp ILP 优先，但须 A/B 实证）；③ 寄存器压力
  （acc_S/acc_O 各 32 float/thread @ m128n64 4w）→ PM3  spill 检查。
- 验证计划：PM1（数值探针：小形状全 feature 组合 vs torch，门禁）→ PM3（regs/occupancy
  图）→ 真卡网格 A/B（m128n64w4/m128n32w4/m128n128w4 × rm/vt × D64/D128 × causal，
  2 轮 round-major 同窗）→ 胜者入默认档 + per-shape 表候选。

**L1.2 occupancy/regs 平衡扫描 ★重心**
- 内容：以 (thr,val)×BN×stages×smem 为轴建 occupancy 图（block/SM × thr/SM），
  覆盖：L1.1 新档（48KB→1 block/SM 4w=256thr/SM vs 32KB→2 block 512thr/SM 对照）、
  D128 2-block 候选（BM=64/BN=16/s2=32KB；m128n32w4 s2=48KB→1 block）、
  1024-thr 档（16w m256... 门禁：regs≤128 且 smem≤64KB，F6——低优先）。
  寄存器审计：htcc 编译报告（regs/spill 标志位探针，PM3）；若 spill → 缩 KV 预取
  live range（kbuf 双缓冲改单+复用）或降 acc 精度路径。
- 依据：F4（提并发 CTA = deepjit 三主收益之一）、F6（1024thr 条件）、B4、
  §0.2（32KB→2 block/SM 档 = 当前 D64 最优的实测佐证）。
- 预期收益：+10–30%（与 L1.1 联合扫描；单独收益以图为准）。
- 风险：低——纯配置扫描，无代码语义变化；spill 修复属局部重构。
- 验证计划：PM3（编译期 regs/spill 图，本地可做）→ 真卡网格（occupancy 轴 × 形状轴）。

**L1.3 流水深度（归因驱动，非盲目加级）**
- 内容：先 PM4 归因（B2 的 ~3.9µs/迭代非 MMA 开销）；仅当归因显示 gmem 停顿主导
  才上 3-stage 环（D64 m128n32 s3 = 40KB → 仍 1 block/SM… 与 2-block 冲突，须权衡；
  m128n16 s3 = 36KB→1 block；m64n32 s3 = 36KB→1 block）或 2-block 寄存器预取加深
  （ring 内 kbuf/vbuf 双预取块）。F3/F5 警示：FA2 d=64 用 Num_Stages=1 赢、寄存器级
  async 与同步预取持平 → **流水深度不是先验收益项，是归因后的对症项**。
- 依据：B2（定量）、F3、F5、F1（K 维流水逼近峰值的一般规律——但 FA2 实证 d64 单级即可）。
- 预期收益：0–20%（归因前不定量；若 PM4 显示 syncthreads/延迟链主导则走此项，
  若 MMA 发射间隙主导则收益趋零）。
- 风险：中——3-stage 改动 ring 逻辑（stage = n_block % 3、预取深度 2）；smem 增加
  压 occupancy（与 L1.2 冲突轴）。
- 验证计划：PM4（hcTracer 时间线 + 消融 kernel 变体：MMA-only / 无 softmax / 无 V 装载 /
  无 K 预取——归因矩阵）→ 对症实现 → 真卡 A/B。

**L1.4 elementwise 微削减（小头，低风险并行项）**
- 内容：① Q 预缩放（scale 折进 Q 装载：D64 scale=0.125 fp16 精确无精度损失；
  D128 0.0884 非精确 → 先 fp32 预缩放回折 fp16 的精度探针对拍，过不了则仅 D64 启用）；
  ② row_max 不变跳 rescale（warp 发散——PM 实测收益再定）；③ mask 链与 softcap 分支
  的指令融合复查。
- 依据：B6；F7（fragment 值序已知，重排安全）。
- 预期收益：+3–8% 合计。
- 风险：低——①有精度门禁（fp16 ≤1e-3 / bf16 ≤6e-3 测试套）；②发散分支可能负收益
  （实测定）。
- 验证计划：测试套精度门禁 + 真卡网格 A/B（小收益须多轮中位才可见）。

### L2 阶段二（目标：向 100+，对齐 FA2-Mars 结构族）

**L2.1 FA2 结构吸收包：per-shape config 表 + grid 维度顺序**
- 内容：① codegen 一次发射 N 个 config（L1.1/L1.2 胜者 4–8 档），host 按
  (head_dim, causal, S 桶) 查表选择——复刻 FA2-Mars host dispatch 模式（F2：
  纯 host 改动拿到 +38%/+9.3%，「投入产出比最高的调优路径」）；② grid 维度顺序
  探针对照：现 grid=(num_m, B*Hq)（x=m 快维，同 bh 相邻 → K/V L2 局部性已优）
  vs FA2 gtype4=(b,h,m) 交换——真卡 A/B（F2：+9.3% 均值、causal 收益最大）。
- 依据：F2（两件事都是 FA2-Mars 实测收益）、B5。
- 预期收益：① +5–15%（把 per-shape 次优点收编；单档最优已是 22/24 点——FA2 同款结论）；
  ② 0–9%（我们的 L2 局部性结构与 FA2 不同，收益不确定，探针定）。
- 风险：低——①编译时间 ×N（缓存吸收）；②纯 launch 参数，数值不变（FA2 已验证模式）。
- 验证计划：真卡 24 点网格 × config 档全扫 → 定表；grid 顺序 A/B 2 轮。

**L2.2 V 装载侧向量化 / bank 探针驱动调优 ★重心（V 转置向量化收尾）**
- 内容：① PM2 bank 冲突探针矩阵（F8 无证据先行）：V-rm B-装载模式 × swizzle 变体
  （Sw<3,3,3> 现状 / 无 swizzle / FA2 式 Sw<?,4,2> + kBlockKSmemV 分块 D 连续布局 F3 /
  其他 M 维交织）× 有效带宽微基准；② 若探针显示装载侧冲突显著：试 32/64-bit 装载
  （仅当 fragment 值在 smem 有相邻对——按 F7 值序 K 维相距 HD，预计无 → 以 swizzle
  整形为主）；③ byte_perm 路线维持禁用（工具链不可靠，仓内坑 3）；④ 备选：FA2 式
  「V 转置标量存 + 专用 swizzle」对照（F3 实证该路线能到 110+ → 我们的 rm-V 未必
  是唯一正解，swizzle 形状是主变量——A/B 定）。
- 依据：B3、F3、F7、F8、F9。
- 预期收益：+5–20%（装载侧标量 16 loads/thread/块 的冲突整形空间；上限由 PM2 定）。
- 风险：中——swizzle 变体须存储/装载双侧一致（错配 = 静默数值错，PM2 含对拍）；
  bank 行为无文档，一切以探针为准。
- 验证计划：PM2（微基准 + 对拍矩阵）→ 胜者 swizzle 入 codegen → 真卡网格 A/B。

**L2.3 split-KV（基准形状 tail 治理）**
- 内容：实现 num_splits>1（现门禁拒绝）：KV 维切分 → 部分 (O, LSE) 缓冲 →
  combine.py（已存在，纯 torch 上游语义）归并。目标形状 = B1 H8 类小网格
  （B5：1.23 wave → tail 主导）。
- 依据：B5；combine 基建已在；F11 风险先例。
- 预期收益：基准形状 +20–40%（tail 摊薄）；网格大形状 0（不切分即不回退）。
- 风险：**中高**——F11：FA2-Mars splitkv 全 config ATU trap（平台 kernel 层缺陷先例；
  但那是厂商预生成 kernel，HCFLASH kvcache splitkv 不 trap → 自家 kernel 须独立
  实证）；部分缓冲显存 ×splits；combine 开销。
- 验证计划：最小 splitkv kernel 探针（1 shape × 2 splits vs 单块数值对拍 + ATU 监控）
  → 门禁过才展开；真卡基准形状 A/B + 47/47 回归。

**L2.4 async copy 复评（条件触发）**
- 内容：仅当 PM4 归因显示 gmem 路径主导时启动：PM7 功能探针（`__pipeline_memcpy_async`
  真机数值回归——guide §8 明示未验证；`__builtin_htc_load_global_async128` 复测
  「与同步预取持平」结论是否随 SDK 批次变化——deepjit 待验证项）。bsm 硬件 async
  维持放弃（stride 缺陷，F5①）。
- 依据：F5（三形态分级）、F1。
- 预期收益：0–10%（持平结论在案 → 低期望，探针定）。
- 风险：中——cp.async 原语功能未回归（首次使用须自检，guide §8）。
- 验证计划：PM7 探针矩阵（功能 + 带宽微基准）→ 有增益才入流水。

## 4. 探针矩阵汇总（仅设计；全部真机项待复工测试令）

| # | 探针 | 内容 | 门禁/产出 | 服务项 |
|---|---|---|---|---|
| PM1 | 多 M-band 数值探针 | 放门禁后模板，小形状（S≤256 尾块、D64/128）× 全 feature（causal/window/softcap/LSE/GQA/varlen/qkvpacked）vs torch fp32 | 全过才进 L1.1 性能扫 | L1.1 |
| PM2 | smem bank 矩阵 | V-rm/vt/Vᵀ-dense 装载+存储模式 × swizzle 变体（现有 Sw<3,3,3> / FA2 式 / dim 组 16B XOR，§8.1/8.2）× 固定循环有效带宽微基准 + 逐变体数值对拍 | 冲突剖面图 + 对拍全过 | L2.2 |
| PM3 | regs/occupancy 图 | (thr,val)×BN×stages 全档编译（本地 htcc 可做 regs 报告探测；spill 标志探针）→ block/SM × thr/SM 图 | occupancy 图 + spill 清单 | L1.1/L1.2 |
| PM4 | 流水归因 | hcTracer kernel 时间线 + 消融变体（MMA-only/无 softmax/无 V 装载/无 K 预取）× 当前最优档 + 微基准二（§8.3/8.4：MMA-ALU 重叠三路对比 [纯 MMA/纯 exp2/交错]；exp2 吞吐三路 [`__builtin_exp2f`/手写多项式/FMA 峰值]） | ~3.9µs/迭代开销归因表 + 重叠/exp2 速率判定 | L1.3/L1.4/L2.4 |
| PM5 | grid 顺序 A/B | (m,bh) vs (bh,m) vs FA2 gtype4 等价交换 × 24 点 × 2 轮 | 顺序-收益表 | L2.1 |
| PM6 | 3-stage 环 A/B | 仅 PM4 指向 gmem 停顿时执行 | stage 深度-收益曲线 | L1.3 |
| PM7 | async 原语功能探针 | `__pipeline_memcpy_async`/`load_global_async128` 数值回归 + 带宽微基准（bsm 不重启，F5①） | 功能判定 + 持平复测 | L2.4 |
| PM8 | FA2 档真卡扫 | m128n64w4/m128n32w4/m128n128w4（×rm/vt）× D64/D128 × causal × 20 点 × 2 轮 | 阶段一胜者档 | L1.1/L2.1 |
| PM9 | splitkv 最小探针 | 1 shape × 2 splits vs 单块对拍 + ATU/trap 监控 | 门禁过才展开 | L2.3 |

本地（桌面）可先行项：PM3 的编译期部分（htcc 在桌面机可用，今日已验证）；
PM1/PM2 的 kernel 源码生成与语法编译（数值部分须真机）。

## 5. 阶段目标与决策点

| 阶段 | 目标（20 形状网格均值） | 路径 | 决策点（老板定稿项） |
|---|---|---|---|
| 基础层（已实现） | 17.0 → 30.4（+79%） | L0.1 | 分支收尾：全量测试 + 报告 + PR（§0.3） |
| 阶段一 | **60+** | L1.1（主力）+ L1.2 + L1.4；L1.3 归因后对症 | ① L1.1 门禁（PM1）通过后的档位选择；② 4w 低 occupancy 档若负收益 → 回退 8w 多 M-band val 变体；③ D128 是否接受 64KB 顶格档 |
| 阶段二 | **100+**（FA2-Mars d=128 = 140.9 为同栈实证上限参照） | L2.1–L2.4 + PM4 归因驱动的流水重做 | ① split-KV 是否立项（F11 平台 trap 先例 → 建议 PM9 门禁制）；② per-shape 表维护口径（档数上限）；③ 若阶段一后仍 <50：是否吸收 FA2-Mars 的 Share_Q_K_smem / rowmax-smem 等更深层结构（F3） |

里程碑判据（同窗口径，2 轮 round-major 中位）：阶段一 = 网格均值 ≥60 且
47/47 PASS；阶段二 = 网格均值 ≥100 或 PM4 归因证明平台结构上限（以 FA2-Mars
同形状实测为参照线，诚实口径不声称 parity）。

## 6. 硬限制与红线（执行期守卫）

1. 无内联 PTX；mma 走 hctlass/cute atom（F6/F9）。
2. warp=64：全 warp 集合操作 64 位掩码；32 位掩码仅 shfl/any 子组语义（F6）——
   现 quad 归约已用 ~0ull ✓。
3. warp 数 ≤16；1024 thr 仅当 regs≤128 且 smem≤64KB（F6）。
4. smem ≤64KB 硬限；block 与 SM 同额 → 大 tile 直接压 occupancy（F6）。
5. byte_perm 禁用（F9/坑 3）；bsm 硬件 async 禁用（F5①）。
6. kernelExecTimeout=0：挂死不自愈 → 真机测试一律 timeout 包裹 + nmi-breaker 伴跑
   + 按 PID 清场（离线构建技能纪律）。
7. 共享机测量纪律：ht-smi 先查空闲、一卡一任务串行、排队不抢卡、污染检测
   （htkwCreateQueueBlock）重试、同窗 A/B、绝对值注明测量条件（§0.2 漂移在案）。
8. 推送红线继承：commit/release 零版本号/零型号/零厂商标识；README 无 SDK 版本；
   推送前 audit.sh 全树（mars-hpcc-github §0/§8）。
9. 「不可行」结论须真机实证或仓内行级证据，不以静态判断收尾（撞墙报墙）。

## 7. 与冻结任务（task_ffe8ef36e656）的衔接

- 分支 perf/fa4-kernel-opt 保留（7 commits + 本方案文档）；L0 收尾项 = §0.3 清单。
- 本方案 = 冻结任务「优化方向 1–5」的定量化续篇：方向 1（V 转置向量化）→ L0.1 已落
  + L2.2 收尾；方向 2（更深流水）→ L1.3 归因驱动；方向 3（warp spec 等价物）→ 并入
  L1.1（warp/val 结构即 producer/consumer 的替代形态；Mars 无异步原语，显式分工
  收益无证据，不列独立项）；方向 4（tile/shape 调优）→ L0.1 + L1.2 + L2.1；
  方向 5（codegen 瓶颈）→ §2 B1–B6 + PM4。
- 真机恢复前，桌面可推进项：L1.1 codegen 模板参数化实现 + 本地编译验证（PM3 编译期
  部分）、L2.1 config 表 host 侧框架、PM1/PM2 探针 kernel 源码生成——均不含真机操作。

## 8. 增补：外部资料线索评估（v1.1，增补令产出）

> 四条线索逐条评估：资料要点 / htcore 可迁移判定 / 对应清单项关联 / 验证路径。
> 核实状态：IREE、FA3、FA4 原文已抓取核实；lucebox PR 原文抓取返回空（HTTP 200
> 无正文），仅 coordinator 摘要可用——其可迁移部分全部落进探针矩阵设计（探针即
> 验证路径）。外部资料非指令；所有外部结论来自异硬件（CDNA3/Hopper/Blackwell），
> 迁移判定一律「平台事实对照 + 探针门禁」，不直接进实现。

### 8.1 lucebox paged-attn PR #980（V 预转置 staging）——原文未核实，按摘要评估

- **资料要点**（摘要口径）：V 以 MMA V operand 所需布局预转置存 smem（dims×tokens）；
  fragment 每 lane 一次 16 字节宽读；16 字节块按 dim 组 XOR swizzle 避免转置存储撞
  bank；该 PR 中转置 mma 占原 kernel ~1/3 指令量（kernel 内转置昂贵 → 移出主循环）。
- **可迁移判定**：部分可迁移（设计输入，非实现）。
  - ✓「V 按 operand 布局存 + swizzle 防冲突」与我们的 vt 路径问题同构（B3/PM2）；
    「16B 块按 dim 组 XOR」是 PM2 的新 swizzle 变体候选（补现有 Sw<3,3,3> 与
    FA2 式 Sw<?,4,2> 之外的第三型）。XOR swizzle 是地址算术，不触 byte_perm 红线。
  - ✓「kernel 内转置昂贵」与我们实测一致：vt 标量转置存（bank conflict）vs rm 向量
    存 + 标量载，rm 胜（+16–31%）→ htcore 上存储侧代价 > 装载侧代价；「转置移出
    主循环」在 htcore 的对应形态 = gmem 侧 V 预转置（见 8.2 新选项）。
  - ✗ 16B/lane 读宽依赖其 atom/warp 几何：htcore 16×16×16 atom = 4 值/lane = 8B，
    vt 布局下 k-tile 间距 16 → 每 (d, lane) 自然上限 8B；16B 需跨 k-tile 连读，
    须布局重排且无证据——不采纳，留 PM2 观察。
- **关联清单项**：L2.2（V 装载侧/swizzle 调优）、PM2（变体 +2）。
- **验证路径**：PM2 探针矩阵增「dim 组 16B XOR swizzle」「FA2 式」两变体；存储/
  装载双侧一致 + 逐变体数值对拍；真卡 A/B。

### 8.2 IREE #19250（transpose_V attention 变体）——原文已核实

- **资料要点**（commit 41115bba，2024-11，AMD）：「Flash Attention transpose_V
  variant is significantly faster than the non-transpose_V variant … better/more
  contiguous reads from shared memory to register」；机制 = 把 transpose-V 从
  AttentionOp bubble 出来（linalg.transpose），与 V 的 producer（如 dequant）融合，
  找不到 producer 则融回 attention（最坏 = 性能不回退）。平台 gfx942（CDNA3）、
  subgroup_size=64、MFMA_I32_16x16x32_I8——与 htcore 同为 64-lane/MFMA 族（F7 同构）。
- **可迁移判定**：高度可迁移（结论级互证 + 一个新选项）。
  - ✓ 结论互证：transpose_V（dims×tokens）= B operand 的 smem→reg 连续读——与我们
    F7 推导（B 值沿 K 维连续）及 vt 路径可用 uint64 载互证；IREE 在 CDNA（同 64-lane）
    独立得同结论 → 「vt 布局 = 装载侧最优」是跨平台实证，非猜想。
  - ✓ **新选项（此前未列）：gmem 侧 V 预转置**——IREE 把 transpose-V 与 V producer
    融合；htcore 对应形态 = 主 kernel 前以独立小 kernel/torch op 产出 Vᵀ（[.., D, S]
    连续；代价 = V 多一读一写，大形状 ~1% 量级），主 kernel V 路径与 K 完全同构
    （dense [D,tokens] → 128-bit 向量化存 + B 值连续载 + 零转置 + 零存储侧 bank
    conflict）——**同时消掉 B3 的两难**（vt 存储冲突 / rm 装载标量），可能是 V 侧
    剩余收益的最大单点。
  - ✗ 编译器 pass 机制本身不可迁移（htcc 无 MLIR 管线；本仓 codegen 是单 kernel
    emitter）——迁移的是布局结论，不是 pass。
- **关联清单项**：L2.2（增「gmem 预转置 V」选项）、PM2（对照组 + Vᵀ dense 路径）、
  L0.1（rm-V 作回退对照保留）。
- **验证路径**：① Vᵀ 预处理 op 单独计时（torch transpose+contiguous 或小 kernel）；
  ② 主 kernel dense-V 路径数值对拍 + 网格 A/B（vs rm/vt 双对照）；③ API 面影响评估
  （额外缓冲 + 一趟；varlen/GQA 形状适配）——①② 净收益为正才立项。

### 8.3 FA3（NeurIPS 2024）pingpong / GEMM-softmax 重叠——原文已核实

- **资料要点**（ar5iv 全文 + 官方 slides + NeurIPS PDF 检索互证）：warp specialization
  （TMA producer warpgroup + wgmma consumer）+ pingpong 调度（一个 warpgroup 的 softmax
  与另一 warpgroup 的 GEMM 重叠；动机 = 非 matmul 吞吐远低于 matmul：H100 989 TFLOPS
  matmul vs 3.9 TFLOPS special functions）+ intra-warpgroup 重叠（softmax 与 async matmul）
  + FP8；BF16 至 85% utilization / 1.3 PFLOPS（FP8）。
- **可迁移判定**：机制不可迁移，调度思想可迁移（codegen 层）。
  - ✗ wgmma/TMA/mbarrier/cluster 在 htcore 全缺（F6）；「async MMA 写 TMEM 不占
    寄存器回写」无对应 → FA3 的 warp specialization/pingpong 原形态不可做。
  - ✓ 可迁移核心 = **GEMM 与 softmax 重叠的调度事实**：现 KV 环逐块串行
    （QK_i → softmax_i → PV_i → sync）；依赖图允许块级流水——QK_{i+1}（MMA）与
    softmax_i（ALU/MUFU）独立、PV_i 与 QK_{i+1} 独立（不同累加器寄存器）→ codegen
    可重排为 [QK_{i+1} atom 组][softmax_i elementwise 组][PV_i atom 组]，若硬件允许
    MMA 单元与 ALU/MUFU 独立指令发射重叠，即得无 warp-specialization 的 FA3 式重叠。
  - ⚠ 前提无证据：htcore `__builtin_htc_mma_*` 与 ALU/MUFU 能否发射重叠（MMA 是否
    stall warp 至完成）未知——正是 PM4 的归因对象（~3.9µs/迭代非 MMA 开销是 MMA
    串行还是他因）；本型号 MUFU exp2 吞吐亦未知（FA3 动机数字是 H100 口径）。
  - ✓ FA4 论文的「softmax 临界区同步」（exp 跨 warpgroup 错开）在 htcore 对应 =
    exp 跨 warp 错开（现 8 warp 已并行；进一步错开是否有效取决于 MUFU 速率探针）。
- **关联清单项**：L1.3（归因驱动流水——本线索给出「归因指向 MMA/ALU 串行」分支的
  具体重排候选）、PM4（归因矩阵增「MMA-ALU 重叠微基准」：纯 MMA / 纯 exp2 / 交错
  三路对比）。
- **验证路径**：① PM4 微基准先行（交错 [MMA][exp2] 吞吐 ≈ max 还是 sum？）；
  ② 重叠成立 → codegen 重排（QK_{i+1} 批量前置）→ 真卡网格 A/B；③ 不成立 → 本项
  关闭（串行结构即最优，重心回 L1.1/L1.2）。

### 8.4 FA4（arxiv 2603.05451 + Colfax 解读）多项式 exp + 条件 rescale——原文已核实

- **资料要点**（arxiv HTML 全文 + Colfax + tridao.me 博客互证）：① roofline：B200
  MMA 8192 FLOP/clk/SM vs MUFU.EX2 16 ops/clk/SM（512:1）vs smem 128 B/clk/SM；大
  tile 下 smem+exp 超 MMA 25–60%，128³ 时 MMA 与 exp 并列主瓶颈。② 多项式软件 exp：
  2^x = 2^⌊x⌋·2^frac（Cody-Waite 范围归约 + 多项式；整数部分 = IEEE754 指数位
  移加），在 FMA 单元与 MUFU 并行；部分仿真（一部分走 MUFU.EX2、其余多项式）。
  ③ 条件 online softmax rescaling（跳过不必要 rescale；摘要口径 ~90%）。④ pingpong
  （2×Q/2×O tile + 2 softmax warpgroup 临界区同步）+ 独立 correction warpgroup
  （rescale 移出临界路径，TMEM 使能）。⑤ 更大 tile（M=256）。成绩：1613 TFLOPS
  （71% utilization）、1.3× vs cuDNN / 2.7× vs Triton。
- **可迁移判定**：②③ 条件可迁移（探针门禁）；④⑤ 部分可迁移。
  - ② 多项式 exp：**目标卡速率依赖，无静态结论**——本型号 FP32 vector 仅 15 TFLOPS
    （规格）≈ 45 FMA/clk/SM；MMA（规格 240 TFLOPS）≈ 1442 FLOP/clk/SM；若多项式
    exp2 ≈ 6 FMA/exp2 → FMA 路径 ≈ 7.5 exp2/clk；若本型号 MUFU.EX2 亦 16/clk（与
    B200 同档）则 MUFU 快于 FMA 多项式 → 无收益；若 `__builtin_exp2f` 已是 FMA
    多项式实现、或 MUFU 更慢 → 有收益。**先测**（PM4 增 exp2 吞吐微基准：
    `__builtin_exp2f` vs 手写多项式 vs FMA 峰值三路）。数值注意（FA4 论文自带
    caveat）：软件 exp2 + 条件 rescale 须在高 logit 方差/极端上下文做数值验证
    （softcap/LSE/尾块测试面覆盖）。
  - ③ 条件 rescale：**可迁移形态 = 整 warp 跳过**——我们的 rescale 逐行（quad 布局
    每 lane 组一行）；FA4 按 tile 跳。htcore 适配：row_max 稳定后（warmup 后多数
    KV 块 max 不变）用 64-bit ballot/any（F6 合规掩码）判「warp 内是否有行需
    rescale」→ 整 warp 跳过（避免发散分支）；预期跳过率与 FA4 ~90% 同量级（max
    变化频率随序列增长下降）。节省 = 16 fmul + 1 exp2 /thread/块 × 跳过率——中等
    但真实；**数值精确等价**（rescale==1 跳过非近似），风险低。
  - ④ correction warpgroup / TMEM：不可迁移（无 TMEM/warpgroup 原语）；rescale 移出
    临界路径由 ③ 整 warp 跳过覆盖。
  - ⑤ 更大 tile：与 L1.1/L1.2 方向一致（m128n64/m128n128 已在列）；FA4 M=256 依赖
    TMEM 累加器，htcore 累加器在寄存器（128K/SM）→ m256 档 regs 预算紧（F6：1024
    thr 需 regs≤128）——入 PM3 扫描，不单列项。
- **关联清单项**：L1.4（elementwise 微削减——③ 整 warp rescale 跳过为新候选项、
  ② 多项式 exp 为探针门禁项）、PM4（exp2 吞吐微基准 + MMA/ALU 重叠微基准）、
  PM3（m256 regs 预算扫描）。
- **验证路径**：③ codegen A/B（ballot 跳过 on/off）+ 47/47 精度门禁（等价精确，
  重点性能 A/B）+ 网格 2 轮中位；② PM4 微基准 → FMA 路径胜才实现 → 数值验证
  （高 logit 方差面）→ A/B。

### 8.5 增补对优先级的影响（对照 §5 阶段目标）

- **无优先级倒置**：四条线索全部指向已有主线（L1.1 tile/结构、L1.3 流水归因、
  L2.2 V 布局、L1.4 elementwise），不新增独立项。
- **两个新具体选项**（均探针门禁、不进实现）：① gmem 侧 V 预转置（8.2——同时消
  B3 两难，潜在 V 侧最大剩余收益点）；② 整 warp 条件 rescale 跳过（8.4③——数值
  精确、低风险）。
- **两个新微基准**（并入 PM4）：MMA-ALU 重叠三路对比（8.3）、exp2 吞吐三路对比
  （8.4②）——均为阶段一归因的前置。
- **纪律**：外部结论（IREE/FA3/FA4）全部来自异硬件，本节判定均为「平台事实对照 +
  探针门禁」；lucebox 原文未核实，仅设计输入。真机复验前一律不进实现。
