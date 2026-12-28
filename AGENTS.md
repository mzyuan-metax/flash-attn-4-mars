# AGENTS.md — flash-attn-4-mars

> 面向 AI agent 与开发者：本仓库是什么、如何构建验证、真卡数据与已知限制。
> 约束/过程细节都在本文件；README 只放入口与摘要。

## 1. 仓库概述

- **项目**：`flash_attn_4_mars` —— FlashAttention-4 公共 API 在 Mars GPU 上的**独立 kernel 实现**。
- **版本线**：`0.2.0`（当前主线，tag `v0.2.0`）；`0.1.0`（首次发布，tag `v0.1.0`）。
- **Mars 版本**：`flash-attn-40.2.0-hpcc3.10.2.6`（版本标识由 tag/Release 承载；README 不含 SDK 版本）。
- **定位**：真实 kernel，经内置 codegen（CuTeDSL 风格 DSL → C++ → `htcc`）编译；
  使用 SDK `hctlass`/`cute`（htcore 16×16×16 MMA）。**不路由到 flash_attn/FA2，不调用厂商注意力库。**
- **目标栈**：Mars HTHPCC（hpcc）；GPU 架构 htcore1000/htcore1500（64-lane warp、原生 16×16×16 MMA）。
- **形态**：纯 Python 包 + 运行时 `htcc` 编译（无预编译扩展）；`py3-none-any` wheel。
- **依赖**：torch（Mars 构建，2.13）；HTHPCC SDK（`htcc` + `cute`/`hctlass` 头 + 运行时库）。

## 2. 架构

```
flash_attn_4_mars/
  __init__.py        # 公共 API re-export
  interface.py       # flash_attn_func / varlen / qkvpacked；门禁；window 解析
  fa4_codegen.py     # C++ emitter（tiled MMA、P→A 寄存器重解释、KV 环、masking）
  fa4_kernel.py      # kernel spec/编译缓存/launch handle（ctypes）
  combine.py         # flash_attn_combine（纯 torch，上游语义）
  scheduler.py       # get_scheduler_metadata（文档化 stub）
  _bridge.py         # 绑定内置 DSL 层
  _dsl/              # vendored：backend trait / DType / htcc 编译+launch runtime
```

执行模型（FA2 级；Mars 无 wgmma/TMA/mbarrier/cluster/cp.async）：
- **P→A 寄存器重解释**（QK 的 C-fragment 直接作 PV 的 A-fragment，无 P smem 往返）
- **Q fragment 寄存器常驻**
- **128-bit KV 装载**（`__builtin_htc_ldg_b128`，行守卫）；V 默认行主序存 smem `[N, D]`
  （向量化 128-bit 存储，与 K 同路径；B-fragment 经 MMA 线程切片显式寻址填充。
  env `FA4_V_STORE=vt` 回退旧转置 `[D, N]` 标量存储路径）
- **默认档 BM=128 / 8 warps；BN=32（D64，2-stage，32KB → 2 block/SM）/ BN=64（D128，
  stages 自动降 1——2 级超 64KB smem 预算）**（env `FA4_TILE_M`/`FA4_TILE_N`/
  `FA4_NUM_WARPS`/`FA4_STAGES` 可覆盖；调优依据见 mars/reports/FA4_PM3_OCCUPANCY_2026-12-28.md）
- **mask 快速路径**（默认开，env `FA4_MASK_FAST=0` 回退）：非尾块跳过 KV-tail 掩码、
  causal 全未掩码块跳过 causal 掩码（块级 uniform 判断）
- **causal 块跳过**；64-lane quad 行统计归约（xor 48/32/16）
- **多 M-band（FA2 同构）**：`tile_m = k*16*warp_m` 时每 warp 持 k 个 M-band
  （cute 自动重复；行统计/rescale/epilogue 为 per-band 数组）；env `FA4_WARP_M`/
  `FA4_WARP_N`（warp_n>1 门禁：跨 warp 行统计归约未实现）
- **L2.1 config 表框架**：无 tile env 覆盖时走 bundle 路径——`emit_fa4_fwd_bundle_cu`
  一次发射 N 档（D64 4 档 / D128 5 档，单 .cu 单 .so，`fa4_fwd_c<i>` 启动器），
  host 按 (head_dim, causal, seqlen 桶) 查表选择（`Fa4BundleSpec.select_index`；
  空表 = 默认档全桶，PM8 扫描后填表）；任一 tile env 设置 → 单 config 回退路径
  （基准 A/B 工作流不变）

## 3. 目录结构

```
flash_attn_4_mars/     # Python 包（见 §2）
mars/
  PROMPT.md            # 完整提示词（环境检测→源码→编译→安装→Demo）
  DEPS.md              # 依赖清单（精确版本，单一事实源）
  reports/             # FA4_API_COVERAGE.md / FA4_PERFORMANCE.md / charts/*.svg
  tests/               # test_fa4_mars.py（真卡门禁）/ bench_fa4_mars.py（TFLOPS）
  benchmarks/         # bench_fa4_family.py（FA4 家族对比网格脚本）+ *.jsonl 原始数据
  scripts/install_deps.sh
setup.py               # 纯 Python wheel（版本线可 env 覆盖）
README.md / LICENSE / AGENTS.md
```

## 4. 构建与运行

### 4.1 前置

- HTHPCC SDK：`/opt/hpcc`（`htcc`、`hctlass`/`cute` 头在 `/opt/hpcc/include`、运行时库）
- Mars 版 torch（建议隔离 venv）
- 无 GPU 的本地机械可运行 `test_gates` 类纯逻辑检查；真卡验证与基准在 Mars GPU 上跑

### 4.2 打包

```bash
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
# 版本线：默认 0.2.0+mars3.10.2.6torch2.13
# 可覆盖：FA4_WHEEL_VERSION 整体，或 MARS_HPCC_VERSION / FA4_TORCH_VERSION 分量
```

### 4.3 真卡运行环境

```bash
source /etc/profile.d/hpcc.sh
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=<free>   # 先 ht-smi 确认空闲卡
python mars/tests/test_fa4_mars.py --smoke
python mars/tests/test_fa4_mars.py
python mars/tests/bench_fa4_mars.py
python mars/benchmarks/bench_fa4_family.py --impl fa4_mars --max-s 8192 --out fa4.jsonl
```

Kernel 首次调用经 `htcc` 编译（约 10–12 s/配置），结果缓存在 `FA4_MARS_CACHE`
（默认 `~/fa4-mars/cache`），后续调用复用 `.so`。

## 5. 已知问题与规避（bring-up 实证）

1. **Q 装载必须按 M-tile 偏移**：`fa4_gmem_load(q_base + m_row0*q_rs, ...)`——
   缺 `m_row0*q_rs` 时每个 M-tile 重复计算 tile 0（row 0–63 对、row 64+ 全错）。
   诊断：按行对比 `o[0,row]` vs 参考，查「o64 是否等于 ref0」。
2. **stages=1 分支掩码变量**：`else`（单级）分支须用 `win_off`（causal `gc > gr + win_off`；
   local `gr + win_off ± win_*`），曾用未声明的 `off` 导致编译错/掩码错。
3. **`__builtin_htc_byte_perm` 在本工具链不可靠**：确定性输入下输出与字节选择语义不符
   → 禁止使用。V 转置向量化因此改走「行主序 `[N, D]` 存储 + B-fragment 显式寻址」
   路线（默认档，真卡实测优于转置标量存储）；旧转置路径（`FA4_V_STORE=vt`，标量
   16-bit smem 存储、bank conflict）保留为回退。
4. **cute B-fragment 的 (N,K) 视图约束**（rm-V 路线实证）：`partition_fragment_B`
   的 fragment 结构须按转置 `(HD, BN)` 布局类型分区（gemm 值模结构要求，N-tiles>4
   时对 smem 布局类型敏感）；行主序物理存储经 `thr_mma.partition_B(make_identity_
   tensor(...))` 取逻辑坐标 (d, nseq) 后显式 swizzle 寻址填 fragment（映射无关，
   真卡对拍通过）。直接对行主序布局分区/retile 会在 D=128 触发 mma_traits
   `size(rB)==RegNumB` 静态断言失败。
5. **softcap 双重 scale 陷阱**：FA4 语义 = 先 `x = raw·scale`，再 `s' = cap·tanh(x/cap)`
   （自然空间），log2 空间换算只乘 log2(e)。
6. **`__builtin_htc_ldg_b128` 首参为 `void*`（非 const）**：const 源指针需去 const。
7. **测试参考布局**：varlen 参考传 `q[lo:lo+L][None]`（[1,L,H,D]）；LSE 参考 `lb[0]` 为 [H,L]。
8. **Mars torch 的 einsum 会重排输出轴**：`einsum("nsbh,nsbhd->bshd", ...)` 返回错序
   → combine 改用显式广播求和 `(wn.unsqueeze(-1)*op).sum(0)`。
9. **GPU 纪律**：测试前 `ht-smi` 确认空闲卡；测试后确认无残留进程；不抢卡、不 `pkill -f`。

## 6. 验证状态（真卡 2026-12-23）

- `mars/tests/test_fa4_mars.py`：**47/47 PASS** —— fp16/bf16 × D64/D128 × causal/非 causal ×
  S 尾块（100/192）× LSE × sliding window × softcap（15/30/50）× GQA × 交叉注意力 ×
  qkvpacked × varlen（含 LSE/GQA/softcap）× combine（3 splits）× 7 项门禁 + deterministic。
  精度：fp16 max\|diff\| ≤1e-3、bf16 ≤6e-3、LSE ≤1e-6、combine O 3.6e-7 / LSE 4.8e-7。
- `mars/tests/bench_fa4_mars.py`：最佳 **21.16 TFLOPS**（B1 H8 S4096 D64 dense fp16）/
  **20.31**（S4096 D128）；同次 FA2 79.09 / 72.22。较 v1 基线 8.71 提升 **2.43×**。
  逐项数据见 `mars/reports/FA4_PERFORMANCE.md`。
- 测试覆盖清单：`mars/reports/FA4_API_COVERAGE.md`。
- 新增 FA4 家族对比报告：`mars/reports/FA4_FAMILY_COMPARISON.md`（本仓 vs FA4 API 基线原型 + 厂商原生 FA2/FA3 参照；20 形状点 S512–8192，峰值 22.0 TFLOPS，较原型均值 2.17×），对应图表 `mars/reports/charts/fa4_family_*.{svg,png}` 与脚本 `mars/benchmarks/bench_fa4_family.py`。

## 7. 已知限制 / 能力边界

1. **性能上限为 FA2 级**（Mars 无 wgmma 异步流水 / TMA / mbarrier / warp-specialization /
   cluster）。当前实测 **21.16 TFLOPS**（S4096 D64 dense，为 MMA 峰值 8.9%）；同栈
   FA2 ~102 TFLOPS（d=128 峰值）是现实上限参照。已做优化：smem swizzle（+90%）、
   LDS 软件预取（+28%）、D=128 BN=32 + 2-stage。剩余方向：V 转置向量化（byte_perm
   在本工具链不可用）、更深流水、warp specialization 等价物。
2. **fp8 无内核**（htcore1000/1500 gated）；输入 dtype 仅 fp16/bf16（fp32 无 MMA atom）。
3. **head_dim / tile 须 16 的倍数**（MMA atom 粒度）；`tile_m` 为 `16*warp_m` 的倍数
   （多 M-band 允许；`warp_m*warp_n = num_warps`，warp_n>1 门禁——跨 warp 行统计归约
   未实现）；head_dim 验证 64/128（任意 16 的倍数由 geometry 门禁允许）。
4. **varlen / softcap / local window / LSE / causal 块跳过已实现**；paged_kv、dropout、
   pack_gqa、split_kv、backward 未实现（门禁拒绝并附原因）。
5. **smem ≤ 64KB**（Q + stages·(K+V)；P 在寄存器）；D=128 默认 BN=64 + stages 自动降 1
   （2 级超预算）；D=128 2-block 候选档 m64n16w4s2（32KB）已定位待真机扫描。
6. 共享机器性能测量有 run-to-run 波动（单次运行口径；正式调优对比须固定时钟 + 多轮中位数）。

## 8. 相关技能

- `mars-hpcc-github`：发布规范（README/AGENTS/commit/审计）。
- `mars-hpcc-gpu-specs`：Mars GPU 规格与 MMA 能力矩阵。
- `mars-hpcc-flash-attn-3` / `mars-hpcc-flash-attention`：FA3/FA2 Mars 栈。
- `mars-hpcc-dev-cpp`：Mars C++ 编程（htcc、hctlass、cute）。

### 审计与 runner 复现记录（AGENTS.md 承载，不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-24 | 推送前全树审计（`audit.sh` 含 README_CN.md） | PASS | 禁串/CI/运维/X 型号/README GPU 与 SDK 版本号检查均通过 |
| 2026-12-24 | 中英双版 README 整理 | 完成 | `README.md`（英文默认，`## 1.` 上方 `[中文版](README_CN.md)`）+ `README_CN.md`（顶部 `[English](README.md)`），两版十节同口径 |

- **Runner 真机复现记录（2026-12-24，Mars GPU）**：从仓库根目录运行 `python mars/tests/test_fa4_mars.py`（`FA4_MARS_CACHE` 指向缓存目录），
  rc=0，`47/47 PASS`；`_REPO` 三层 `dirname` 解析至仓库根正确。
- **一键 runner（2026-12-25 新增，§5A runner 可复现门禁）**：`bash mars/tests/run_all.sh`
  （GPU1 + flock 排队 + hpcc.sh/htcc PATH + 运行时库路径 + 仓库结构自检 + 测毕 ht-smi 复核；
  `FA4_SMOKE=1` 冒烟子集、`FA4_BENCH=1` 追加 TFLOPS 基准）；真机终验 **ALL PASS**
  （fa-venv，47/47 全矩阵）。四态摘要清单：`mars/reports/api-coverage.md`（4/5=80%）+
  `ops-coverage.md`（11/17=64.7%）——逐项明细以 FA4_API_COVERAGE.md 为准。
