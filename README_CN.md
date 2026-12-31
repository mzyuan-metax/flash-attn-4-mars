# flash-attn-4-mars

[English](README.md)

## 1. 概述

`flash_attn_4_mars` 是 FlashAttention-4 公共 API 在 Mars GPU 上的独立实现，带真实 kernel。kernel 在运行时由内置 codegen 管线（CuTeDSL 风格 DSL → C++ → `htcc` 编译器）生成，使用 SDK `hctlass`/`cute` 头与原生 htcore 16×16×16 MMA 指令，**不路由到 FlashAttention-2，也不调用厂商注意力库**。

> 上游设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（FlashAttention-4 CuTeDSL API 设计，BSD-3-Clause）。
> 发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags。

### 版本

| 分支 / tag | 版本 | 状态 | 特性要点 |
|---|---|---|---|
| `main`（tag `v0.2.0`） | 0.2.0 | 支持（当前主线） | 独立 FA4 codegen kernel（smem swizzle + LDS 预取 + D128 BN32 2 级 KV 环） |
| tag `v0.1.0` | 0.1.0 | 历史版本 | 首次发布 |

## 2. 特性

**支持**（Mars GPU 真卡验证）：
- FA4 公共 API：`flash_attn_func`（dense）、`flash_attn_varlen_func`、`flash_attn_qkvpacked_func`、`flash_attn_combine`（split-KV 归并，纯 torch）、`get_scheduler_metadata`（文档化 stub）。
- fp16 / bf16；head_dim 为 16 的倍数（验证 64 / 128）。
- Causal（含全掩码 KV 块跳过）、sliding window（FA4 语义）、softcap（`cap·tanh(scale·qk/cap)`）、GQA（`Hq % Hkv == 0`）、LSE（自然对数 logsumexp）、交叉注意力（`Sq != Sk`）、任意序列尾块、varlen。
- 执行模型优化：P→A 寄存器重解释（无 P smem 往返）、Q fragment 常驻寄存器、128-bit KV 装载、D≤64 两级 KV 环预取、smem swizzle、LDS 预取。

**不支持**（以 `NotImplementedError`/`ValueError` 附明确原因拒绝，绝不静默丢弃）：
- `qv`/MLA、`learnable_sink`、`score_mod`/`mask_mod`、辅助/块稀疏注意力、`pack_gqa`、`num_splits>1`（split-KV）、fp8、反向（本包为前向包）、`get_scheduler_metadata`（stub）。
- `deterministic` 接受为前向 no-op；head_dim 非 16 倍数或 `Dq != Dv` 拒绝。

## 3. 功能

核心能力：
- 通过内置 codegen 在真实 Mars GPU kernel 上执行 dense / varlen / qkvpacked 的 FA4 公共 API 前向。
- 内置特性门禁矩阵（不支持参数 fail-fast 并附原因）。
- 纯 torch `flash_attn_combine` 做部分输出归并。

**测试覆盖**（只列本项目涉及的类别；逐项数据见 [AGENTS.md](AGENTS.md)）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 4/5 支持——80.0%（1 项不支持为文档化 stub，附原因） | [api-coverage.md](mars/reports/api-coverage.md)；逐项明细：[FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md) |
| 算子 | 11/17 支持——64.7%（6 项不支持均门禁拒绝并附原因）；真卡矩阵 47/47 通过 | [ops-coverage.md](mars/reports/ops-coverage.md)；逐项明细：[FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md) |

**性能 — FlashAttention-4 对比**（Mars GPU，fp16，head_dim 64/128、hidden=2048、batch=16384/seqlen、causal 开/关共 20 形状点，S=512..8192，不含首次一次性 `htcc` 编译时间）：

对比对象：
- **FA4-Mars（本仓）**：本仓独立 codegen kernel 实现（`main` / `v0.2.0`）。
- **FA4 API 原型（基线）**：早期 FA4 API 原型（`mars-hctlass-dsl` 的 `fa4/` 子包）：基线 codegen kernel（BM64/BN64，无 swizzle 与 LDS 预取），暴露同一 FA4 API。
- **FA2 原生（厂商 wheel）** 与 **FA3 原生（厂商二进制）**：厂商预编译 FlashAttention-2 与 FlashAttention-3 包，作为外部原生参照基线。

| 实现 | 峰值 TFLOPS（20 点） | 20 点均值 TFLOPS | S≤4096 均值（12 点） |
|---|---|---|---|
| **FA4-Mars（本仓）** | **22.0** | **17.0** | **16.0** |
| FA4 API 原型（基线） | 10.1 | 7.8 | 7.5 |
| FA2 原生（厂商 wheel，参照） | 136.8 | 97.8 | 92.1 |
| FA3 原生（厂商二进制，参照） | 131.1 | 74.4 | 69.4 |

典型形状点（前向 TFLOPS）：

| head_dim | causal | S | FA4-Mars（本仓） | FA4 API 原型 | FA2 原生 | FA3 原生 |
|---|---|---|---|---|---|---|
| 64 | 0 | 2048 | **20.2** | 9.7 | 99.6 | 38.1 |
| 64 | 0 | 8192 | **22.0** | 10.1 | 109.6 | 65.6 |
| 64 | 1 | 4096 | **18.0** | 8.5 | 105.5 | 63.9 |
| 128 | 0 | 4096 | **21.4** | 8.7 | 130.4 | 125.6 |
| 128 | 0 | 8192 | **22.0** | 8.8 | 136.8 | 131.1 |
| 128 | 1 | 4096 | **18.0** | 7.5 | 119.3 | 90.0 |

诚实结论：
1. **比 FA4 API 原型基线快 117%**（均值 2.17×：17.0 对 7.8 TFLOPS；峰值 22.0 对 10.1）。收益来自本仓加入的 smem swizzle、LDS 预取与 D128 分块/KV 环调优。
2. **仍明显低于成熟的原生 FA2 / FA3 kernel**：同样 20 个形状点上，原生 FA2 均值 97.8、原生 FA3 均值 74.4 TFLOPS。这套独立 codegen FA4 kernel 约 22 TFLOPS（约为原生 FA2 均值的 16%、硬件 MMA 峰值的 9%），且为前向包，不是成熟训练内核的替代品。

完整 20 点表与原始数据：[FA4_FAMILY_COMPARISON.md](mars/reports/FA4_FAMILY_COMPARISON.md)；优化阶段报告：[FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md)。

![FA4 家族前向速度 vs 序列长度](mars/reports/charts/fa4_family_vs_seqlen.svg)

![FA4 家族峰值与均值](mars/reports/charts/fa4_family_peak_mean.svg)

## 4. 提示词

复制以下提示词给 AI agent（完整版：[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上安装并验证 flash-attn-4-mars。按序执行、每步报告结果、失败即止：
1. 检测环境：Mars GPU 空闲（ht-smi），HTHPCC SDK 在 /opt/hpcc（which htcc，ls /opt/hpcc/include 有 cute/hctlass 头），Python 为 Mars 构建的 torch。
2. 下载源码：git clone https://github.com/mzyuan-metax/flash-attn-4-mars.git && cd flash-attn-4-mars
3. 构建安装纯 Python wheel：python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/ && python -m pip install --no-index dist/flash_attn_4_mars-*.whl
4. 配置运行环境：source /etc/profile.d/hpcc.sh（或设 LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib），并指定空闲的 CUDA_VISIBLE_DEVICES。
5. 真卡验证：python mars/tests/test_fa4_mars.py --smoke，然后 python mars/tests/test_fa4_mars.py（预期 47/47 PASS；每个配置首次调用用 htcc 编译需几十秒，缓存于 FA4_MARS_CACHE）。
```

## 5. 编译

```bash
bash mars/scripts/install_deps.sh            # Python 依赖（离线感知）
python -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python -m pip install --no-index dist/flash_attn_4_mars-*.whl
```

> 纯 Python 包——kernel 在首次调用时由包内 codegen 生成并经 `htcc` 编译（无预编译 C 扩展）。详情：[AGENTS.md](AGENTS.md) §4。

## 6. 验证

```bash
bash mars/tests/run_all.sh                     # 一键 runner：环境编排 + 仓库结构自检 + 全矩阵（FA4_SMOKE=1 冒烟、FA4_BENCH=1 追加基准）
source /etc/profile.d/hpcc.sh
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=<空闲 GPU 编号>
python mars/tests/test_fa4_mars.py --smoke    # 快速冒烟子集
python mars/tests/test_fa4_mars.py            # 全矩阵（47 项真卡检查）
```

> 每个 kernel 配置首次调用经 `htcc` 编译（数十秒），生成的 `.so` 缓存于 `FA4_MARS_CACHE`。详情：[AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

```bash
python - <<'EOF'
import torch
from flash_attn_4_mars import flash_attn_func
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.float16)
out = flash_attn_func(q, k, v, causal=True)
out, lse = flash_attn_func(q, k, v, causal=True, return_lse=True)
print(out.shape, lse.shape)   # torch.Size([1, 256, 8, 64]) torch.Size([1, 8, 256])
EOF
```

基准：

```bash
python mars/tests/bench_fa4_mars.py            # 原有固定形状基准（含对照）
python mars/benchmarks/bench_fa4_family.py --impl fa4_mars --max-s 8192 --out fa4.jsonl   # 上文使用的 FA4 网格
```

## 8. Requirements

**硬件**：Mars GPU。

**软件门槛**：`HTHPCC SDK ≥ 3.10.2.6`（最低版本约束；需 `htcc` 及 `hctlass`/`cute` 头；确切构建版本见 [AGENTS.md](AGENTS.md)）；Linux；Python ≥ 3.10。

**关键依赖**（精确版本见 [mars/DEPS.md](mars/DEPS.md)；安装脚本 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 张量、stream、参考对拍 |
| HTHPCC SDK（`htcc` + `cute`/`hctlass`） | ≥ 3.10.2.6（最低） | 运行时 codegen 编译与 MMA 头（SDK 组件） |

## 9. Release 情况

tag 发布（`v0.1.0`、`v0.2.0`），附纯 Python wheel：见 [Releases](../../releases) 页。
许可与引用：[LICENSE](LICENSE)（BSD-3-Clause）。公共 API 设计基于 FlashAttention-4（Dao-AILab/flash-attention）；如用于研究请引用原始 FlashAttention 工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
