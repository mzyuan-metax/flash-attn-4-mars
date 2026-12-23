# flash-attn-4-mars

## 1. 概述

`flash_attn_4_mars` 是 **FlashAttention-4 公共 API 在 Mars GPU 上的独立 kernel 实现**：
真实 kernel 经内置 codegen（CuTeDSL 风格 DSL → C++ → `htcc` → Mars GPU）编译运行，
使用 SDK `hctlass`/`cute`（htcore 16×16×16 MMA）。**不路由到 flash_attn/FA2，
不调用任何厂商注意力库。**

> 上游设计参考：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
> （FlashAttention-4 CuTeDSL API，BSD-3-Clause）。
> **版本线**：`0.1.0`（见 tags 与 [AGENTS.md](AGENTS.md)）；SDK 版本口径在 AGENTS.md。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.0 | 首次发布：FA4 公共 API（dense/varlen/qkvpacked/combine）+ hctlass/cute 真实 kernel |

## 2. 特性

**支持**（真机验证，详见 §3 测试覆盖）：
- FA4 公共 API：`flash_attn_func`（dense）、`flash_attn_varlen_func`、`flash_attn_qkvpacked_func`、
  `flash_attn_combine`（split-KV 归并，纯 torch）、`get_scheduler_metadata`（文档化 stub）
- fp16 / bf16；head_dim 为 16 的倍数（验证 64 / 128）
- causal（含全掩码 KV 块跳过）、sliding window（FA4 语义）、softcap（`cap·tanh(scale·qk/cap)`）、
  GQA（Hq % Hkv == 0）、LSE（自然对数 logsumexp）、交叉注意力（Sq ≠ Sk）、任意 S 尾块、varlen
- P→A 寄存器重解释（无 P smem 往返）、Q fragment 寄存器常驻、128-bit KV 装载、
  D≤64 两级 KV 环预取、causal 块跳过

**不支持**（抛 `NotImplementedError` 并附原因，绝不静默丢弃）：
qv/MLA、learnable_sink、score_mod/mask_mod、aux/block-sparsity、pack_gqa、
num_splits>1（split-KV）、fp8、backward（前向包）、`get_scheduler_metadata`（stub）。
`deterministic` 接受为前向 no-op（仅影响 backward）。

## 3. 功能

核心能力：
- FA4 公共 API（dense / varlen / qkvpacked 前向）在 Mars GPU 的真实 kernel 执行
- 内置 codegen（DSL → C++ → `htcc` 编译 → ctypes 装载 → torch stream 启动）
- 特性门禁矩阵（不支持的参数/特性 fail-fast 并附原因）

**测试覆盖**（项目有什么测什么；逐项数据见 [AGENTS.md](AGENTS.md)）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 4 支持 / 13 类门禁拒绝 | [FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md) |
| 算子 | 47/47 用例通过（fp16/bf16 × D64/D128 × causal × window × softcap × GQA × varlen × combine） | [FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md) |

**性能概要**（Mars GPU 真机，fp16，B1 H8，hidden=2048）：

**本包 vs FA2（同形状同次实测）**：

![fa4_vs_fa2](mars/reports/charts/fa4_vs_fa2.svg)

**优化前后（v1 基线 → v0.2.0）**：

![fa4_optimization](mars/reports/charts/fa4_optimization.svg)

1. **本包最佳 21.16 TFLOPS**（S4096 D64 dense fp16）/ 20.31（S4096 D128）——smem swizzle + LDS 预取 + D128 BN32/2-stage 优化后
2. **较 v1 基线 8.71 TFLOPS 提升 2.43×**（S4096 D64；其余档位 2.35–2.94×）
3. **同形状 FA2 79.09 TFLOPS**（S4096 D64）——fa4/FA2 ≈ 0.17–0.37（优化前 0.07–0.18）；
   现实上限参照：FA2 ~102 TFLOPS（d=128 峰值）、HCFLASH ~145 TFLOPS
4. **正确性**：47/47 PASS（fp16 ≤1e-3 / bf16 ≤6e-3 / LSE ≤1e-6 / combine O 3.6e-7）

同栈跨实现参照图（FA2/FA3/SDPA/triton/tilelang，供生态对照）：
[跨实现峰值对比](mars/reports/charts/attn_peak_comparison.svg) ·
[前向速度 vs 序列长度](mars/reports/charts/attn_forward_vs_seqlen.svg)。
数据：[mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md)。

## 4. 提示词

完整提示词（环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo）见
[mars/PROMPT.md](mars/PROMPT.md)。

```bash
# 环境检测 → 安装 → 验证（精简版）
source /etc/profile.d/hpcc.sh
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3 mars/tests/test_fa4_mars.py --smoke
```

## 5. 编译

前置条件：**无需编译扩展**（纯 Python 包）；kernel 在运行时由 `htcc`（HTHPCC SDK）
按需编译为 `.so`（codegen → htcc → ctypes）。完整环境见 [AGENTS.md](AGENTS.md)。

```bash
python3 -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
```

## 6. 验证

```bash
# Mars GPU 上（先 ht-smi 确认空闲卡）
export CUDA_VISIBLE_DEVICES=<free>
python3 mars/tests/test_fa4_mars.py --smoke   # bring-up 子集
python3 mars/tests/test_fa4_mars.py           # 全矩阵 47 项
```

测试条件：Mars GPU 真机；fp16 阈 5e-3、bf16 相对阈 2e-2、LSE 阈 1e-3（vs fp32 参考）。
逐项数据与验证状态见 [AGENTS.md](AGENTS.md) 与
[mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md)。

## 7. 运行（Demo）

```python
import torch
from flash_attn_4_mars import flash_attn_func, flash_attn_varlen_func

# 稠密前向：q/k/v [B, S, H, D]，fp16/bf16
out = flash_attn_func(q, k, v, causal=True)
out, lse = flash_attn_func(q, k, v, return_lse=True)   # lse: fp32 [B, H, S]

# 变长前向：q [total_q, H, D] + cu_seqlens（int32 [B+1] 设备张量）
out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                             max_seqlen_q=S, max_seqlen_k=S)
```

性能基准：

```bash
python3 mars/tests/bench_fa4_mars.py          # TFLOPS + 同栈 FA2 对照
# 结果见 mars/reports/FA4_PERFORMANCE.md
```

## 8. Requirements

**硬件**：Mars GPU。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低约束；确切构建版本见 [AGENTS.md](AGENTS.md)）；
Python ≥ 3.10。

**关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars 构建） | 张量/stream/对拍参考 |
| HTHPCC SDK | ≥ 3.10.2.6 | `htcc` + `cute`/`hctlass` 头（kernel codegen 编译） |

依赖单一事实源：[mars/DEPS.md](mars/DEPS.md)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）。设计参考上游工作：

```bibtex
@inproceedings{dao2022flashattention,
  title   {FlashAttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author  {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{é}, Christopher},
  booktitle = NeurIPS, year = {2022}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
