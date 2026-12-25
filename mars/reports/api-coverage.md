# 函数 API 覆盖清单（摘要）— flash-attn-4-mars

> 五类覆盖之**函数 API** 类（本项目涉及；算子类见 [ops-coverage.md](ops-coverage.md)；
> CLI/服务 API/Web 不涉及，整行不写）。逐项明细（签名约束/门禁行为/原因）见
> [FA4_API_COVERAGE.md](FA4_API_COVERAGE.md)；测试代码 [../tests/](../tests/)
> （runner：`run_all.sh`，门禁 = `test_fa4_mars.py` gate 用例 + 全矩阵对拍）；
> 真机数据与复现入口见根目录 AGENTS.md §6。

## 分母口径（头部声明）

公开 API = `flash_attn_4_mars` 顶层 re-export 的 4 个公共函数 + 1 个文档化 stub
（`get_scheduler_metadata`）。13 类门禁拒绝参数（qv / learnable_sink / score_mod /
mask_mod / aux_* / block_sparse_* / pack_gqa / num_splits>1 / scales(fp8) / config /
gather_* / page_table / seqused_*）为**参数面**约束，不计入 API 分母（逐项原因与
门禁行为见 FA4_API_COVERAGE.md §2）。

## 覆盖率结论（2026-12-25 真机复跑，runner ALL PASS）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 4 | — |
| 不支持 ❌ | 1 | — |
| 初判不支持 ⏳ | 0 | — |
| **覆盖率 = 4/(4+1)** | — | **80.0%** |

## 支持（✅，4 项）

`flash_attn_func` / `flash_attn_varlen_func` / `flash_attn_qkvpacked_func` /
`flash_attn_combine`（纯 torch 上游语义）——fp16/bf16、D64/D128、causal、
sliding window、softcap、GQA、交叉注意力、LSE、varlen、deterministic 全矩阵
真卡对拍（47/47，AGENTS §6）。

## 不支持（❌，1 项，原因具体）

| 项 | 原因 |
|---|---|
| `get_scheduler_metadata` | 文档化 stub（NotImplementedError + 原因）：HCFLASH/上游 C API 无对应调度元数据接口，FA4 执行模型无 scheduler 层需求 |

## 诚实声明

只列**已真机验证**项；未验证项一律按不支持处理（FA4_API_COVERAGE.md §120）。
