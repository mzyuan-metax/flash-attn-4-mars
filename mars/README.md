# mars/ — flash-attn-4-mars 移植新增目录

本目录存放独立仓库的移植文档、测试、报告与性能基准（上游源码结构保持原样；维护技能：`mars-hpcc-github` / `mars-hpcc-flash-attn-4` / `mars-hpcc-audit` / `mars-hpcc-offline-build`）。

| 文件/子目录 | 用途 |
|---|---|
| `PERF.md` | 性能基准、SDK 平台基线与「基线不是上限」评估台账 |
| `PROMPT.md` | 完整安装运行提示词 |
| `DEPS.md` | 依赖清单单一事实源 |
| `reports/` | API 覆盖清单、性能报告、家族对比报告与图表 |
| `tests/` | 真卡测试 runner（`test_fa4_mars.py`、`bench_fa4_mars.py`） |
| `benchmarks/` | 家族对比基准脚本与原始 jsonl 数据 |
| `scripts/` | 依赖安装脚本 |

根 `README.md`（英文十节）与 `README_CN.md`（中文十节）为对外主入口，维护约束与验证细节见 `AGENTS.md`。
