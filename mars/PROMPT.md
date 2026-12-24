# flash-attn-4-mars 安装与运行提示词

> 结构化提示词：环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 仓库维护约定与真机细节见 [AGENTS.md](../../AGENTS.md)。

## 1. 环境检测

```bash
python3 --version                 # 需 ≥ 3.10（纯 Python codegen 包）
which htcc                        # HTHPCC SDK 编译器（kernel codegen 产物在首次调用时编译）
ls /opt/hpcc/include              # SDK cute / hctlass 头文件（codegen 依赖）
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ht-smi                            # 确认所选 GPU 无外部进程
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/flash-attn-4-mars.git
cd flash-attn-4-mars
```

## 3. 编译与安装

包本身是纯 Python（无需预编译 C++ 扩展）；kernel 在首次调用时由包内 codegen 生成 C++ 并调 `htcc` 编译。

```bash
bash mars/scripts/install_deps.sh        # Python 依赖（离线感知：优先本地 wheelhouse）
python3 -m pip wheel . --no-index --no-deps --no-build-isolation -w dist/
python3 -m pip install --no-index dist/flash_attn_4_mars-*.whl
```

## 4. 运行环境

```bash
source /etc/profile.d/hpcc.sh
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=<free_gpu_index>
# 可选：指定 kernel 编译缓存目录（默认 ~/fa4-mars/cache）
export FA4_MARS_CACHE=$HOME/fa4-mars-cache
```

## 5. 运行 Demo 与验证

```bash
python3 mars/tests/test_fa4_mars.py --smoke   # 冒烟子集
python3 mars/tests/test_fa4_mars.py          # 全矩阵 47 项真卡对拍
python3 - <<'EOF'
import torch
from flash_attn_4_mars import flash_attn_func
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn_like(q); v = torch.randn_like(q)
out = flash_attn_func(q, k, v, causal=True)
print(out.shape)   # torch.Size([1, 256, 8, 64])
EOF
```

首次编译每个 kernel 配置约需几十秒，缓存命中后为毫秒级启动。测试需 Mars GPU 真卡与 HTHPCC SDK。
