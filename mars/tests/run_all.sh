#!/usr/bin/env bash
# flash-attn-4-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh              # full matrix (GPU1 + flock)
#   FA4_SMOKE=1 bash mars/tests/run_all.sh  # bring-up subset (D=64 fp16)
#   FA4_BENCH=1  bash mars/tests/run_all.sh # append TFLOPS benchmark step
#   FA4_TEST_GPU=0 bash mars/tests/run_all.sh
#
# Steps (each under timeout; SUMLINE per step; exit 0 = all pass):
#   1 env   probe: torch import + GPU visibility + ht-smi
#   2 full  mars/tests/test_fa4_mars.py (47-case gate: fp16/bf16 x D64/D128 x
#           causal x tail-S x LSE x window x softcap x GQA x cross-attn x
#           qkvpacked x varlen x combine x 7 gates + deterministic)
#   3 bench (optional, FA4_BENCH=1) bench_fa4_mars.py TFLOPS
#
# The test inserts the repo root into sys.path itself (tests the repo tree,
# no wheel install required). Kernel first-call compiles via htcc (~10-12 s
# per config) and caches under $FA4_MARS_CACHE (default ~/fa4-mars/cache).
#
# GPU discipline: CUDA_VISIBLE_DEVICES default 1 (GPU0 may host external
# workloads); flock-serialized on $FA4_TEST_LOCK (default
# /home/test/.gpu-test.lock); ht-smi post-check for leftover processes.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# repo-root self-check (relative depth guard)
if [ ! -f "$REPO/setup.py" ] || [ ! -d "$REPO/flash_attn_4_mars" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

# GPU lock (re-exec under flock)
LOCK="${FA4_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${FA4_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export FA4_TEST_LOCKED=1
    exec flock -w "${FA4_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi

# environment (runtime htcc compile + HCFLASH-era SDK runtime libs)
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
[ -f /etc/profile.d/hpcc.sh ] && . /etc/profile.d/hpcc.sh || true
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${FA4_TEST_GPU:-1}"
GPU="$CUDA_VISIBLE_DEVICES"
STEP_TIMEOUT="${FA4_STEP_TIMEOUT:-3600}"

PY="${FA4_PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in "$HOME/fa-venv/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && \
            "$cand" -c "import torch" >/dev/null 2>&1 && { PY="$cand"; break; }
    done
fi
[ -n "$PY" ] || { echo "FATAL: no python with torch found" >&2; exit 4; }

REPORT="${FA4_REPORT:-/tmp/fa4-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0

echo "=== flash-attn-4-mars functional test runner ==="
echo "repo: $REPO | python: $PY | gpu: $GPU | report: $REPORT"

run_step() {  # run_step <name> <cmd...>
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT"
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

# step 1: env probe
echo; echo "===== env ====="
ht-smi 2>/dev/null | tail -6 || true
(cd /tmp && "$PY" - <<'EOF' 2>&1 | tee -a "$REPORT"
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
EOF
)

# step 2: full matrix (or smoke subset)
if [ "${FA4_SMOKE:-0}" = "1" ]; then
    run_step full "$PY" "$HERE/test_fa4_mars.py" --smoke
else
    run_step full "$PY" "$HERE/test_fa4_mars.py"
fi

# step 3: optional benchmark
if [ "${FA4_BENCH:-0}" = "1" ]; then
    run_step bench "$PY" "$HERE/bench_fa4_mars.py"
fi

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; Process section must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then
    echo "RESULT: ALL PASS"; exit 0
else
    echo "RESULT: FAILURES PRESENT"; exit 1
fi
