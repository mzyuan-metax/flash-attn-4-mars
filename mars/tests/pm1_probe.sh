#!/usr/bin/env bash
# pm1_probe.sh — PM1 multi-M-band numerical probe runner (REAL MACHINE ONLY).
#
# Runs test_fa4_mars.py against each L1.1 config via env overrides. Gate
# semantics: a config passes PM1 only if its run is fully PASS — any numerical
# failure blocks that config from the performance sweep (PM8).
#
# Usage (on the Mars machine; GPU discipline applies — check ht-smi first):
#   bash mars/tests/pm1_probe.sh                   # smoke subset per config
#   FA4_PM1_FULL=1 bash mars/tests/pm1_probe.sh    # full matrix per config
#
# Env:
#   FA4_PM1_GPU      CUDA_VISIBLE_DEVICES for every run (default 1)
#   FA4_PM1_FULL     1 = full matrix instead of --smoke
#   FA4_PM1_CONFIGS  override config list (same format as below)
#   FA4_PYTHON       interpreter (auto-probed like run_all.sh)
#
# Config format (space-separated entries, 8 colon fields):
#   name:M:N:W:WM:ST:VS:MF
#   WM = warp_m (default = W), ST = stages ("_" = auto), VS = vt|rm, MF = 0|1
#   example: fa2_d64:128:64:4:4:_:rm:1
#
# NOTE: performs real-machine operations. Do NOT run before the 复工测试令
# (committed as the probe asset, not auto-executed).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
[ -f /etc/profile.d/hpcc.sh ] && . /etc/profile.d/hpcc.sh || true
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${FA4_PM1_GPU:-1}"
export FA4_MARS_CACHE="${FA4_MARS_CACHE:-$HOME/fa4-mars/cache}"

PY="${FA4_PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in "$HOME/fa-venv/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && \
            "$cand" -c "import torch" >/dev/null 2>&1 && { PY="$cand"; break; }
    done
fi
[ -n "$PY" ] || { echo "FATAL: no python with torch found" >&2; exit 4; }

# Controls first, then L1.1 candidates (FA2-style 4-warp + current 8-warp).
DEFAULT_CONFIGS="legacy_d64:64:64:4:64:_:vt:0 legacy_d128:64:32:4:64:_:vt:0 curdefault_d64:128:32:8:128:_:rm:1 curdefault_d128:128:64:8:128:1:rm:1 fa2_m128n64w4_d64:128:64:4:4:_:rm:1 fa2_m128n32w4_d64:128:32:4:4:_:rm:1 fa2_m128n64w4_d128:128:64:4:4:1:rm:1 fa2_m128n32w4_d128:128:32:4:4:_:rm:1"
CONFIGS="${FA4_PM1_CONFIGS:-$DEFAULT_CONFIGS}"

SMOKE_ARGS=(--smoke)
[ "${FA4_PM1_FULL:-0}" = "1" ] && SMOKE_ARGS=()

PASS=0; FAIL=0; SUMMARY=()
for cfg in $CONFIGS; do
    IFS=':' read -r name tm tn nw wm st vs mf <<< "$cfg"
    [ "$wm" = "_" ] && wm="$nw"
    env_args=(FA4_TILE_M="$tm" FA4_TILE_N="$tn" FA4_NUM_WARPS="$nw"
              FA4_WARP_M="$wm" FA4_WARP_N=1 FA4_V_STORE="$vs" FA4_MASK_FAST="$mf")
    [ "$st" != "_" ] && env_args+=(FA4_STAGES="$st")
    log="/tmp/pm1_${name}_$$.log"
    echo "=== PM1 $name (M=$tm N=$tn W=$nw WM=$wm ST=$st V=$vs MF=$mf) ==="
    env "${env_args[@]}" timeout 3600 "$PY" "$HERE/test_fa4_mars.py" \
        "${SMOKE_ARGS[@]}" > "$log" 2>&1
    rc=$?
    tail -3 "$log"
    if [ $rc -eq 0 ]; then PASS=$((PASS+1)); SUMMARY+=("PASS $name");
    else FAIL=$((FAIL+1)); SUMMARY+=("FAIL $name rc=$rc (log: $log)"); fi
done

echo; echo "===== PM1 summary ====="
printf '%s\n' "${SUMMARY[@]}"
echo "PM1: $PASS pass / $FAIL fail"
[ $FAIL -eq 0 ] || exit 1