#!/usr/bin/env bash
# sweep_fa4_ab.sh — alternate FA4 kernel-config runs of bench_fa4_ab.py.
#
# Usage: bash sweep_fa4_ab.sh <outdir> <rounds>
# Config table entries: "name:dspec:ENV=VAL ENV=VAL..." where dspec is
# 64 | 128 | all (head_dims the config applies to; a tile config that is
# illegal for one D must not run there). Rounds are round-major so A/B
# comparisons share the same machine-state window. Raw jsonl + per-run logs
# land in <outdir>.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?outdir required}"
ROUNDS="${2:-1}"
mkdir -p "$OUT"

# D64-general configs (run on both Ds unless noted)
CONFIGS=(
  "base:all:"
  "m128n64w8:64:FA4_TILE_M=128 FA4_NUM_WARPS=8"
  "m64n32:64:FA4_TILE_N=32"
  "m128n32w8:128:FA4_TILE_M=128 FA4_NUM_WARPS=8 FA4_TILE_N=32"
  "m64n128s1:64:FA4_TILE_N=128 FA4_STAGES=1"
  "m128n128w8s1:64:FA4_TILE_M=128 FA4_NUM_WARPS=8 FA4_TILE_N=128 FA4_STAGES=1"
  "m32n64w2:64:FA4_TILE_M=32 FA4_NUM_WARPS=2"
  # rm-V: D=64 only for now (D=128 blocked by cute retile/recast contract —
  # 16-bit copy atom breaks the 8-byte MMA value-mode requirement at N-tiles=8)
  "vrm:64:FA4_V_STORE=rm"
  "m128vrm:64:FA4_TILE_M=128 FA4_NUM_WARPS=8 FA4_V_STORE=rm"
  "mf:all:FA4_MASK_FAST=1"
  "vrm_mf:64:FA4_V_STORE=rm FA4_MASK_FAST=1"
  # D128-specific configs (default there is BN=32; these probe alternatives)
  "d128_m128n64s1:128:FA4_TILE_M=128 FA4_NUM_WARPS=8 FA4_TILE_N=64 FA4_STAGES=1"
  "d128_n64s1:128:FA4_TILE_N=64 FA4_STAGES=1"
  "d128_m32w2:128:FA4_TILE_M=32 FA4_NUM_WARPS=2"
)

for ((r=1; r<=ROUNDS; r++)); do
  for cfg in "${CONFIGS[@]}"; do
    IFS=':' read -r name dspec envs <<<"$cfg"
    case "$dspec" in
      all) dargs="64,128" ;;
      *)   dargs="$dspec" ;;
    esac
    log="$OUT/r${r}_${name}.log"
    jsonl="$OUT/r${r}_${name}.jsonl"
    echo "=== round $r config $name d=$dargs ($envs) ===" | tee -a "$OUT/sweep.log"
    # shellcheck disable=SC2086
    env FA4_AB_TAG="r${r}_${name}" $envs \
      "$HOME/fa-venv/bin/python" "$HERE/bench_fa4_ab.py" \
      --out "$jsonl" --d "$dargs" --check >>"$log" 2>&1
    rc=$?
    tail -1 "$log" | tee -a "$OUT/sweep.log"
    [ $rc -ne 0 ] && echo "FAIL $name rc=$rc (see $log)" | tee -a "$OUT/sweep.log"
  done
done
echo "sweep done" | tee -a "$OUT/sweep.log"
