#!/bin/bash
# Tutorial 7.3: CUDA shared-memory lowering policies in CuPBoP (docs/7.3.tutorial_shared_memory.md).
#
#   ./run.sh                      # apply the LOCALMEM=2 policy patch, compare LOCALMEM=0/1/2 on the examples
#   ./run.sh dotproduct psum      # selected examples
#   BUDGET=4096 ./run.sh          # per-CTA budget of the size-aware policy (VORTEX_LOCALMEM_BUDGET, bytes)
#   ./run.sh --revert             # remove the patch from cupbop/ and rebuild
#
# LOCALMEM=0: __shared__ -> global memory (mem_share2global_sche_2)
# LOCALMEM=1: __shared__ -> Vortex local memory (mem_share2local), the default
# LOCALMEM=2: size-aware policy added by cupbop_localmem_auto.patch (mem_share2auto_sche_2)
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
PATCH=$HERE/cupbop_localmem_auto.patch

if [ "$1" = "--revert" ]; then
  tut_revert_patch "$CuPBoP_PATH" "$PATCH" && tut_build_cupbop
  exit $?
fi

EXAMPLES=${*:-"dotproduct psum backprop pathfinder hotspot nw srad_v2"}
export VORTEX_LOCALMEM_BUDGET=${BUDGET:-16384}
LOG_DIR=$HERE/logs; mkdir -p "$LOG_DIR"
RES=$LOG_DIR/results.csv

tut_banner "7.3 shared-memory policies (SCHEDULE=2, budget=${VORTEX_LOCALMEM_BUDGET} B)"
tut_apply_patch "$CuPBoP_PATH" "$PATCH" || exit 1
tut_build_cupbop || exit 1

echo "example,localmem,result,instrs,cycles,policy" > "$RES"
fail=0
printf "%-12s | %-24s | %-24s | %-24s | %s\n" example "LOCALMEM=0 (global)" "LOCALMEM=1 (local)" "LOCALMEM=2 (auto)" "auto picked"
for ex in $EXAMPLES; do
  row=""; picked=""
  for lm in 0 1 2; do
    log=$LOG_DIR/${ex}_l${lm}.log
    tut_run_cupbop_example "$ex" 2 "$lm" "$log"
    pol=""
    [ "$lm" = 2 ] && pol=$(grep -o 'policy auto: .*' "$log" | head -1 | sed 's/.*-> //')
    [ "$lm" = 2 ] && picked=$pol
    echo "$ex,$lm,$TUT_RESULT,$TUT_INSTRS,$TUT_CYCLES,$pol" >> "$RES"
    [ "$TUT_RESULT" = PASS ] || fail=$((fail + 1))
    row="$row | $(printf '%-4s cycles=%-12s' "$TUT_RESULT" "${TUT_CYCLES:--}")"
  done
  printf "%-12s%s | %s\n" "$ex" "$row" "$picked"
done
echo
echo "results: $RES   logs: $LOG_DIR"
[ $fail -eq 0 ] && echo "ALL PASSED" || { echo "$fail run(s) FAILED"; exit 1; }
