#!/bin/bash
# Tutorial 7.2: host runtime function support extension in CuPBoP (docs/7.2.tutorial_host_extension.md).
#
#   ./run.sh              # apply the cudaMemGetInfo patch, rebuild the CuPBoP runtime, run both examples
#   ./run.sh --baseline   # without the patch (cuda_memgetinfo fails to link: undefined cudaMemGetInfo)
#   ./run.sh --revert     # remove the patch from cupbop/ and rebuild
#
# cuda_memcpytosymbol: the existing deferred cudaMemcpyToSymbol path (no patch needed)
# cuda_memgetinfo    : a new CUDA host API (cudaMemGetInfo) implemented on vx_mem_info
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
PATCH=$HERE/cupbop_memgetinfo.patch
LOG_DIR=$HERE/logs; mkdir -p "$LOG_DIR"

case $1 in
  --revert)   tut_revert_patch "$CuPBoP_PATH" "$PATCH"; tut_build_cupbop; exit $? ;;
  --baseline) tut_banner "7.2 baseline (no patch)"; tut_revert_patch "$CuPBoP_PATH" "$PATCH"; tut_build_cupbop || exit 1 ;;
  "")         tut_banner "7.2 apply patch + rebuild"; tut_apply_patch "$CuPBoP_PATH" "$PATCH" || exit 1; tut_build_cupbop || exit 1 ;;
  *)          echo "usage: $0 [--baseline | --revert]"; exit 1 ;;
esac

fail=0
tut_banner "cudaMemcpyToSymbol: deferred copy into __constant__ before each launch"
tut_run_cuda "$HERE/cuda_memcpytosymbol" tut_tosymbol 2 1 "$LOG_DIR/cuda_memcpytosymbol.log"
grep -E "CHECK: cudamemcpytosymbol|launch [12]:|Test PASSED|Test FAILED" "$LOG_DIR/cuda_memcpytosymbol.log" | sed 's/^/  /'
echo "  -> $TUT_RESULT"
[ "$TUT_RESULT" = PASS ] || fail=$((fail + 1))

tut_banner "cudaMemGetInfo: new host API on vx_mem_info"
tut_run_cuda "$HERE/cuda_memgetinfo" tut_memgetinfo 2 1 "$LOG_DIR/cuda_memgetinfo.log"
grep -E "undefined reference|total device|cudaMalloc\(|first kernel|cudaFree|Test PASSED|Test FAILED" "$LOG_DIR/cuda_memgetinfo.log" | sed 's/^/  /'
echo "  -> $TUT_RESULT"
[ "$TUT_RESULT" = PASS ] || fail=$((fail + 1))

echo
if [ "$1" = "--baseline" ]; then
  echo "baseline: $fail of 2 examples failed (expected: 1, cudaMemGetInfo is not implemented yet)"
else
  [ $fail -eq 0 ] && echo "ALL PASSED" || { echo "$fail example(s) FAILED"; exit 1; }
fi
