#!/bin/bash
# Tutorial 7.1: kernel function support extension (docs/7.1.tutorial_kernel_extension.md).
#
#   ./run.sh              # apply both patches, rebuild PoCL + CuPBoP, run the two examples
#   ./run.sh --baseline   # run the examples WITHOUT the patches (both are expected to fail to build)
#   ./run.sh --revert     # remove the patches from pocl/ and cupbop/ and rebuild
#
# OpenCL: pocl_vx_shfl_up()     -> PoCL built-in library  -> Vortex shfl.up instruction
# CUDA  : __reduce_add_sync()  -> llvm.nvvm.redux.sync.add -> CuPBoP runtime (vx_shfl_bfly)
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
POCL_PATCH=$HERE/pocl_shfl_up.patch
CUPBOP_PATCH=$HERE/cupbop_reduce_add.patch
LOG_DIR=$HERE/logs; mkdir -p "$LOG_DIR"

case $1 in
  --revert)
    tut_revert_patch "$PRJ/pocl" "$POCL_PATCH"
    tut_revert_patch "$CuPBoP_PATH" "$CUPBOP_PATCH"
    tut_build_pocl && tut_build_cupbop
    exit $? ;;
  --baseline)
    tut_banner "7.1 baseline (no patches)"
    tut_revert_patch "$PRJ/pocl" "$POCL_PATCH"
    tut_revert_patch "$CuPBoP_PATH" "$CUPBOP_PATCH"
    tut_build_pocl && tut_build_cupbop || exit 1 ;;
  "")
    tut_banner "7.1 apply patches + rebuild"
    tut_apply_patch "$PRJ/pocl" "$POCL_PATCH" || exit 1
    tut_apply_patch "$CuPBoP_PATH" "$CUPBOP_PATCH" || exit 1
    tut_build_pocl && tut_build_cupbop || exit 1 ;;
  *) echo "usage: $0 [--baseline | --revert]"; exit 1 ;;
esac

fail=0
tut_banner "OpenCL: pocl_vx_shfl_up (4 cores x 16 warps x 32 threads)"
tut_run_opencl "$HERE/opencl_shfl_up" shfl_up "$LOG_DIR/opencl_shfl_up.log" --cores=4 --warps=16 --threads=32
grep -E "use of undeclared|out\[0|PASSED|FAILED" "$LOG_DIR/opencl_shfl_up.log" | sed 's/^/  /'
echo "  -> $TUT_RESULT   (log: $LOG_DIR/opencl_shfl_up.log)"
[ "$TUT_RESULT" = PASS ] || fail=$((fail + 1))

tut_banner "CUDA: __reduce_add_sync (SCHEDULE=2)"
tut_run_cuda "$HERE/cuda_reduce_add" tut_reduce_add 2 1 "$LOG_DIR/cuda_reduce_add.log"
grep -E "Do not know how|warps=|Test PASSED|Test FAILED" "$LOG_DIR/cuda_reduce_add.log" | sed 's/^/  /'
if [ -f "$CuPBoP_PATH/examples/tut_reduce_add/kernel.dump" ]; then
  echo "  Vortex extension instructions in kernel.elf: $(python3 "$HERE/../isa_count.py" "$CuPBoP_PATH/examples/tut_reduce_add/kernel.dump")"
fi
echo "  -> $TUT_RESULT   (log: $LOG_DIR/cuda_reduce_add.log)"
[ "$TUT_RESULT" = PASS ] || fail=$((fail + 1))

echo
if [ "$1" = "--baseline" ]; then
  echo "baseline: $fail of 2 examples failed (expected: 2, the built-ins are not implemented yet)"
else
  [ $fail -eq 0 ] && echo "ALL PASSED" || { echo "$fail example(s) FAILED"; exit 1; }
fi
