#!/bin/bash
# Run Vortex OpenCL benchmarks (vortex/tests/opencl) on Vortex 3.0 SimX through PoCL.
#
#   ./run_opencl.sh                         # default benchmark set
#   ./run_opencl.sh vecadd sgemm bfs        # selected benchmarks
#   CORES=4 WARPS=16 THREADS=32 L2=1 ./run_opencl.sh
#   VX_BRANCH_OPT=9 ./run_opencl.sh         # Volt -vortex-branch-opt level (1-9, default 8; needs the LLVM
#                                           # built by ./build.sh llvm). VORTEX_DIVERGENCE_OPT_LEVEL=9 also works.
#   VX_BRANCH_DIVERGENCE=2 ./run_opencl.sh  # LLVM -vortex-branch-divergence mode (0 off, 1 default, 2)
#
# Benchmarks run one after another through ci/blackbox.sh (they share the SimX runtime build).
# Results: logs/opencl_<timestamp>/results.csv (+ one log per benchmark)
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env.sh"

CORES=${CORES:-4}
WARPS=${WARPS:-16}
THREADS=${THREADS:-32}
L2=${L2:-1}
TIMEOUT=${TIMEOUT:-1800}

DEFAULT_TESTS="vecadd sgemm conv3 psort saxpy sfilter sgemm2 sgemm3 psum oclprintf dotproduct spmv stencil \
nearn guassian kmeans blackscholes bfs codegen pathfinder nw lud hotspot hotspot3D srad backprop streamcluster \
lavaMD btree cfd dwt2d myocyte heartwall"
TESTS=${*:-$DEFAULT_TESTS}

[ -f "$POCL_PREFIX/.volt_source_build" ] || echo "WARN: $POCL_PREFIX was not built by ./build.sh pocl (using the prebuilt PoCL?)"
[ -x "$VORTEX_BUILD/ci/blackbox.sh" ] || { echo "ERROR: Vortex is not built, run ./build.sh vortex"; exit 1; }

LOGS=$SCRIPT_DIR/logs/opencl_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGS"
RES=$LOGS/results.csv
echo "test,result,seconds,instrs,cycles" > "$RES"

# The OpenCL test host code is built with -Wall -Werror; GCC >= 12 (e.g. Ubuntu 24.04) adds warnings
# that Vortex 3.0's reference compiler (GCC 11, Ubuntu 22.04) does not emit. The host program of each
# benchmark is therefore pre-built with those warnings relaxed (only that step: the same CXXFLAGS would
# also reach the SimX runtime that blackbox.sh builds, which must keep its own flags).
HOST_RELAX=""
if [ "$(gcc -dumpversion | cut -d. -f1)" -ge 12 ]; then
  HOST_RELAX="-Wno-error=maybe-uninitialized -Wno-error=address -Wno-error=uninitialized"
fi

# Vortex LLVM (vortex_3.x) divergence handling, passed to PoCL's kernel compile through VX_CFLAGS
# (tests/opencl/common.mk -> POCL_VORTEX_CFLAGS): 0 = off, 1 = default, 2 = structurize all divergent branches.
if [ -n "$VX_BRANCH_DIVERGENCE" ]; then
  export VX_CFLAGS="${VX_CFLAGS:+$VX_CFLAGS }-mllvm -vortex-branch-divergence=$VX_BRANCH_DIVERGENCE"
fi
if [ -n "$VX_BRANCH_OPT" ]; then
  "$LLVM_PREFIX/bin/llc" --help-hidden 2>/dev/null | grep -q -- "-vortex-branch-opt=" \
    || { echo "ERROR: $LLVM_PREFIX has no -vortex-branch-opt (prebuilt LLVM?), run ./build.sh llvm"; exit 1; }
  export VX_CFLAGS="${VX_CFLAGS:+$VX_CFLAGS }-mllvm -vortex-branch-opt=$VX_BRANCH_OPT"
fi

BB_ARGS="--driver=simx --cores=$CORES --warps=$WARPS --threads=$THREADS"
[ "$L2" = "1" ] && BB_ARGS="$BB_ARGS --l2cache"

echo "=== OpenCL on Vortex 3.0: $BB_ARGS${VX_BRANCH_DIVERGENCE:+ vortex-branch-divergence=$VX_BRANCH_DIVERGENCE}${VX_BRANCH_OPT:+ vortex-branch-opt=$VX_BRANCH_OPT}${VORTEX_DIVERGENCE_OPT_LEVEL:+ VORTEX_DIVERGENCE_OPT_LEVEL=$VORTEX_DIVERGENCE_OPT_LEVEL}"
cd "$VORTEX_BUILD"
for t in $TESTS; do
  t0=$SECONDS
  log=$LOGS/$t.log
  if [ -n "$HOST_RELAX" ]; then
    CXXFLAGS="$HOST_RELAX" make -C "$VORTEX_BUILD/tests/opencl/$t" all > "$log" 2>&1
  fi
  timeout "$TIMEOUT" ./ci/blackbox.sh $BB_ARGS --app=opencl/$t >> "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && ! grep -qi "FAILED" "$log"; then r=PASS
  elif [ $rc -eq 124 ]; then r=TIMEOUT
  else r=FAIL; fi
  # last "PERF: instrs=..., cycles=..." line printed by the run
  perf=$(grep 'PERF: instrs=' "$log" | tail -1)
  instrs=$(sed -n 's/.*instrs=\([0-9]*\).*/\1/p' <<< "$perf")
  cycles=$(sed -n 's/.*cycles=\([0-9]*\).*/\1/p' <<< "$perf")
  echo "$t,$r,$((SECONDS - t0)),$instrs,$cycles" >> "$RES"
  printf "%-16s %-7s %5ss  instrs=%-10s cycles=%-10s (%s)\n" "$t" "$r" "$((SECONDS - t0))" "${instrs:--}" "${cycles:--}" "$log"
done

echo
echo "=== Summary ($RES)"
total=$(($(wc -l < "$RES") - 1))
pass=$(grep -c ',PASS,' "$RES")
fail=$((total - pass))
grep -v ',PASS,' "$RES" | tail -n +2 | sed 's/^/  not passed: /'
echo "total=$total pass=$pass fail=$fail"
[ "$fail" -eq 0 ]
