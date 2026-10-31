#!/bin/bash
# Run CuPBoP CUDA examples on Vortex 3.0 SimX and check their results.
#
#   ./run_cuda.sh                       # default example set, SCHEDULE=2 LOCALMEM=1
#   ./run_cuda.sh vecadd saxpy sgemm    # selected examples
#   PAR=8 SCHEDULE=0 ./run_cuda.sh      # 8 examples in parallel, FLAT scheduler
#
# Each example is translated by CuPBoP, its kernel ELF is built in a Vortex 3.0 regression cell
# ($VORTEX_PATH/tests/regression/cupbop_<name>_s<S>_l<L>) and it runs on the CuPBoP SimX build.
# Correctness is decided by cupbop/ci/check_correctness.sh (same checker as CuPBoP's CI).
# Results: logs/cuda_<timestamp>/results.csv (+ one log per example)
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env.sh"

SCHEDULE=${SCHEDULE:-2}
LOCALMEM=${LOCALMEM:-1}
PAR=${PAR:-4}
TIMEOUT=${TIMEOUT:-1800}

DEFAULT_TESTS="vecadd saxpy sgemm psum dotproduct conv3 stencil transpose backprop bfs btree nn pathfinder \
blackscholes cfd gauss hotspot lud nw psort sfilter spmv srad_v2 streamcluster"
TESTS=${*:-$DEFAULT_TESTS}

[ -x "$CuPBoP_PATH/build/compilation/kernelTranslator" ] || { echo "ERROR: CuPBoP is not built, run ./build.sh cupbop"; exit 1; }
[ -f "$VORTEX_PATH/sw/runtime/libvortex-simx.so" ]     || { echo "ERROR: CuPBoP SimX ($VORTEX_PATH) is not built, run ./build.sh cupbop"; exit 1; }

LOGS=$SCRIPT_DIR/logs/cuda_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGS"
RES=$LOGS/results.csv
echo "test,schedule,localmem,result,seconds" > "$RES"
export LOGS RES SCHEDULE LOCALMEM TIMEOUT

run_one() {
  local t=$1 t0=$SECONDS log=$LOGS/$1.log r
  cd "$CuPBoP_PATH"
  make -C examples/$t clean > /dev/null 2>&1
  rm -f examples/$t/ci_status_*.txt examples/$t/ci_output.txt
  timeout "$TIMEOUT" make -C examples/$t ci SCHEDULE=$SCHEDULE LOCALMEM=$LOCALMEM > "$log" 2>&1
  r=$(./ci/check_correctness.sh "$t" "$SCHEDULE" "$LOCALMEM" 2>&1 | tee -a "$log" | sed -n 's/^RESULT=//p')
  echo "$t,$SCHEDULE,$LOCALMEM,${r:-FAIL},$((SECONDS - t0))" >> "$RES"
  printf "%-16s %-5s %5ss   (%s)\n" "$t" "${r:-FAIL}" "$((SECONDS - t0))" "$log"
}
export -f run_one

echo "=== CuPBoP on Vortex 3.0: SCHEDULE=$SCHEDULE LOCALMEM=$LOCALMEM PAR=$PAR"
echo "=== VORTEX_PATH=$VORTEX_PATH"
echo "=== VORTEX_CONFIGS=$VORTEX_CONFIGS"
echo "$TESTS" | tr ' ' '\n' | grep -v '^$' | xargs -P "$PAR" -I{} bash -c 'run_one {}'

echo
echo "=== Summary ($RES)"
total=$(($(wc -l < "$RES") - 1))
pass=$(grep -c ',PASS,' "$RES")
fail=$((total - pass))
grep -v ',PASS,' "$RES" | tail -n +2 | sed 's/^/  not passed: /'
echo "total=$total pass=$pass fail=$fail"
[ "$fail" -eq 0 ]
