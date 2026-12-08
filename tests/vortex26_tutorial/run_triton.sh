#!/bin/bash
# Run Triton kernels and PyTorch models on Vortex 3.0 SimX through CuPBoP's Triton backend and PyTorch device.
#
#   ./run_triton.sh                          # every case of triton_cases.txt (Triton kernels, descriptors, tutorials, PyTorch)
#   ./run_triton.sh vecadd matmul128 torch_xfmr   # selected cases (ids of triton_cases.txt)
#   PAR=16 TIMEOUT=3600 ./run_triton.sh      # 16 cases at a time, one hour each at most
#
# Every case runs in its own directory: its Triton and Inductor caches, its kernel builds and an overlay of the SimX build of
# this flow ($VORTEX_PATH_TRITON, see set_env_triton.sh), so cases can run in parallel. A case compares its result with a CPU
# reference; a negative control (expect=FAIL) must report FAIL. Needs ./build.sh cupbop triton.
# Results: logs/triton_<timestamp>/results.csv (+ one directory per case with its out.log)
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env_triton.sh"

PAR=${PAR:-8}
TIMEOUT=${TIMEOUT:-3600}
CASES=${CASES:-$SCRIPT_DIR/triton_cases.txt}

[ -x "$TRITON_VENV/bin/python" ]                      || { echo "ERROR: $TRITON_VENV is missing, run ./build.sh triton"; exit 1; }
[ -f "$VORTEX_PATH_TRITON/sw/runtime/libvortex-simx.so" ] || { echo "ERROR: $VORTEX_PATH_TRITON is not built, run ./build.sh triton"; exit 1; }
[ -f "$VXBLAS_LIB" ] || echo "WARN: $VXBLAS_LIB is missing: PyTorch matrix products fall back to the CPU (./build.sh triton builds it)"

LOGS=$SCRIPT_DIR/logs/triton_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGS"
RES=$LOGS/results.csv
echo "id,runner,expect,verdict,result,seconds,cycles" > "$RES"
export LOGS RES TIMEOUT

run_one() {   # <id> <runner> <args...> [expect=FAIL] [cyctol=..]
  local id=$1 runner=$2; shift 2
  local expect=PASS args=() a script
  for a in "$@"; do
    case $a in expect=FAIL) expect=FAIL ;; cyctol=*) ;; *) args+=("$a") ;; esac
  done
  case $runner in
    suite) script=tests/triton/suite.py ;;
    cov)   script=tests/triton/coverage.py ;;
    desc)  script=tests/triton/desc.py ;;
    tut)   script=tests/triton/tutorial_${args[0]}.py; args=() ;;
    torch) script=tests/torch/cases.py ;;
    *) echo "$id: unknown runner $runner"; return ;;
  esac
  local d=$LOGS/$id t0=$SECONDS
  mkdir -p "$d/vx/tests/regression" "$d/tmp" "$d/home" "$d/xdg" "$d/triton_home"
  # overlay of the SimX build: the kernel cells of this case go to its own tests/regression
  local f
  for f in $(ls -A "$VORTEX_PATH_TRITON"); do [ "$f" = tests ] || ln -sfn "$VORTEX_PATH_TRITON/$f" "$d/vx/$f"; done
  ln -sfn "$VORTEX_PATH_TRITON/tests/regression/common.mk" "$d/vx/tests/regression/common.mk"
  ( export VORTEX_PATH=$d/vx VORTEX_PATH_TCU=$d/vx VORTEX_PATH_NT16=$d/vx
    export LD_LIBRARY_PATH=$d/vx/sw/runtime:$LD_LIBRARY_PATH
    export TMPDIR=$d/tmp HOME=$d/home XDG_CACHE_HOME=$d/xdg PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
    export TRITON_HOME=$d/triton_home TRITON_CACHE_DIR=$d/triton_cache TRITON_VORTEX_BUILD_DIR=$d/vxbuild
    export TORCHINDUCTOR_CACHE_DIR=$d/inductor_cache TORCH_VORTEX_BUILD_DIR=$d/tv_build CUPBOP_PERF_KERNEL_FILE=$d/perf.jsonl
    cd "$d" && timeout "$TIMEOUT" "$TRITON_VENV/bin/python" "$TRITON_VORTEX_REPO/$script" "${args[@]}" ) > "$d/out.log" 2>&1
  local verdict cycles result
  read -r verdict cycles < <(python3 -I - "$runner" "$d/out.log" <<'PY'
import json, re, sys
runner, log = sys.argv[1:3]
text = open(log, errors="replace").read()
verdict, cycles = "ERROR", ""
js = [l[5:] for l in text.splitlines() if l.startswith("JSON ")]
if runner in ("suite", "desc", "torch") and js:
    j = json.loads(js[-1])
    verdict, cycles = j.get("verdict", "ERROR"), j.get("cycles") or ""
elif runner == "cov":
    m = re.findall(r"^COV \S+ (PASS|FAIL)$", text, re.M)
    verdict = m[-1] if m else verdict
elif runner == "tut":
    m = re.findall(r"maximum difference between torch and triton is (?:tensor\()?([0-9.eE+-]+)", text)
    if m:
        verdict = "PASS" if float(m[-1]) <= 1e-5 else "FAIL"
    m = re.findall(r"allclose (True|False)", text)
    if m:
        verdict = "PASS" if m[-1] == "True" else "FAIL"
print(verdict, cycles)
PY
)
  [ "$verdict" = "$expect" ] && result=PASS || result=FAIL
  printf "%-16s %-5s %-5s %4ds  verdict=%-5s expect=%-4s cycles=%s\n" "$id" "$result" "$runner" $((SECONDS - t0)) "$verdict" "$expect" "$cycles"
  echo "$id,$runner,$expect,$verdict,$result,$((SECONDS - t0)),$cycles" >> "$RES"
}
export -f run_one

if [ $# -gt 0 ]; then
  want=" $* "
  grep -v '^#' "$CASES" | grep . | while read -r id rest; do [[ "$want" == *" $id "* ]] && echo "$id $rest"; done
else
  grep -v '^#' "$CASES" | grep .
fi | xargs -P "$PAR" -L 1 bash -c 'run_one "$@"' _

total=$(($(wc -l < "$RES") - 1))
pass=$(awk -F, 'NR > 1 && $5 == "PASS"' "$RES" | wc -l)
echo
echo "=== Summary ($RES)"
echo "total=$total pass=$pass fail=$((total - pass))"
[ "$total" -gt 0 ] && [ "$pass" -eq "$total" ]
