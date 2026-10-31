# Helpers shared by the tutorial scripts (sourced, not executed).
TUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$TUT_DIR/../set_env.sh"
JOBS=${JOBS:-$(nproc)}
TUT_MAKE_ARGS=()

tut_banner() { printf '\n==================== %s ====================\n' "$*"; }

# tut_apply_patch <repo> <patch> : apply once (no-op if it is already applied)
tut_apply_patch() {
  local repo=$1 patch=$2
  if git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
    echo "patch already applied: $(basename "$patch")"
  else
    git -C "$repo" apply "$patch" && echo "patch applied: $(basename "$patch") -> $repo"
  fi
}

# tut_revert_patch <repo> <patch> : undo tut_apply_patch (no-op if it is not applied)
tut_revert_patch() {
  local repo=$1 patch=$2
  if git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$repo" apply --reverse "$patch" && echo "patch reverted: $(basename "$patch")"
  fi
}

# tut_build_cupbop : rebuild the CuPBoP translators and host runtime after a source change
# (the device runtime is compiled per example, so it needs no rebuild)
tut_build_cupbop() {
  make -C "$CuPBoP_PATH/build" -j"$JOBS" kernelTranslator hostTranslator vortexRuntime ThreadPool > /dev/null 2>&1 \
    || { echo "ERROR: CuPBoP build failed (make -C $CuPBoP_PATH/build)"; return 1; }
  echo "CuPBoP translators + runtime rebuilt"
}

# tut_build_pocl : rebuild + reinstall PoCL after a source change
tut_build_pocl() {
  make -C "$PRJ/pocl/build" -j"$JOBS" > /dev/null 2>&1 && make -C "$PRJ/pocl/build" install > /dev/null 2>&1 \
    || { echo "ERROR: PoCL build failed (make -C $PRJ/pocl/build)"; return 1; }
  echo "PoCL rebuilt + installed to $POCL_PREFIX"
}

# tut_run_cuda <src_dir> <name> <schedule> <localmem> [log]
# Copies a CUDA example into $CuPBoP_PATH/examples/<name> (examples share ../common.mk),
# translates, builds and runs it on the CuPBoP SimX. Sets TUT_RESULT (PASS/FAIL) and
# TUT_INSTRS / TUT_CYCLES (from the run's perf counters).
tut_run_cuda() {
  local src=$1 name=$2 sched=$3 lmem=$4 log=${5:-/dev/null}
  local ex=$CuPBoP_PATH/examples/$name
  if [ "$src" != "$ex" ]; then
    rm -rf "$ex" && mkdir -p "$ex" && cp -r "$src"/. "$ex"/
  fi
  make -C "$ex" clean clean-perf > /dev/null 2>&1
  make -C "$ex" ci SCHEDULE="$sched" LOCALMEM="$lmem" > "$log" 2>&1
  if grep -qE "Test PASSED|^PASSED|Result = PASS" "$ex/ci_output.txt" 2>/dev/null \
     && ! grep -qE "FAILED|^FAIL" "$ex/ci_output.txt"; then
    TUT_RESULT=PASS
  else
    TUT_RESULT=FAIL
  fi
  local perf
  perf=$(cat "$ex"/Perf_counter_*.txt 2>/dev/null | grep 'PERF:' | tail -1)
  TUT_INSTRS=$(sed -n 's/.*instrs=\([0-9]*\).*/\1/p' <<< "$perf")
  TUT_CYCLES=$(sed -n 's/.*cycles=\([0-9]*\).*/\1/p' <<< "$perf")
}

# tut_run_cupbop_example <name> <schedule> <localmem> [log] : same for an example already in cupbop/examples,
# with the result decided by cupbop/ci/check_correctness.sh. Extra make variables: TUT_MAKE_ARGS=(VAR=value ...)
tut_run_cupbop_example() {
  local name=$1 sched=$2 lmem=$3 log=${4:-/dev/null}
  local ex=$CuPBoP_PATH/examples/$name
  make -C "$ex" clean clean-perf > /dev/null 2>&1
  make -C "$ex" ci SCHEDULE="$sched" LOCALMEM="$lmem" "${TUT_MAKE_ARGS[@]}" > "$log" 2>&1
  TUT_RESULT=$(cd "$CuPBoP_PATH" && ./ci/check_correctness.sh "$name" "$sched" "$lmem" 2>&1 | tee -a "$log" | sed -n 's/^RESULT=//p')
  TUT_RESULT=${TUT_RESULT:-FAIL}
  local perf
  perf=$(cat "$ex"/Perf_counter_*.txt 2>/dev/null | grep 'PERF:' | tail -1)
  TUT_INSTRS=$(sed -n 's/.*instrs=\([0-9]*\).*/\1/p' <<< "$perf")
  TUT_CYCLES=$(sed -n 's/.*cycles=\([0-9]*\).*/\1/p' <<< "$perf")
}

# tut_run_opencl <src_dir> <name> <log> [blackbox args...] : copies an OpenCL test (Makefile, main.cc, kernel.cl)
# into $VORTEX_BUILD/tests/opencl/<name> and runs it with ci/blackbox.sh. Sets TUT_RESULT / TUT_INSTRS / TUT_CYCLES.
tut_run_opencl() {
  local src=$1 name=$2 log=$3; shift 3
  local dst=$VORTEX_BUILD/tests/opencl/$name
  mkdir -p "$dst" && cp "$src"/* "$dst"/
  # the host program is pre-built so GCC >= 12 warnings in -Werror host code do not stop it
  CXXFLAGS="-Wno-error=maybe-uninitialized" make -C "$dst" clean all > "$log" 2>&1
  (cd "$VORTEX_BUILD" && ./ci/blackbox.sh --driver=simx "$@" --app="opencl/$name") >> "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && grep -q "PASSED" "$log" && ! grep -q "FAILED" "$log"; then TUT_RESULT=PASS; else TUT_RESULT=FAIL; fi
  local perf
  perf=$(grep 'PERF: instrs=' "$log" | tail -1)
  TUT_INSTRS=$(sed -n 's/.*instrs=\([0-9]*\).*/\1/p' <<< "$perf")
  TUT_CYCLES=$(sed -n 's/.*cycles=\([0-9]*\).*/\1/p' <<< "$perf")
}
