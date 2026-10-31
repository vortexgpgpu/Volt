#!/bin/bash
# Build the Vortex 3.0 tutorial toolchain: Vortex 3.0 (+ prebuilt toolchain v3.0.x), PoCL (vortex_3.x)
# and CuPBoP (vortex3.0).
#
#   ./build.sh                 # all steps: vortex pocl cupbop
#   ./build.sh pocl cupbop     # only the given steps (in the given order)
#
# Every step ends with a smoke test on SimX. Logs: $PRJ/tests/vortex26_tutorial/logs/build_<step>.log
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env.sh"

JOBS=${JOBS:-$(nproc)}
LOG_DIR=$SCRIPT_DIR/logs
mkdir -p "$LOG_DIR" "$TOOL_DIR"

echo "Volt: $PRJ   tools: $TOOL_DIR"
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(vortex pocl cupbop)

banner() { printf '\n==================== %s ====================\n' "$*"; }

#-----------------------------------------------------------------------------#
# 1. Vortex 3.0
#-----------------------------------------------------------------------------#
build_vortex() {
  banner "Vortex 3.0 ($(git -C "$VORTEX_HOME" describe --tags --always))"
  mkdir -p "$VORTEX_BUILD"
  cd "$VORTEX_BUILD"
  ../configure --xlen=64 --tooldir="$TOOL_DIR" --prefix="$VORTEX_INSTALL"

  # Prebuilt toolchain (TOOLCHAIN_REV in vortex/VERSION): RISC-V GCC sysroot, LLVM 20, libc/libcrt,
  # Verilator and a prebuilt PoCL (replaced by the PoCL built from $PRJ/pocl in step 2).
  # Already-installed components are skipped; delete $TOOL_DIR/<name> to force a re-download.
  local comps=()
  [ -x "$TOOL_DIR/riscv64-gnu-toolchain/bin/riscv64-unknown-elf-gcc" ] || comps+=(--riscv64)
  [ -x "$LLVM_PREFIX/bin/clang" ]                                     || comps+=(--llvm)
  [ -d "$TOOL_DIR/libc64/lib" ]                                       || comps+=(--libc64)
  [ -d "$TOOL_DIR/libcrt64/lib" ]                                     || comps+=(--libcrt64)
  [ -x "$TOOL_DIR/verilator/bin/verilator" ]                          || comps+=(--verilator)
  [ -d "$POCL_PREFIX" ] || [ -d "$TOOL_DIR/pocl-prebuilt" ]           || comps+=(--pocl)
  if [ ${#comps[@]} -gt 0 ]; then
    echo "Installing prebuilt toolchain components: ${comps[*]}"
    ./ci/toolchain_install.sh "${comps[@]}"
  fi

  # third_party first and serially: ramulator's CMake step fetches spdlog, which the GDDR6 extension
  # in the same Makefile needs (a parallel top-level make can compile it before the fetch).
  make -s third_party
  # core only (simulators, kernel/runtime libraries); ci/blackbox.sh builds each test on demand.
  # (`make -s` would also prebuild every test under tests/, whose host code is -Werror and
  #  does not build cleanly with GCC >= 12, e.g. Ubuntu 24.04.)
  make -s -j"$JOBS" hardware software
  make install

  # smoke test: regression kernel on SimX
  ./ci/blackbox.sh --driver=simx --cores=4 --warps=16 --threads=32 --app=vecadd
  echo "Vortex build + install done: $VORTEX_INSTALL"
}

#-----------------------------------------------------------------------------#
# 2. PoCL (vortex_3.x) built from $PRJ/pocl against the Vortex 3.0 SDK
#    Flags follow vortex/docs/building_toolchain.md ("POCL for Vortex"): PoCL consumes Vortex through
#    pkg-config ($VORTEX_INSTALL/lib/pkgconfig) and is built ICD-only (libpocl.so + pocl.icd).
#-----------------------------------------------------------------------------#
build_pocl() {
  banner "PoCL ($(git -C "$PRJ/pocl" log -1 --format=%h))"
  [ -f "$VORTEX_INSTALL/lib/pkgconfig/vortex-runtime.pc" ] \
    || { echo "ERROR: $VORTEX_INSTALL is not installed, run './build.sh vortex' first"; exit 1; }

  # keep the prebuilt PoCL from the toolchain tarball aside (as in the CC'26 flow)
  if [ -d "$POCL_PREFIX" ] && [ ! -f "$POCL_PREFIX/.volt_source_build" ]; then
    rm -rf "$TOOL_DIR/pocl-prebuilt"
    mv "$POCL_PREFIX" "$TOOL_DIR/pocl-prebuilt"
  fi

  mkdir -p "$PRJ/pocl/build"
  cd "$PRJ/pocl/build"
  cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$POCL_PREFIX" \
    -DWITH_LLVM_CONFIG="$LLVM_PREFIX/bin/llvm-config" \
    -DVORTEX_PATH_64="$VORTEX_INSTALL" \
    -DENABLE_VORTEX=ON \
    -DENABLE_HOST_CPU_DEVICES=OFF \
    -DENABLE_SPIRV=ON \
    -DENABLE_LOADABLE_DRIVERS=OFF \
    -DENABLE_TESTS=OFF \
    -DKERNEL_CACHE_DEFAULT=OFF \
    -DENABLE_ICD=ON \
    -DPOCL_ICD_ABSOLUTE_PATH=OFF \
    -DINSTALL_OPENCL_HEADERS=ON \
    -DPOCL_DEBUG_MESSAGES=ON \
    ..
  make -j"$JOBS"
  make install

  # point the vendor .icd at the installed libpocl (what ci/toolchain_install.sh does for the prebuilt one)
  local libpocl
  libpocl=$(ls "$POCL_PREFIX"/lib/libpocl.so.*.* 2>/dev/null | head -1)
  mkdir -p "$POCL_PREFIX/etc/OpenCL/vendors"
  echo "$libpocl" > "$POCL_PREFIX/etc/OpenCL/vendors/pocl.icd"
  touch "$POCL_PREFIX/.volt_source_build"

  # smoke test: OpenCL vecadd on SimX through the freshly built PoCL
  cd "$VORTEX_BUILD"
  ./ci/blackbox.sh --driver=simx --cores=4 --warps=16 --threads=32 --app=opencl/vecadd
  echo "PoCL build + install done: $POCL_PREFIX"
}

#-----------------------------------------------------------------------------#
# 3. CuPBoP (vortex3.0)
#-----------------------------------------------------------------------------#
build_cupbop() {
  banner "CuPBoP ($(git -C "$CuPBoP_PATH" log -1 --format=%h))"
  cd "$CuPBoP_PATH"

  # CUDA headers used by the CuPBoP host runtime
  if [ ! -f runtime/threadPool/include/cuda_runtime.h ]; then
    [ -f cuda-header.tar.gz ] || wget "https://dl.dropboxusercontent.com/scl/fi/m9ap1tiybau4zk720t2z7/cuda-header.tar.gz?rlkey=zmdpst5l66t48ywrbtkj426nu&st=luao6zy7" -O cuda-header.tar.gz
    tar -xzf cuda-header.tar.gz
    cp -r include/* runtime/threadPool/include/
  fi
  # CUDA 12.1 toolkit (headers for clang's CUDA front end); no NVIDIA GPU or driver is needed
  if [ ! -f "$CUDA_PATH/include/cuda_runtime.h" ]; then
    [ -f cuda_12.1.1_530.30.02_linux.run ] || wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
    mkdir -p "$CUDA_PATH"
    sh cuda_12.1.1_530.30.02_linux.run --silent --toolkit --toolkitpath="$CUDA_PATH" --tmpdir="$CuPBoP_PATH"
  fi

  # translators + host runtime, compiled with the VX_CFG_* flags of the SimX configuration
  local xcfg
  xcfg=$(python3 "$VORTEX_HOME/ci/gen_config.py" --config="$VORTEX_HOME/VX_config.toml" --cflags="$VORTEX_CONFIGS -DVX_CFG_XLEN=64")
  rm -rf build && mkdir build && cd build
  cmake .. -DLLVM_CONFIG_PATH="$LLVM_CONFIG_PATH" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$xcfg"
  make -j"$JOBS" kernelTranslator hostTranslator vortexRuntime ThreadPool
  cd "$CuPBoP_PATH"

  # SimX build for CuPBoP ($VORTEX_PATH, configured with $VORTEX_CONFIGS: atomics + Zacas + L2)
  SLURM_CPUS_PER_TASK=$JOBS cupbop_v3_ensure_simx "$VORTEX_PATH" "$VORTEX_CONFIGS"

  # smoke test: CUDA vecadd on SimX
  make -C examples/vecadd clean > /dev/null
  make -C examples/vecadd ci SCHEDULE=2 LOCALMEM=1
  ./ci/check_correctness.sh vecadd 2 1
  echo "CuPBoP build done: $CuPBoP_PATH/build"
}

for step in "${STEPS[@]}"; do
  case $step in
    vortex|pocl|cupbop)
      "build_$step" 2>&1 | tee "$LOG_DIR/build_$step.log" ;;
    *) echo "unknown step: $step (expected: vortex pocl cupbop)"; exit 1 ;;
  esac
done

banner "DONE: ${STEPS[*]}"
