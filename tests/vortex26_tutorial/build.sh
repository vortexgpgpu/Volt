#!/bin/bash
# Build the Vortex 3.0 tutorial toolchain: LLVM (vortex_3.x + Volt divergence optimizations),
# Vortex 3.0 (+ prebuilt toolchain v3.0.x), PoCL (vortex_3.x) and CuPBoP (vortex3.0).
#
#   ./build.sh                 # all steps: llvm vortex pocl cupbop triton
#   ./build.sh pocl cupbop     # only the given steps (in the given order)
#   ./build.sh vortex pocl cupbop   # skip the LLVM build: use the prebuilt LLVM of the Vortex toolchain
#                                   # (no -vortex-branch-opt; see README.md)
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
[ ${#STEPS[@]} -eq 0 ] && STEPS=(llvm vortex pocl cupbop triton)

banner() { printf '\n==================== %s ====================\n' "$*"; }

#-----------------------------------------------------------------------------#
# 0. LLVM from $PRJ/llvm (vortexgpgpu/llvm vortex_3.x + Volt's -vortex-branch-opt / reconstruction pass)
#    Configuration of vortex/docs/building_toolchain.md ("LLVM for Vortex"), plus SPIRV-LLVM-Translator
#    (llvm_release_200), which PoCL's SPIR-V path links. Installed to $LLVM_PREFIX ($TOOL_DIR/llvm-vortex);
#    a prebuilt LLVM already there is moved to $TOOL_DIR/llvm-vortex-prebuilt.
#-----------------------------------------------------------------------------#
build_llvm() {
  local src=$PRJ/llvm
  [ -f "$src/llvm/CMakeLists.txt" ] \
    || { echo "ERROR: $src is not checked out: git submodule update --init llvm"; exit 1; }
  banner "LLVM ($(git -C "$src" log -1 --format=%h))"

  if [ -d "$LLVM_PREFIX" ] && [ ! -f "$LLVM_PREFIX/.volt_source_build" ]; then
    rm -rf "$TOOL_DIR/llvm-vortex-prebuilt"
    mv "$LLVM_PREFIX" "$TOOL_DIR/llvm-vortex-prebuilt"
  fi

  mkdir -p "$src/build"
  cd "$src/build"
  cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$LLVM_PREFIX" \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_TARGETS_TO_BUILD="RISCV;X86" \
    -DBUILD_SHARED_LIBS=ON \
    -DLLVM_ABI_BREAKING_CHECKS=FORCE_OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_TESTS=OFF \
    ../llvm
  make -j"$JOBS"
  make install

  # SPIRV-LLVM-Translator (libLLVMSPIRVLib + llvm-spirv) into the same prefix
  local spv=$TOOL_DIR/src/SPIRV-LLVM-Translator
  if [ ! -d "$spv" ]; then
    mkdir -p "$TOOL_DIR/src"
    git clone --branch llvm_release_200 --depth 1 https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git "$spv"
  fi
  mkdir -p "$spv/build"
  cd "$spv/build"
  cmake -DCMAKE_BUILD_TYPE=Release -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" -DCMAKE_INSTALL_PREFIX="$LLVM_PREFIX" ..
  cmake --build . --target llvm-spirv -j"$JOBS"
  cmake --install .

  touch "$LLVM_PREFIX/.volt_source_build"
  "$LLVM_PREFIX/bin/llc" --help-hidden | grep -E -- "-vortex-branch-(opt|divergence)="
  echo "LLVM build + install done: $LLVM_PREFIX"
}

#-----------------------------------------------------------------------------#
# 1. Vortex 3.0
#-----------------------------------------------------------------------------#
build_vortex() {
  banner "Vortex 3.0 ($(git -C "$VORTEX_HOME" describe --tags --always))"
  # Vortex patches of this release (patches/vortex/*.patch, see README.md): applied once, skipped when already in the tree
  local p
  for p in "$SCRIPT_DIR"/patches/vortex/*.patch; do
    [ -f "$p" ] || continue
    if git -C "$VORTEX_HOME" apply --reverse --check "$p" 2>/dev/null; then
      echo "patch already applied: $(basename "$p")"
    else
      git -C "$VORTEX_HOME" apply "$p"
      echo "patch applied: $(basename "$p")"
    fi
  done
  mkdir -p "$VORTEX_BUILD"
  cd "$VORTEX_BUILD"
  ../configure --xlen=64 --tooldir="$TOOL_DIR" --prefix="$VORTEX_INSTALL"

  # Prebuilt toolchain (TOOLCHAIN_REV in vortex/VERSION): RISC-V GCC sysroot, libc/libcrt, Verilator,
  # a prebuilt PoCL (replaced by the PoCL built from $PRJ/pocl in step 2) and, only when the llvm step
  # was skipped, the prebuilt LLVM 20.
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

#-----------------------------------------------------------------------------#
# 4. Triton and PyTorch: the Triton backend, the PyTorch device and libvxblas of the triton submodule (triton/)
#    A SimX build with the configuration of this flow ($VORTEX_CONFIGS_TRITON, set_env_triton.sh), a Python virtual
#    environment with Triton, the CPU wheels of PyTorch and the two packages, and libvxblas for that build.
#-----------------------------------------------------------------------------#
build_triton() {
  source "$SCRIPT_DIR/set_env_triton.sh"
  banner "Triton / PyTorch (triton $(git -C "$TRITON_VORTEX_REPO" log -1 --format=%h), cupbop $(git -C "$CuPBoP_PATH" log -1 --format=%h))"
  [ -x "$CuPBoP_PATH/build/compilation/kernelTranslator" ] \
    || { echo "ERROR: CuPBoP is not built, run './build.sh cupbop' first"; exit 1; }

  # SimX build of the flow ($VORTEX_PATH_TRITON)
  SLURM_CPUS_PER_TASK=$JOBS cupbop_v3_ensure_simx "$VORTEX_PATH_TRITON" "$VORTEX_CONFIGS_TRITON"

  # Python: PyTorch 2.15 has wheels for Python 3.11 and newer
  local py=${PYTHON:-python3}
  "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || { echo "ERROR: $py is $("$py" -V 2>&1); PyTorch $TORCH_VERSION needs Python 3.11 or newer (PYTHON=python3.12 ./build.sh triton)"; exit 1; }
  [ -x "$TRITON_VENV/bin/python" ] || "$py" -m venv "$TRITON_VENV"
  "$TRITON_VENV/bin/pip" install -q --upgrade pip
  "$TRITON_VENV/bin/pip" install -q "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/cpu
  "$TRITON_VENV/bin/pip" install -q "triton==$TRITON_VERSION" "numpy==$NUMPY_VERSION"
  "$TRITON_VENV/bin/pip" install -q "$TRITON_VORTEX_REPO/triton-vortex" "$TRITON_VORTEX_REPO/torch-vortex"

  # libvxblas for this build (its kernel variants next to libvxblas.so)
  make -C "$TRITON_VORTEX_REPO/vxblas" -j"$JOBS" VORTEX_BUILD="$VORTEX_PATH_TRITON" VORTEX_HOME="$VORTEX_HOME" OUT="$VXBLAS_BUILD"

  # smoke test: one Triton kernel on SimX against its CPU reference
  local d=$LOG_DIR/smoke_triton
  rm -rf "$d" && mkdir -p "$d"
  ( cd "$d" && TRITON_CACHE_DIR=$d/triton_cache TRITON_VORTEX_BUILD_DIR=$d/vxbuild \
      "$TRITON_VENV/bin/python" "$TRITON_VORTEX_REPO/tests/triton/suite.py" vecadd n=4096 ) | tee "$d/out.log" | tail -1
  grep -q '"verdict": "PASS"' "$d/out.log" || { echo "ERROR: Triton smoke test failed ($d/out.log)"; exit 1; }
  echo "Triton / PyTorch build done: $TRITON_VENV, $VORTEX_PATH_TRITON, $VXBLAS_LIB"
}

for step in "${STEPS[@]}"; do
  case $step in
    llvm|vortex|pocl|cupbop|triton)
      "build_$step" 2>&1 | tee "$LOG_DIR/build_$step.log" ;;
    *) echo "unknown step: $step (expected: llvm vortex pocl cupbop triton)"; exit 1 ;;
  esac
done

banner "DONE: ${STEPS[*]}"
