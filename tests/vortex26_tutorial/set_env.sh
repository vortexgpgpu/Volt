# Environment for the Vortex 3.0 tutorial flow (Vortex 3.0 + PoCL vortex_3.x + CuPBoP vortex3.0).
# Usage (from this directory):  source set_env.sh
#
# Layout
#   $PRJ                  Volt repository root
#   $TOOL_DIR             prebuilt Vortex toolchain v3.0.x (llvm-vortex = clang 20, riscv64-gnu-toolchain,
#                         libc64, libcrt64, verilator) + PoCL built from $PRJ/pocl
#   $VORTEX_BUILD         Vortex build dir used for the OpenCL flow (default SimX config)
#   $VORTEX_INSTALL       Vortex 3.0 SDK (`make install`), consumed by PoCL through pkg-config
#   $CUPBOP_VX_BUILD      Vortex build dir used by CuPBoP (SimX built with atomics + Zacas + L2, see below)

_VX26_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
# PRJ / TOOL_DIR are always derived from this file's location; values already exported by the shell
# (e.g. from another Vortex/Volt checkout in ~/.bashrc) are deliberately ignored.
export PRJ="$(cd "$_VX26_DIR/../.." && pwd)"
export TOOL_DIR="$PRJ/tools"
export TOOLDIR=$TOOL_DIR
# Prebuilt toolchain revision for ci/toolchain_install.sh. Vortex 01d0ac750 asks for v3.0.2 in VERSION; this flow and its
# Triton/PyTorch results use v3.0.1 (llvm-vortex = clang 20). Already-installed components are not downloaded again.
export TOOLCHAIN_REV=${TOOLCHAIN_REV:-v3.0.1}

# ---------------------------------------------------------------- Vortex 3.0
export VORTEX_HOME=$PRJ/vortex
export VORTEX_ARCHITECTURE=64
export VORTEX_BUILD=$VORTEX_HOME/build
export VORTEX_INSTALL=$VORTEX_BUILD/install
export PKG_CONFIG_PATH=$VORTEX_INSTALL/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}

# ---------------------------------------------------------------- LLVM (prebuilt, clang 20)
# Vortex 3.0 ships its own LLVM 20 (`ci/toolchain_install.sh --llvm`). PoCL vortex_3.x and
# CuPBoP vortex3.0 are both built and tested against it, so the Volt LLVM 18 submodule
# ($PRJ/llvm) is not used in this flow.
export LLVM_PREFIX=$TOOL_DIR/llvm-vortex
export LLVM_VORTEX=$LLVM_PREFIX
export LLVM_POCL=$LLVM_PREFIX
export LLVM_CONFIG_PATH=$LLVM_PREFIX/bin/llvm-config

# ---------------------------------------------------------------- PoCL (built from $PRJ/pocl)
export POCL_PREFIX=$TOOL_DIR/pocl
export POCL_PATH=$POCL_PREFIX
export POCL_ROOT=$POCL_PREFIX

# ---------------------------------------------------------------- CuPBoP
# CuPBoP's own Vortex 3.0 environment (cupbop/ci/rg-ci-setup-v3.sh) is sourced below with
# every path pointed into this repository. It exports VORTEX_PATH (= the CuPBoP SimX build dir),
# VORTEX_CONFIGS and the helpers cupbop_v3_ensure_simx / cupbop_v3_select_simx.
#
# VORTEX_CONFIGS defaults to 4 cores x 16 warps x 32 threads with the A, Zacas and L2 options:
# Vortex 3.0 builds without atomics by default and the CUDA examples need them (see
# cupbop/ci/CI_Docs.md, "Vortex 3.0 configuration").
export CuPBoP_PATH=$PRJ/cupbop
export CUDA_PATH=$CuPBoP_PATH/cuda-12.1
export VORTEX_PATH=$VORTEX_HOME/build64_cupbop
export VORTEX_PATH_TCU=$VORTEX_HOME/build64_cupbop_tcu
export CUPBOP_VX_BUILD=$VORTEX_PATH
export CUPBOP_VX_BUILD_TCU=$VORTEX_PATH_TCU

if [ -f "$CuPBoP_PATH/ci/rg-ci-setup-v3.sh" ]; then
  _vx26_saved_umask=$(umask)
  source "$CuPBoP_PATH/ci/rg-ci-setup-v3.sh"
  umask "$_vx26_saved_umask"   # rg-ci-setup-v3.sh sets umask 002 for the shared CI tree
else
  echo "WARN: $CuPBoP_PATH/ci/rg-ci-setup-v3.sh not found (is the cupbop submodule checked out?)" >&2
fi

# ---------------------------------------------------------------- host C++ headers for clang
# CuPBoP's examples compile the CUDA host code with clang (examples/common.mk). On Ubuntu 22.04, /usr/lib/gcc/x86_64-linux-gnu/12
# can exist (libgcc-12) without the libstdc++ 12 headers; clang then picks GCC 12 and stops on <cmath>. Point it at the newest
# GCC whose C++ headers are installed. EXTRA_CLANG_FLAGS set by the user is kept.
if [ -z "${EXTRA_CLANG_FLAGS:-}" ] && [ -d /usr/lib/gcc/x86_64-linux-gnu ]; then
  _vx26_gcc=$(ls /usr/lib/gcc/x86_64-linux-gnu | sort -V | tail -1)
  if [ -n "$_vx26_gcc" ] && [ ! -d "/usr/include/c++/$_vx26_gcc" ]; then
    for _vx26_v in $(ls /usr/lib/gcc/x86_64-linux-gnu | sort -Vr); do
      if [ -d "/usr/include/c++/$_vx26_v" ]; then
        export EXTRA_CLANG_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/$_vx26_v"
        break
      fi
    done
  fi
  unset _vx26_gcc _vx26_v
fi

# ---------------------------------------------------------------- PATH / libraries
export PATH=$LLVM_PREFIX/bin:$TOOL_DIR/verilator/bin:$PATH
export LD_LIBRARY_PATH=$LLVM_PREFIX/lib:$POCL_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

unset _VX26_DIR _vx26_saved_umask
