# Environment for the Triton / PyTorch flow on Vortex 3.0 SimX: the Triton backend, the PyTorch device and libvxblas of the
# `triton` submodule ($PRJ/triton), with CuPBoP-Vortex ($PRJ/cupbop) as the code generator.
# Usage (from this directory):  source set_env_triton.sh
#
# Sources set_env.sh, then points VORTEX_PATH at the SimX build of this flow ($VORTEX_PATH_TRITON). Its configuration
# ($VORTEX_CONFIGS_TRITON) is 2 cores x 16 warps x 32 threads with atomics, Zacas and L2, the tensor core unit (TCU), the data
# transfer accelerator (DXA), one TFU lane (exp/log/rcp), 64 KB of local memory per core, dispatch and FPU queues of 8 and a
# 32-bank memory model. The CUDA examples keep their own build (set_env.sh: vortex/build64_cupbop).
# The Triton backend reads the hardware from the build itself (triton/triton-vortex/README.md, "Target profile").

_VX26T_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
source "$_VX26T_DIR/set_env.sh"

# ---------------------------------------------------------------- SimX build of this flow
export VORTEX_PATH_TRITON=$VORTEX_HOME/build64_triton
export VORTEX_CONFIGS_TRITON="-DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_L2_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=32 -DVX_CFG_PLATFORM_CLOCK_RATE=300 -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=900 -DVX_CFG_PLATFORM_MEMORY_LATENCY=26 -DVX_CFG_LMEM_LOG_SIZE=16 -DVX_CFG_EXT_TFU_ENABLE -DVX_CFG_NUM_TFU_LANES=1 -DVX_CFG_DISPATCH_QUEUE_SIZE=8 -DVX_CFG_FPU_QUEUE_SIZE=8"
export VORTEX_PATH=$VORTEX_PATH_TRITON
export VORTEX_CONFIGS="$VORTEX_CONFIGS_TRITON"
export VORTEX_PATH_TCU=$VORTEX_PATH VORTEX_CONFIGS_TCU="$VORTEX_CONFIGS" VORTEX_PATH_NT16=$VORTEX_PATH
export VORTEX_NUM_CORES=2 VORTEX_NUM_WARPS=16 VORTEX_NUM_THREADS=32
export VORTEX_VER=3 VORTEX_DRIVER=simx

# ---------------------------------------------------------------- Python (Triton, PyTorch CPU wheels, the two packages)
export TRITON_VERSION=3.9.0 TORCH_VERSION=2.15.0 NUMPY_VERSION=2.5.4
export TRITON_VENV=$TOOL_DIR/venv-triton

# ---------------------------------------------------------------- the triton submodule
export TRITON_VORTEX_REPO=$PRJ/triton

# ---------------------------------------------------------------- libvxblas (cuBLAS v2 subset) for this build
export VXBLAS_BUILD=$VORTEX_PATH_TRITON/vxblas
export VXBLAS_LIB=$VXBLAS_BUILD/libvxblas.so

# ---------------------------------------------------------------- options of the flow
# Schedule 2: one Triton warp on one hardware warp. The three CuPBoP options are the defaults of this flow: reuse the
# parameter buffer in every schedule, drop unused shared-memory reservations, and exp/log/rcp on the TFU.
export TRITON_VORTEX_SCHEDULE=2
export CUPBOP_PARAM_FORWARD=all CUPBOP_SMEM_RESERVE_DROP=1 CUPBOP_MUFU=1 PERF_CLASS=2
# Inductor compiles autotuning candidates in one process: under load, parallel precompilation can time out and drop candidates.
export TORCHINDUCTOR_COMPILE_THREADS=1

export LD_LIBRARY_PATH=$VORTEX_PATH/sw/runtime:$CuPBoP_PATH/build/runtime:$CuPBoP_PATH/build/runtime/threadPool${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if [ -f "$TRITON_VENV/bin/activate" ]; then
  source "$TRITON_VENV/bin/activate"
fi
unset _VX26T_DIR
