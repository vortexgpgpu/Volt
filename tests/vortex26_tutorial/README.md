# Volt on Vortex 3.0 (Vortex Tutorial 2026)

This directory builds and tests the Volt front ends on **Vortex 3.0**: PoCL for OpenCL and CuPBoP for CUDA, both with the Volt LLVM.
Release notes: [`RELEASE_NOTES.md`](../../RELEASE_NOTES.md) (Volt v1.1).
For the original CC'26 artifact (Vortex 2.x, Volt LLVM 18), see the `v1.0` tag and [`tests/cc26_ae`](../cc26_ae/README.md).

## 0. Versions

| Component | Repository | Branch | Commit |
|---|---|---|---|
| Vortex | `vortexgpgpu/vortex` | `master` (3.0) | `50cb17454` |
| PoCL | `vortexgpgpu/pocl` | `vortex_3.x` (PoCL 7.0) | `5e06f2f44` |
| CuPBoP | `cupbop/CuPBoP_Vortex` | `vortex3.0` | `d289d365f` |
| LLVM | `vortexgpgpu/llvm` | `vortex_3.x` (LLVM 20.1.8) | `ca6791f23` |
| Toolchain | `vortexgpgpu/vortex-toolchain-prebuilt` | `v3.0.1` | RISC-V GCC sysroot, libc64, libcrt64, Verilator |

Changes from the CC'26 flow:
- **LLVM**:
  - It is built from the `llvm` submodule (`vortex_3.x` = the Vortex LLVM 20 plus Volt's `-vortex-branch-opt` divergence levels, see [§6](#6-divergence-optimization-levels)).
  - The prebuilt LLVM of the Vortex toolchain is the same LLVM without those levels. It can be used instead by skipping the `llvm` step.
  - No NVPTX back end is needed: CuPBoP's 3.0 flow uses `clang --cuda-device-only`, which does not run NVPTX code generation.
- **PoCL**:
  - It reads Vortex through the installed SDK (`vortex/build/install`) with `pkg-config`.
  - It is built **ICD-only** (`libpocl.so` + `pocl.icd`), and host programs link the system `ocl-icd` loader.
  - The flags follow `vortex/docs/building_toolchain.md` ("POCL for Vortex"). `pocl/README.vortex` describes the older `ENABLE_ICD=OFF` / `-DVORTEX_PREFIX` build.
- **CuPBoP**: it uses its own SimX build (`vortex/build64_cupbop`), configured with `-DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_L2_ENABLE`. Vortex 3.0 turns atomics off by default, and the CUDA examples need them (`cupbop/ci/CI_Docs.md`).

## 1. Clone Volt

```bash
git clone --recurse-submodules https://github.com/vortexgpgpu/Volt.git
cd Volt
git submodule update --init --recursive    # vortex, pocl, cupbop, llvm
```

## 2. System dependencies

The reference platform for Vortex 3.0 is Ubuntu 22.04. Ubuntu 24.04 (GCC 13) was also tested; see the notes below.

```bash
cd vortex
sudo ./ci/install_dependencies.sh          # build-essential cmake ccache uuid-dev libpng-dev libboost-serialization-dev
                                           # opencl-headers ocl-icd-opencl-dev ...
sudo apt-get install -y libtinfo-dev zlib1g-dev libhwloc-dev   # CuPBoP / LLVM link
```

Use CMake 3.x. With CMake ≥ 4.0, Ramulator's bundled yaml-cpp fails to configure ("Compatibility with CMake < 3.5 has been removed").

<details>
<summary>No sudo? (conda-based dependencies, as used for the verification below)</summary>

```bash
conda create -y -p $HOME/vx-deps -c conda-forge --override-channels \
  "cmake>=3.20,<4" make pkg-config libboost-devel libpng libuuid ocl-icd opencl-headers libhwloc ncurses zlib ccache
D=$HOME/vx-deps
export PATH=$PATH:$D/bin CPATH=$D/include LIBRARY_PATH=$D/lib LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$D/lib
export PKG_CONFIG_PATH=$D/lib/pkgconfig CMAKE_PREFIX_PATH=$D
export OCL_ICD_LIB_DIR=$D/lib     # where tests/opencl links/loads libOpenCL (default /usr/lib/x86_64-linux-gnu)
```
</details>

## 3. Build

```bash
cd tests/vortex26_tutorial
./build.sh                 # = ./build.sh llvm vortex pocl cupbop
```

`set_env.sh` (sourced by every script) sets all paths from the location of this directory. It **ignores** `PRJ` / `TOOL_DIR` values already exported by your shell, so another Volt or Vortex checkout set up in `~/.bashrc` is never picked up. To use the tools from your own shell, run `source set_env.sh`.

| Step | What it does | Check |
|---|---|---|
| `llvm` | builds `llvm/` (clang + lld, `RISCV;X86`, shared libs, the configuration of `vortex/docs/building_toolchain.md`) and SPIRV-LLVM-Translator `llvm_release_200`; installs to `tools/llvm-vortex` (a prebuilt LLVM there is moved to `tools/llvm-vortex-prebuilt`) | `llc --help-hidden` lists `-vortex-branch-opt` |
| `vortex` | `configure --xlen=64 --tooldir=$PRJ/tools --prefix=vortex/build/install`; installs the missing prebuilt toolchain parts (riscv64 GCC, libc64, libcrt64, Verilator, prebuilt PoCL; LLVM only if the `llvm` step was skipped); `make third_party` (serial), `make hardware software`, `make install` | `blackbox.sh --app=vecadd` |
| `pocl` | moves the prebuilt PoCL to `tools/pocl-prebuilt`; builds `pocl/` against `vortex/build/install` + `tools/llvm-vortex`; installs to `tools/pocl` | `blackbox.sh --app=opencl/vecadd` |
| `cupbop` | downloads the CUDA headers + CUDA 12.1 toolkit (headers only, no GPU needed); builds `kernelTranslator hostTranslator vortexRuntime ThreadPool`; builds the CuPBoP SimX in `vortex/build64_cupbop` | `examples/vecadd` + `ci/check_correctness.sh` |

You can run single steps, for example `./build.sh pocl cupbop`. Logs go to `logs/build_<step>.log`. On a 128-core machine the `llvm` step took about 15 minutes. The other steps take a few minutes each (much less with a warm `ccache`), plus the 4 GB CUDA toolkit download.

## 4. Test OpenCL (PoCL → Vortex 3.0)

```bash
./run_opencl.sh                         # 33 benchmarks from vortex/tests/opencl, 4C/16W/32T + L2
./run_opencl.sh vecadd sgemm bfs        # a subset
CORES=2 WARPS=8 THREADS=8 L2=0 ./run_opencl.sh vecadd
VX_BRANCH_OPT=3 ./run_opencl.sh         # Volt divergence level, see §6
```

Expected output:
```
vecadd           PASS        2s  instrs=10752      cycles=5730
...
heartwall        PASS        3s  instrs=23243      cycles=15691

=== Summary (.../logs/opencl_<time>/results.csv)
total=33 pass=33 fail=0
```

Each benchmark runs through `vortex/build/ci/blackbox.sh --driver=simx`. Results (`test,result,seconds,instrs,cycles`) and per-benchmark logs go to `logs/opencl_<time>/`. The default set is Vortex's own default OpenCL sweep (`vortex/tests/opencl/Makefile`). That sweep excludes `transpose lbm copybuf`, the atomics tests (`histogram atomicreduce hybridsort`, which need `CONFIGS=-DVX_CFG_EXT_A_ENABLE`) and the `image_*` tests.

## 5. Test CUDA (CuPBoP → Vortex 3.0)

```bash
./run_cuda.sh                           # 24 examples, SCHEDULE=2 (1 CUDA thread : 1 HW thread), LOCALMEM=1
PAR=8 ./run_cuda.sh                     # 8 examples in parallel
SCHEDULE=0 ./run_cuda.sh vecadd saxpy   # flat scheduler, subset
VORTEX_DIVERGENCE_OPT_LEVEL=9 ./run_cuda.sh
```

Expected output:
```
=== Summary (.../logs/cuda_<time>/results.csv)
total=24 pass=24 fail=0
```

Each example runs `make -C cupbop/examples/<name> ci SCHEDULE=.. LOCALMEM=..` and is checked by `cupbop/ci/check_correctness.sh` (PASSED marker, golden file, or exact diff, depending on the example). The kernel ELF is built in a Vortex regression cell, `vortex/build64_cupbop/tests/regression/cupbop_<name>_s<S>_l<L>`. Tensor-core, wgmma and DXA examples: see [tutorial 7.4](../../docs/7.4.tutorial_tensor_core.md).

## 6. Divergence optimization levels

The `llvm` submodule (`vortex_3.x`) carries Volt's divergence optimization levels, ported from the CC'26 LLVM 18 (`volt` branch):

| Option | Values |
|---|---|
| `-vortex-branch-opt` (or env `VORTEX_DIVERGENCE_OPT_LEVEL`) | `1` basic, `2` + hardware always-uniform analysis, `3` + uniform annotations, `4` + function-argument analysis, `8` default, `9` + reconstruction pass (experimental) |
| `-vortex-branch-divergence` | `0` off · `1` (default) structurize only non-region divergent branches first · `2` structurize all divergent branches first |
| `-vortex-divergence-max-bbs` | skip the divergence pipeline for functions with more basic blocks than this (default 100) |

- **OpenCL:** `run_opencl.sh` passes the options to PoCL's kernel compile (`VX_CFLAGS` → `POCL_VORTEX_CFLAGS`): `VX_BRANCH_OPT=<n>`, `VX_BRANCH_DIVERGENCE=<n>`.
- **CUDA (and OpenCL):** the environment variable `VORTEX_DIVERGENCE_OPT_LEVEL` reaches every kernel compile.

Verified results (OpenCL 33 apps / CUDA 24 apps, all checked):

| level | 1 | 2 | 3 | 4 | 8 (default) | 9 |
|---|---|---|---|---|---|---|
| OpenCL | 33/33 | 33/33 | 33/33 | 33/33 | 33/33 | 33/33 |
| CUDA | | | | | 24/24 | 24/24 |

Details and measurements: [docs/6](../../docs/6.analysis_and_transform_passess.md). With `-vortex-branch-divergence=0`, divergent kernels compute wrong results (bfs fails), as expected.

## 7. Tutorials (docs section 7)

Every tutorial has a script that applies its patch, rebuilds, runs and checks the examples:

| Tutorial | Script | What it adds / measures |
|---|---|---|
| [7.1 Kernel function extension](../../docs/7.1.tutorial_kernel_extension.md) | `tutorials/kernel_extension/run.sh [--baseline\|--revert]` | OpenCL `pocl_vx_shfl_up` (PoCL built-in) and CUDA `__reduce_add_sync` (CuPBoP built-in) |
| [7.2 Host function extension](../../docs/7.2.tutorial_host_extension.md) | `tutorials/host_extension/run.sh [--baseline\|--revert]` | `cudaMemcpyToSymbol` deferral; new `cudaMemGetInfo` |
| [7.3 Shared-memory lowering](../../docs/7.3.tutorial_shared_memory.md) | `tutorials/shared_memory/run.sh [--revert]` | `LOCALMEM=0/1` and a new size-aware policy `LOCALMEM=2` |
| [7.4 Tensor cores, wgmma, DXA](../../docs/7.4.tutorial_tensor_core.md) | `tutorials/tensor_core/run.sh [paths\|n64\|lto]` | WMMA / wgmma → TCU, DXA tile copies, LTO; SIMT vs TCU vs DXA cycles |

`--baseline` runs the examples without the patch, to see the failure the patch fixes. `--revert` restores `pocl/` / `cupbop/`. `tutorials/isa_count.py kernel.dump` counts the TCU / DXA / shuffle / vote instructions in a kernel binary.

## 8. Play with the Vortex configuration

```bash
source set_env.sh
cd $VORTEX_BUILD
./ci/blackbox.sh --driver=simx --cores=<#cores> --warps=<#warps> --threads=<#threads> --l2cache --app=opencl/<benchmark>
CONFIGS="-DVX_CFG_EXT_A_ENABLE" ./ci/blackbox.sh --driver=simx --app=opencl/histogram   # atomics are off by default in 3.0
./ci/blackbox.sh --help
```

## 9. Troubleshooting

- **`-Werror` failures in `tests/opencl/*` host code with GCC ≥ 12** (`maybe-uninitialized`, `address`), e.g. bfs, blackscholes, dotproduct on Ubuntu 24.04: `run_opencl.sh` pre-builds each host program with these warnings relaxed. Do not export `CXXFLAGS` globally for this. It reaches the SimX runtime build too, which then fails with `-Werror=type-limits` (`processor.cpp`, `VX_CFG_L3_MEM_PORTS`) when `--l2cache` is set.
- **`spdlog/spdlog.h: No such file or directory`** during a parallel `make` of Vortex: build `make third_party` serially first (`build.sh` does this).
- **A CUDA kernel aborts on the first atomic, hangs in `atomicCAS`, or gets wrong counts across cores**: the CuPBoP SimX was built without A / Zacas / L2. Check `vortex/build64_cupbop/.cupbop_simx_configs`.
- **`-vortex-branch-opt` is unknown / `VX_BRANCH_OPT` stops with "no -vortex-branch-opt"**: `tools/llvm-vortex` is the prebuilt LLVM. Run `./build.sh llvm` (and then `pocl cupbop`).
- **`[VXDRV] Warning: CP has not retired a command in 10s`**: SimX's poll warning on long kernels. It is not a failure.
