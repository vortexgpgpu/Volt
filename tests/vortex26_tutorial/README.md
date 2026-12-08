# Volt on Vortex 3.0 (Vortex Tutorial 2026)

This directory builds and tests the Volt front ends on **Vortex 3.0**: PoCL for OpenCL, CuPBoP for CUDA and, since Volt v1.2, Triton and PyTorch through CuPBoP, all with the Volt LLVM.
Release notes: [`RELEASE_NOTES.md`](../../RELEASE_NOTES.md) (Volt v1.2).
For the original CC'26 artifact (Vortex 2.x, Volt LLVM 18), see the `v1.0` tag and its [`tests/cc26_ae`](https://github.com/vortexgpgpu/Volt/tree/v1.0/tests/cc26_ae).

## 0. Versions

| Component | Repository | Branch | Commit |
|---|---|---|---|
| Vortex | `vortexgpgpu/vortex` | `master` (3.0) | `01d0ac750` + the two patches in [`patches/vortex`](patches/vortex) |
| PoCL | `vortexgpgpu/pocl` | `vortex_3.x` (PoCL 7.0) | `5e06f2f44` |
| CuPBoP | `cupbop/CuPBoP_Vortex` | `volt-v1.2` (CUDA and Triton input) | `17c2355` |
| Triton_Vortex | `cupbop/Triton_Vortex` | `main` (Triton backend, PyTorch device, libvxblas, tests) | `28d2ce2` |
| LLVM | `vortexgpgpu/llvm` | `vortex_3.x` (LLVM 20.1.8) | `ca6791f23` |
| Toolchain | `vortexgpgpu/vortex-toolchain-prebuilt` | `v3.0.1` (`TOOLCHAIN_REV` in `set_env.sh`) | RISC-V GCC sysroot, libc64, libcrt64, Verilator |
| Python (Triton flow) | PyPI | Triton 3.9.0, PyTorch 2.15.0 (CPU wheels), NumPy 2.5.4 | Python 3.11 or newer |

Changes from the CC'26 flow:
- **LLVM**:
  - It is built from the `llvm` submodule (`vortex_3.x` = the Vortex LLVM 20 plus Volt's `-vortex-branch-opt` divergence levels, see [§8](#8-divergence-optimization-levels)).
  - The prebuilt LLVM of the Vortex toolchain is the same LLVM without those levels. It can be used instead by skipping the `llvm` step.
  - No NVPTX back end is needed: CuPBoP's 3.0 flow uses `clang --cuda-device-only`, which does not run NVPTX code generation.
- **PoCL**:
  - It reads Vortex through the installed SDK (`vortex/build/install`) with `pkg-config`.
  - It is built **ICD-only** (`libpocl.so` + `pocl.icd`), and host programs link the system `ocl-icd` loader.
  - The flags follow `vortex/docs/building_toolchain.md` ("POCL for Vortex"). `pocl/README.vortex` describes the older `ENABLE_ICD=OFF` / `-DVORTEX_PREFIX` build.
- **CuPBoP**: it uses its own SimX build (`vortex/build64_cupbop`), configured with `-DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_L2_ENABLE`. Vortex 3.0 turns atomics off by default, and the CUDA examples need them (`cupbop/ci/CI_Docs.md`).

Changes in v1.2:
- **Triton and PyTorch**: the new `triton` build step and `run_triton.sh` ([§6](#6-test-triton-and-pytorch-cupbop--vortex-30)). The code is in the new `triton` submodule (`cupbop/Triton_Vortex`):
  - `triton/triton-vortex`, `triton/torch-vortex`, `triton/tests`: the Triton backend, the PyTorch device and their tests;
  - `triton/vxblas`: libvxblas, the subset of the cuBLAS API that PyTorch's matrix products use.
  - The Triton input of the translator is in the `cupbop` submodule, branch `volt-v1.2`.
- **Vortex**: `01d0ac750`, the commit the Triton/PyTorch flow is tested on, with two patches (`patches/vortex`, applied by `build.sh vortex`):
  - a replay in the SimX L1 cache waits behind an in-flight request to the same word, as in the RTL (without it, a load can read a stale value);
  - the TLS image and the per-hart TLS stride are 16-byte aligned in `link64.ld`.
- **Toolchain**: pinned to v3.0.1 (`TOOLCHAIN_REV` in `set_env.sh`); Vortex `01d0ac750` itself names v3.0.2.
- **Host C++ headers for clang**: on Ubuntu 22.04 hosts with a GCC 12 runtime but only GCC 11 headers, `set_env.sh` points clang at GCC 11 ([§11](#11-troubleshooting)).

## 1. Clone Volt

```bash
git clone --recurse-submodules --branch v1.2 https://github.com/vortexgpgpu/Volt.git
cd Volt
git submodule update --init --recursive    # only if the clone was made without --recurse-submodules
```

## 2. System dependencies

The reference platform for Vortex 3.0 is Ubuntu 22.04. The OpenCL and CUDA flows were also tested on Ubuntu 24.04 (GCC 13); see the notes below. The Triton/PyTorch flow was tested on Ubuntu 22.04 with the conda environment below.

```bash
cd vortex
sudo ./ci/install_dependencies.sh          # build-essential cmake ccache uuid-dev libpng-dev libboost-serialization-dev
                                           # opencl-headers ocl-icd-opencl-dev ...
sudo apt-get install -y libtinfo-dev zlib1g-dev libhwloc-dev   # CuPBoP / LLVM link
```

- **CMake:** use CMake 3.x. With CMake ≥ 4.0, Ramulator's bundled yaml-cpp fails to configure ("Compatibility with CMake < 3.5 has been removed").
- **Python:** the `triton` step needs Python 3.11 or newer with `venv` and network access to PyPI. Ubuntu 22.04 ships Python 3.10. Take Python 3.12 from conda (`python=3.12` in the environment below) and export `PYTHON` to it.

<details>
<summary>No sudo? (conda-based dependencies, as used for the verification below)</summary>

```bash
conda create -y -p $HOME/vx-deps -c conda-forge --override-channels \
  "cmake>=3.20,<4" make pkg-config libboost-devel libpng libuuid ocl-icd opencl-headers libhwloc ncurses zlib ccache \
  python=3.12                     # the Python of the Triton/PyTorch flow (./build.sh triton)
D=$HOME/vx-deps
export PYTHON=$D/bin/python3.12
export PATH=$PATH:$D/bin CPATH=$D/include LIBRARY_PATH=$D/lib LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$D/lib
export PKG_CONFIG_PATH=$D/lib/pkgconfig CMAKE_PREFIX_PATH=$D
export OCL_ICD_LIB_DIR=$D/lib     # where tests/opencl links/loads libOpenCL (default /usr/lib/x86_64-linux-gnu)
```
</details>

## 3. Build

```bash
cd tests/vortex26_tutorial
./build.sh                 # = ./build.sh llvm vortex pocl cupbop triton
```

`set_env.sh` (sourced by every script) sets all paths from the location of this directory. It **ignores** `PRJ` / `TOOL_DIR` values already exported by your shell, so another Volt or Vortex checkout set up in `~/.bashrc` is never picked up. To use the tools from your own shell, run `source set_env.sh`.

| Step | What it does | Check |
|---|---|---|
| `llvm` | builds `llvm/` (clang + lld, `RISCV;X86`, shared libs, the configuration of `vortex/docs/building_toolchain.md`) and SPIRV-LLVM-Translator `llvm_release_200`; installs to `tools/llvm-vortex` (a prebuilt LLVM there is moved to `tools/llvm-vortex-prebuilt`) | `llc --help-hidden` lists `-vortex-branch-opt` |
| `vortex` | `configure --xlen=64 --tooldir=$PRJ/tools --prefix=vortex/build/install`; installs the missing prebuilt toolchain parts (riscv64 GCC, libc64, libcrt64, Verilator, prebuilt PoCL; LLVM only if the `llvm` step was skipped); `make third_party` (serial), `make hardware software`, `make install` | `blackbox.sh --app=vecadd` |
| `pocl` | moves the prebuilt PoCL to `tools/pocl-prebuilt`; builds `pocl/` against `vortex/build/install` + `tools/llvm-vortex`; installs to `tools/pocl` | `blackbox.sh --app=opencl/vecadd` |
| `cupbop` | downloads the CUDA headers + CUDA 12.1 toolkit (headers only, no GPU needed); builds `kernelTranslator hostTranslator vortexRuntime ThreadPool`; builds the CuPBoP SimX in `vortex/build64_cupbop` | `examples/vecadd` + `ci/check_correctness.sh` |
| `triton` | builds the SimX of the Triton flow in `vortex/build64_triton` (`VORTEX_CONFIGS_TRITON`, `set_env_triton.sh`); creates `tools/venv-triton` with `PYTHON` (3.11 or newer) and installs PyTorch, Triton, NumPy and `triton/{triton-vortex,torch-vortex}`; builds libvxblas into `vortex/build64_triton/vxblas` | `triton/tests/triton/suite.py vecadd` |

- **Python:** export `PYTHON` first if `python3` is older than 3.11 (the conda block of step 2 does this).
- **Single steps:** you can run single steps, for example `./build.sh pocl cupbop`.
- **Patches:** the `vortex` step applies the patches in `patches/vortex` to the `vortex` submodule (once; a patched tree is left as it is).
- **Logs:** they go to `logs/build_<step>.log`.
- **Time:** from a fresh clone with an empty `ccache`, the whole build took 40 minutes on 32 cores:
  - `llvm`: 17 minutes;
  - `vortex`: 8;
  - `pocl`: 2;
  - `cupbop`: 10, with the 4 GB CUDA toolkit download;
  - `triton`: 3.
- **Disk:** the checkout and the build take 24 GB, and the conda environment of step 2 takes 0.6 GB.

## 4. Test OpenCL (PoCL → Vortex 3.0)

```bash
./run_opencl.sh                         # 33 benchmarks from vortex/tests/opencl, 4C/16W/32T + L2
./run_opencl.sh vecadd sgemm bfs        # a subset
CORES=2 WARPS=8 THREADS=8 L2=0 ./run_opencl.sh vecadd
VX_BRANCH_OPT=3 ./run_opencl.sh         # Volt divergence level, see §8
```

Expected output:
```
vecadd           PASS        2s  instrs=10752      cycles=4687
...
heartwall        PASS        3s  instrs=23243      cycles=13025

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

## 6. Test Triton and PyTorch (CuPBoP → Vortex 3.0)

```bash
PYTHON=python3.12 ./build.sh triton     # only if ./build.sh in step 3 skipped it
./run_triton.sh                         # 37 cases of triton_cases.txt
./run_triton.sh vecadd matmul128        # selected cases
PAR=16 ./run_triton.sh                  # 16 cases in parallel (default 8)
```

Expected output:
```
=== Summary (.../logs/triton_<time>/results.csv)
total=37 pass=37 fail=0
```

Each case runs one program of `triton/tests` and compares its result with a CPU reference. The programs cover Triton kernels (vector add, matmul with `tl.dot` on the tensor core unit, softmax, LayerNorm, FlashAttention), language coverage, host tensor descriptors on the DXA, two Triton tutorials and four `torch.compile` cases. Two cases are negative controls (`expect=FAIL`): they perturb the reference and must report FAIL. A case runs in its own directory (`logs/triton_<time>/<id>`: output, caches, kernel builds, an overlay of `vortex/build64_triton`), so cases run in parallel. To use the flow from your own shell or a notebook, run `source set_env_triton.sh`. See [docs section 8](../../docs/8.Triton_PyTorch_vortex.md) for examples, the components and what the backend reads from the Vortex build.

## 7. Check against the reference results

```bash
./check_results.sh                       # the newest logs/opencl_*, logs/cuda_* and logs/triton_* runs
./check_results.sh logs/triton_<time>    # one run
```

Output after the three default runs of steps 4 to 6 on a fresh clone (`torch_xfmr` can also match exactly):
```
opencl  opencl_<time>: results as in the reference 33/33; instrs same 30/30; cycles same 30/30
cuda    cuda_<time>: results as in the reference 24/24
triton  triton_<time>: results as in the reference 37/37; cycles same 21/22, within 2% 1 (torch_xfmr -0.04%)
```

- **What is compared:**
  - `expected/{opencl,cuda,triton}.csv` hold the results of this release with the default settings of `build.sh` and the run scripts.
  - The OpenCL and Triton files also hold the instruction and cycle counts. `dotproduct`, `kmeans` and `stencil` print none.
- **When the check fails:** a different PASS/FAIL (or Triton verdict) fails the check.
- **Count changes:**
  - SimX is deterministic: the same build gives the same counts.
  - The PyTorch cases (`torch_*`) can move by up to 2% between runs (`TOL=<percent>` changes the tolerance). They are listed as "within 2%".
  - Any other change is listed with its percentage. Runs with other settings (`CORES=`, `VX_BRANCH_OPT=`, `SCHEDULE=` ...) are expected to differ.

## 8. Divergence optimization levels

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

## 9. Tutorials (docs section 7)

Every tutorial has a script that applies its patch, rebuilds, runs and checks the examples:

| Tutorial | Script | What it adds / measures |
|---|---|---|
| [7.1 Kernel function extension](../../docs/7.1.tutorial_kernel_extension.md) | `tutorials/kernel_extension/run.sh [--baseline\|--revert]` | OpenCL `pocl_vx_shfl_up` (PoCL built-in) and CUDA `__reduce_add_sync` (CuPBoP built-in) |
| [7.2 Host function extension](../../docs/7.2.tutorial_host_extension.md) | `tutorials/host_extension/run.sh [--baseline\|--revert]` | `cudaMemcpyToSymbol` deferral; new `cudaMemGetInfo` |
| [7.3 Shared-memory lowering](../../docs/7.3.tutorial_shared_memory.md) | `tutorials/shared_memory/run.sh [--revert]` | `LOCALMEM=0/1` and a new size-aware policy `LOCALMEM=2` |
| [7.4 Tensor cores, wgmma, DXA](../../docs/7.4.tutorial_tensor_core.md) | `tutorials/tensor_core/run.sh [paths\|n64\|lto]` | WMMA / wgmma → TCU, DXA tile copies, LTO; SIMT vs TCU vs DXA cycles |

`--baseline` runs the examples without the patch, to see the failure the patch fixes. `--revert` restores `pocl/` / `cupbop/`. `tutorials/isa_count.py kernel.dump` counts the TCU / DXA / shuffle / vote instructions in a kernel binary.

## 10. Play with the Vortex configuration

```bash
source set_env.sh
cd $VORTEX_BUILD
./ci/blackbox.sh --driver=simx --cores=<#cores> --warps=<#warps> --threads=<#threads> --l2cache --app=opencl/<benchmark>
CONFIGS="-DVX_CFG_EXT_A_ENABLE" ./ci/blackbox.sh --driver=simx --app=opencl/histogram   # atomics are off by default in 3.0
./ci/blackbox.sh --help
```

## 11. Troubleshooting

- **`-Werror` failures in `tests/opencl/*` host code with GCC ≥ 12** (`maybe-uninitialized`, `address`), e.g. bfs, blackscholes, dotproduct on Ubuntu 24.04: `run_opencl.sh` pre-builds each host program with these warnings relaxed. Do not export `CXXFLAGS` globally for this. It reaches the SimX runtime build too, which then fails with `-Werror=type-limits` (`processor.cpp`, `VX_CFG_L3_MEM_PORTS`) when `--l2cache` is set.
- **`spdlog/spdlog.h: No such file or directory`** during a parallel `make` of Vortex: build `make third_party` serially first (`build.sh` does this).
- **A CUDA kernel aborts on the first atomic, hangs in `atomicCAS`, or gets wrong counts across cores**: the CuPBoP SimX was built without A / Zacas / L2. Check `vortex/build64_cupbop/.cupbop_simx_configs`.
- **`-vortex-branch-opt` is unknown / `VX_BRANCH_OPT` stops with "no -vortex-branch-opt"**: `tools/llvm-vortex` is the prebuilt LLVM. Run `./build.sh llvm` (and then `pocl cupbop`).
- **`[VXDRV] Warning: CP has not retired a command in 10s`**: SimX's poll warning on long kernels. It is not a failure.
- **`'cmath' file not found` / `Could not find standard C++ header` in a CUDA host compile** (Ubuntu 22.04): `/usr/lib/gcc/x86_64-linux-gnu/12` exists without the libstdc++ 12 headers, and clang picks GCC 12. `set_env.sh` detects this and sets `EXTRA_CLANG_FLAGS=--gcc-install-dir=...` to the newest GCC with headers; installing `libstdc++-12-dev` also fixes it.
- **`./build.sh triton` stops on the Python version**: PyTorch 2.15 needs Python 3.11 or newer. Give one with `PYTHON=python3.12` (on Ubuntu 22.04, from conda: add `python=3.12` to the conda environment of §2).
- **`torch.compile` on `vortex` fails in a process that sees an NVIDIA GPU**: run with `CUDA_VISIBLE_DEVICES=`.
