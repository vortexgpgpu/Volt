# Volt on Vortex 3.0 (Vortex Tutorial 2026)

This directory builds and tests the Volt front ends (PoCL for OpenCL, CuPBoP for CUDA) on **Vortex 3.0**.
For the original CC'26 artifact (Vortex 2.x, Volt LLVM 18), see [`tests/cc26_ae`](../cc26_ae/README.md) and the `v1.0` tag.

## 0. Versions

| Component | Repository | Branch | Commit |
|---|---|---|---|
| Vortex | `vortexgpgpu/vortex` | `master` (3.0) | `50cb17454` |
| PoCL | `vortexgpgpu/pocl` | `vortex_3.x` | `5e06f2f44` |
| CuPBoP | `cupbop/CuPBoP_Vortex` | `vortex3.0` | `d289d365f` |
| LLVM | `vortexgpgpu/llvm` | `vortex_3.x` | `a81a5957f` (prebuilt, LLVM 20.1.8, from Vortex toolchain `v3.0.1`) |

Changes from the CC'26 flow:
- **LLVM**: the flow uses the prebuilt LLVM 20 that `vortex/ci/toolchain_install.sh --llvm` installs. It is built from `vortexgpgpu/llvm` `vortex_3.x`. The `llvm` submodule (Volt LLVM 18, branch `volt`) is not built here.
- **No NVPTX back end is needed**: CuPBoP's Vortex 3.0 flow generates device bitcode with `clang --cuda-device-only`, which does not run NVPTX code generation. The prebuilt LLVM (targets `RISCV X86`) is enough.
- **PoCL** reads Vortex through its installed SDK (`vortex/build/install`) with `pkg-config`. It is built **ICD-only** (`libpocl.so` + `pocl.icd`), and host programs link the system `ocl-icd` loader. The build flags follow `vortex/docs/building_toolchain.md` ("POCL for Vortex"). `pocl/README.vortex` describes the older `ENABLE_ICD=OFF` / `-DVORTEX_PREFIX` build.
- **CuPBoP** uses its own SimX build (`vortex/build64_cupbop`), configured with `-DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_L2_ENABLE`. Vortex 3.0 turns atomics off by default, and the CUDA examples need them (see `cupbop/ci/CI_Docs.md`).
- **Divergence options**: Volt's `VORTEX_DIVERGENCE_OPT_LEVEL` / `-vortex-branch-opt` (levels 1–9) does not exist in LLVM `vortex_3.x`. The equivalent option is `-mllvm -vortex-branch-divergence={0,1,2}` (see [§6](#6-divergence-handling-llvm-vortex_3x)).

## 1. Clone Volt

```bash
git clone --recurse-submodules https://github.com/vortexgpgpu/Volt.git
cd Volt
git submodule update --init --recursive vortex pocl cupbop   # llvm is not needed for this flow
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
./build.sh                 # = ./build.sh vortex pocl cupbop
```

`set_env.sh` (sourced by every script) sets all paths from the location of this directory. It **ignores** `PRJ` / `TOOL_DIR` values already exported by your shell, so another Volt or Vortex checkout set up in `~/.bashrc` is never picked up. To use the tools from your own shell, run `source set_env.sh`.

| Step | What it does | Smoke test |
|---|---|---|
| `vortex` | `configure --xlen=64 --tooldir=$PRJ/tools --prefix=vortex/build/install`; installs prebuilt toolchain v3.0.x (riscv64 GCC, LLVM 20, libc64, libcrt64, Verilator, prebuilt PoCL) into `$PRJ/tools`; `make third_party` (serial), `make hardware software`, `make install` | `blackbox.sh --app=vecadd` |
| `pocl` | moves the prebuilt PoCL to `tools/pocl-prebuilt`; builds `pocl/` against `vortex/build/install` + LLVM 20; installs to `tools/pocl` | `blackbox.sh --app=opencl/vecadd` |
| `cupbop` | downloads the CUDA headers + CUDA 12.1 toolkit (headers only, no GPU needed); builds `kernelTranslator hostTranslator vortexRuntime ThreadPool`; builds the CuPBoP SimX in `vortex/build64_cupbop` | `examples/vecadd` + `ci/check_correctness.sh` |

You can run single steps, for example `./build.sh pocl cupbop`. Logs go to `logs/build_<step>.log`.

## 4. Test OpenCL (PoCL → Vortex 3.0)

```bash
./run_opencl.sh                         # 33 benchmarks from vortex/tests/opencl, 4C/16W/32T + L2
./run_opencl.sh vecadd sgemm bfs        # a subset
CORES=2 WARPS=8 THREADS=8 L2=0 ./run_opencl.sh vecadd
```

Expected output:
```
vecadd           PASS        2s
...
heartwall        PASS        3s

=== Summary (.../logs/opencl_<time>/results.csv)
total=33 pass=33 fail=0
```

Each benchmark runs through `vortex/build/ci/blackbox.sh --driver=simx`. Per-benchmark logs go to `logs/opencl_<time>/<name>.log`. The default set is Vortex's own default OpenCL sweep (`vortex/tests/opencl/Makefile`). That sweep excludes `transpose lbm copybuf`, the atomics tests (`histogram atomicreduce hybridsort`, which need `CONFIGS=-DVX_CFG_EXT_A_ENABLE`) and the `image_*` tests.

## 5. Test CUDA (CuPBoP → Vortex 3.0)

```bash
./run_cuda.sh                           # 24 examples, SCHEDULE=2 (1 CUDA thread : 1 HW thread), LOCALMEM=1
PAR=8 ./run_cuda.sh                     # 8 examples in parallel
SCHEDULE=0 ./run_cuda.sh vecadd saxpy   # FLAT scheduler, subset
```

Expected output:
```
=== Summary (.../logs/cuda_<time>/results.csv)
total=24 pass=24 fail=0
```

Each example runs `make -C cupbop/examples/<name> ci SCHEDULE=.. LOCALMEM=..` and is checked by `cupbop/ci/check_correctness.sh` (PASSED marker, golden file, or exact diff, depending on the example). The kernel ELF is built in a Vortex regression cell, `vortex/build64_cupbop/tests/regression/cupbop_<name>_s<S>_l<L>`.

The tensor examples (`sgemm_tcu*`, `sgemm_dxa`, `sgemm_wgmma*`) need a second SimX build with TCU + DXA. `set_env.sh` provides CuPBoP's helpers:
```bash
source set_env.sh
cupbop_v3_ensure_simx $VORTEX_PATH_TCU "$VORTEX_CONFIGS_TCU"
cupbop_v3_select_simx sgemm_tcu
make -C $CuPBoP_PATH/examples/sgemm_tcu ci SCHEDULE=2 LOCALMEM=1
```

## 6. Divergence handling (LLVM `vortex_3.x`)

| Option (LLVM `vortex_3.x`) | Values |
|---|---|
| `-vortex-branch-divergence` | `0` off · `1` (default) structurize only non-region divergent branches first · `2` structurize all divergent branches first |
| `-vortex-divergence-max-bbs` | skip the divergence pipeline for functions with more basic blocks than this (default 100) |
| `-vortex-kernel-scheduler` | `0` off · `1` on |

For OpenCL, `run_opencl.sh` passes the mode to PoCL's kernel compile (`VX_CFLAGS` → `POCL_VORTEX_CFLAGS`):
```bash
VX_BRANCH_DIVERGENCE=2 ./run_opencl.sh bfs
```
Measured on bfs: modes `1` and `2` PASS (520,269 instructions). Mode `0` produces wrong results (FAIL), because divergent branches are not handled.

## 7. Play with the Vortex configuration

```bash
source set_env.sh
cd $VORTEX_BUILD
./ci/blackbox.sh --driver=simx --cores=<#cores> --warps=<#warps> --threads=<#threads> --l2cache --app=opencl/<benchmark>
./ci/blackbox.sh --help
```

## 8. Troubleshooting

- **`-Werror` failures in `tests/opencl/*` host code with GCC ≥ 12** (`maybe-uninitialized`, `address`), e.g. bfs, blackscholes, dotproduct on Ubuntu 24.04: `run_opencl.sh` pre-builds each host program with these warnings relaxed. Do not export `CXXFLAGS` globally for this. It reaches the SimX runtime build too, which then fails with `-Werror=type-limits` (`processor.cpp`, `VX_CFG_L3_MEM_PORTS`) when `--l2cache` is set.
- **`spdlog/spdlog.h: No such file or directory`** during a parallel `make` of Vortex: build `make third_party` serially first (`build.sh` does this).
- **A CUDA kernel aborts on the first atomic, hangs in `atomicCAS`, or gets wrong counts across cores**: the CuPBoP SimX was built without A / Zacas / L2. Check `vortex/build64_cupbop/.cupbop_simx_configs`.
- **`[VXDRV] Warning: CP has not retired a command in 10s`**: SimX's poll warning on long kernels. It is not a failure.
