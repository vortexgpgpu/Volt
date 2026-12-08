# Volt Release Notes

## v1.2: Triton and PyTorch

Volt v1.2 adds **Triton** kernels and **PyTorch** programs as front ends. They reach Vortex through CuPBoP-Vortex, like CUDA:
1. Triton's own compiler emits LLVM IR, as it would for an NVIDIA GPU.
2. CuPBoP-Vortex translates that IR.
3. LLVM-Vortex generates the kernel.

Triton 3.9 and PyTorch 2.15 are the releases on PyPI, unmodified, and no NVIDIA GPU is needed.

- **Triton:** `@triton.jit` kernels, `triton.autotune`, `tl.dot` on the tensor core unit, and host tensor descriptors as DXA transfers.
- **PyTorch:** the device `vortex`, in eager mode and with `torch.compile` through stock Inductor. Matrix products run on libvxblas, a subset of the cuBLAS API.
- **The backend reads the Vortex build.** It takes the lanes, warps, cores, local memory and units from the build it runs on, and decides the settings that depend on them.
- **Docs:** [section 8](docs/8.Triton_PyTorch_vortex.md), the build step `triton`, and the test set `run_triton.sh` (37 cases).

### Components

| Submodule | v1.1 | v1.2 |
|---|---|---|
| `vortex` | `master` `50cb174` | `master` `01d0ac750` + 2 patches (`tests/vortex26_tutorial/patches/vortex`) |
| `pocl` | `vortex_3.x` `5e06f2f` | unchanged |
| `cupbop` | `vortex3.0` `d289d36` | `volt-v1.2` `17c2355`: Triton input |
| `triton` | - | new: [Triton_Vortex](https://github.com/cupbop/Triton_Vortex) `main` `28d2ce2`: Triton backend, PyTorch device, tests, libvxblas |
| `llvm` | `vortex_3.x` `ca6791f` | unchanged |
| toolchain | v3.0.1 | v3.0.1, pinned with `TOOLCHAIN_REV` (Vortex `01d0ac750` names v3.0.2) |

### Quick start

The requirements (packages, Python 3.11 or newer, disk, time) are in the [README](README.md#build-and-test-volt-v12-vortex-30).

```bash
git clone --recurse-submodules --branch v1.2 https://github.com/vortexgpgpu/Volt.git
cd Volt/tests/vortex26_tutorial
./build.sh            # LLVM, Vortex 3.0 + toolchain, PoCL, CuPBoP, Triton / PyTorch
./run_opencl.sh       # total=33 pass=33 fail=0
./run_cuda.sh         # total=24 pass=24 fail=0
./run_triton.sh       # total=37 pass=37 fail=0
./check_results.sh    # results, instruction and cycle counts against expected/
```

### Verified results (SimX)

| Suite | SimX configuration | Result |
|---|---|---|
| OpenCL, `run_opencl.sh` (33 apps) | 4 cores × 16 warps × 32 threads, L2 | 33/33 |
| CUDA, `run_cuda.sh` (24 apps, schedule 2) | 4 × 16 × 32, atomics, Zacas, L2 | 24/24 |
| Triton and PyTorch, `run_triton.sh` (37 cases, two of them negative controls that must report FAIL) | 2 × 16 × 32, TCU, DXA, TFU, 64 KB local memory (`set_env_triton.sh`) | 37/37 |

Tested on Ubuntu 22.04 (GCC 11.4) with the conda dependencies of `tests/vortex26_tutorial/README.md` §2 and Python 3.12:
- **From a fresh clone:** the commands above, run as written on a new clone of this branch, with an empty `ccache`.
- **Two LLVM builds:** `./build.sh` (LLVM built from the `llvm` submodule, default divergence level 8) and `./build.sh vortex pocl cupbop triton` (the prebuilt LLVM of the toolchain). Both give the same results and the same instruction and cycle counts.
- **Reference results:** `tests/vortex26_tutorial/expected/` holds them, and `check_results.sh` compares a run with them.

### LLVM

`llvm` stays at `ca6791f` (v1.1), the pairing validated above. The later `vortex_3.x` commits up to `a0df07abb` include fixes for loads through stack pointers taken as uniform, warp-gather registers clobbered under divergence, RV64 GPRG2 spills and duplicated joins. CuPBoP-Vortex already works around these cases, so the test set passes without them. They are left for a release that moves Vortex and LLVM together.

### Vortex patches

`build.sh vortex` applies both patches to the `vortex` submodule, once:
- `0001-simx-cache-replay-link-hold.patch`: a replay in the SimX L1 cache waits behind an in-flight request to the same word, as the RTL does (`replay_link_hold`). Without it, a load can read a stale value. This showed as `IPDOM stack is empty!` on some LayerNorm launches of schedule 1, and as a wrong FlashAttention result.
- `0002-link64-tls-align16.patch`: the TLS image and the per-hart TLS stride are 16-byte aligned in `link64.ld`.

### Other changes

- `set_env.sh`:
  - `TOOLCHAIN_REV=v3.0.1`.
  - On Ubuntu 22.04 hosts that have a GCC 12 runtime but only GCC 11 C++ headers, clang picks GCC 12 and the CUDA host compiles stop on `<cmath>`. `set_env.sh` now sets `EXTRA_CLANG_FLAGS=--gcc-install-dir=...` to the newest GCC with headers.
- `set_env_triton.sh`: the environment of the Triton flow (its SimX build, the Python environment, libvxblas, the CuPBoP options of the flow).
- `run_triton.sh`, `triton_cases.txt`: the Triton and PyTorch test set. Each case runs in its own directory, so cases run in parallel.
- `expected/`, `check_results.sh`: the reference results of this release and their check.
- Docs:
  - [section 8](docs/8.Triton_PyTorch_vortex.md) (new);
  - the overview and index list the Triton and PyTorch front ends;
  - `tests/vortex26_tutorial/README.md` has §6 (Triton and PyTorch), §7 (reference results) and three new troubleshooting items.
  - The README lists the requirements, and the clone commands name the `v1.2` branch.
- Vortex 3 only: the Vortex 2 build instructions and the CC'26 scripts (`tests/cc26_ae`, `tests/opencl`, `tests/cuda`) are removed from this branch. They stay in the `v1.0` tag.

---

## v1.1: Vortex 3.0 support (2026-10-31)

Volt v1.1 moves the whole toolchain to **release Vortex 3.0**:
- OpenCL through **PoCL 7.0**
- CUDA through **CuPBoP-Vortex for 3.0**
- **LLVM 20** with Volt's divergence optimization levels

It comes with a build-and-test flow ([`tests/vortex26_tutorial`](tests/vortex26_tutorial/README.md)) and updated tutorials (docs section 7), including a new tensor-core / wgmma / DXA tutorial.

The CC'26 artifact (Vortex 2.x, LLVM 18) stays available as **v1.0**: `git clone --recurse-submodules --branch v1.0 https://github.com/vortexgpgpu/Volt.git` and [`tests/cc26_ae`](https://github.com/vortexgpgpu/Volt/tree/v1.0/tests/cc26_ae).

### Components

| Submodule | v1.0 | v1.1 |
|---|---|---|
| `vortex` | `volt` `a4b6543` (Vortex 2.x) | `master` `50cb174` (**Vortex 3.0**, toolchain v3.0.1) |
| `pocl` | `volt` `f613f42` | `vortex_3.x` `5e06f2f` (**PoCL 7.0**) |
| `cupbop` | `master` `799891e` | `vortex3.0` `d289d36` |
| `llvm` | `volt` `bb85f7e` (LLVM 18) | `vortex_3.x` `ca6791f` (**LLVM 20.1.8** + Volt divergence levels) |

### Quick start

```bash
git clone --recurse-submodules https://github.com/vortexgpgpu/Volt.git
cd Volt/tests/vortex26_tutorial
./build.sh          # LLVM, Vortex 3.0 + toolchain, PoCL, CuPBoP
./run_opencl.sh     # total=33 pass=33 fail=0
./run_cuda.sh       # total=24 pass=24 fail=0
```

### Verified results (SimX, 4 cores × 16 warps × 32 threads, L2)

| Suite | Result |
|---|---|
| OpenCL, Vortex's default sweep (33 apps), divergence levels 1, 2, 3, 4, 8 (default), 9 | 33/33 at every level |
| CUDA, `run_cuda.sh` (24 apps, schedule 2) at the default level and at level 9 | 24/24 |
| Tutorial 7.1 (PoCL + CuPBoP built-ins), 7.2 (host APIs), 7.3 (shared-memory policies, 21 runs), 7.4 (tensor paths, 14 runs) | all pass (and 7.1/7.2 fail as documented without their patches) |

Tested on Ubuntu 24.04 (GCC 13) with the dependencies of `vortex/ci/install_dependencies.sh`. The reference platform of Vortex 3.0 is Ubuntu 22.04.

---

### LLVM (`vortexgpgpu/llvm` `vortex_3.x`)

v1.1 builds LLVM from the `llvm` submodule (`./build.sh llvm`). It is the Vortex 3.0 LLVM 20, plus the CC'26 divergence optimization levels, ported from the LLVM 18 `volt` branch:

- **`-vortex-branch-opt=<1..9>`**, or `VORTEX_DIVERGENCE_OPT_LEVEL` as in v1.0:
  - 1: basic
  - 2: + hardware always-uniform analysis
  - 3: + uniform annotations
  - 4: + function-argument analysis
  - 8: default, identical to the `vortex_3.x` pipeline without the option
  - 9: + reconstruction pass, experimental
- **Level 5 (zicond)** of the paper is now always on: Vortex 3.0 compiles every kernel with `+zicond`.
- **Changes vs. v1.0's LLVM 18 implementation**:
  - the command-line option is honored (v1.0 read only the environment variable);
  - the level is resolved once;
  - the target feature is `+xvortex`;
  - after reconstruction, switches are lowered again before the divergence passes, which `vortex_3.x` requires.
- **Reconstruction-pass fixes** (level 9):
  - PHIs of the original block were replaced by one predecessor's value even when other predecessors remained. This was a miscompile: srad and heartwall computed wrong results.
  - Uses outside the cloned chain are now repaired with `SSAUpdater`.
  - Chains next to loop headers are no longer cloned. Cloning them gave the loop a second entry, and CuPBoP hotspot hung.
- **Measured instruction effect** on the OpenCL suite: level 3 removes 1.4% of all dynamic instructions vs. levels 1-2 (sgemm −19%, pathfinder −7%). Details: [docs/6](docs/6.analysis_and_transform_passess.md).
- **Unchanged options**: `-vortex-branch-divergence` (0/1/2), `-vortex-kernel-scheduler`, and the new `-vortex-divergence-max-bbs` (default 100).

The prebuilt LLVM of the Vortex toolchain is the same LLVM without these levels. `./build.sh vortex pocl cupbop` uses it.

---

### OpenCL on Vortex 3.0: PoCL 7.0

**Ownership**
- External: `vortexgpgpu/pocl` @ `vortex_3.x` (device driver + built-in library), installed to `$TOOLDIR/pocl`.
- In the Vortex tree:
  - `tests/opencl`: the test applications (Rodinia ports included) and `common.mk`;
  - `ci/testcases/opencl.yaml`: the CI matrix;
  - `sw/kernel` → `libvortex2.a`: the device runtime kernels link against.

**Driver**
- `pocl-vortex.c`:
  - `pocl_device_ops` and device capabilities;
  - program build;
  - `pocl_vortex_run` (launch);
  - buffers and images;
  - the asynchronous worker.
- `vortex_utils.cc`:
  - `processKernels`: wraps each kernel to take one argument buffer, passes by-value structs inline, adds the `vortex-kernel` attribute and `vortex.uniform` metadata, and runs `verifyModule`;
  - `compile_vortex_program`: compiles the program into one multi-entry `.vxbin`.

**Async model**
- `submit` → ready list / command list. A per-device worker thread (`pocl_vortex_driver_thread`) runs `pocl_exec_command` off the caller's stack.
- Why: inline execution re-enters the buffer lock through `pocl_free_event_memobjs()` and self-deadlocks (seen on `opencl/copybuf`).

**Launch and memory model (Vortex 3.0 KMU)**
- Every OpenCL kernel is its own KMU entry point in the `.vxbin`, looked up by name. The launch is `vx_enqueue_launch` (grid = work-groups, block = local size).
- Work-item and group ids come from KMU CSRs. `work_dim` and `global_offset` come from the argument block (`__vx_kernel_setup`).
- `__local` arguments are aligned to `VX_LOCAL_ALIGN` = 128 B inside the per-CTA local memory (`VX_CSR_CTA_LMEM_ADDR`).
- When images use the fixed-function TEX unit, the TEX DCR writes and the launch go out as one `vx_enqueue_commands` batch.

**Config threading**
- `tests/opencl/common.mk` hands the device build to PoCL through `POCL_VORTEX_XLEN`, `POCL_VORTEX_CFLAGS`, `POCL_VORTEX_LDFLAGS` and `POCL_VORTEX_BINTOOL`.
- Volt's `run_opencl.sh` adds the divergence options there (`VX_BRANCH_OPT`, `VX_BRANCH_DIVERGENCE`).

**Device capabilities**

| `CL_DEVICE_*` | Vortex 3.0 |
|---|---|
| profile / version | `FULL_PROFILE`, OpenCL C 1.2 (PoCL 7.0 core) |
| `MAX_WORK_GROUP_SIZE` | `num_warps × num_threads` (one CTA on one core) |
| int64 | yes (software on rv32) |
| int32 atomics | advertised only with the A extension (`VX_ISA_EXT_A`), which is off in the default 3.0 configuration |
| images | software sampling; fixed-function 2-D fast path through TEX (`VX_ISA_EXT_TEX`) |
| fp64 / fp16 | not advertised (no double / half built-ins) |
| `MAX_MEM_ALLOC_SIZE` | max(global / 4, 128 MB) |
| `MAX_CONSTANT_BUFFER_SIZE` | 64 KB |

**Rules**
- **"True-GPU" rule**: a missing capability is added to Vortex, never emulated in PoCL.
- **Missing built-ins fail early**: the built-in `.bc` is not self-contained, so a missing built-in fails at link time. `verifyModule` is on, although PoCL itself disables it.
- **PoCL 7.0 builds its built-in library at `-O0`**: Vortex built-ins that need an instruction emit it with inline asm. The `inline` helpers of `vx_intrinsics.h` would stay unresolved ([tutorial 7.1](docs/7.1.tutorial_kernel_extension.md)).

**Build changes**
- PoCL reads Vortex through the installed SDK with `pkg-config` (`vortex-runtime.pc`), not through source-tree paths.
- It is built ICD-only: `libpocl.so` + `etc/OpenCL/vendors/pocl.icd`, used with the system `ocl-icd` loader and `OCL_ICD_VENDORS`.

**Results**: 33/33 on Vortex's default OpenCL sweep at every divergence level (see above).

---

### CUDA on Vortex 3.0: CuPBoP-Vortex `vortex3.0`

What v1.1 contains (CuPBoP `vortex3.0` `d289d36`):

**Release Vortex 3.0 + LLVM 20**
- CUDA → bitcode with two clang 20 invocations: `--cuda-device-only -nocudalib` and `--cuda-host-only`. No NVPTX back end is needed. Only the CUDA 12.1 headers are needed, not NVIDIA's libdevice.
- The kernel ELF is built in a Vortex 3.0 regression cell (`examples/v3_cell.mk`), with upstream start-up code, linker script and `libvortex.a`. The back end is chosen with `VORTEX_DRIVER` (default `simx`, the one tested for this release).
- **Device-runtime LTO** (`CUPBOP_LTO=1`, default): the runtime is llvm-linked into the kernel before `-O3`. The wrappers inline and fragment arrays stay in registers: 1.9× fewer cycles on a WMMA GEMM ([7.4](docs/7.4.tutorial_tensor_core.md)).
- **libdevice compatibility**: 291 `__nv_*` functions (f32/f64 math, rounding modes, conversions, bit operations) in `nv_libdevice_compat.cpp`, defined `weak` so that they inline.

**Vortex 3.0 configuration**
- The A extension is off by default in 3.0. CuPBoP builds SimX with:
  - `VX_CFG_EXT_A_ENABLE`;
  - `VX_CFG_EXT_ZACAS_ENABLE`, so that `atomicCAS` does not livelock on lr/sc;
  - `VX_CFG_L2_ENABLE`, so that cross-core atomics see one last-level cache.
- TCU and DXA are opt-in and use a second SimX build.

**Tensor and Hopper features on Vortex 3.0 hardware**
- **WMMA** `m16n16k16` f16 → f32 on the TCU through `vx_tensor.h`'s `wmma_context`.
- **`mma.sync`** `m16n8k{8,16}` f16/bf16 from lifted (CuLifter) or Triton IR, on the TCU or in software (`CUPBOP_MMA_LOWERING=auto|sw|tcu`).
- **`wgmma.mma_async`** `m64nNk16` f16/bf16 (sm_90a): shared-memory descriptors decoded, executed as TCU ops.
- **DXA tile copies** through `cudaDxaProgramDesc2D` + `__vx_dxa_issue_2d`, with the 3.0 `expect_tx` barrier protocol and optional double buffering.

**Other changes**
- **`cudaMemcpyToSymbol`**: the data is inlined into the launch argument block and copied by the generated `main()` before the kernel ([7.2](docs/7.2.tutorial_host_extension.md)). No temporary device buffer is used.
- **CI**: CuPBoP's GitHub CI runs a 77-entry matrix (examples × schedules × local-memory modes) on the v3.0 tool install.

**Known limitations in this version**
- The WMMA path lowers f16 only: `sgemm_tcu_bf16` stops in the translator. bf16 works on `mma.sync` and `wgmma`.
- The automatic `cp.async` → DXA rewrite is experimental: `examples/cp_async_test` emits DXA commands but does not produce the right result yet, and it is not in the CI.
- Schedule 0 (flat): CuPBoP's CI lists `wedford-cuda`, `score-cuda`, `jaccard-cuda` and `huffman` as known failures (`cupbop/ci/CI_Docs.md`).

**In development (CuPBoP `virt` branch, not part of v1.1)**
- **Launch**:
  - Vortex 3.0 KMU launch path (`kernel_main` + `vx_enqueue_launch`, ids from CSRs instead of TLS copies), which cuts the empty-kernel launch cost by 51-73%;
  - CTA barrier.
- **Scheduling**: core-mapping schedule (`SCHEDULE=1`, `CUPBOP_VIRT_WARPS`).
- **Synchronization**: named barriers, `bar.red`, `redux.sync`, mbarrier and bulk copies.
- **Tensor types**: tf32 / int8 / fp8 / f64 MMA types, `stmatrix`.
- **Toolchain and ABI**:
  - PIE host builds;
  - the Vortex kernel ABI with a static ABI check;
  - automatic relocation of large per-thread state for the fixed 8 KB per-thread stack;
  - raised LLVM limits for large kernels (`-vortex-divergence-max-bbs`, `-structurizecfg-max-bbs`).

---

### Tutorials (docs section 7)

All tutorials were rewritten for Vortex 3.0. Each one comes with a script in `tests/vortex26_tutorial/tutorials/` that applies its patch, rebuilds, runs and checks:

- **[7.1 Kernel function extension](docs/7.1.tutorial_kernel_extension.md)**: an OpenCL built-in `pocl_vx_shfl_up` (PoCL) and CUDA `__reduce_add_sync` (CuPBoP), both on Vortex shuffles. Fixes from v1.0:
  - the shuffle operands (`mask = -1` moved nothing);
  - PoCL 7.0's `-O0` built-in library;
  - the intrinsic's argument order;
  - the reduction itself (`vx_shfl_bfly`).
- **[7.2 Host function extension](docs/7.2.tutorial_host_extension.md)**: the 3.0 `cudaMemcpyToSymbol` path, and a new `cudaMemGetInfo` on `vx_mem_info`.
- **[7.3 Shared-memory lowering](docs/7.3.tutorial_shared_memory.md)**: `LOCALMEM=0/1` and a new size-aware policy `LOCALMEM=2`, compared on 7 applications.
- **[7.4 Tensor cores, wgmma and DXA](docs/7.4.tutorial_tensor_core.md)** (new): the CUDA → TCU / DXA lowering paths, an instruction classifier for Vortex extensions (`isa_count.py`), and measurements:
  - 64³ GEMM: WMMA 1.66× over SIMT;
  - DXA −25% for wgmma;
  - 128³: double-buffered DXA −16% vs. single-buffered.

docs 1-6 were updated for Vortex 3.0 (PoCL 7.0 driver, CuPBoP 3.0 flow, LLVM levels).

### Upgrading from v1.0

- **Environment**: use `tests/vortex26_tutorial/set_env.sh`. Vortex 3.0 has no `toolchain_env.sh`: `configure` writes the toolchain paths into the build directory.
- **Target feature**: `+vortex` → `+xvortex`.
- **Divergence level**: `VORTEX_DIVERGENCE_OPT_LEVEL` keeps working. Level 5 equals level 4 now, because `+zicond` is always on.
- **CuPBoP**: build and run examples with `make -C cupbop/examples/<app> ci SCHEDULE=<s> LOCALMEM=<l>` (the 3.0 flow of `examples/common.mk`), not the `kjrun_llvm18.sh` scripts of the 2.x flow.
- **OpenCL tests**: atomics tests need `CONFIGS=-DVX_CFG_EXT_A_ENABLE` on 3.0.

---

## v1.0: CC'26 artifact

Volt as evaluated in *Inside VOLT: Designing an Open-Source GPU Compiler (Tool)* (CC '26): Vortex 2.x, PoCL `volt`, CuPBoP `master`, LLVM 18 `volt`. See [`tests/cc26_ae`](https://github.com/vortexgpgpu/Volt/tree/v1.0/tests/cc26_ae) in the `v1.0` tag.
