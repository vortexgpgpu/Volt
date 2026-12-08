# Vortex-Optimized Light-weight Toolchain (VOLT)
VOLT is an end-to-end, open-source compiler framework for the Vortex open-source GPU and its variants.
- **Front ends:** it compiles CUDA, OpenCL and, since v1.2, Triton kernels and PyTorch programs. It does this by extending two open-source projects, PoCL and CuPBoP.
- **Middle end:** VOLT extends LLVM to enable SIMT-aware IR-level optimizations for portability across GPU variants.
- **Back end:** it augments LLVM-RISC-V to provide full support for the Vortex ISA.

<img src="docs/framework.png" alt="Volt Overview" width="400"/>

The figure shows an overview of VOLT, with the modules extended or introduced by VOLT highlighted in blue. CUDA and OpenCL programs enter at the top as kernel and host code. The front-end compiler (PoCL-Vortex for OpenCL, CuPBoP-Vortex for CUDA) turns them into LLVM IR with thread-scheduling code and links the host side to the Vortex runtime. LLVM-Vortex then manages divergence and generates Vortex code.

## Triton and PyTorch (new in v1.2)

<img src="docs/triton_pytorch.png" alt="Triton and PyTorch in Volt" width="400"/>

Triton kernels and PyTorch programs reach Vortex through the same CuPBoP-Vortex front end as CUDA. Triton and PyTorch are not forked: both are the releases on PyPI. In the figure:
- white: Triton and PyTorch as released;
- orange: the parts v1.2 adds;
- blue and green: the CuPBoP-Vortex and LLVM-Vortex parts of the overview above.

- **Triton kernels:**
  1. Triton's own compiler emits LLVM IR, as it would for an NVIDIA GPU.
  2. The Triton backend `triton-vortex` adapts that IR to the Vortex build it targets (warp width, LLVM 20).
  3. CuPBoP-Vortex translates the IR, as it translates CUDA. It lowers NVIDIA's inline PTX and intrinsics, puts `tl.dot` on the tensor core unit and generates the thread scheduling.
  4. LLVM-Vortex generates the kernel.
- **PyTorch programs:** the device `torch-vortex` keeps tensors in Vortex memory and runs `torch.compile` through stock Inductor. Inductor writes Triton kernels, which take the path above. Eager operators are compiled the same way on their first call.
- **Matrix products:** they go to libvxblas, a cuBLAS v2 subset with SIMT and tensor-core kernels. CUDA programs that call cuBLAS can link it too.
- **The Vortex build:** the backend reads the build it runs on (lanes, warps, cores, local memory, units) and decides the settings that depend on it. One compiler therefore serves differently configured Vortex builds.

The Triton backend, the PyTorch device, libvxblas and their tests are in the `triton` submodule ([Triton_Vortex](https://github.com/cupbop/Triton_Vortex)); the Triton input of the translator is in the `cupbop` submodule. Docs [section 8](docs/8.Triton_PyTorch_vortex.md) has the components, examples, the test set and the limits.

## Build and Test (Volt v1.2, Vortex 3.0)

Volt v1.2 targets **Vortex 3.0** ([release notes](RELEASE_NOTES.md)):

| Submodule | Branch | Commit |
|---|---|---|
| `vortex` | `master` (Vortex 3.0) | `01d0ac750` + 2 patches applied by `build.sh` |
| `pocl` | `vortex_3.x` (PoCL 7.0) | `5e06f2f44` |
| `cupbop` | `volt-v1.2` (CUDA and Triton input) | `17c2355` |
| `triton` | `main` (Triton backend, PyTorch device, libvxblas, tests) | `28d2ce2` |
| `llvm` | `vortex_3.x` (LLVM 20.1.8 + Volt divergence levels `-vortex-branch-opt`) | `ca6791f23` |

Everything runs on SimX, the cycle-level simulator of Vortex: OpenCL through PoCL; CUDA, Triton and PyTorch through CuPBoP. No GPU is needed.

### Requirements

- **System:** Linux x86-64. The reference platform is Ubuntu 22.04.
- **Packages:**
  - the packages of `vortex/ci/install_dependencies.sh`, plus `libtinfo-dev zlib1g-dev libhwloc-dev`;
  - CMake 3.x (not 4.x);
  - Python 3.11 or newer for Triton and PyTorch (Ubuntu 22.04 ships 3.10).

  Without sudo, one conda environment provides all of them. Both ways are in [step 2 of the tutorial README](tests/vortex26_tutorial/README.md#2-system-dependencies).
- **Disk and network:** about 25 GB of disk. The build needs network access: it downloads the prebuilt Vortex toolchain, the CUDA 12.1 toolkit (4 GB, of which only the headers are used) and the PyTorch, Triton and NumPy wheels.
- **Time:** on 32 cores:
  - about 10 minutes to clone (most of it is the LLVM history);
  - 40 minutes to build;
  - 16 minutes for the three test sets.

### Reproduce

```bash
git clone --recurse-submodules --branch v1.2 https://github.com/vortexgpgpu/Volt.git
cd Volt/tests/vortex26_tutorial
# install the dependencies (tutorial README step 2); if python3 is older than 3.11: export PYTHON=<python 3.11 or newer>
./build.sh            # llvm vortex pocl cupbop triton; logs in logs/build_<step>.log
./run_opencl.sh       # 33 OpenCL benchmarks          -> total=33 pass=33 fail=0
./run_cuda.sh         # 24 CUDA examples              -> total=24 pass=24 fail=0
./run_triton.sh       # 37 Triton and PyTorch cases   -> total=37 pass=37 fail=0
./check_results.sh    # compare the three runs with the reference results
```

Output of `check_results.sh` on a fresh clone (`torch_xfmr` can also match exactly):
```
opencl  opencl_<time>: results as in the reference 33/33; instrs same 30/30; cycles same 30/30
cuda    cuda_<time>: results as in the reference 24/24
triton  triton_<time>: results as in the reference 37/37; cycles same 21/22, within 2% 1 (torch_xfmr -0.04%)
```

- **The reference:** `tests/vortex26_tutorial/expected/` holds the results and the instruction and cycle counts of this release.
  - SimX is deterministic: the same build gives the same counts.
  - The PyTorch cases (`torch_*`) can move by up to 2% between runs. `check_results.sh` accepts that and lists any other change.
- **Outputs:** each test set writes `logs/<set>_<time>/results.csv` and one log per test.

- [tests/vortex26_tutorial/README.md](tests/vortex26_tutorial/README.md): dependencies, single build steps, options, the Triton/PyTorch flow (step 6) and the divergence levels (`VX_BRANCH_OPT` / `VORTEX_DIVERGENCE_OPT_LEVEL`).
- [Documentation](docs/0.index.md):
  - section 8 covers Triton and PyTorch;
  - section 7 has the tutorials (kernel and host function extension, shared-memory lowering, tensor core / wgmma / DXA), with runnable scripts in `tests/vortex26_tutorial/tutorials`.

> **Volt v1.1 (Vortex 3.0 tutorial 2026, without Triton/PyTorch):** use the `v1.1` tag.

> **CC'26 artifact (Vortex 2.x, Volt LLVM 18):** use the `v1.0` tag (`git clone --recurse-submodules --branch v1.0 https://github.com/vortexgpgpu/Volt.git`) and follow [tests/cc26_ae/README.md](tests/cc26_ae/README.md). The "Build Toolchain (Vortex v2)" section below describes that version.

## Citation and Presentation Materials
### Vortex Tutorials
- https://vortex.cc.gatech.edu/
- https://github.com/vortexgpgpu/vortex_tutorials/tree/main

### VOLT paper ([link](https://dl.acm.org/doi/10.1145/3771775.3786275))
The VOLT paper was accepted in the 35th ACM SIGPLAN International Conference on Compiler Construction (CC' 2026).
```bibtex

BibTeX
@inproceedings{10.1145/3771775.3786275,
author = {Jeong, Shinnung and Ahn, Chihyo and Pu, Huanzhi and Zhao, Jisheng and Kim, Hyesoon and Tine, Blaise},
title = {Inside VOLT: Designing an Open-Source GPU Compiler (Tool)},
year = {2026},
isbn = {9798400722745},
url = {https://doi.org/10.1145/3771775.3786275},
doi = {10.1145/3771775.3786275},
booktitle = {Proceedings of the 35th ACM SIGPLAN International Conference on Compiler Construction},
keywords = {Compiler, Divergence Management, Open GPU},
location = {Sydney, NSW, Australia},
series = {CC '26}
}
```

## Build Toolchain (Vortex v2, 64-bit)

> This section and "Test Toolchain" below apply to the CC'26 version (`v1.0` tag: Vortex 2.x, PoCL `volt`, Volt LLVM 18). For Vortex 3.0, see [Build and Test (Volt v1.2, Vortex 3.0)](#build-and-test-volt-v12-vortex-30).

### 1. Folder structure

```bash
<VOLT>
├── tools # location of libraries and bin files
│   ├── libc32
│   ├── libc64
│   ├── libcrt32
│   ├── libcrt64
│   ├── llvm-vortex
│   ├── pocl
│   ├── riscv32-gnu-toolchain
│   ├── riscv64-gnu-toolchain
│   ├── sv2v
│   ├── verilator
│   ├── vortex
│   └── yosys
├── pocl 
├── llvm-vortex
└── vortex
```

### 2. Set up folders

```bash
cd Volt
mkdir tools 
```

### 3. Make a config file (add to the bash file)

```bash
  export PRJ=<path-to-volt-folder>
  export TOOL_DIR=$PRJ/tools
  export VORTEX_PREFIX=$TOOL_DIR/vortex
  export LLVM_PREFIX=$TOOL_DIR/llvm-vortex
  export POCL_PREFIX=$TOOL_DIR/pocl
  source $PRJ/vortex/build/ci/toolchain_env.sh
```

### 4. Install vortex 

```bash
cd $PRJ/vortex
sudo ./ci/install_dependencies.sh
mkdir build && cd build

../configure --xlen=64 --tooldir=$TOOL_DIR --prefix=$VORTEX_PREFIX #setup 32bit
./ci/toolchain_install.sh --all # install prebuilt toolchain
source ./ci/toolchain_env.sh
make -s
make install
./ci/blackbox.sh --cores=2 --app=opencl/vecadd # test
```

### 5. Install llvm-vortex 

```bash
cd $PRJ
mv $LLVM_PREFIX $TOOL_DIR/llvm-vortex-prebuilt 
mkdir $TOOL_DIR/llvm-vortex

cd llvm
mkdir build && cd build

export RISCV_TOOLCHAIN_ELF_PATH=$PRJ/tools/riscv64-gnu-toolchain/riscv64-unknown-elf

cmake -G "Unix Makefiles" -DLLVM_ABI_BREAKING_CHECKS=FORCE_OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_TESTS=OFF -DBUILD_SHARED_LIBS=True -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_PROJECTS="clang" -DCMAKE_INSTALL_PREFIX=$LLVM_PREFIX -DDEFAULT_SYSROOT=$RISCV_TOOLCHAIN_ELF_PATH -DLLVM_DEFAULT_TARGET_TRIPLE="riscv64-unknown-elf" -DLLVM_TARGETS_TO_BUILD="X86;RISCV;NVPTX" ../llvm
make -j`nproc`
make install
```

### 6. Install POCL-Vortex

```bash
cd $PRJ
mv $POCL_PREFIX $TOOL_DIR/pocl-vortex-prebuilt 
mkdir $TOOL_DIR/pocl-vortex

cd $PRJ/pocl
mkdir build && cd build

cmake -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_INSTALL_PREFIX=$POCL_PREFIX \
  -DWITH_LLVM_CONFIG=$LLVM_PREFIX/bin/llvm-config \
  -DVORTEX_HOME=$VORTEX_HOME \
  -DVORTEX_BUILD=$VORTEX_PREFIX \
  -DENABLE_VORTEX=ON \
  -DKERNEL_CACHE_DEFAULT=OFF \
  -DENABLE_HOST_CPU_DEVICES=OFF \
  -DENABLE_TESTS=OFF \
  -DPOCL_DEBUG_MESSAGES=ON \
  -DENABLE_ICD=OFF ..

make -j`nproc`
make install
```

### 7. Install CuPBoP-Vortex
```bash
cd $PRJ/cupbop
export CuPBoP_PATH=pwd
export LD_LIBRARY_PATH=$CuPBoP_PATH/build/runtime:$CuPBoP_PATH/build/runtime/threadPool:$LD_LIBRARY_PATH

wget "https://dl.dropboxusercontent.com/scl/fi/m9ap1tiybau4zk720t2z7/cuda-header.tar.gz?rlkey=zmdpst5l66t48ywrbtkj426nu&st=luao6zy7" -O cuda-header.tar.gz
tar -xzf 'cuda-header.tar.gz'
cp -r include/* runtime/threadPool/include/

wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
mkdir -p cuda-12.1
sh cuda_12.1.1_530.30.02_linux.run --silent --toolkit --toolkitpath=$CuPBoP_PATH/cuda-12.1

$CuPBoP_PATH/CuPBoP_env_setup.sh
export VORTEX_ARCHITECTUE = 64                  # 64 if using 64-bit vortex
mkdir build && cd build
cmake .. -DLLVM_CONFIG_PATH=`which llvm-config` # need path to llvm-config
make 
```

Extend the config file (add to the bash file)

```bash
export RISCV_TOOLCHAIN=${TOOL_DIR}/riscv64-gnu-toolchain # Assume Vortex is setup with 64-bit RISC-V
export VORTEX_HOME= # VORTEX repo path
export CuPBoP_PATH= # CUPBOP repo path
export VORTEX_PATH=$VORTEX_HOME/build
export PATH=$LLVM_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CuPBoP_PATH/build/runtime:$CuPBoP_PATH/build/runtime/threadPool:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CuPBoP_PATH/cuda-12.1/lib64:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=${LLVM_PREFIX}/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=${VORTEX_PATH}/runtime/:${LD_LIBRARY_PATH}
```
CuPBoP Running Test

```bash
cd ./exampless/cfd
./kjrun_llvm18.sh
```

## Test Toolchain

### 0. Test Benchmark Location for Each Pipeline 
- OpenCL to Vortex pipeline is in vortex/tests/opencl
- CUDA to Vortex pipeline is in cupbop/examples 

### 1. Test OpenCL Benchmarks with Thread Divergence Optimizations

```bash
cd $PRJ/tests/test_opencl_w_divergence_opt
./run_evaluation.sh
```

### 2. Test CuPBoP with ISA extensions
```bash
cd $PRJ/tests/test_cupbop
./run_isa_extensions.sh
```

### 3. Test CuPBoP with Memory Hierarchy Support and API Support
```bash
cd $PRJ/tests/test_cupbop
./run_mem_hierarchy.sh
```
