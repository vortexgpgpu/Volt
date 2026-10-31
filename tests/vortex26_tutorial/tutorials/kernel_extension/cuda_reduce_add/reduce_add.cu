// Tutorial 7.1 (CuPBoP): __reduce_add_sync, i.e. the NVVM intrinsic llvm.nvvm.redux.sync.add (sm_80+).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

__global__ void warp_reduce_kernel(const int *data, int *warp_sums, int *total, int n) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int val = (tid < n) ? data[tid] : 0;
  int sum = __reduce_add_sync(0xFFFFFFFF, val);   // sum over the 32 lanes of the warp
  if ((threadIdx.x & 31) == 0) {
    warp_sums[tid / 32] = sum;
    atomicAdd(total, sum);
  }
}

int main(int argc, char **argv) {
  int n = 4096, block = 256;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "-n")) n = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "-b")) block = atoi(argv[i + 1]);
  }
  int nwarps = (n + 31) / 32;
  int *h_data = (int *)malloc(n * sizeof(int));
  int *h_warp = (int *)malloc(nwarps * sizeof(int));
  for (int i = 0; i < n; ++i) h_data[i] = (i % 7) - 3;   // mixed signs

  int *d_data, *d_warp, *d_total, h_total = 0;
  cudaMalloc((void **)&d_data, n * sizeof(int));
  cudaMalloc((void **)&d_warp, nwarps * sizeof(int));
  cudaMalloc((void **)&d_total, sizeof(int));
  cudaMemcpy(d_data, h_data, n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_total, &h_total, sizeof(int), cudaMemcpyHostToDevice);

  warp_reduce_kernel<<<(n + block - 1) / block, block>>>(d_data, d_warp, d_total, n);
  cudaDeviceSynchronize();

  cudaMemcpy(h_warp, d_warp, nwarps * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);

  int errors = 0, ref_total = 0;
  for (int w = 0; w < nwarps; ++w) {
    int ref = 0;
    for (int l = 0; l < 32 && w * 32 + l < n; ++l) ref += h_data[w * 32 + l];
    ref_total += ref;
    if (h_warp[w] != ref) {
      if (errors < 8) printf("warp %d: got %d, expected %d\n", w, h_warp[w], ref);
      ++errors;
    }
  }
  if (h_total != ref_total) {
    printf("total: got %d, expected %d\n", h_total, ref_total);
    ++errors;
  }
  printf("warps=%d total=%d (expected %d)\n", nwarps, h_total, ref_total);
  printf(errors ? "Test FAILED\n" : "Test PASSED\n");
  cudaFree(d_data); cudaFree(d_warp); cudaFree(d_total);
  free(h_data); free(h_warp);
  return errors ? 1 : 0;
}
