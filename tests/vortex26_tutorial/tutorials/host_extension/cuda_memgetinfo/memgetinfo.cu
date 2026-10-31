// Tutorial 7.2 (CuPBoP host runtime): cudaMemGetInfo implemented on vx_mem_info.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void fill(int *a, int n, int v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = v + i;
}

int main() {
  const int n = 1 << 20;                       // 4 MB buffer
  const size_t bytes = n * sizeof(int);
  size_t free0, total0, free1, total1, free2, total2, free3, total3;

  if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) { printf("Test FAILED (cudaMemGetInfo)\n"); return 1; }
  int *d = nullptr;
  cudaMalloc((void **)&d, bytes);
  cudaMemGetInfo(&free1, &total1);             // after cudaMalloc
  fill<<<(n + 255) / 256, 256>>>(d, n, 7);
  cudaDeviceSynchronize();
  int h[4];
  cudaMemcpy(h, d + n - 4, sizeof(h), cudaMemcpyDeviceToHost);
  cudaMemGetInfo(&free2, &total2);             // after the first kernel launch
  cudaFree(d);
  cudaMemGetInfo(&free3, &total3);             // after cudaFree

  printf("total device memory : %zu MB\n", total0 >> 20);
  printf("cudaMalloc(%zu B)   : free -%zu B\n", bytes, free0 - free1);
  printf("first kernel launch : free -%zu B (allocated by the runtime for the launch)\n", free1 - free2);
  printf("cudaFree            : free +%zu B\n", free3 - free2);
  int ok = total0 > 0 && total0 == total1 && total1 == total2 && total2 == total3  // constant total
        && free0 - free1 >= bytes                  // the buffer is accounted at cudaMalloc
        && free3 - free2 >= bytes                  // and returned at cudaFree
        && h[3] == 7 + n - 1;                      // the kernel wrote that buffer
  printf(ok ? "Test PASSED\n" : "Test FAILED\n");
  return ok ? 0 : 1;
}
