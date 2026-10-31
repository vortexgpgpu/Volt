// Tutorial 7.2 (CuPBoP host runtime): cudaMemcpyToSymbol is deferred to the kernel launch.
// The __constant__ coefficients change between two launches; each launch must see its own values.
#include <cstdio>
#include <cuda_runtime.h>

__constant__ float coef[3];

__global__ void poly(const float *x, float *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = coef[0] + coef[1] * x[i] + coef[2] * x[i] * x[i];
}

static int check(const float *x, const float *y, int n, const float *c, const char *tag) {
  int err = 0;
  for (int i = 0; i < n; ++i) {
    float ref = c[0] + c[1] * x[i] + c[2] * x[i] * x[i];
    float d = y[i] - ref;
    if (d > 1e-4f || d < -1e-4f) { if (err < 4) printf("%s: y[%d]=%f expected %f\n", tag, i, y[i], ref); ++err; }
  }
  printf("%s: coef={%g, %g, %g} errors=%d\n", tag, c[0], c[1], c[2], err);
  return err;
}

int main() {
  const int n = 1024;
  float hx[n], hy[n];
  for (int i = 0; i < n; ++i) hx[i] = 0.01f * i;
  float *dx, *dy;
  cudaMalloc((void **)&dx, n * sizeof(float));
  cudaMalloc((void **)&dy, n * sizeof(float));
  cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice);

  int errors = 0;
  const float c1[3] = {1.0f, 2.0f, 3.0f};
  cudaMemcpyToSymbol(coef, c1, sizeof(c1));
  poly<<<n / 256, 256>>>(dx, dy, n);
  cudaMemcpy(hy, dy, sizeof(hy), cudaMemcpyDeviceToHost);
  errors += check(hx, hy, n, c1, "launch 1");

  const float c2[3] = {-0.5f, 0.25f, 4.0f};
  cudaMemcpyToSymbol(coef, c2, sizeof(c2));                // same symbol, new values
  poly<<<n / 256, 256>>>(dx, dy, n);
  cudaMemcpy(hy, dy, sizeof(hy), cudaMemcpyDeviceToHost);
  errors += check(hx, hy, n, c2, "launch 2");

  printf(errors ? "Test FAILED\n" : "Test PASSED\n");
  cudaFree(dx); cudaFree(dy);
  return errors != 0;
}
