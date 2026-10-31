// Tutorial 7.1 (PoCL): host program for the shfl_up kernel.
#include <CL/opencl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vector>

#define CL_CHECK(_expr)                                                  \
  do {                                                                   \
    cl_int _err = _expr;                                                 \
    if (_err != CL_SUCCESS) {                                            \
      printf("OpenCL Error: '%s' returned %d!\n", #_expr, (int)_err);   \
      exit(-1);                                                          \
    }                                                                    \
  } while (0)

static std::vector<char> read_file(const char *name) {
  FILE *fp = fopen(name, "rb");
  if (!fp) { fprintf(stderr, "cannot open %s\n", name); exit(-1); }
  fseek(fp, 0, SEEK_END);
  long n = ftell(fp);
  rewind(fp);
  std::vector<char> buf(n);
  if (fread(buf.data(), 1, n, fp) != (size_t)n) { fprintf(stderr, "read error\n"); exit(-1); }
  fclose(fp);
  return buf;
}

int main(int argc, char **argv) {
  int size = 1024, local = 64, width = 32;   // width = hardware threads per warp (--threads)
  int c;
  while ((c = getopt(argc, argv, "n:l:w:")) != -1) {
    if (c == 'n') size = atoi(optarg);
    else if (c == 'l') local = atoi(optarg);
    else if (c == 'w') width = atoi(optarg);
  }
  printf("size=%d local=%d warp width=%d\n", size, local, width);

  cl_platform_id platform;
  cl_device_id device;
  cl_int err;
  CL_CHECK(clGetPlatformIDs(1, &platform, NULL));
  CL_CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_DEFAULT, 1, &device, NULL));
  cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err); CL_CHECK(err);
  cl_command_queue q = clCreateCommandQueue(ctx, device, 0, &err); CL_CHECK(err);

  std::vector<char> src = read_file("kernel.cl");
  const char *srcp = src.data();
  size_t srcn = src.size();
  cl_program prog = clCreateProgramWithSource(ctx, 1, &srcp, &srcn, &err); CL_CHECK(err);
  err = clBuildProgram(prog, 1, &device, NULL, NULL, NULL);
  if (err != CL_SUCCESS) {
    char log[8192] = {0};
    clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
    printf("build failed (%d):\n%s\n", err, log);
    return -1;
  }
  cl_kernel k = clCreateKernel(prog, "shfl_up", &err); CL_CHECK(err);

  std::vector<int> h_in(size), h_out(size, -1);
  for (int i = 0; i < size; ++i) h_in[i] = 1000 + i;
  cl_mem d_in = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size * sizeof(int), h_in.data(), &err); CL_CHECK(err);
  cl_mem d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, size * sizeof(int), NULL, &err); CL_CHECK(err);
  CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &d_in));
  CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &d_out));
  CL_CHECK(clSetKernelArg(k, 2, sizeof(int), &width));

  size_t gws = size, lws = local;
  CL_CHECK(clEnqueueNDRangeKernel(q, k, 1, NULL, &gws, &lws, 0, NULL, NULL));
  CL_CHECK(clFinish(q));
  CL_CHECK(clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, size * sizeof(int), h_out.data(), 0, NULL, NULL));

  // Expected: within each warp of `width` consecutive work-items of a work-group,
  // lane i gets the value of lane i-1 and lane 0 keeps its own value.
  int errors = 0;
  for (int i = 0; i < size; ++i) {
    int lane = (i % local) % width;
    int ref = (lane == 0) ? h_in[i] : h_in[i - 1];
    if (h_out[i] != ref) {
      if (errors < 8) printf("*** error: [%d] lane=%d expected=%d actual=%d\n", i, lane, ref, h_out[i]);
      ++errors;
    }
  }
  printf("out[0..4] = %d %d %d %d %d\n", h_out[0], h_out[1], h_out[2], h_out[3], h_out[4]);
  printf(errors ? "FAILED! - %d errors\n" : "PASSED!\n", errors);

  clReleaseMemObject(d_in); clReleaseMemObject(d_out);
  clReleaseKernel(k); clReleaseProgram(prog);
  clReleaseCommandQueue(q); clReleaseContext(ctx);
  return errors;
}
