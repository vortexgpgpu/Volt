// Tutorial 7.1 (PoCL): calling a Vortex ISA extension from OpenCL C through the PoCL built-in library.
// pocl_vx_shfl_up is declared in pocl/include/_clang_opencl.h and implemented in
// pocl/lib/kernel/vortex/vortex_extension.c (see kernel_extension/pocl_shfl_up.patch).
__kernel void shfl_up(__global const int *in, __global int *out, const int width) {
  const int gid = get_global_id(0);
  const int value = in[gid];
  // Shift up by one lane within the warp: lane i reads lane i-1, lane 0 keeps its own value.
  //   bval = 1 (delta), cval = width - 1 (last lane of the segment), mask = 0 (one segment = whole warp)
  out[gid] = pocl_vx_shfl_up(value, 1, width - 1, 0);
}
