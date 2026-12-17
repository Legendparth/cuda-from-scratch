// Phase 1a: vector add and SAXPY.
// Learn: thread/block/grid indexing, bounds checks, why these kernels are
// memory-bound, and how close you get to peak DRAM bandwidth.
//
// Usage: ./vector_add [n]
#include "common.cuh"

// ============================================================ CPU references
static void vector_add_cpu(const float* a, const float* b, float* c, int n) {
  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}
static void saxpy_cpu(float alpha, const float* x, const float* y, float* out, int n) {
  for (int i = 0; i < n; ++i) out[i] = alpha * x[i] + y[i];
}

// ============================================================ GPU versions

// WORKED EXAMPLE (the only kernel written for you). Study it, then write the rest.
// One thread per element. blockIdx.x * blockDim.x + threadIdx.x is the global index.
// The `if (i < n)` guard matters because the grid is rounded up to a multiple of the block size.
__global__ void vector_add_naive(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
static bool launch_vector_add_naive(const float* a, const float* b, float* c, int n) {
  int block = 256;
  vector_add_naive<<<ceil_div(n, block), block>>>(a, b, c, n);
  return true;
}

// Grid-stride loop: a fixed-size grid (enough blocks to fill every SM a few times) where
// each thread processes elements i, i + stride, i + 2*stride, ... Same memory traffic as
// naive, so the bandwidth is similar: this kernel is DRAM-bound either way. The benefit is
// fewer block launches and reuse of one launch config for any n.
__global__ void vector_add_gridstride(const float* a, const float* b, float* c, int n) {
  int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) c[i] = a[i] + b[i];
}
static int grid_for_device(int block) {
  static int sms = 0, per_sm = 0;
  if (!sms) {
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vector_add_gridstride, block, 0));
  }
  return sms * per_sm * 2;
}
static bool launch_vector_add_gridstride(const float* a, const float* b, float* c, int n) {
  int block = 256;
  vector_add_gridstride<<<std::min(grid_for_device(block), ceil_div(n, block)), block>>>(a, b, c, n);
  return true;
}

__global__ void saxpy_kernel(float alpha, const float* x, const float* y, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = alpha * x[i] + y[i];
}
static bool launch_saxpy(float alpha, const float* x, const float* y, float* out, int n) {
  int block = 256;
  saxpy_kernel<<<ceil_div(n, block), block>>>(alpha, x, y, out, n);
  return true;
}

// float4: each thread moves 16 bytes per load instead of 4, so a warp issues 4x fewer load
// instructions (LDG.128). cudaMalloc pointers are 256-byte aligned, so the cast is safe.
// The n % 4 tail is handled by the first few threads with scalar code.
__global__ void saxpy_float4_kernel(float alpha, const float* x, const float* y, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int n4 = n / 4;
  if (i < n4) {
    float4 xv = reinterpret_cast<const float4*>(x)[i];
    float4 yv = reinterpret_cast<const float4*>(y)[i];
    float4 r;
    r.x = alpha * xv.x + yv.x;
    r.y = alpha * xv.y + yv.y;
    r.z = alpha * xv.z + yv.z;
    r.w = alpha * xv.w + yv.w;
    reinterpret_cast<float4*>(out)[i] = r;
  }
  int t = n4 * 4 + i;
  if (i < 4 && t < n) out[t] = alpha * x[t] + y[t];
}
static bool launch_saxpy_float4(float alpha, const float* x, const float* y, float* out, int n) {
  int block = 256;
  int threads = std::max(n / 4, 4);
  saxpy_float4_kernel<<<ceil_div(threads, block), block>>>(alpha, x, y, out, n);
  return true;
}

// ============================================================ driver
int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : (1 << 26);
  RunCtx c;
  c.dev = query_device();
  Csv csv("vector_add.csv");
  c.csv = &csv;
  c.size = std::to_string(n);

  std::vector<float> a(n), b(n), ref(n);
  fill_random(a, 1);
  fill_random(b, 2);
  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  c.work = 3.0 * n * sizeof(float);  // 2 reads + 1 write
  c.metric = Metric::GBps;

  std::printf("\nvector_add n=%d\n", n);
  c.kernel = "vector_add";
  vector_add_cpu(a.data(), b.data(), ref.data(), n);
  run_variant(c, "naive", [&] { return launch_vector_add_naive(da, db, dc, n); }, dc, ref);
  run_variant(c, "grid_stride", [&] { return launch_vector_add_gridstride(da, db, dc, n); }, dc, ref);

  std::printf("\nsaxpy n=%d\n", n);
  c.kernel = "saxpy";
  const float alpha = 2.5f;
  saxpy_cpu(alpha, a.data(), b.data(), ref.data(), n);
  run_variant(c, "naive", [&] { return launch_saxpy(alpha, da, db, dc, n); }, dc, ref);
  run_variant(c, "float4", [&] { return launch_saxpy_float4(alpha, da, db, dc, n); }, dc, ref);

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dc));
  return c.failures ? 1 : 0;
}
