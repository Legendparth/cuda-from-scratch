// Phase 1b: parallel sum reduction.
// Learn: shared memory, __syncthreads, divergence, bank conflicts, warp shuffles,
// atomics, and multi-level (grid-wide) reductions.
//
// Usage: ./reduction [n]
#include "common.cuh"

// ============================================================ CPU reference
static float reduce_cpu(const std::vector<float>& x) {
  double s = 0;  // accumulate in double so the reference is trustworthy
  for (float v : x) s += v;
  return static_cast<float>(s);
}

// ============================================================ GPU versions
// Every launcher writes the final sum to out[0]. `out` is zeroed by the harness
// only before the correctness run, so if you accumulate with atomicAdd you must
// cudaMemsetAsync(out, 0, sizeof(float)) inside the launcher yourself.
// `partial` is a scratch buffer of kMaxPartials floats for two-pass schemes.
constexpr int kMaxPartials = 1 << 16;

// v1 naive: every thread atomically adds its element to one address. All 2^26 atomics
// target the same L2 location and serialise there, so this is far below DRAM bandwidth.
__global__ void reduce_atomic_kernel(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}
static bool launch_reduce_atomic(const float* x, float* out, float* partial, int n) {
  (void)partial;
  CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
  reduce_atomic_kernel<<<ceil_div(n, 256), 256>>>(x, out, n);
  return true;
}

// v2 shared-memory tree with sequential addressing: active threads are always the
// contiguous range [0, s), so whole warps retire together (no divergence inside a warp
// until s < 32) and sm[tid + s] reads are conflict-free. One atomicAdd per block.
constexpr int RBLOCK = 256;
__global__ void reduce_shared_kernel(const float* x, float* out, int n) {
  __shared__ float sm[RBLOCK];
  int tid = threadIdx.x;
  // Each thread first adds two elements ("first add during load") to halve idle threads.
  int i = blockIdx.x * (2 * RBLOCK) + tid;
  float v = 0.f;
  if (i < n) v += x[i];
  if (i + RBLOCK < n) v += x[i + RBLOCK];
  sm[tid] = v;
  __syncthreads();
  for (int s = RBLOCK / 2; s > 0; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sm[0]);
}
static bool launch_reduce_shared(const float* x, float* out, float* partial, int n) {
  (void)partial;
  CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
  reduce_shared_kernel<<<ceil_div(n, 2 * RBLOCK), RBLOCK>>>(x, out, n);
  return true;
}

// v3 warp shuffle + thread coarsening: a fixed grid; each thread sums many elements with
// float4 loads in a grid-stride loop (lots of independent loads in flight), then registers
// are reduced within the warp by __shfl_down_sync (no shared memory, no __syncthreads),
// one value per warp goes to shared memory, warp 0 finishes, one atomic per block.
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}
__global__ void reduce_warp_kernel(const float* x, float* out, int n) {
  __shared__ float warp_sums[32];
  float v = 0.f;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  int n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = gid; i < n4; i += stride) {
    float4 q = x4[i];
    v += (q.x + q.y) + (q.z + q.w);
  }
  for (int i = n4 * 4 + gid; i < n; i += stride) v += x[i];  // tail

  v = warp_sum(v);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.f;
    v = warp_sum(v);
    if (lane == 0) atomicAdd(out, v);
  }
}
static bool launch_reduce_warp(const float* x, float* out, float* partial, int n) {
  (void)partial;
  static int grid = 0;
  if (!grid) {
    int sms = 0, per_sm = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, reduce_warp_kernel, 256, 0));
    grid = sms * per_sm;
  }
  CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
  reduce_warp_kernel<<<std::max(1, std::min(grid, ceil_div(n / 4 + 1, 256))), 256>>>(x, out, n);
  return true;
}

// ============================================================ driver
int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : (1 << 24);
  RunCtx c;
  c.dev = query_device();
  Csv csv("reduction.csv");
  c.csv = &csv;
  c.kernel = "reduction";
  c.size = std::to_string(n);
  c.work = double(n) * sizeof(float);
  c.metric = Metric::GBps;
  c.atol = 1e-3f;
  // Float sums differ from the double CPU sum. The naive atomic version accumulates ~n values
  // into ONE float, so its error grows with n (try ./reduction 67108864 and watch it fail):
  // a correctness lesson, not only a speed one. Tree/warp versions add similar-sized numbers.
  c.rtol = 1e-3f;

  std::vector<float> x(n);
  fill_random(x, 3, 0.f, 1.f);
  std::vector<float> ref{reduce_cpu(x)};

  float *dx, *dout, *dpartial;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dpartial, kMaxPartials * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  std::printf("\nreduction n=%d (cpu sum=%.4f)\n", n, ref[0]);
  run_variant(c, "atomic_naive", [&] { return launch_reduce_atomic(dx, dout, dpartial, n); }, dout, ref);
  run_variant(c, "shared_tree", [&] { return launch_reduce_shared(dx, dout, dpartial, n); }, dout, ref);
  run_variant(c, "warp_shuffle", [&] { return launch_reduce_warp(dx, dout, dpartial, n); }, dout, ref);

  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dout));
  CUDA_CHECK(cudaFree(dpartial));
  return c.failures ? 1 : 0;
}
