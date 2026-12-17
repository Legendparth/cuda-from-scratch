// Phase 1c: matrix transpose.
// Learn: memory coalescing, shared-memory tiling, bank conflicts and padding.
// A plain copy kernel is the "speed of light" for transpose - compare against it.
//
// Usage: ./transpose [rows] [cols]
#include "common.cuh"

// in is rows x cols (row-major), out is cols x rows (row-major).

// ============================================================ CPU reference
static void transpose_cpu(const float* in, float* out, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) out[c * rows + r] = in[r * cols + c];
}

// ============================================================ GPU versions
constexpr int TILE = 32;
constexpr int ROWS = 8;  // blockDim = (32, 8); each thread handles TILE / ROWS = 4 rows

// v0 copy: same launch shape as the transposes, coalesced reads and writes. Upper bound.
__global__ void copy_kernel(const float* in, float* out, int rows, int cols) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    if (x < cols && y + j < rows) out[size_t(y + j) * cols + x] = in[size_t(y + j) * cols + x];
}
static dim3 tgrid(int rows, int cols) { return dim3(ceil_div(cols, TILE), ceil_div(rows, TILE)); }
static bool launch_copy(const float* in, float* out, int rows, int cols) {
  copy_kernel<<<tgrid(rows, cols), dim3(TILE, ROWS)>>>(in, out, rows, cols);
  return true;
}

// v1 naive: reads coalesced (consecutive x), writes strided by `rows`: each thread of a warp
// writes a different 32-byte sector, so stores use 1/8 of each sector they touch.
__global__ void transpose_naive_kernel(const float* in, float* out, int rows, int cols) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    if (x < cols && y + j < rows) out[size_t(x) * rows + (y + j)] = in[size_t(y + j) * cols + x];
}
static bool launch_transpose_naive(const float* in, float* out, int rows, int cols) {
  transpose_naive_kernel<<<tgrid(rows, cols), dim3(TILE, ROWS)>>>(in, out, rows, cols);
  return true;
}

// v2/v3 tiled: read a tile row-wise (coalesced) into shared memory, then write it out
// row-wise from the transposed position (coalesced). The transpose happens inside shared
// memory: tile[threadIdx.x][...] reads a COLUMN. With PAD = 0 the 32 threads of a warp hit
// addresses 32 floats apart -> all in the same bank -> 32-way bank conflict.
// PAD = 1 shifts each row by one bank so a column spans all 32 banks.
template <int PAD>
__global__ void transpose_tiled_kernel(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[TILE][TILE + PAD];
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[size_t(y + j) * cols + x];
  __syncthreads();
  // Output block is the transposed block position: swap blockIdx.x and blockIdx.y.
  x = blockIdx.y * TILE + threadIdx.x;  // column in out (= row in in)
  y = blockIdx.x * TILE + threadIdx.y;  // row in out (= column in in)
  for (int j = 0; j < TILE; j += ROWS)
    if (x < rows && y + j < cols) out[size_t(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}
static bool launch_transpose_tiled(const float* in, float* out, int rows, int cols) {
  transpose_tiled_kernel<0><<<tgrid(rows, cols), dim3(TILE, ROWS)>>>(in, out, rows, cols);
  return true;
}
static bool launch_transpose_padded(const float* in, float* out, int rows, int cols) {
  transpose_tiled_kernel<1><<<tgrid(rows, cols), dim3(TILE, ROWS)>>>(in, out, rows, cols);
  return true;
}

// ============================================================ driver
int main(int argc, char** argv) {
  int rows = argc > 1 ? std::atoi(argv[1]) : 8192;
  int cols = argc > 2 ? std::atoi(argv[2]) : 8192;
  size_t n = size_t(rows) * cols;
  RunCtx c;
  c.dev = query_device();
  Csv csv("transpose.csv");
  c.csv = &csv;
  c.kernel = "transpose";
  c.size = std::to_string(rows) + "x" + std::to_string(cols);
  c.work = 2.0 * n * sizeof(float);
  c.metric = Metric::GBps;
  c.atol = 0.f;
  c.rtol = 0.f;

  std::vector<float> in(n), ref(n);
  fill_random(in, 4);
  float *din, *dout;
  CUDA_CHECK(cudaMalloc(&din, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(din, in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  std::printf("\ntranspose %s\n", c.size.c_str());
  run_variant(c, "copy_upper_bound", [&] { return launch_copy(din, dout, rows, cols); }, dout, in);

  transpose_cpu(in.data(), ref.data(), rows, cols);
  run_variant(c, "naive", [&] { return launch_transpose_naive(din, dout, rows, cols); }, dout, ref);
  run_variant(c, "smem_tiled", [&] { return launch_transpose_tiled(din, dout, rows, cols); }, dout, ref);
  run_variant(c, "smem_padded", [&] { return launch_transpose_padded(din, dout, rows, cols); }, dout, ref);

  CUDA_CHECK(cudaFree(din));
  CUDA_CHECK(cudaFree(dout));
  return c.failures ? 1 : 0;
}
