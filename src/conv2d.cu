// Phase 3: 2D convolution (single channel, KxK filter, zero padding, "same" output size).
// Learn: constant memory and its broadcast cache, shared-memory tiles with halos,
// and why convolution sits between memory-bound and compute-bound.
//
// Usage: ./conv2d [width] [height] [K]          random image
//        ./conv2d frame.pgm [K]                 a real camera frame (binary PGM, P5, 8-bit)
// To get frames from your IMAV rosbag, see scripts/rosbag_to_pgm.py.
#include <cctype>
#include <cstring>

#include "common.cuh"

constexpr int MAX_K = 15;
// Filter in constant memory: cached and broadcast when all threads of a warp read the
// same address (which is exactly the access pattern of convolution weights).
__constant__ float c_filter[MAX_K * MAX_K];

// ============================================================ CPU reference
// out(y,x) = sum_{i,j} in(y+i-R, x+j-R) * f(i,j), out-of-bounds pixels are 0.
static void conv2d_cpu(const float* in, const float* f, float* out, int W, int H, int K) {
  int R = K / 2;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      float s = 0.f;
      for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
          int yy = y + i - R, xx = x + j - R;
          if (yy >= 0 && yy < H && xx >= 0 && xx < W) s += in[yy * W + xx] * f[i * K + j];
        }
      out[y * W + x] = s;
    }
}

// ============================================================ GPU versions

constexpr int CT = 16;  // output tile / block is CT x CT threads

// v1 naive: one thread per output pixel, weights from global memory. Neighbouring threads
// re-read overlapping input pixels (K*K reads per output); L1/L2 absorb much of it.
__global__ void conv_naive_kernel(const float* in, const float* f, float* out, int W, int H, int K) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  int R = K / 2;
  float s = 0.f;
  for (int i = 0; i < K; ++i) {
    int yy = y + i - R;
    if (yy < 0 || yy >= H) continue;
    for (int j = 0; j < K; ++j) {
      int xx = x + j - R;
      if (xx >= 0 && xx < W) s += in[yy * W + xx] * f[i * K + j];
    }
  }
  out[y * W + x] = s;
}
static dim3 cgrid(int W, int H) { return dim3(ceil_div(W, CT), ceil_div(H, CT)); }
static bool launch_conv_naive(const float* in, const float* d_f, float* out, int W, int H, int K) {
  conv_naive_kernel<<<cgrid(W, H), dim3(CT, CT)>>>(in, d_f, out, W, H, K);
  return true;
}

// v2 constant memory: every thread of a warp reads the same weight at the same time, which
// the constant cache serves as a single broadcast, freeing L1 / load bandwidth for pixels.
__global__ void conv_const_kernel(const float* in, float* out, int W, int H, int K) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  int R = K / 2;
  float s = 0.f;
  for (int i = 0; i < K; ++i) {
    int yy = y + i - R;
    if (yy < 0 || yy >= H) continue;
    for (int j = 0; j < K; ++j) {
      int xx = x + j - R;
      if (xx >= 0 && xx < W) s += in[yy * W + xx] * c_filter[i * K + j];
    }
  }
  out[y * W + x] = s;
}
static bool launch_conv_const(const float* in, float* out, int W, int H, int K) {
  conv_const_kernel<<<cgrid(W, H), dim3(CT, CT)>>>(in, out, W, H, K);
  return true;
}

// v3 shared-memory tile with halo: the block loads its (CT+2R) x (CT+2R) input patch once
// (zero outside the image), then all K*K reads per output hit shared memory. Each input
// pixel is fetched from global ~ (CT+2R)^2 / CT^2 times instead of up to K*K times, and
// the inner loop has no bounds checks.
__global__ void conv_tiled_kernel(const float* in, float* out, int W, int H, int K) {
  extern __shared__ float tile[];
  const int R = K / 2, TW = CT + 2 * R;
  const int x0 = blockIdx.x * CT - R, y0 = blockIdx.y * CT - R;  // top-left of the patch
  const int tid = threadIdx.y * CT + threadIdx.x;
  for (int e = tid; e < TW * TW; e += CT * CT) {
    int ty = e / TW, tx = e % TW, gx = x0 + tx, gy = y0 + ty;
    tile[e] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? in[gy * W + gx] : 0.f;
  }
  __syncthreads();
  int x = blockIdx.x * CT + threadIdx.x, y = blockIdx.y * CT + threadIdx.y;
  if (x >= W || y >= H) return;
  float s = 0.f;
  for (int i = 0; i < K; ++i)
    for (int j = 0; j < K; ++j) s += tile[(threadIdx.y + i) * TW + threadIdx.x + j] * c_filter[i * K + j];
  out[y * W + x] = s;
}
static bool launch_conv_tiled(const float* in, float* out, int W, int H, int K) {
  int TW = CT + 2 * (K / 2);
  conv_tiled_kernel<<<cgrid(W, H), dim3(CT, CT), TW * TW * sizeof(float)>>>(in, out, W, H, K);
  return true;
}

// ============================================================ PGM loader
static bool load_pgm(const char* path, std::vector<float>& img, int& W, int& H) {
  std::FILE* fp = std::fopen(path, "rb");
  if (!fp) return false;
  char magic[3] = {0};
  int maxv = 0;
  if (std::fscanf(fp, "%2s", magic) != 1 || std::strcmp(magic, "P5") != 0) { std::fclose(fp); return false; }
  auto next_int = [&](int& v) {  // skips '#' comments
    int ch;
    while ((ch = std::fgetc(fp)) != EOF) {
      if (ch == '#') { while ((ch = std::fgetc(fp)) != '\n' && ch != EOF) {} }
      else if (!std::isspace(ch)) { std::ungetc(ch, fp); break; }
    }
    return std::fscanf(fp, "%d", &v) == 1;
  };
  if (!next_int(W) || !next_int(H) || !next_int(maxv) || maxv > 255) { std::fclose(fp); return false; }
  std::fgetc(fp);  // single whitespace after header
  std::vector<unsigned char> raw(size_t(W) * H);
  bool ok = std::fread(raw.data(), 1, raw.size(), fp) == raw.size();
  std::fclose(fp);
  img.resize(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) img[i] = raw[i] / 255.f;
  return ok;
}

// ============================================================ driver
int main(int argc, char** argv) {
  int W = 4096, H = 4096, K = 7;
  std::vector<float> img;
  std::string label;
  if (argc > 1 && std::strstr(argv[1], ".pgm")) {
    if (!load_pgm(argv[1], img, W, H)) { std::fprintf(stderr, "cannot read PGM %s\n", argv[1]); return 1; }
    if (argc > 2) K = std::atoi(argv[2]);
    label = "pgm_";
  } else {
    if (argc > 1) W = std::atoi(argv[1]);
    if (argc > 2) H = std::atoi(argv[2]);
    if (argc > 3) K = std::atoi(argv[3]);
    img.resize(size_t(W) * H);
    fill_random(img, 5, 0.f, 1.f);
  }
  if (K % 2 == 0 || K > MAX_K) { std::fprintf(stderr, "K must be odd and <= %d\n", MAX_K); return 1; }

  RunCtx c;
  c.dev = query_device();
  Csv csv("conv2d.csv");
  c.csv = &csv;
  c.kernel = "conv2d";
  c.size = label + std::to_string(W) + "x" + std::to_string(H) + "_k" + std::to_string(K);
  c.work = 2.0 * W * H * sizeof(float);  // ideal traffic: read image once, write once
  c.metric = Metric::GBps;
  c.atol = 1e-4f;
  c.rtol = 1e-5f;

  std::vector<float> f(K * K), ref(img.size());
  fill_random(f, 6);
  conv2d_cpu(img.data(), f.data(), ref.data(), W, H, K);

  float *din, *dout, *df;
  CUDA_CHECK(cudaMalloc(&din, img.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, img.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&df, f.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(din, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(df, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(c_filter, f.data(), f.size() * sizeof(float)));

  std::printf("\nconv2d %s (%% is of peak DRAM BW using ideal traffic)\n", c.size.c_str());
  run_variant(c, "naive", [&] { return launch_conv_naive(din, df, dout, W, H, K); }, dout, ref);
  run_variant(c, "const_filter", [&] { return launch_conv_const(din, dout, W, H, K); }, dout, ref);
  run_variant(c, "smem_halo", [&] { return launch_conv_tiled(din, dout, W, H, K); }, dout, ref);

  CUDA_CHECK(cudaFree(din));
  CUDA_CHECK(cudaFree(dout));
  CUDA_CHECK(cudaFree(df));
  return c.failures ? 1 : 0;
}
