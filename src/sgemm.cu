// Phase 2: SGEMM benchmark against cuBLAS.
// Your kernels live in include/sgemm_kernels.cuh.
//
// Usage: ./sgemm               -> sizes 512 1024 2048 4096
//        ./sgemm 1024 2048     -> chosen square sizes
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

#include "common.cuh"
#include "sgemm_kernels.cuh"

#define CUBLAS_CHECK(call)                                                       \
  do {                                                                           \
    cublasStatus_t s_ = (call);                                                  \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                           \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s_), __FILE__, __LINE__); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

// ============================================================ CPU reference (row-major)
static void sgemm_cpu(int M, int N, int K, const float* A, const float* B, float* C) {
  for (int i = 0; i < M; ++i) {
    float* c = C + size_t(i) * N;
    for (int j = 0; j < N; ++j) c[j] = 0.f;
    for (int k = 0; k < K; ++k) {  // i-k-j order: streams through B and C rows
      float a = A[size_t(i) * K + k];
      const float* b = B + size_t(k) * N;
      for (int j = 0; j < N; ++j) c[j] += a * b[j];
    }
  }
}

// cuBLAS is column-major. A row-major C = A*B is the column-major C^T = B^T * A^T,
// and a row-major buffer read as column-major is already the transpose, so we just
// swap the operands: no data movement needed.
static void sgemm_cublas(cublasHandle_t h, int M, int N, int K, float alpha, const float* A,
                         const float* B, float beta, float* C) {
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
}

// ============================================================ stretch: FP16 tensor cores (WMMA)
// Inputs in FP16, accumulation in FP32. Block = 4 warps (2x2) computing a 64x64 C tile; each
// warp owns 32x32 = 2x2 WMMA 16x16 fragments. A/B tiles are staged in shared memory with
// 16-byte vector loads; the +8 half padding staggers rows across banks for load_matrix_sync.
// Requires M % 64 == 0, N % 64 == 0, K % 32 == 0 (returns false = skipped otherwise).
using namespace nvcuda;
constexpr int WM = 64, WN = 64, WK = 32, PADH = 8;
__global__ void __launch_bounds__(128) sgemm_wmma_kernel(int M, int N, int K, const half* A,
                                                         const half* B, float* C) {
  __shared__ __align__(32) half As[WM][WK + PADH];
  __shared__ __align__(32) half Bs[WK][WN + PADH];
  const int warp = threadIdx.x / 32, wr = warp / 2, wc = warp % 2;
  const int bm = blockIdx.y * WM, bn = blockIdx.x * WN;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  for (int k0 = 0; k0 < K; k0 += WK) {
    for (int v = threadIdx.x; v < WM * WK / 8; v += blockDim.x) {  // 8 halves = 16 bytes
      int r = v / (WK / 8), c = (v % (WK / 8)) * 8;
      *reinterpret_cast<float4*>(&As[r][c]) =
          *reinterpret_cast<const float4*>(&A[size_t(bm + r) * K + k0 + c]);
    }
    for (int v = threadIdx.x; v < WK * WN / 8; v += blockDim.x) {
      int r = v / (WN / 8), c = (v % (WN / 8)) * 8;
      *reinterpret_cast<float4*>(&Bs[r][c]) =
          *reinterpret_cast<const float4*>(&B[size_t(k0 + r) * N + bn + c]);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < WK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[wr * 32 + i * 16][kk], WK + PADH);
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[kk][wc * 32 + j * 16], WN + PADH);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(&C[size_t(bm + wr * 32 + i * 16) * N + bn + wc * 32 + j * 16], acc[i][j], N,
                              wmma::mem_row_major);
}
static bool sgemm_wmma(int M, int N, int K, const half* A, const half* B, float* C) {
  if (M % WM || N % WN || K % WK) return false;
  sgemm_wmma_kernel<<<dim3(N / WN, M / WM), 128>>>(M, N, K, A, B, C);
  return true;
}
// cuBLAS with FP16 inputs, FP32 output and FP32 compute (uses tensor cores).
static void hgemm_cublas(cublasHandle_t h, int M, int N, int K, const half* A, const half* B, float* C) {
  const float one = 1.f, zero = 0.f;
  CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, N, A, CUDA_R_16F, K,
                            &zero, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int main(int argc, char** argv) {
  std::vector<int> sizes;
  for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
  if (sizes.empty()) sizes = {512, 1024, 2048, 4096};

  RunCtx c;
  c.dev = query_device();
  Csv csv("sgemm.csv");
  c.csv = &csv;
  c.kernel = "sgemm";
  c.metric = Metric::GFLOPS;
  c.atol = 1e-3f;
  c.rtol = 1e-4f;

  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  // Keep cuBLAS in plain FP32 (no TF32 tensor cores) so the comparison is fair.
  CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));

  for (int n : sizes) {
    const int M = n, N = n, K = n;
    c.size = std::to_string(n);
    c.work = 2.0 * M * N * K;
    c.ref_metric = 0;
    std::printf("\nsgemm M=N=K=%d\n", n);

    std::vector<float> A(size_t(M) * K), B(size_t(K) * N), ref(size_t(M) * N);
    fill_random(A, 10 + n);
    fill_random(B, 20 + n);
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Reference: CPU for small sizes (also validates the cuBLAS call), cuBLAS output above that.
    if (n <= 1024) {
      sgemm_cpu(M, N, K, A.data(), B.data(), ref.data());
    } else {
      sgemm_cublas(h, M, N, K, 1.f, dA, dB, 0.f, dC);
      CUDA_CHECK(cudaMemcpy(ref.data(), dC, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    c.ref_metric = run_variant(
        c, "cublas", [&] { sgemm_cublas(h, M, N, K, 1.f, dA, dB, 0.f, dC); return true; }, dC, ref);
    std::printf("  (percentages below are %% of cuBLAS)\n");

    run_variant(c, "v1_naive", [&] { return sgemm_naive(M, N, K, 1.f, dA, dB, 0.f, dC); }, dC, ref);
    run_variant(c, "v2_coalesced", [&] { return sgemm_coalesced(M, N, K, 1.f, dA, dB, 0.f, dC); }, dC, ref);
    run_variant(c, "v3_smem_tiled", [&] { return sgemm_smem_tiled(M, N, K, 1.f, dA, dB, 0.f, dC); }, dC, ref);
    run_variant(c, "v4_reg_tiled", [&] { return sgemm_reg_tiled(M, N, K, 1.f, dA, dB, 0.f, dC); }, dC, ref);
    run_variant(c, "v5_vectorized", [&] { return sgemm_vectorized(M, N, K, 1.f, dA, dB, 0.f, dC); }, dC, ref);

    // FP16 tensor cores. Compared with the FP32 reference, so tolerance covers FP16 input rounding.
    {
      std::vector<half> A16(A.size()), B16(B.size());
      for (size_t i = 0; i < A.size(); ++i) A16[i] = __float2half(A[i]);
      for (size_t i = 0; i < B.size(); ++i) B16[i] = __float2half(B[i]);
      half *dA16, *dB16;
      CUDA_CHECK(cudaMalloc(&dA16, A16.size() * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&dB16, B16.size() * sizeof(half)));
      CUDA_CHECK(cudaMemcpy(dA16, A16.data(), A16.size() * sizeof(half), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dB16, B16.data(), B16.size() * sizeof(half), cudaMemcpyHostToDevice));
      RunCtx h16 = c;
      h16.kernel = "hgemm_fp16_tc";
      h16.atol = 5e-2f;
      h16.rtol = 2e-3f;
      h16.ref_metric = 0;
      std::printf("  -- FP16 inputs, FP32 accumulate, tensor cores (%% of cuBLAS FP16) --\n");
      h16.ref_metric = run_variant(h16, "cublas_fp16", [&] { hgemm_cublas(h, M, N, K, dA16, dB16, dC); return true; }, dC, ref);
      run_variant(h16, "wmma", [&] { return sgemm_wmma(M, N, K, dA16, dB16, dC); }, dC, ref);
      c.failures += h16.failures;
      CUDA_CHECK(cudaFree(dA16));
      CUDA_CHECK(cudaFree(dB16));
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return c.failures ? 1 : 0;
}
