// Phase 2: SGEMM benchmark against cuBLAS.
// Your kernels live in include/sgemm_kernels.cuh.
//
// Usage: ./sgemm               -> sizes 512 1024 2048 4096
//        ./sgemm 1024 2048     -> chosen square sizes
#include <cublas_v2.h>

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

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return c.failures ? 1 : 0;
}
