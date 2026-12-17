// Phase 2: SGEMM kernels. Lives in a header so the MLP (mlp/mlp.cu) can reuse the best version.
//
// Convention (all row-major):  C[M x N] = alpha * A[M x K] * B[K x N] + beta * C
// All versions handle arbitrary M, N, K (bounds-checked, out-of-range tile entries are 0).
//
// Measure each version at 512/1024/2048/4096 and profile it with Nsight Compute; README asks
// you to write down WHY each one is limited where it is.
#pragma once
#include "common.cuh"

__device__ __forceinline__ void store_c(float* C, size_t idx, float acc, float alpha, float beta) {
  C[idx] = beta == 0.f ? alpha * acc : alpha * acc + beta * C[idx];  // don't read C when beta = 0
}

// ------------------------------------------------------------------ v1 naive
// threadIdx.x -> ROW. Within a warp, 32 threads have 32 different rows and the same column:
// B[k][col] is a broadcast but A[row][k] is strided by K (32 sectors per load) and the C
// write is strided by N. Uncoalesced -> slowest version.
__global__ void sgemm_naive_kernel(int M, int N, int K, float alpha, const float* A, const float* B,
                                   float beta, float* C) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[size_t(row) * K + k] * B[size_t(k) * N + col];
    store_c(C, size_t(row) * N + col, acc, alpha, beta);
  }
}
inline bool sgemm_naive(int M, int N, int K, float alpha, const float* A, const float* B, float beta,
                        float* C) {
  dim3 block(32, 32), grid(ceil_div(M, 32), ceil_div(N, 32));
  sgemm_naive_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// ------------------------------------------------------------------ v2 coalesced
// Identical math, threadIdx.x -> COLUMN. A warp now reads 32 consecutive B elements (one
// 128-byte line), A[row][k] is a broadcast, and C writes are contiguous.
__global__ void sgemm_coalesced_kernel(int M, int N, int K, float alpha, const float* A,
                                       const float* B, float beta, float* C) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[size_t(row) * K + k] * B[size_t(k) * N + col];
    store_c(C, size_t(row) * N + col, acc, alpha, beta);
  }
}
inline bool sgemm_coalesced(int M, int N, int K, float alpha, const float* A, const float* B,
                            float beta, float* C) {
  dim3 block(32, 32), grid(ceil_div(N, 32), ceil_div(M, 32));
  sgemm_coalesced_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// ------------------------------------------------------------------ v3 shared-memory tiling
// Each 32x32 block stages 32x32 tiles of A and B in shared memory, so every global element
// loaded is reused 32 times from shared memory. Arithmetic intensity w.r.t. DRAM goes from
// ~0.25 FLOP/byte to ~8 FLOP/byte. Now the limit is shared-memory bandwidth: 2 shared loads
// per FMA.
constexpr int T3 = 32;
__global__ void sgemm_smem_kernel(int M, int N, int K, float alpha, const float* A, const float* B,
                                  float beta, float* C) {
  __shared__ float As[T3][T3];
  __shared__ float Bs[T3][T3];
  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * T3 + ty, col = blockIdx.x * T3 + tx;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T3) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[size_t(row) * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[size_t(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < T3; ++k) acc += As[ty][k] * Bs[k][tx];  // As: broadcast, Bs: conflict-free
    __syncthreads();
  }
  if (row < M && col < N) store_c(C, size_t(row) * N + col, acc, alpha, beta);
}
inline bool sgemm_smem_tiled(int M, int N, int K, float alpha, const float* A, const float* B,
                             float beta, float* C) {
  dim3 block(T3, T3), grid(ceil_div(N, T3), ceil_div(M, T3));
  sgemm_smem_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// ------------------------------------------------------------------ v4 2D register tiling
// Block tile BM x BN = 128 x 128, K-step BK = 8, 256 threads, each computing TM x TN = 8 x 8
// outputs held in 64 registers. Per k step a thread loads 8 A values + 8 B values from
// shared memory and does 64 FMAs: 16 shared loads per 64 FMAs (vs 2 per 1 in v3).
// As is stored transposed (As[k][m]) so the 8 A values a thread needs are contiguous.
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
constexpr int NT4 = (BM / TM) * (BN / TN);  // 256 threads

__global__ void __launch_bounds__(NT4) sgemm_reg_kernel(int M, int N, int K, float alpha,
                                                        const float* A, const float* B, float beta,
                                                        float* C) {
  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];
  const int t = threadIdx.x;
  const int trow = t / (BN / TN), tcol = t % (BN / TN);
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

  float acc[TM][TN] = {};
  float regM[TM], regN[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: BM x BK = 1024 elements, 4 per thread. Consecutive threads read consecutive k.
#pragma unroll
    for (int i = 0; i < (BM * BK) / NT4; ++i) {
      int e = t + i * NT4, r = e / BK, c = e % BK;
      As[c][r] = (bm + r < M && k0 + c < K) ? A[size_t(bm + r) * K + k0 + c] : 0.f;
    }
    // B tile: BK x BN = 1024 elements, 4 per thread. Consecutive threads read consecutive n.
#pragma unroll
    for (int i = 0; i < (BK * BN) / NT4; ++i) {
      int e = t + i * NT4, r = e / BN, c = e % BN;
      Bs[r][c] = (k0 + r < K && bn + c < N) ? B[size_t(k0 + r) * N + bn + c] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) regM[i] = As[k][trow * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) regN[j] = Bs[k][tcol * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += regM[i] * regN[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int r = bm + trow * TM + i;
    if (r >= M) break;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int c = bn + tcol * TN + j;
      if (c < N) store_c(C, size_t(r) * N + c, acc[i][j], alpha, beta);
    }
  }
}
inline bool sgemm_reg_tiled(int M, int N, int K, float alpha, const float* A, const float* B,
                            float beta, float* C) {
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  sgemm_reg_kernel<<<grid, NT4>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// ------------------------------------------------------------------ v5 vectorised
// v4 + 128-bit (float4) global loads/stores and float4 shared-memory reads. Fewer load
// instructions -> less pressure on the LSU / MIO pipe. Needs K % 4 == 0 and N % 4 == 0 so
// every float4 is 16-byte aligned and either fully in or fully out of bounds; otherwise it
// falls back to v4.
__global__ void __launch_bounds__(NT4) sgemm_vec_kernel(int M, int N, int K, float alpha,
                                                        const float* A, const float* B, float beta,
                                                        float* C) {
  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Bs[BK][BN];
  const int t = threadIdx.x;
  const int trow = t / (BN / TN), tcol = t % (BN / TN);
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  // A tile 128 x 8 = 256 float4: thread t loads row t/2, columns (t%2)*4 .. +3
  const int a_r = t / 2, a_c = (t % 2) * 4;
  // B tile 8 x 128 = 256 float4: thread t loads row t/32, columns (t%32)*4 .. +3
  const int b_r = t / 32, b_c = (t % 32) * 4;

  float acc[TM][TN] = {};
  float regM[TM], regN[TN];
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k0 = 0; k0 < K; k0 += BK) {
    float4 a = (bm + a_r < M && k0 + a_c < K)
                   ? *reinterpret_cast<const float4*>(&A[size_t(bm + a_r) * K + k0 + a_c])
                   : zero4;
    As[a_c + 0][a_r] = a.x;  // transpose into shared memory
    As[a_c + 1][a_r] = a.y;
    As[a_c + 2][a_r] = a.z;
    As[a_c + 3][a_r] = a.w;
    float4 b = (k0 + b_r < K && bn + b_c < N)
                   ? *reinterpret_cast<const float4*>(&B[size_t(k0 + b_r) * N + bn + b_c])
                   : zero4;
    *reinterpret_cast<float4*>(&Bs[b_r][b_c]) = b;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; i += 4) {
        float4 v = *reinterpret_cast<const float4*>(&As[k][trow * TM + i]);
        regM[i] = v.x; regM[i + 1] = v.y; regM[i + 2] = v.z; regM[i + 3] = v.w;
      }
#pragma unroll
      for (int j = 0; j < TN; j += 4) {
        float4 v = *reinterpret_cast<const float4*>(&Bs[k][tcol * TN + j]);
        regN[j] = v.x; regN[j + 1] = v.y; regN[j + 2] = v.z; regN[j + 3] = v.w;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += regM[i] * regN[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int r = bm + trow * TM + i;
    if (r >= M) break;
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      int c = bn + tcol * TN + j;
      if (c >= N) break;
      float4* p = reinterpret_cast<float4*>(&C[size_t(r) * N + c]);
      float4 o = make_float4(alpha * acc[i][j], alpha * acc[i][j + 1], alpha * acc[i][j + 2],
                             alpha * acc[i][j + 3]);
      if (beta != 0.f) {
        float4 old = *p;
        o.x += beta * old.x; o.y += beta * old.y; o.z += beta * old.z; o.w += beta * old.w;
      }
      *p = o;
    }
  }
}
inline bool sgemm_vectorized(int M, int N, int K, float alpha, const float* A, const float* B,
                             float beta, float* C) {
  if (K % 4 || N % 4) return sgemm_reg_tiled(M, N, K, alpha, A, B, beta, C);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  sgemm_vec_kernel<<<grid, NT4>>>(M, N, K, alpha, A, B, beta, C);
  return true;
}

// The MLP's "own" backend uses this. Shape-based dispatch: the 128x128 register-tiled kernels
// waste most of each tile when N or M is tiny (the NumPy-compat net has N = 10), so skinny
// problems go to the 32x32 shared-memory kernel instead.
//
// Split-K: when the output is small but K is long (the weight gradient A^T * dZ has K = batch
// size = 41000), there are too few output tiles to fill the GPU. Each block then handles one
// K-slice (blockIdx.z) and atomically adds its partial tile into a zeroed C.
__global__ void sgemm_smem_splitk_kernel(int M, int N, int K, int k_per_split, float alpha,
                                         const float* A, const float* B, float* C) {
  __shared__ float As[T3][T3];
  __shared__ float Bs[T3][T3];
  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * T3 + ty, col = blockIdx.x * T3 + tx;
  int kb = blockIdx.z * k_per_split, ke = min(K, kb + k_per_split);
  float acc = 0.f;
  for (int k0 = kb; k0 < ke; k0 += T3) {
    As[ty][tx] = (row < M && k0 + tx < ke) ? A[size_t(row) * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < ke && col < N) ? B[size_t(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < T3; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) atomicAdd(&C[size_t(row) * N + col], alpha * acc);
}
inline void sgemm_smem_splitk(int M, int N, int K, float alpha, const float* A, const float* B, float* C) {
  int tiles = ceil_div(M, T3) * ceil_div(N, T3);
  int splits = std::max(1, std::min(ceil_div(K, 1024), ceil_div(160, tiles)));  // aim for ~160 blocks
  int kps = ceil_div(ceil_div(K, splits), T3) * T3;
  splits = ceil_div(K, kps);
  CUDA_CHECK(cudaMemsetAsync(C, 0, size_t(M) * N * sizeof(float)));
  dim3 block(T3, T3), grid(ceil_div(N, T3), ceil_div(M, T3), splits);
  sgemm_smem_splitk_kernel<<<grid, block>>>(M, N, K, kps, alpha, A, B, C);
}

inline bool sgemm_best(int M, int N, int K, float alpha, const float* A, const float* B,
                       float beta, float* C) {
  if (N < 64 || M < 64) {
    int tiles = ceil_div(M, T3) * ceil_div(N, T3);
    if (beta == 0.f && tiles < 80 && K >= 4096) {
      sgemm_smem_splitk(M, N, K, alpha, A, B, C);
      return true;
    }
    return sgemm_smem_tiled(M, N, K, alpha, A, B, beta, C);
  }
  return sgemm_vectorized(M, N, K, alpha, A, B, beta, C);
}

// Out-of-place transpose used by the MLP to form A^T / B^T before calling sgemm_best.
// Same algorithm as transpose_tiled_kernel<1> in src/transpose.cu.
__global__ void transpose_padded_kernel(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8)
    if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[size_t(y + j) * cols + x];
  __syncthreads();
  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8)
    if (x < rows && y + j < cols) out[size_t(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}
inline void transpose_device(const float* in, float* out, int rows, int cols) {
  transpose_padded_kernel<<<dim3(ceil_div(cols, 32), ceil_div(rows, 32)), dim3(32, 8)>>>(in, out, rows, cols);
}
