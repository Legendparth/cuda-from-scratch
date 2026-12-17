// Phase 4: MLP for MNIST on the GPU, a port of the NumPy MLP in
// github.com/Legendparth/Basic_Neural_network_from_scratch (Neural_Network_5.py).
//
// Architecture: Linear -> ReLU -> ... -> Linear -> softmax cross-entropy, SGD.
// --numpy-compat reproduces the NumPy setup exactly (see usage()); the defaults are a
// mini-batch configuration that trains a wider net faster.
//
// Data: by default the dataset is uploaded to the GPU once and each batch is gathered there
// (gather_rows_kernel); --host-batches restores the per-batch CPU gather + copy for comparison.
//
// Backends:
//   cpu    : plain C++ reference (also used by --check). Not NumPy: time NumPy separately.
//   own    : your GEMM (include/sgemm_kernels.cuh) + your elementwise kernels below
//   cublas : cuBLAS GEMM + your elementwise kernels below
//
// Usage: ./mlp --help
//
// Memory layout (row-major): activations are [batch x features], W is [in x out], b is [out].
//   forward : A[l+1] = act(A[l] * W[l] + b[l])
//   backward: dZ[L]  = grad_scale * (softmax(A[L]) - onehot(y)) / m
//             dW[l]  = A[l]^T * dZ[l+1],  db[l] = column sums of dZ[l+1]
//             dZ[l]  = (dZ[l+1] * W[l]^T) .* (A[l] > 0)
#include <cublas_v2.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>

#include "common.cuh"
#include "mnist.h"
#include "sgemm_kernels.cuh"

#define CUBLAS_CHECK(call)                                                               \
  do {                                                                                   \
    cublasStatus_t s_ = (call);                                                          \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                   \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s_), __FILE__, __LINE__);   \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

// ============================================================ operation interface
struct Ops {
  virtual ~Ops() = default;
  // C[MxN] = op(A) * op(B), op = transpose if tA/tB. Row-major. Overwrites C.
  virtual void gemm(bool tA, bool tB, int M, int N, int K, const float* A, const float* B, float* C) = 0;
  // A[m x n] = A + b (broadcast over rows), then ReLU if relu. In place.
  virtual void bias_act(float* A, const float* b, int m, int n, bool relu) = 0;
  // dlogits = scale * (softmax(logits) - onehot(labels)) / m; *loss_sum += sum of -log p[label].
  // scale = 1 is the true cross-entropy gradient; the NumPy repo uses 2 (see --numpy-compat).
  virtual void softmax_ce(const float* logits, const int* labels, float* dlogits, float* loss_sum, int m, int n,
                          float scale) = 0;
  // dA[i] *= (A[i] > 0). In place.
  virtual void relu_bwd(float* dA, const float* A, int count) = 0;
  // db[j] = sum_i dZ[i][j], dZ is m x n.
  virtual void bias_grad(const float* dZ, float* db, int m, int n) = 0;
  // W -= lr * dW.
  virtual void sgd(float* W, const float* dW, float lr, int count) = 0;
  virtual void sync() {}
  virtual bool on_gpu() const = 0;
};

// ============================================================ CPU reference
struct CpuOps : Ops {
  bool on_gpu() const override { return false; }
  void gemm(bool tA, bool tB, int M, int N, int K, const float* A, const float* B, float* C) override {
    for (int i = 0; i < M * N; ++i) C[i] = 0.f;
    for (int i = 0; i < M; ++i)
      for (int k = 0; k < K; ++k) {
        float a = tA ? A[size_t(k) * M + i] : A[size_t(i) * K + k];
        float* c = C + size_t(i) * N;
        if (!tB) {
          const float* b = B + size_t(k) * N;
          for (int j = 0; j < N; ++j) c[j] += a * b[j];
        } else {
          for (int j = 0; j < N; ++j) c[j] += a * B[size_t(j) * K + k];
        }
      }
  }
  void bias_act(float* A, const float* b, int m, int n, bool relu) override {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        float v = A[i * n + j] + b[j];
        A[i * n + j] = relu && v < 0.f ? 0.f : v;
      }
  }
  void softmax_ce(const float* logits, const int* labels, float* d, float* loss_sum, int m, int n,
                  float scale) override {
    for (int i = 0; i < m; ++i) {
      const float* z = logits + i * n;
      float mx = z[0];
      for (int j = 1; j < n; ++j) mx = std::max(mx, z[j]);  // subtract max for stability
      double s = 0;
      for (int j = 0; j < n; ++j) s += std::exp(double(z[j] - mx));
      for (int j = 0; j < n; ++j) {
        float p = float(std::exp(double(z[j] - mx)) / s);
        d[i * n + j] = scale * (p - (j == labels[i] ? 1.f : 0.f)) / m;
      }
      *loss_sum += float(-(z[labels[i]] - mx - std::log(s)));
    }
  }
  void relu_bwd(float* dA, const float* A, int count) override {
    for (int i = 0; i < count; ++i)
      if (A[i] <= 0.f) dA[i] = 0.f;
  }
  void bias_grad(const float* dZ, float* db, int m, int n) override {
    for (int j = 0; j < n; ++j) db[j] = 0.f;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) db[j] += dZ[i * n + j];
  }
  void sgd(float* W, const float* dW, float lr, int count) override {
    for (int i = 0; i < count; ++i) W[i] -= lr * dW[i];
  }
};

// ============================================================ GPU: elementwise kernels
// `./mlp --check --backend cublas` compares every gradient with the CPU reference.
constexpr int EB = 256;

__global__ void bias_act_kernel(float* A, const float* b, int m, int n, bool relu) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * n) return;
  float v = A[i] + b[i % n];
  A[i] = relu ? fmaxf(v, 0.f) : v;
}
static void gpu_bias_act(float* A, const float* b, int m, int n, bool relu) {
  bias_act_kernel<<<ceil_div(m * n, EB), EB>>>(A, b, m, n, relu);
}

// One warp per row (n = 10 classes fits easily; loops handle any n). Max and sum are
// reduced with __shfl_xor_sync so every lane ends up with the result. Subtracting the max
// keeps exp() from overflowing for large logits; log-sum-exp gives the loss directly.
__global__ void softmax_ce_kernel(const float* logits, const int* labels, float* d, float* loss_sum,
                                  int m, int n, float scale) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= m) return;
  const float* z = logits + size_t(row) * n;
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) mx = fmaxf(mx, z[j]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.f;
  for (int j = lane; j < n; j += 32) sum += __expf(z[j] - mx);
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  int y = labels[row];
  float inv_m = scale / m;
  for (int j = lane; j < n; j += 32) {
    float p = __expf(z[j] - mx) / sum;
    d[size_t(row) * n + j] = (p - (j == y ? 1.f : 0.f)) * inv_m;
  }
  if (lane == 0) atomicAdd(loss_sum, -(z[y] - mx - logf(sum)));
}
static void gpu_softmax_ce(const float* logits, const int* labels, float* d, float* loss_sum, int m, int n,
                           float scale) {
  const int rows_per_block = EB / 32;
  softmax_ce_kernel<<<ceil_div(m, rows_per_block), EB>>>(logits, labels, d, loss_sum, m, n, scale);
}

__global__ void relu_bwd_kernel(float* dA, const float* A, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && A[i] <= 0.f) dA[i] = 0.f;
}
static void gpu_relu_bwd(float* dA, const float* A, int count) {
  relu_bwd_kernel<<<ceil_div(count, EB), EB>>>(dA, A, count);
}

// Column sums. Threads in x cover columns (coalesced reads along a row); blockIdx.y splits
// the rows into chunks of BG_ROWS so a full batch (m = 41000, n = 10) still spreads over many
// blocks. Each block adds its partial sum with one atomicAdd per column, so db is zeroed first.
constexpr int BG_ROWS = 256;
__global__ void bias_grad_kernel(const float* dZ, float* db, int m, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  int r0 = blockIdx.y * BG_ROWS, r1 = min(m, r0 + BG_ROWS);
  float s = 0.f;
  for (int i = r0; i < r1; ++i) s += dZ[size_t(i) * n + j];
  atomicAdd(&db[j], s);
}
static void gpu_bias_grad(const float* dZ, float* db, int m, int n) {
  CUDA_CHECK(cudaMemsetAsync(db, 0, n * sizeof(float)));
  int bx = std::min(n, 128);
  bias_grad_kernel<<<dim3(ceil_div(n, bx), ceil_div(m, BG_ROWS)), bx>>>(dZ, db, m, n);
}

__global__ void sgd_kernel(float* W, const float* dW, float lr, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) W[i] -= lr * dW[i];
}
static void gpu_sgd(float* W, const float* dW, float lr, int count) {
  sgd_kernel<<<ceil_div(count, EB), EB>>>(W, dW, lr, count);
}

struct GpuOpsBase : Ops {
  bool on_gpu() const override { return true; }
  void bias_act(float* A, const float* b, int m, int n, bool relu) override { gpu_bias_act(A, b, m, n, relu); }
  void softmax_ce(const float* z, const int* y, float* d, float* loss, int m, int n, float scale) override {
    gpu_softmax_ce(z, y, d, loss, m, n, scale);
  }
  void relu_bwd(float* dA, const float* A, int count) override { gpu_relu_bwd(dA, A, count); }
  void bias_grad(const float* dZ, float* db, int m, int n) override { gpu_bias_grad(dZ, db, m, n); }
  void sgd(float* W, const float* dW, float lr, int count) override { gpu_sgd(W, dW, lr, count); }
  void sync() override { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); }
};

// Version A: own GEMM. Backward needs A^T*B and A*B^T; sgemm_best only does A*B, so the
// transposed operand is materialised with the padded transpose kernel first. This costs one
// extra read+write of that operand; a GEMM templated on the layout would avoid it (stretch).
struct OwnGemmOps : GpuOpsBase {
  float* scratch = nullptr;
  size_t cap = 0;
  ~OwnGemmOps() override { if (scratch) cudaFree(scratch); }
  float* buf(size_t n) {
    if (n > cap) {
      if (scratch) CUDA_CHECK(cudaFree(scratch));
      CUDA_CHECK(cudaMalloc(&scratch, n * sizeof(float)));
      cap = n;
    }
    return scratch;
  }
  void gemm(bool tA, bool tB, int M, int N, int K, const float* A, const float* B, float* C) override {
    const float* a = A;
    const float* b = B;
    if (tA) {  // A is stored K x M
      float* t = buf(size_t(K) * M);
      transpose_device(A, t, K, M);
      a = t;
    } else if (tB) {  // B is stored N x K (never both in this MLP)
      float* t = buf(size_t(N) * K);
      transpose_device(B, t, N, K);
      b = t;
    }
    sgemm_best(M, N, K, 1.f, a, b, 0.f, C);
  }
};

// Version B: cuBLAS GEMM.
struct CublasOps : GpuOpsBase {
  cublasHandle_t h{};
  CublasOps() {
    CUBLAS_CHECK(cublasCreate(&h));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  }
  ~CublasOps() override { cublasDestroy(h); }
  // Row-major C = op(A) op(B) equals column-major C^T = op(B)^T op(A)^T; a row-major buffer
  // seen as column-major is already transposed, so pass B first and keep the op flags.
  void gemm(bool tA, bool tB, int M, int N, int K, const float* A, const float* B, float* C) override {
    const float one = 1.f, zero = 0.f;
    CUBLAS_CHECK(cublasSgemm(h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K,
                             &one, B, tB ? K : N, A, tA ? M : K, &zero, C, N));
  }
};

// ============================================================ memory helpers
template <class T>
static T* mem_alloc(size_t n, bool gpu) {
  if (gpu) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
  }
  return new T[n]();
}
template <class T>
static void mem_free(T* p, bool gpu) {
  if (gpu) CUDA_CHECK(cudaFree(p));
  else delete[] p;
}
template <class T>
static void copy_in(T* dst, const T* src, size_t n, bool gpu) {
  if (gpu) CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
  else std::memcpy(dst, src, n * sizeof(T));
}
template <class T>
static void copy_out(T* dst, const T* src, size_t n, bool gpu) {
  if (gpu) CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost));
  else std::memcpy(dst, src, n * sizeof(T));
}

// ============================================================ model
// Gather rows idx[0..m) of a device-resident dataset into the input batch (and labels).
// This replaces the per-batch host gather + cudaMemcpy: the dataset is uploaded once.
__global__ void gather_rows_kernel(const float* X, const int* Y, const int* idx, float* out, int* yout,
                                   int m, int f) {
  int row = blockIdx.y;
  int src = idx[row];
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < f; j += blockDim.x * gridDim.x)
    out[size_t(row) * f + j] = X[size_t(src) * f + j];
  if (blockIdx.x == 0 && threadIdx.x == 0) yout[row] = Y[src];
}

// A dataset copied to the GPU once.
struct DevSet {
  float* X = nullptr;
  int* y = nullptr;
  int* idx = nullptr;  // order of samples for the current epoch
  int n = 0, f = 0;
  explicit DevSet(const MnistSet& d) : n(d.n), f(d.rows * d.cols) {
    CUDA_CHECK(cudaMalloc(&X, d.images.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&idx, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(X, d.images.data(), d.images.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y, d.labels.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    set_order(id);
  }
  void set_order(const std::vector<int>& id) {
    CUDA_CHECK(cudaMemcpy(idx, id.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  }
  ~DevSet() { cudaFree(X); cudaFree(y); cudaFree(idx); }
  DevSet(const DevSet&) = delete;
  DevSet& operator=(const DevSet&) = delete;
};

struct Mlp {
  std::vector<int> sz;  // layer sizes, e.g. {784, 128, 10}
  int L = 0, maxB = 0;
  bool gpu = false;
  float grad_scale = 1.f;
  std::vector<float*> W, b, dW, db, A, dZ;  // A[0] is the input batch
  int* y = nullptr;
  float* loss = nullptr;

  Mlp(const std::vector<int>& sizes, int max_batch, bool on_gpu, const std::vector<std::vector<float>>& w0)
      : sz(sizes), L(int(sizes.size()) - 1), maxB(max_batch), gpu(on_gpu) {
    for (int l = 0; l < L; ++l) {
      size_t nw = size_t(sz[l]) * sz[l + 1];
      W.push_back(mem_alloc<float>(nw, gpu));
      dW.push_back(mem_alloc<float>(nw, gpu));
      b.push_back(mem_alloc<float>(sz[l + 1], gpu));  // biases start at 0
      db.push_back(mem_alloc<float>(sz[l + 1], gpu));
      copy_in(W[l], w0[l].data(), nw, gpu);
    }
    for (int l = 0; l <= L; ++l) {
      A.push_back(mem_alloc<float>(size_t(maxB) * sz[l], gpu));
      dZ.push_back(mem_alloc<float>(size_t(maxB) * sz[l], gpu));
    }
    y = mem_alloc<int>(maxB, gpu);
    loss = mem_alloc<float>(1, gpu);
  }
  ~Mlp() {
    for (int l = 0; l < L; ++l) { mem_free(W[l], gpu); mem_free(dW[l], gpu); mem_free(b[l], gpu); mem_free(db[l], gpu); }
    for (int l = 0; l <= L; ++l) { mem_free(A[l], gpu); mem_free(dZ[l], gpu); }
    mem_free(y, gpu);
    mem_free(loss, gpu);
  }

  void forward(Ops& op, int m) {
    for (int l = 0; l < L; ++l) {
      op.gemm(false, false, m, sz[l + 1], sz[l], A[l], W[l], A[l + 1]);
      op.bias_act(A[l + 1], b[l], m, sz[l + 1], l < L - 1);
    }
  }
  void backward(Ops& op, int m) {
    op.softmax_ce(A[L], y, dZ[L], loss, m, sz[L], grad_scale);
    for (int l = L - 1; l >= 0; --l) {
      op.gemm(true, false, sz[l], sz[l + 1], m, A[l], dZ[l + 1], dW[l]);
      op.bias_grad(dZ[l + 1], db[l], m, sz[l + 1]);
      if (l > 0) {
        op.gemm(false, true, m, sz[l], sz[l + 1], dZ[l + 1], W[l], dZ[l]);
        op.relu_bwd(dZ[l], A[l], m * sz[l]);
      }
    }
  }
  void update(Ops& op, float lr) {
    for (int l = 0; l < L; ++l) {
      op.sgd(W[l], dW[l], lr, sz[l] * sz[l + 1]);
      op.sgd(b[l], db[l], lr, sz[l + 1]);
    }
  }
  // Host path: gather on the CPU, copy the batch (used by the cpu backend and --host-batches).
  void load_batch(const MnistSet& d, const int* idx, int m, std::vector<float>& xb, std::vector<int>& yb) {
    const int f = sz[0];
    for (int i = 0; i < m; ++i) {
      std::memcpy(&xb[size_t(i) * f], &d.images[size_t(idx[i]) * f], f * sizeof(float));
      yb[i] = d.labels[idx[i]];
    }
    copy_in(A[0], xb.data(), size_t(m) * f, gpu);
    copy_in(y, yb.data(), m, gpu);
  }
  // Device path: rows [start, start + m) of the epoch order, gathered on the GPU.
  void load_batch(const DevSet& d, int start, int m) {
    int bx = 256;
    gather_rows_kernel<<<dim3(ceil_div(d.f, bx), m), bx>>>(d.X, d.y, d.idx + start, A[0], y, m, d.f);
  }
};

// "he": randn * sqrt(2 / fan_in).  "uniform": rand - 0.5 in [-0.5, 0.5), the NumPy repo's init
// (np.random.rand(n_neurons, n_inputs) - 0.5). Same distribution, different RNG stream.
static std::vector<std::vector<float>> init_weights(const std::vector<int>& sz, unsigned seed,
                                                    const std::string& mode) {
  std::mt19937 rng(seed);
  std::vector<std::vector<float>> w;
  for (size_t l = 0; l + 1 < sz.size(); ++l) {
    std::normal_distribution<float> nd(0.f, std::sqrt(2.f / sz[l]));
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> m(size_t(sz[l]) * sz[l + 1]);
    for (auto& x : m) x = mode == "uniform" ? ud(rng) : nd(rng);
    w.push_back(std::move(m));
  }
  return w;
}

// Kaggle "digit-recognizer" train.csv (header, then label,pixel0..pixel783), as used by the
// NumPy repo. Shuffled with `seed`, the first `holdout` rows become the test set.
static bool load_kaggle_csv(const std::string& path, int holdout, unsigned seed, MnistSet& train, MnistSet& test) {
  std::ifstream in(path);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
  std::string line;
  std::getline(in, line);  // header
  std::vector<std::vector<unsigned char>> rows;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::vector<unsigned char> r;
    r.reserve(785);
    const char* p = line.c_str();
    while (*p) {
      r.push_back(static_cast<unsigned char>(std::strtol(p, const_cast<char**>(&p), 10)));
      if (*p == ',') ++p;
      else if (*p) ++p;
    }
    if (r.size() != 785) { std::fprintf(stderr, "bad CSV row (%zu values)\n", r.size()); return false; }
    rows.push_back(std::move(r));
  }
  std::mt19937 rng(seed);
  std::shuffle(rows.begin(), rows.end(), rng);
  auto fill = [&](MnistSet& s, size_t a, size_t b) {
    s.n = int(b - a); s.rows = 28; s.cols = 28;
    s.images.resize(size_t(s.n) * 784);
    s.labels.resize(s.n);
    for (size_t i = a; i < b; ++i) {
      s.labels[i - a] = rows[i][0];
      for (int j = 0; j < 784; ++j) s.images[(i - a) * 784 + j] = rows[i][1 + j] / 255.f;
    }
  };
  fill(test, 0, size_t(holdout));
  fill(train, size_t(holdout), rows.size());
  return true;
}

static float accuracy_of(const std::vector<float>& logits, const std::vector<int>& labels, int m, int c) {
  int correct = 0;
  for (int i = 0; i < m; ++i) {
    const float* z = &logits[size_t(i) * c];
    correct += int(std::max_element(z, z + c) - z) == labels[i];
  }
  return float(correct) / m;
}

// Host-path evaluation (cpu backend / --host-batches).
static float evaluate(Mlp& net, Ops& op, const MnistSet& d) {
  std::vector<int> idx(d.n);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> xb(size_t(net.maxB) * net.sz[0]), logits(size_t(net.maxB) * net.sz[net.L]);
  std::vector<int> yb(net.maxB);
  int correct = 0;
  for (int s = 0; s < d.n; s += net.maxB) {
    int m = std::min(net.maxB, d.n - s);
    net.load_batch(d, &idx[s], m, xb, yb);
    net.forward(op, m);
    copy_out(logits.data(), net.A[net.L], size_t(m) * net.sz[net.L], net.gpu);
    correct += int(std::lround(accuracy_of(logits, yb, m, net.sz[net.L]) * m));
  }
  return float(correct) / d.n;
}

// Device-path evaluation: the set stays on the GPU; only logits come back.
static float evaluate(Mlp& net, Ops& op, DevSet& d, const MnistSet& host) {
  std::vector<int> id(d.n);
  std::iota(id.begin(), id.end(), 0);
  d.set_order(id);
  const int c = net.sz[net.L];
  std::vector<float> logits(size_t(net.maxB) * c);
  int correct = 0;
  for (int s = 0; s < d.n; s += net.maxB) {
    int m = std::min(net.maxB, d.n - s);
    net.load_batch(d, s, m);
    net.forward(op, m);
    copy_out(logits.data(), net.A[net.L], size_t(m) * c, true);
    std::vector<int> lab(host.labels.begin() + s, host.labels.begin() + s + m);
    correct += int(std::lround(accuracy_of(logits, lab, m, c) * m));
  }
  return float(correct) / d.n;
}

// ============================================================ main
struct Args {
  std::string backend = "cublas";
  std::vector<int> layers = {784, 128, 10};
  int epochs = 10, batch = 64;  // batch 0 = full batch (all training samples per step)
  float lr = 0.1f, grad_scale = 1.f;
  unsigned seed = 42;
  std::string init = "he", data = "mnist", csv = std::string(DATA_DIR) + "/train.csv";
  int holdout = 1000, print_every = 1;
  bool check = false, host_batches = false;
};

static void usage() {
  std::printf(
      "Usage: ./mlp [options]\n"
      "  --backend own|cublas|cpu   --layers 784,128,10   --epochs N   --batch B (0 = full batch)\n"
      "  --lr F   --seed S   --init he|uniform   --grad-scale F\n"
      "  --data mnist|csv   --csv PATH (Kaggle train.csv)   --holdout N   --print-every N\n"
      "  --host-batches   gather batches on the CPU and copy each one (old path, for comparison)\n"
      "  --check          gradient check of one batch vs the CPU reference\n"
      "  --numpy-compat   reproduce Legendparth/Basic_Neural_network_from_scratch:\n"
      "                   784-10-10-10, uniform init, full batch, 500 iterations, lr 0.1,\n"
      "                   output gradient 2*(p - y), Kaggle train.csv with 1000 held out\n");
}

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (k == "--backend") a.backend = val();
    else if (k == "--epochs") a.epochs = std::stoi(val());
    else if (k == "--batch") a.batch = std::stoi(val());
    else if (k == "--lr") a.lr = std::stof(val());
    else if (k == "--seed") a.seed = unsigned(std::stoul(val()));
    else if (k == "--init") a.init = val();
    else if (k == "--grad-scale") a.grad_scale = std::stof(val());
    else if (k == "--data") a.data = val();
    else if (k == "--csv") { a.csv = val(); a.data = "csv"; }
    else if (k == "--holdout") a.holdout = std::stoi(val());
    else if (k == "--print-every") a.print_every = std::stoi(val());
    else if (k == "--host-batches") a.host_batches = true;
    else if (k == "--check") a.check = true;
    else if (k == "--numpy-compat") {
      a.layers = {784, 10, 10, 10};
      a.init = "uniform";
      a.batch = 0;
      a.epochs = 500;
      a.lr = 0.1f;
      a.grad_scale = 2.f;
      a.data = "csv";
      a.holdout = 1000;
      a.print_every = 50;
    } else if (k == "--layers") {
      a.layers.clear();
      std::stringstream ss(val());
      std::string t;
      while (std::getline(ss, t, ',')) a.layers.push_back(std::stoi(t));
    } else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
    else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); usage(); std::exit(1); }
  }
  if (a.layers.size() < 2 || a.layers.front() != 784 || a.layers.back() != 10) {
    std::fprintf(stderr, "--layers must start with 784 and end with 10\n");
    std::exit(1);
  }
  return a;
}

static std::unique_ptr<Ops> make_ops(const std::string& name) {
  if (name == "cpu") return std::make_unique<CpuOps>();
  if (name == "own") return std::make_unique<OwnGemmOps>();
  if (name == "cublas") return std::make_unique<CublasOps>();
  std::fprintf(stderr, "unknown backend %s\n", name.c_str());
  std::exit(1);
}

static std::string join(const std::vector<int>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "-" : "") + std::to_string(v[i]);
  return s;
}

// One batch through CPU and GPU from identical weights; compare loss and every gradient.
static int grad_check(const Args& a, const MnistSet& train) {
  const int B = a.batch;
  auto w0 = init_weights(a.layers, a.seed, a.init);
  CpuOps cpu;
  auto gpu = make_ops(a.backend == "cpu" ? "cublas" : a.backend);
  Mlp nc(a.layers, B, false, w0), ng(a.layers, B, true, w0);
  nc.grad_scale = ng.grad_scale = a.grad_scale;
  std::vector<int> idx(B);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> xb(size_t(B) * 784);
  std::vector<int> yb(B);
  nc.load_batch(train, idx.data(), B, xb, yb);
  ng.load_batch(train, idx.data(), B, xb, yb);
  for (Mlp* n : {&nc, &ng}) {
    Ops& op = n->gpu ? *gpu : static_cast<Ops&>(cpu);
    n->forward(op, B);
    n->backward(op, B);
    op.sync();
  }
  bool ok = true;
  auto cmp = [&](const char* name, int l, const float* hc, const float* dg, size_t cnt) {
    std::vector<float> c(hc, hc + cnt), g(cnt);
    copy_out(g.data(), dg, cnt, true);
    float err = max_abs_err(c, g), tol = 1e-4f + 1e-3f * max_abs(c);
    std::printf("  %-6s layer %d  max_abs_err=%.3e  %s\n", name, l, err, err <= tol ? "ok" : "MISMATCH");
    ok = ok && err <= tol;
  };
  std::printf("gradient check (%s vs cpu), batch=%d\n", a.backend.c_str(), B);
  cmp("loss", -1, nc.loss, ng.loss, 1);
  cmp("logits", int(a.layers.size()) - 1, nc.A.back(), ng.A.back(), size_t(B) * 10);
  for (int l = 0; l < nc.L; ++l) {
    cmp("dW", l, nc.dW[l], ng.dW[l], size_t(a.layers[l]) * a.layers[l + 1]);
    cmp("db", l, nc.db[l], ng.db[l], a.layers[l + 1]);
  }
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  DeviceInfo dev = query_device();
  MnistSet train, test;
  const std::string dir = DATA_DIR;
  if (a.data == "csv") {
    if (!load_kaggle_csv(a.csv, a.holdout, a.seed, train, test)) return 1;
  } else if (!load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", train) ||
             !load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", test)) {
    return 1;
  }
  const int B = a.batch > 0 ? a.batch : train.n;
  if (a.check) {
    if (a.batch <= 0) a.batch = 64;
    return grad_check(a, train);
  }
  auto op = make_ops(a.backend);
  const bool resident = op->on_gpu() && !a.host_batches;
  std::printf("%s: %d train, %d test | layers %s | init %s | batch %d%s | lr %g | grad scale %g | backend %s | %s\n",
              a.data == "csv" ? "Kaggle CSV" : "MNIST", train.n, test.n, join(a.layers).c_str(), a.init.c_str(), B,
              a.batch > 0 ? "" : " (full)", a.lr, a.grad_scale, a.backend.c_str(),
              op->on_gpu() ? (resident ? "data resident on GPU" : "host batches") : "cpu");

  Mlp net(a.layers, B, op->on_gpu(), init_weights(a.layers, a.seed, a.init));
  net.grad_scale = a.grad_scale;
  std::unique_ptr<DevSet> dtrain, dtest;
  if (resident) {
    dtrain = std::make_unique<DevSet>(train);
    dtest = std::make_unique<DevSet>(test);
  }
  Csv csv("mlp.csv");  // columns reused: version=backend, size=config, time_ms=epoch time, metric=test acc
  const std::string config = (a.data == "csv" ? "csv_" : "mnist_") + join(a.layers) + "_b" + std::to_string(B) +
                             "_" + a.init + (resident ? "_resident" : "_hostbatch");
  std::vector<int> idx(train.n);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> xb(size_t(B) * 784);
  std::vector<int> yb(B);
  std::mt19937 rng(a.seed);
  const int nbatches = train.n / B;  // drops the last partial batch
  const bool full_batch = B == train.n;
  double total = 0;
  bool input_ready = false;

  for (int e = 1; e <= a.epochs; ++e) {
    if (!full_batch) {
      std::shuffle(idx.begin(), idx.end(), rng);  // full batch: order is irrelevant, as in NumPy
      if (resident) dtrain->set_order(idx);
    }
    float zero = 0.f;
    copy_in(net.loss, &zero, 1, net.gpu);
    op->sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int bi = 0; bi < nbatches; ++bi) {
      if (resident) {
        // Full batch: the input never changes, so gather once (found with Nsight Systems: the
        // per-iteration 128 MB gather was ~45% of GPU time). Evaluation overwrites A[0].
        if (!(full_batch && input_ready)) net.load_batch(*dtrain, bi * B, B);
        input_ready = full_batch;
      } else {
        net.load_batch(train, &idx[size_t(bi) * B], B, xb, yb);
      }
      net.forward(*op, B);
      net.backward(*op, B);
      net.update(*op, a.lr);
    }
    op->sync();
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    total += secs;
    if (e % a.print_every == 0 || e == 1 || e == a.epochs) {
      float loss_sum = 0.f;
      copy_out(&loss_sum, net.loss, 1, net.gpu);
      float acc = resident ? evaluate(net, *op, *dtest, test) : evaluate(net, *op, test);
      input_ready = false;
      std::printf("%s %4d  time %8.3f ms  train_loss %.4f  test_acc %.2f%%\n", full_batch ? "iter " : "epoch", e,
                  secs * 1e3, loss_sum / (nbatches * B), 100 * acc);
      csv.row(dev.name, "mlp_epoch" + std::to_string(e), a.backend, config, float(secs * 1e3), 100.0 * acc,
              "test_acc_pct", loss_sum / (nbatches * B), true, 0);
    }
  }
  std::printf("total training time %.3f s, mean %.3f ms per %s\n", total, 1e3 * total / a.epochs,
              full_batch ? "iteration" : "epoch");
  return 0;
}
