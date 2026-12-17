// Phase 4: MLP for MNIST on the GPU (port of your NumPy MLP).
//
// Architecture: Linear -> ReLU -> ... -> Linear -> softmax cross-entropy, mini-batch SGD.
// Set --layers to EXACTLY the sizes in your NumPy repo, and match its init, lr, batch size,
// epochs and shuffling so the accuracy comparison is honest.
//
// Backends:
//   cpu    : plain C++ reference (also used by --check). Not NumPy: time NumPy separately.
//   own    : your GEMM (include/sgemm_kernels.cuh) + your elementwise kernels below
//   cublas : cuBLAS GEMM + your elementwise kernels below
//
// Usage: ./mlp --backend own|cublas|cpu --layers 784,128,10 --epochs 10 --batch 64 --lr 0.1
//        ./mlp --check --backend cublas     gradient check of one batch vs the CPU reference
//
// Memory layout (row-major): activations are [batch x features], W is [in x out], b is [out].
//   forward : A[l+1] = act(A[l] * W[l] + b[l])
//   backward: dZ[L]  = (softmax(A[L]) - onehot(y)) / m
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
  // dlogits = (softmax(logits) - onehot(labels)) / m; *loss_sum += sum of -log p[label].
  virtual void softmax_ce(const float* logits, const int* labels, float* dlogits, float* loss_sum, int m, int n) = 0;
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
  void softmax_ce(const float* logits, const int* labels, float* d, float* loss_sum, int m, int n) override {
    for (int i = 0; i < m; ++i) {
      const float* z = logits + i * n;
      float mx = z[0];
      for (int j = 1; j < n; ++j) mx = std::max(mx, z[j]);  // subtract max for stability
      double s = 0;
      for (int j = 0; j < n; ++j) s += std::exp(double(z[j] - mx));
      for (int j = 0; j < n; ++j) {
        float p = float(std::exp(double(z[j] - mx)) / s);
        d[i * n + j] = (p - (j == labels[i] ? 1.f : 0.f)) / m;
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
                                  int m, int n) {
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
  float inv_m = 1.f / m;
  for (int j = lane; j < n; j += 32) {
    float p = __expf(z[j] - mx) / sum;
    d[size_t(row) * n + j] = (p - (j == y ? 1.f : 0.f)) * inv_m;
  }
  if (lane == 0) atomicAdd(loss_sum, -(z[y] - mx - logf(sum)));
}
static void gpu_softmax_ce(const float* logits, const int* labels, float* d, float* loss_sum, int m, int n) {
  const int rows_per_block = EB / 32;
  softmax_ce_kernel<<<ceil_div(m, rows_per_block), EB>>>(logits, labels, d, loss_sum, m, n);
}

__global__ void relu_bwd_kernel(float* dA, const float* A, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && A[i] <= 0.f) dA[i] = 0.f;
}
static void gpu_relu_bwd(float* dA, const float* A, int count) {
  relu_bwd_kernel<<<ceil_div(count, EB), EB>>>(dA, A, count);
}

// Column sums: one thread per column, looping down the rows. Adjacent threads read adjacent
// columns of the same row, so every load is coalesced. m is the batch size (small), so this
// is cheap; for huge m you'd split rows across blocks and reduce like src/reduction.cu.
__global__ void bias_grad_kernel(const float* dZ, float* db, int m, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  float s = 0.f;
  for (int i = 0; i < m; ++i) s += dZ[size_t(i) * n + j];
  db[j] = s;
}
static void gpu_bias_grad(const float* dZ, float* db, int m, int n) {
  bias_grad_kernel<<<ceil_div(n, EB), EB>>>(dZ, db, m, n);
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
  void softmax_ce(const float* z, const int* y, float* d, float* loss, int m, int n) override { gpu_softmax_ce(z, y, d, loss, m, n); }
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
struct Mlp {
  std::vector<int> sz;  // layer sizes, e.g. {784, 128, 10}
  int L = 0, maxB = 0;
  bool gpu = false;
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
    op.softmax_ce(A[L], y, dZ[L], loss, m, sz[L]);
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
  void load_batch(const MnistSet& d, const int* idx, int m, std::vector<float>& xb, std::vector<int>& yb) {
    const int f = sz[0];
    for (int i = 0; i < m; ++i) {
      std::memcpy(&xb[size_t(i) * f], &d.images[size_t(idx[i]) * f], f * sizeof(float));
      yb[i] = d.labels[idx[i]];
    }
    copy_in(A[0], xb.data(), size_t(m) * f, gpu);
    copy_in(y, yb.data(), m, gpu);
  }
};

// He initialisation (matches the usual NumPy: randn * sqrt(2 / fan_in)). Change it to match yours.
static std::vector<std::vector<float>> init_weights(const std::vector<int>& sz, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<float>> w;
  for (size_t l = 0; l + 1 < sz.size(); ++l) {
    std::normal_distribution<float> nd(0.f, std::sqrt(2.f / sz[l]));
    std::vector<float> m(size_t(sz[l]) * sz[l + 1]);
    for (auto& x : m) x = nd(rng);
    w.push_back(std::move(m));
  }
  return w;
}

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
    for (int i = 0; i < m; ++i) {
      const float* z = &logits[size_t(i) * net.sz[net.L]];
      int arg = int(std::max_element(z, z + net.sz[net.L]) - z);
      correct += arg == yb[i];
    }
  }
  return float(correct) / d.n;
}

// ============================================================ main
struct Args {
  std::string backend = "cublas";
  std::vector<int> layers = {784, 128, 10};  // CHANGE to your NumPy repo's sizes
  int epochs = 10, batch = 64;
  float lr = 0.1f;
  unsigned seed = 42;
  bool check = false;
};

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
    else if (k == "--check") a.check = true;
    else if (k == "--layers") {
      a.layers.clear();
      std::stringstream ss(val());
      std::string t;
      while (std::getline(ss, t, ',')) a.layers.push_back(std::stoi(t));
    } else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); std::exit(1); }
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
  auto w0 = init_weights(a.layers, a.seed);
  CpuOps cpu;
  auto gpu = make_ops(a.backend == "cpu" ? "cublas" : a.backend);
  Mlp nc(a.layers, a.batch, false, w0), ng(a.layers, a.batch, true, w0);
  std::vector<int> idx(a.batch);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> xb(size_t(a.batch) * 784);
  std::vector<int> yb(a.batch);
  nc.load_batch(train, idx.data(), a.batch, xb, yb);
  ng.load_batch(train, idx.data(), a.batch, xb, yb);
  for (Mlp* n : {&nc, &ng}) {
    Ops& op = n->gpu ? *gpu : static_cast<Ops&>(cpu);
    n->forward(op, a.batch);
    n->backward(op, a.batch);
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
  std::printf("gradient check (%s vs cpu), batch=%d\n", a.backend.c_str(), a.batch);
  cmp("loss", -1, nc.loss, ng.loss, 1);
  cmp("logits", int(a.layers.size()) - 1, nc.A.back(), ng.A.back(), size_t(a.batch) * 10);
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
  if (!load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", train) ||
      !load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", test))
    return 1;
  std::printf("MNIST: %d train, %d test | layers %s | batch %d | lr %g | backend %s\n", train.n, test.n,
              join(a.layers).c_str(), a.batch, a.lr, a.backend.c_str());

  if (a.check) return grad_check(a, train);

  auto op = make_ops(a.backend);
  Mlp net(a.layers, a.batch, op->on_gpu(), init_weights(a.layers, a.seed));
  Csv csv("mlp.csv");  // reuses the common CSV columns: version=backend, size=layers, metric=accuracy
  std::vector<int> idx(train.n);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> xb(size_t(a.batch) * 784);
  std::vector<int> yb(a.batch);
  std::mt19937 rng(a.seed);
  const int nbatches = train.n / a.batch;  // drops the last partial batch; match your NumPy code

  for (int e = 1; e <= a.epochs; ++e) {
    std::shuffle(idx.begin(), idx.end(), rng);
    float zero = 0.f;
    copy_in(net.loss, &zero, 1, net.gpu);
    op->sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int bi = 0; bi < nbatches; ++bi) {
      net.load_batch(train, &idx[size_t(bi) * a.batch], a.batch, xb, yb);
      net.forward(*op, a.batch);
      net.backward(*op, a.batch);
      net.update(*op, a.lr);
    }
    op->sync();
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float loss_sum = 0.f;
    copy_out(&loss_sum, net.loss, 1, net.gpu);
    float acc = evaluate(net, *op, test);
    std::printf("epoch %2d  time %.3f s  train_loss %.4f  test_acc %.2f%%\n", e, secs,
                loss_sum / (nbatches * a.batch), 100 * acc);
    csv.row(dev.name, "mlp_epoch" + std::to_string(e), a.backend, join(a.layers) + "_b" + std::to_string(a.batch),
            float(secs * 1e3), 100.0 * acc, "test_acc_pct", loss_sum / (nbatches * a.batch), true, 0);
  }
  return 0;
}
