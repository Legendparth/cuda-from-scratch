// Shared infrastructure: error checking, timing harness, correctness checks, CSV output.
// This file is "plumbing" - you do not need to modify it to do the exercises.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err_ = (call);                                                    \
    if (err_ != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_), \
                   __FILE__, __LINE__);                                           \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// A launcher enqueues one run of a GPU version. It returns false if the
// version is still a TODO stub, so the harness can skip it.
using Launcher = std::function<bool()>;

// ---------------------------------------------------------------- device info
struct DeviceInfo {
  std::string name;
  int cc_major = 0, cc_minor = 0, sm_count = 0;
  double peak_bw_gbs = 0.0;  // theoretical DRAM bandwidth
  double peak_fp32_gflops = 0.0;  // SMs x FP32 lanes/SM x 2 (FMA) x max SM clock
};

// FP32 lanes per SM: 128 on GA10x (CC 8.6/8.7) and Ada (8.9); 64 on GA100 (8.0) and Volta/Turing.
inline int fp32_lanes_per_sm(int major, int minor) {
  if (major == 8 && minor == 0) return 64;
  if (major >= 8) return 128;
  return 64;
}

inline DeviceInfo query_device(bool print = true) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  DeviceInfo d;
  d.name = p.name;
  d.cc_major = p.major;
  d.cc_minor = p.minor;
  d.sm_count = p.multiProcessorCount;
  int mem_clock_khz = 0, bus_bits = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  // x2 for double data rate. Note: some drivers report a clock that already
  // includes the DDR factor; cross-check against the spec sheet for your GPU.
  d.peak_bw_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
  int sm_clock_khz = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, dev));
  // Max clock: a power-limited laptop GPU usually runs below it under sustained load.
  d.peak_fp32_gflops = double(d.sm_count) * fp32_lanes_per_sm(d.cc_major, d.cc_minor) * 2.0 *
                       sm_clock_khz * 1e3 / 1e9;
  int rt = 0, drv = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  if (print) {
    std::printf("GPU: %s | CC %d.%d | %d SMs | peak DRAM BW ~%.1f GB/s | peak FP32 ~%.0f GFLOPS | runtime %d | driver %d\n",
                d.name.c_str(), d.cc_major, d.cc_minor, d.sm_count, d.peak_bw_gbs, d.peak_fp32_gflops, rt, drv);
  }
  return d;
}

// ---------------------------------------------------------------- timing
// Warm-up runs, then `iters` timed runs with cudaEvents; returns the median in ms.
inline float time_median_ms(const Launcher& launch, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[iters / 2];
}

// ---------------------------------------------------------------- data helpers
inline void fill_random(std::vector<float>& v, unsigned seed, float lo = -1.f, float hi = 1.f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  for (auto& x : v) x = dist(rng);
}

inline float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    float d = std::fabs(a[i] - b[i]);
    if (!(d <= m)) m = d;  // also catches NaN
  }
  return m;
}

inline float max_abs(const std::vector<float>& a) {
  float m = 0.f;
  for (float x : a) m = std::max(m, std::fabs(x));
  return m;
}

// ---------------------------------------------------------------- CSV
class Csv {
 public:
  explicit Csv(const std::string& file) {
    // CFS_RESULTS_DIR overrides the default (ctest uses it so tests don't pollute results/).
    const char* env = std::getenv("CFS_RESULTS_DIR");
    std::string path = std::string(env && *env ? env : RESULTS_DIR) + "/" + file;
    bool exists = std::ifstream(path).good();
    f_.open(path, std::ios::app);
    if (!exists) f_ << "gpu,kernel,version,size,time_ms,metric,unit,max_abs_err,pass,pct_of_ref\n";
  }
  void row(const std::string& gpu, const std::string& kernel, const std::string& version,
           const std::string& size, float ms, double metric, const char* unit, float err, bool pass,
           double pct) {
    f_ << '"' << gpu << "\"," << kernel << ',' << version << ',' << size << ',' << ms << ','
       << metric << ',' << unit << ',' << err << ',' << (pass ? 1 : 0) << ',' << pct << '\n';
  }

 private:
  std::ofstream f_;
};

// ---------------------------------------------------------------- variant runner
enum class Metric { GBps, GFLOPS };

struct RunCtx {
  DeviceInfo dev;
  Csv* csv = nullptr;
  const char* kernel = "";
  std::string size;
  double work = 0;           // bytes moved (GBps) or flops (GFLOPS)
  Metric metric = Metric::GBps;
  float atol = 1e-5f, rtol = 1e-5f;  // pass if err <= atol + rtol * max|ref|
  double ref_metric = 0;     // e.g. cuBLAS GFLOPS; 0 => use peak BW for GBps
  int failures = 0;
};

// Runs one version: correctness check against `ref`, then timing. Returns the metric (0 if skipped).
inline double run_variant(RunCtx& c, const char* version, const Launcher& launch, float* d_out,
                          const std::vector<float>& ref) {
  CUDA_CHECK(cudaMemset(d_out, 0, ref.size() * sizeof(float)));
  if (!launch()) {
    std::printf("  %-24s skipped (not implemented / unsupported size)\n", version);
    return 0;
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> out(ref.size());
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  float err = max_abs_err(out, ref);
  bool pass = err <= c.atol + c.rtol * max_abs(ref);
  if (!pass) {
    std::printf("  %-24s FAIL  max_abs_err=%.3e\n", version, err);
    c.failures++;
    if (c.csv) c.csv->row(c.dev.name, c.kernel, version, c.size, 0, 0, "", err, false, 0);
    return 0;
  }
  float ms = time_median_ms(launch);
  double metric = c.work / (ms * 1e6);  // (bytes|flops) / 1e9 / (ms / 1e3)
  const char* unit = c.metric == Metric::GBps ? "GB/s" : "GFLOPS";
  double base = c.ref_metric > 0 ? c.ref_metric : (c.metric == Metric::GBps ? c.dev.peak_bw_gbs : 0);
  double pct = base > 0 ? 100.0 * metric / base : 0;
  if (base > 0)
    std::printf("  %-24s %9.4f ms  %9.1f %-6s  %5.1f%% of %s  err=%.2e\n", version, ms, metric, unit,
                pct, c.ref_metric > 0 ? "ref" : "peak", err);
  else
    std::printf("  %-24s %9.4f ms  %9.1f %-6s  (reference)     err=%.2e\n", version, ms, metric, unit, err);
  if (c.csv) c.csv->row(c.dev.name, c.kernel, version, c.size, ms, metric, unit, err, true, pct);
  return metric;
}
