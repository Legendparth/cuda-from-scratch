# cuda-from-scratch

CUDA kernels written from first principles (vector add, reduction, transpose, SGEMM, 2D convolution),
each profiled and compared against a CPU reference and, for SGEMM, cuBLAS. Ends with an MNIST MLP
trained on the GPU with my own kernels and with cuBLAS.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere, CC 8.6, 20 SMs) |
| Driver | 595.99.02 |
| CUDA toolkit | 12.8 (nvcc V12.8.93), conda env `cuda` from `environment.yml` |
| Peak DRAM bandwidth | ~129.9 GB/s (from device attributes; cross-check with the spec sheet) |
| Peak FP32 | _2 x CUDA cores x boost clock; fill in_ |
| Host | Ubuntu 22.04, g++ 11.4, CMake 3.22 |

## Build and run

```bash
conda env create -f environment.yml && conda activate cuda   # once
cmake -B build -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc -DCMAKE_BUILD_TYPE=Release      # -DCMAKE_CUDA_ARCHITECTURES=87 for Jetson Orin
cmake --build build -j
cd build && ctest --output-on-failure && cd ..  # correctness tests
./build/sgemm 512 1024 2048 4096               # benchmarks append to results/*.csv
scripts/download_mnist.sh && ./build/mlp --backend cublas --layers 784,128,10
```

Every benchmark: CPU reference, max-abs-error check with tolerance, 10 warm-up runs, median of 100
`cudaEvent`-timed runs, GB/s or GFLOPS, % of peak (or of cuBLAS). Versions not yet written print `TODO`.

## Results

Only measured numbers. Raw data in `results/*.csv`; plots via `scripts/plot_results.py`.

Measured 2026-12-17 on the GPU above (Release build, laptop on AC power).

### Vector add / SAXPY (n = 2^26)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| add naive | 6.556 | 122.8 | 94.6 |
| add grid-stride | 7.029 | 114.6 | 88.2 |
| saxpy naive | 6.555 | 122.9 | 94.6 |
| saxpy float4 | 6.573 | 122.5 | 94.3 |

### Reduction (n = 2^24)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| atomic naive | 30.649 | 2.2 | 1.7 |
| shared tree | 0.534 | 125.6 | 96.7 |
| warp shuffle | 0.535 | 125.5 | 96.7 |

### Transpose (8192 x 8192)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| copy (upper bound) | 4.433 | 121.1 | 93.3 |
| naive | 10.748 | 50.0 | 38.5 |
| smem tiled | 4.502 | 119.3 | 91.8 |
| smem padded | 4.500 | 119.3 | 91.9 |

### SGEMM (GFLOPS, % of cuBLAS FP32)
| Version | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| cuBLAS | 3164 | 4500 | 4079 | 3848 |
| v1 naive | 66 (2.1%) | 64 (1.4%) | 65 (1.6%) | 64 (1.7%) |
| v2 coalesced | 525 (16.6%) | 471 (10.5%) | 465 (11.4%) | 430 (11.2%) |
| v3 smem tiled | 655 (20.7%) | 609 (13.5%) | 618 (15.2%) | 563 (14.6%) |
| v4 2D register tiled | 2069 (65.4%) | 2941 (65.4%) | 3341 (81.9%) | 2896 (75.3%) |
| v5 vectorised | 2521 (79.7%) | 3400 (75.6%) | 3710 (91.0%) | 3310 (86.0%) |

### Conv2D (4096 x 4096, K = 7)
| Version | Time (ms) | GB/s (ideal traffic) |
|---|---|---|
| naive | 3.820 | 35.1 |
| constant filter | 3.423 | 39.2 |
| smem + halo | 2.702 | 49.7 |

### MLP on MNIST (784-128-10, batch 64, lr 0.1, 10 epochs, He init)
| Implementation | Epoch time (s) | Test acc (epoch 10) | Speed-up vs NumPy |
|---|---|---|---|
| NumPy (CPU) | _measure_ | | 1x |
| C++ CPU reference (naive loops) | 1.285 (1 epoch) | 93.31% after epoch 1 | |
| CUDA, own kernels | 0.24-0.44 | 97.65% | |
| CUDA, cuBLAS | 0.20-0.25 | 97.67% | |

Epoch time includes the per-batch host gather and host-to-device copy.

## Nsight analysis

Screenshots in `docs/screenshots/`. For each step, one paragraph: what limited the previous version,
which metric showed it, what changed.

## Lessons learned

_..._
