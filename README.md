# cuda-from-scratch

CUDA kernels written from first principles (vector add, reduction, transpose, SGEMM incl. FP16
tensor cores, 2D convolution), each checked against a CPU reference and benchmarked (and, for
SGEMM, compared with cuBLAS). Ends with a CUDA port of my NumPy MLP
([Basic_Neural_network_from_scratch](https://github.com/Legendparth/Basic_Neural_network_from_scratch)),
trained with my own kernels and with cuBLAS.

**Headline:** SGEMM reaches 71-92% of cuBLAS FP32 at 1024-4096 (FP16 WMMA: 72-99% of cuBLAS FP16);
the MLP trains **15.2x faster than NumPy with cuBLAS and 4.1x with my own kernels** at the same
accuracy.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere GA107, CC 8.6, 20 SMs, 2560 FP32 lanes) |
| CPU (NumPy baseline) | 13th Gen Intel Core i7-13620H |
| Driver | 595.99.02 |
| CUDA toolkit | 12.8 (nvcc V12.8.93), conda env `cuda` from `environment.yml` |
| Nsight | Nsight Systems 2026.5.2, Nsight Compute 2025.1.1 (in the conda env) |
| Peak DRAM bandwidth | 129.9 GB/s (2 x 6001 MHz x 96-bit, from device attributes) |
| Peak FP32 | 7.33 TFLOPS at the 1432 MHz clock the driver reports (20 SMs x 128 lanes x 2 FLOP x 1.432 GHz); 10.75 TFLOPS at the 2100 MHz max clock in `nvidia-smi -q`. A 50 W laptop GPU does not sustain the max clock. |
| Host | Ubuntu 22.04, g++ 11.4, CMake 3.22, Python 3.11 + NumPy 2.4.6 (conda env) |

## Build, test, run

```bash
conda env create -f environment.yml          # once
conda activate cuda
cmake -B build -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc   # -DCFS_CUDA_ARCH=87 for Jetson Orin
cmake --build build -j
(cd build && ctest --output-on-failure)      # correctness tests (small, odd sizes)

./build/vector_add; ./build/reduction; ./build/transpose; ./build/conv2d
./build/sgemm                                # 512..4096 FP32 + FP16 tensor cores, ~6 min
./build/conv2d data/frames/sample_1080p.pgm 7   # a real image (see "Conv2D on real frames")

scripts/download_mnist.sh                    # MNIST IDX files for the mini-batch MLP
./build/mlp --check --backend own            # GPU gradients vs CPU reference
./build/mlp --backend own --epochs 10        # mini-batch, 784-128-10
./build/mlp --numpy-compat --backend cublas  # exact NumPy-repo setup, needs data/train.csv
python scripts/numpy_baseline.py             # the NumPy baseline, timed
./build/mlp --help
```

`data/train.csv` is the Kaggle digit-recognizer file from the NumPy repo (`training/train.csv`).
Every benchmark: CPU reference, max-abs-error check with tolerance, 10 warm-up runs, median of 100
`cudaEvent`-timed runs, GB/s or GFLOPS, % of peak or of cuBLAS. Benchmarks append to `results/*.csv`.

## Results

Only measured numbers (2026-12-17, laptop on AC power). Raw data: `results/*.csv`; plots:
`python scripts/plot_results.py`. Laptop clocks vary by a few % between runs.

### Vector add / SAXPY (n = 2^26)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| add naive | 6.555 | 122.8 | 94.6 |
| add grid-stride | 7.020 | 114.7 | 88.3 |
| saxpy naive | 6.552 | 122.9 | 94.6 |
| saxpy float4 | 6.568 | 122.6 | 94.4 |

Purely DRAM-bound: one FLOP per 12 bytes. float4 and grid-stride don't help because the
naive kernel already saturates the bus.

### Reduction (n = 2^24)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| atomic naive | 30.649 | 2.2 | 1.7 |
| shared tree | 0.534 | 125.6 | 96.7 |
| warp shuffle | 0.535 | 125.5 | 96.7 |

The naive version serialises 16.7M atomics on one address and also loses precision (error 921 on a
sum of 8.4M, since every element goes into one float). Tree and shuffle both reach the DRAM limit;
the shuffle version uses far fewer `__syncthreads` and no shared memory for the intra-warp part.

### Transpose (8192 x 8192)
| Version | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| copy (upper bound) | 4.433 | 121.1 | 93.3 |
| naive | 10.748 | 50.0 | 38.5 |
| smem tiled | 4.502 | 119.3 | 91.8 |
| smem padded | 4.500 | 119.3 | 91.9 |

Naive writes are strided (one 32-byte sector per 4-byte store). Tiling makes both sides coalesced
and reaches 98.5% of copy. Padding makes no measurable difference here: the 32-way bank conflict
in the unpadded tile is real (to confirm with Nsight Compute's shared-memory bank-conflict
metrics once counters are enabled) but hidden behind DRAM time at this size.

### SGEMM FP32 (GFLOPS, % of cuBLAS)
| Version | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| cuBLAS | 3692 | 4685 | 3995 | 3811 |
| v1 naive | 66 (1.8%) | 66 (1.4%) | 67 (1.7%) | 63 (1.7%) |
| v2 coalesced | 512 (13.9%) | 468 (10.0%) | 465 (11.6%) | 433 (11.4%) |
| v3 smem tiled | 646 (17.5%) | 610 (13.0%) | 612 (15.3%) | 564 (14.8%) |
| v4 2D register tiled | 2066 (56.0%) | 2914 (62.2%) | 3261 (81.6%) | 3067 (80.5%) |
| v5 vectorised | 2537 (68.7%) | 3329 (71.1%) | 3666 (91.8%) | 3375 (88.6%) |

cuBLAS FP32 peaks at 4.7 TFLOPS = 64% of the 7.33 TFLOPS nominal peak.
- v1 -> v2 (8x): `threadIdx.x` moved from rows to columns, so B loads and C stores are coalesced.
- v2 -> v3 (1.3x): shared-memory tiles cut DRAM traffic 32x, but the kernel is now bound by shared memory (2 shared loads per FMA).
- v3 -> v4 (4-5x): each thread computes an 8x8 output block from registers, so 16 shared loads feed 64 FMAs.
- v4 -> v5 (+10-20%): 128-bit loads and stores mean fewer load instructions and less MIO pressure.
- The remaining gap to cuBLAS is mostly at small sizes (512 gives only 16 blocks for 20 SMs) and from double buffering and autotuned tile shapes that cuBLAS has.

### SGEMM FP16 tensor cores (FP16 in, FP32 accumulate; GFLOPS, % of cuBLAS FP16)
| Version | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| cuBLAS `cublasGemmEx` | 3167 | 11523 | 13305 | 13519 |
| WMMA 64x64 tile | 6242 (197%) | 11348 (98.5%) | 10552 (79.3%) | 9713 (71.8%) |

Tensor cores give ~3x the best FP32 kernel. At 512, cuBLAS FP16 picks a slow kernel (slower
than its own FP32), so the 197% isn't a real win. At large sizes the gap comes from the
lack of double buffering (`cp.async`) and larger warp tiles. Errors vs the FP32 reference are
0.01-0.03, which is the FP16 input rounding.

### Conv2D (K x K filter, zero padding)
| Input | K | naive (ms) | constant filter (ms) | smem + halo (ms) |
|---|---|---|---|---|
| random 4096 x 4096 | 7 | 3.820 | 3.423 | 2.702 |
| real image 1920 x 1080 | 7 | 0.463 | 0.418 | 0.316 |
| real image 1920 x 1080 | 3 | 0.161 | 0.159 | 0.187 |

Constant memory broadcasts each weight to the warp (about 10% gain). The shared tile removes
redundant global loads, which pays off at K = 7. At K = 3 the halo-load overhead outweighs the
reuse and L1 already caches the neighbours, so naive wins.

#### Conv2D on real frames
`data/frames/sample*.pgm` were made from matplotlib's bundled sample photo (grayscale, native
512x600 and resized to 1920x1080) to exercise the real-image path. For the IMAV rosbag:
`python scripts/rosbag_to_pgm.py <bag> <camera topic> data/frames 10`, then
`./build/conv2d data/frames/frame_000000.pgm 7`.

### MLP: port of the NumPy repo (`--numpy-compat`)
Exact NumPy setup: 784-10-10-10 (ReLU, ReLU, softmax), weights `rand - 0.5`, zero biases,
full-batch gradient descent on 41000 samples, output gradient `2 * (p - y)`, lr 0.1, 500
iterations, Kaggle `train.csv` with 1000 held out.

| Implementation | ms / iteration | 500 iterations (s) | Test acc | Speed-up vs NumPy |
|---|---|---|---|---|
| NumPy (`scripts/numpy_baseline.py`, multithreaded BLAS) | 45.87 | 22.93 | 89.1% | 1x |
| C++ CPU reference, naive loops (20 iterations) | 288.9 | - | - | 0.16x |
| CUDA, own kernels | 11.22 | 5.61 | 87.5% | 4.1x |
| CUDA, cuBLAS GEMM + own elementwise kernels | 3.02 | 1.51 | 87.4% | 15.2x |

The accuracy difference against NumPy (89.1 vs 87.4-87.5%) comes from different random streams
(NumPy's `rand` and `shuffle` vs C++ `mt19937`), which give a different init and a different
held-out set. Both GPU backends match the CPU reference gradients (`--check`), and the own and
cuBLAS runs agree to 3-4 digits.

Own-kernel optimisations found while matching this shape:
- N = 10 wastes 92% of a 128x128 tile, so skinny GEMMs dispatch to the 32x32 kernel (30 -> 19 ms).
- The weight gradient (784x10 output, K = 41000) gives only 25 blocks, so it uses split-K with atomics (19 -> 12.5 ms).
- Nsight Systems showed the full-batch input was re-gathered every iteration (128 MB, 45% of cuBLAS-run GPU time). It is now gathered once (cuBLAS 5.3 -> 3.0 ms, own 13.2 -> 11.2 ms).

### MLP: mini-batch configuration (MNIST IDX, 784-128-10, batch 64, lr 0.1, He init, 10 epochs)
| Implementation | ms / epoch (mean) | Test acc |
|---|---|---|
| cuBLAS, data resident on GPU | 78 | 97.67% |
| cuBLAS, per-batch host gather + copy | 138 | 97.67% |
| own kernels, data resident on GPU | 203 | 97.65% |
| own kernels, per-batch host gather + copy | 290 | 97.65% |

## Nsight analysis

Nsight Systems kernel and API summaries are in `docs/profiles/*.csv`
(`scripts/profile.sh nsys mlp --numpy-compat --backend own --epochs 50`).
- **NumPy-compat, own kernels:** GEMM is 75% of GPU time (split-K 38%, 32x32 tile 37%); the explicit transpose for A^T / W^T is 21%. Next step: a GEMM that reads the transposed layout directly.
- **NumPy-compat, cuBLAS:** cuBLAS SGEMM is 82% and the elementwise kernels are about 2% each.
- **Mini-batch, cuBLAS:** 33,740 kernel launches in 2 epochs. `cudaLaunchKernel` CPU time (121 ms) is about equal to total GPU kernel time (118 ms), so the run is launch-bound. Next steps: fuse SGD for all layers into one kernel, or capture an iteration in a CUDA Graph.

Nsight Compute (per-kernel metrics and screenshots) needs GPU counter access, which this machine
restricts to admins (`ERR_NVGPUCTRPERM`). See LEARNING.md for how to enable it.

Screenshots go in `docs/screenshots/`.

## Lessons learned
- Measure against the right ceiling: memory-bound kernels against DRAM bandwidth (most here reach 92-97%), GEMM against cuBLAS.
- Coalescing matters most (8x on GEMM, 2.4x on transpose); after that, data reuse per load (register tiling) gives the next 5x.
- An optimisation can be real and still not show up: padding removes bank conflicts but doesn't change transpose time when DRAM is the limit.
- Shape matters as much as size: kernels tuned for square matrices waste most of their work on the MLP's 10-wide matrices.
- Profile the whole application, not just kernels: the largest MLP win came from a needless copy that Nsight Systems found, not from a faster kernel.
