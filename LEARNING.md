# What's done, what you write, what to learn

## What's already in the repo (plumbing, not the interview value)
- CMake build (`CMakeLists.txt`), `ctest` correctness tests, `-lineinfo` for Nsight source view
- `include/common.cuh`: `CUDA_CHECK`, device info and peak bandwidth, timing harness
  (warm-up + median of 100 `cudaEvent` runs), max-abs-error check, CSV output
- CPU reference + driver for every kernel; cuBLAS SGEMM baseline (row-major via operand swap)
- MLP: MNIST loader, CPU reference MLP, training loop, evaluation, cuBLAS GEMM backend,
  `--check` gradient comparison against the CPU
- Scripts: MNIST download, Nsight profiling, plots, rosbag -> PGM frames

## Kernels: all written and passing (you asked for them to be written)
To keep the interview value, rewrite each one yourself from a blank function in this order,
using the existing version only to check against. Each step: `ctest`, benchmark, profile with
`scripts/profile.sh ncu ...`, write one paragraph in README explaining the number.

| Week | File | Kernels |
|---|---|---|
| 1 | `src/vector_add.cu` | naive add, grid-stride add, SAXPY, float4 SAXPY |
| 1-2 | `src/reduction.cu` | atomic, shared tree, warp shuffle |
| 2 | `src/transpose.cu` | copy, naive, tiled, padded |
| 3-4 | `include/sgemm_kernels.cuh` | v1-v5 (`sgemm_best` = v5) |
| 5 | `src/conv2d.cu` | naive, constant memory, smem with halo |
| 6-7 | `mlp/mlp.cu` | bias+ReLU, softmax-CE, ReLU backward, bias grad, SGD, transposed GEMM |

For the MLP: do the 5 elementwise kernels first and use `--backend cublas --check`, so a GEMM bug
can't hide an elementwise bug. Then `--backend own --check`.

## Concepts to learn, per phase

**Before starting**
- C++: pointers, `std::vector`, lambdas (the harness passes them), templates (basics)
- CMake basics: targets, `target_link_libraries`
- GPU execution model: host vs device, kernel launch, `<<<grid, block>>>`, async execution

**Phase 1**
- Thread hierarchy: thread / warp (32) / block / grid; SM; occupancy
- Memory hierarchy: registers, shared memory, L1/L2, global (DRAM), constant
- Coalescing: a warp's 32 loads merged into as few 32-byte sectors as possible
- Bandwidth math: bytes moved / time, vs theoretical peak; roofline model
- Shared memory banks (32 banks, 4 bytes), bank conflicts, why padding fixes them
- `__syncthreads`, warp divergence, warp shuffles (`__shfl_down_sync`), atomics

**Phase 2 (SGEMM)**
- Arithmetic intensity (FLOP/byte) and why it decides memory-bound vs compute-bound
- Tiling for data reuse; register blocking; ILP; vectorised `float4` loads; alignment
- Occupancy vs registers per thread trade-off
- Nsight Compute: Speed-of-Light, Memory Workload Analysis, Warp State Statistics
  (stall reasons: Long Scoreboard, MIO Throttle, Barrier), Source view
- Stretch: tensor cores, WMMA API, FP16/TF32

**Phase 3**: constant memory broadcast, halo cells, input-reuse ratio, boundary handling

**Phase 4**: backprop as GEMMs (shapes of each), numerically stable softmax, row-major vs
column-major and the cuBLAS operand-swap trick, kernel launch overhead (Nsight Systems timeline:
with small batches the GPU idles between tiny kernels; try batch 256 and compare)

**Phase 5**: writing measured, reproducible results; optional HIP (`hipify-perl`)

## Reading
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj), 4th ed.: ch. 1-6 for Phase 1,
  then the reduction, convolution and matrix-multiply chapters
- CUDA C++ Programming Guide: programming model, memory hierarchy, performance guidelines
- CUDA C++ Best Practices Guide: coalescing, shared memory, occupancy
- Nsight Compute documentation: Kernel Profiling Guide (metric meanings)
- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" - read AFTER
  writing each of your SGEMM versions, to compare, not before

## Interview questions you should be able to answer at the end
- Why is vector add memory-bound, and what % of peak did you get? Why not 100%?
- Walk through the SGEMM jumps: which Nsight metric changed at each step?
- What is a bank conflict? Show one in your transpose and how padding removed it.
- Why does cuBLAS still beat you at 4096? (double buffering, autotuned tile sizes, SASS-level tuning)
- Where did the MLP spend time (Nsight Systems)? Was it GEMM, elementwise, or launch overhead/H2D copies?

## Enabling Nsight Compute (one-time, needs sudo)
`ncu` fails with `ERR_NVGPUCTRPERM` because the driver restricts GPU performance counters to admins.
Either run it as root for a single session:
```bash
sudo $(which ncu) --set full -k regex:sgemm -o profiles/sgemm ./build/sgemm 1024
```
or allow it for all users permanently (NVIDIA's documented method), then reboot:
```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```
Then `scripts/profile.sh ncu sgemm 1024` and open the `.ncu-rep` in `ncu-ui` (also in the conda env)
for screenshots: Speed Of Light, Memory Workload Analysis, Warp State Statistics for each SGEMM version.

## Further optimisations (open)
- MLP own backend: GEMM templated on transposed layouts, to remove the explicit transpose (21% of GPU time).
- Mini-batch MLP: launch-bound. Fuse all SGD updates into one kernel, fuse bias+ReLU into the GEMM epilogue, or capture an iteration in a CUDA Graph.
- WMMA: double buffering with `cp.async`, 128x128 block tiles.
- AMD: `hipify-perl` the kernels if ROCm hardware becomes available.
