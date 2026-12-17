#!/usr/bin/env bash
# Profiling helpers. Reports go to profiles/ (open .ncu-rep in Nsight Compute GUI, .nsys-rep in Nsight Systems).
# Usage: scripts/profile.sh ncu sgemm 1024        full per-kernel metrics for every kernel launched
#        scripts/profile.sh nsys mlp --backend cublas --epochs 1   timeline
# Tip: limit ncu to one kernel with:  ncu --set full -k regex:<name> -c 1 ...
# If ncu reports ERR_NVGPUCTRPERM, see "Enabling Nsight Compute" in LEARNING.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p profiles
tool=$1; bin=$2; shift 2
case $tool in
  ncu)  ncu --set full -o "profiles/${bin}_$(date +%H%M%S)" "./build/$bin" "$@" ;;
  nsys) out="profiles/${bin}_$(date +%H%M%S)"
        nsys profile --trace=cuda -o "$out" "./build/$bin" "$@"
        mkdir -p docs/profiles
        nsys stats --force-export=true --report cuda_gpu_kern_sum --report cuda_api_sum --format csv \
          -o "docs/profiles/$(basename "$out")" "$out.nsys-rep" ;;
  *) echo "tool must be ncu or nsys"; exit 1 ;;
esac
