#!/usr/bin/env bash
# Downloads MNIST into data/ (uncompressed IDX files).
# Mirror used by torchvision; the original yann.lecun.com host is often unavailable.
set -euo pipefail
cd "$(dirname "$0")/../data"
BASE=https://ossci-datasets.s3.amazonaws.com/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  if [ ! -f "$f" ]; then
    curl -fL -o "$f.gz" "$BASE/$f.gz"
    gunzip -f "$f.gz"
  fi
done
ls -l
