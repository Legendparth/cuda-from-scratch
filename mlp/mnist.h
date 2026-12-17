// MNIST IDX file loader (uncompressed files, see scripts/download_mnist.sh).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct MnistSet {
  int n = 0, rows = 0, cols = 0;
  std::vector<float> images;  // n x (rows*cols), scaled to [0, 1]
  std::vector<int> labels;    // n
};

namespace mnist_detail {
inline uint32_t read_be32(std::FILE* f) {
  unsigned char b[4];
  if (std::fread(b, 1, 4, f) != 4) return 0;
  return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | b[3];
}
}  // namespace mnist_detail

inline bool load_mnist(const std::string& images_path, const std::string& labels_path, MnistSet& s) {
  using namespace mnist_detail;
  std::FILE* fi = std::fopen(images_path.c_str(), "rb");
  std::FILE* fl = std::fopen(labels_path.c_str(), "rb");
  if (!fi || !fl) {
    std::fprintf(stderr, "cannot open %s or %s (run scripts/download_mnist.sh)\n", images_path.c_str(),
                 labels_path.c_str());
    if (fi) std::fclose(fi);
    if (fl) std::fclose(fl);
    return false;
  }
  bool ok = read_be32(fi) == 2051 && read_be32(fl) == 2049;
  s.n = int(read_be32(fi));
  s.rows = int(read_be32(fi));
  s.cols = int(read_be32(fi));
  ok = ok && int(read_be32(fl)) == s.n;
  if (ok) {
    size_t px = size_t(s.n) * s.rows * s.cols;
    std::vector<unsigned char> raw(px), lab(s.n);
    ok = std::fread(raw.data(), 1, px, fi) == px && std::fread(lab.data(), 1, s.n, fl) == size_t(s.n);
    s.images.resize(px);
    for (size_t i = 0; i < px; ++i) s.images[i] = raw[i] / 255.f;
    s.labels.assign(lab.begin(), lab.end());
  }
  std::fclose(fi);
  std::fclose(fl);
  if (!ok) std::fprintf(stderr, "bad MNIST file format\n");
  return ok;
}
