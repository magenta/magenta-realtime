// Checks the MusicCoCa RVQ codebooks MLXEngine extracts from the quantizer
// model: a greedy RVQ built only on dequantize_musiccoca_tokens must pick
// exactly the tokens the TFLite quantizer picks. Needs the MusicCoCa assets.
//
// Usage: musiccoca_codebook_test <resources_dir>
//   (the directory containing musiccoca/, e.g.
//    ~/Documents/Magenta/magenta-rt-v2/resources)

#include <magentart/mlx_engine.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using magentart::core::kMusicCoCaEmbeddingDim;
using magentart::core::kMusicCoCaRVQLevels;
using magentart::core::MLXEngine;

namespace {

constexpr int kCodebookSize = 1024;
constexpr int kTrials = 20;

// codebooks[k][j] = dequantize of token j alone at level k.
std::vector<std::vector<std::vector<float>>> read_codebooks(const MLXEngine &engine) {
  std::vector<std::vector<std::vector<float>>> codebooks(kMusicCoCaRVQLevels);
  std::vector<int> tokens(kMusicCoCaRVQLevels, -1);
  for (size_t k = 0; k < kMusicCoCaRVQLevels; ++k) {
    codebooks[k].resize(kCodebookSize, std::vector<float>(kMusicCoCaEmbeddingDim));
    for (int j = 0; j < kCodebookSize; ++j) {
      tokens[k] = j;
      engine.dequantize_musiccoca_tokens(tokens.data(), tokens.size(),
                                         codebooks[k][j].data());
    }
    tokens[k] = -1;
  }
  return codebooks;
}

std::vector<int> greedy_rvq(const std::vector<std::vector<std::vector<float>>> &codebooks,
                            std::vector<float> residual) {
  std::vector<int> tokens;
  for (const auto &level : codebooks) {
    int best = 0;
    double best_dist = INFINITY;
    for (int j = 0; j < kCodebookSize; ++j) {
      double dist = 0.0;
      for (int i = 0; i < kMusicCoCaEmbeddingDim; ++i) {
        double d = residual[i] - level[j][i];
        dist += d * d;
      }
      if (dist < best_dist) {
        best_dist = dist;
        best = j;
      }
    }
    tokens.push_back(best);
    for (int i = 0; i < kMusicCoCaEmbeddingDim; ++i) residual[i] -= level[best][i];
  }
  return tokens;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <resources_dir>\n", argv[0]);
    return 2;
  }
  MLXEngine engine;
  if (!engine.init_assets(argv[1], "musiccoca")) {
    std::fprintf(stderr, "FAIL: init_assets(%s)\n", argv[1]);
    return 1;
  }
  if (!engine.has_musiccoca_codebooks()) {
    std::fprintf(stderr, "FAIL: no codebooks extracted\n");
    return 1;
  }
  auto codebooks = read_codebooks(engine);

  std::mt19937 rng(0);
  std::normal_distribution<float> normal;
  int failures = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<float> x(kMusicCoCaEmbeddingDim);
    double norm_sq = 0.0;
    for (float &v : x) {
      v = normal(rng);
      norm_sq += (double)v * v;
    }
    for (float &v : x) v /= (float)std::sqrt(norm_sq);

    std::vector<int> expected;
    if (!engine.quantize_musiccoca_embedding(x.data(), expected)) {
      std::fprintf(stderr, "FAIL: quantize_musiccoca_embedding\n");
      return 1;
    }
    std::vector<int> actual = greedy_rvq(codebooks, x);
    if (actual != expected) {
      ++failures;
      std::fprintf(stderr, "MISMATCH trial %d:\n  tflite:", trial);
      for (int t : expected) std::fprintf(stderr, " %d", t);
      std::fprintf(stderr, "\n  codebook:");
      for (int t : actual) std::fprintf(stderr, " %d", t);
      std::fprintf(stderr, "\n");
    }
  }
  if (failures) {
    std::fprintf(stderr, "FAIL: %d/%d trials mismatched\n", failures, kTrials);
    return 1;
  }
  std::printf("OK: codebook RVQ matches the TFLite quantizer on %d embeddings\n", kTrials);
  return 0;
}

