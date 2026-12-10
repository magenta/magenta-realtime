// benchmark_musiccoca.cpp — End-to-end latency of the MusicCoCa audio prompt
// path in MLXEngine (audio_preprocessor -> music_encoder -> quantizer, TFLite).
//
// Times set_audio_prompt_samples() until the quantizer reports success, using
// only the public MLXEngine API (the path hello_a2a's audio prompt takes).
// Writes the 768-d embedding of the last iteration per clip for parity checks.
// `text:<prompt>` arguments time the text prompt path once per prompt.
//
// Run:
//   ./build/core/benchmark_musiccoca <resources_dir> <num_iters> <out_prefix>
//       <clip_16k_mono_f32.bin | text:prompt> [more...]

#include <magentart/mlx_engine.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kEmbeddingDim = 768;

std::vector<float> read_f32(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  const std::streamsize bytes = f.tellg();
  f.seekg(0);
  std::vector<float> data(bytes / sizeof(float));
  if (!f.read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("cannot read " + path);
  return data;
}

// Returns wall-clock ms from set_audio_prompt_samples() to quantizer success.
double encode_once(magentart::core::MLXEngine &engine,
                   const std::vector<float> &clip, const std::string &name) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  engine.set_audio_prompt_samples(0, name, clip.data(), clip.size());
  int status = engine.get_quantizer_status();
  while (status != 2 && status != 3) {
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    status = engine.get_quantizer_status();
  }
  const double ms =
      std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  if (status != 2 || engine.get_prompt_status(0) != 2)
    throw std::runtime_error("audio prompt encode failed for " + name);
  // Let the worker thread exit so the next call starts a fresh thread, as a
  // new prompt from the app would.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  return ms;
}

// Returns wall-clock ms from set_text_prompt() to quantizer success. Text
// embeddings are cached per prompt, so only the first call per text encodes.
double encode_text_once(magentart::core::MLXEngine &engine,
                        const std::string &text) {
  using clock = std::chrono::steady_clock;
  engine.set_audio_prompt_samples(0, "", nullptr, 0);
  const auto t0 = clock::now();
  engine.set_text_prompt(text);
  int status = engine.get_quantizer_status();
  while (status != 2 && status != 3) {
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    status = engine.get_quantizer_status();
  }
  const double ms =
      std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  if (status != 2)
    throw std::runtime_error("text prompt encode failed for " + text);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  return ms;
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc < 5) {
    fprintf(stderr,
            "usage: %s <resources_dir> <num_iters> <out_prefix> "
            "<clip.bin | text:prompt>...\n"
            "  MRT_BENCH_MAPPER=0|1 sets set_use_musiccoca_mapper.\n",
            argv[0]);
    return 2;
  }
  const std::string resources_dir = argv[1];
  const int num_iters = std::atoi(argv[2]);
  const std::string out_prefix = argv[3];

  magentart::core::MLXEngine engine;
  if (const char *mapper = std::getenv("MRT_BENCH_MAPPER"))
    engine.set_use_musiccoca_mapper(std::string(mapper) == "1");
  printf("RESULT use_musiccoca_mapper=%d\n", engine.get_use_musiccoca_mapper());
  using clock = std::chrono::steady_clock;
  const auto t_init = clock::now();
  if (!engine.init_assets(resources_dir.c_str(), "musiccoca")) {
    fprintf(stderr, "init_assets failed for %s\n", resources_dir.c_str());
    return 1;
  }
  printf("RESULT init_assets_ms=%.1f\n",
         std::chrono::duration<double, std::milli>(clock::now() - t_init)
             .count());

  for (int c = 4; c < argc; ++c) {
    const std::string arg = argv[c];
    if (arg.rfind("text:", 0) == 0) {
      const std::string text = arg.substr(5);
      printf("RESULT text=\"%s\" ms=%.1f\n", text.c_str(),
             encode_text_once(engine, text));
      continue;
    }
    const std::string clip_path = arg;
    const std::vector<float> clip = read_f32(clip_path);
    std::vector<double> times;
    for (int i = 0; i < num_iters; ++i)
      times.push_back(encode_once(engine, clip, clip_path));

    // First call includes one-time interpreter work; report it separately.
    const double first = times.front();
    std::vector<double> rest(times.begin() + (num_iters > 1 ? 1 : 0),
                             times.end());
    std::sort(rest.begin(), rest.end());
    const double mean =
        std::accumulate(rest.begin(), rest.end(), 0.0) / rest.size();
    printf("RESULT clip=%s samples=%zu first_ms=%.1f mean_ms=%.1f "
           "median_ms=%.1f min_ms=%.1f max_ms=%.1f n=%zu\n",
           clip_path.c_str(), clip.size(), first, mean,
           rest[rest.size() / 2], rest.front(), rest.back(), rest.size());

    std::vector<float> emb(kEmbeddingDim);
    if (!engine.get_audio_embedding(0, emb.data()))
      throw std::runtime_error("get_audio_embedding failed");
    const std::string out_path =
        out_prefix + "_clip" + std::to_string(c - 4) + "_embedding.f32";
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(emb.data()),
              emb.size() * sizeof(float));
    if (!out)
      throw std::runtime_error("cannot write " + out_path);
    printf("RESULT embedding[:4]=%.6f %.6f %.6f %.6f -> %s\n", emb[0], emb[1],
           emb[2], emb[3], out_path.c_str());
  }
  return 0;
}
