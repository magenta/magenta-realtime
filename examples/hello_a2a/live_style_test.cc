// Headless check of the live style pipeline against the real MusicCoCa
// assets: audio → LiveStyleSource → StyleMixer (encode, blend, quantize).
//
// Usage: a2a_live_style_test <resources_dir> <audio.wav> [prompt tokens...]
//   <audio.wav> is 16-bit PCM, 48 kHz mono; it's looped to fill the window.

#include "HelloA2aLiveStyle.h"

#include <magentart/mlx_engine.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using hello_a2a::LiveStyleSource;
using hello_a2a::StyleMixer;

namespace {

std::vector<float> read_wav_mono16(const char *path) {
  std::ifstream f(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
  for (size_t p = 12; p + 8 <= bytes.size();) {
    uint32_t size;
    std::memcpy(&size, &bytes[p + 4], 4);
    if (std::memcmp(&bytes[p], "data", 4) == 0) {
      std::vector<float> out(size / 2);
      for (size_t i = 0; i < out.size(); ++i) {
        int16_t s;
        std::memcpy(&s, &bytes[p + 8 + 2 * i], 2);
        out[i] = s / 32768.0f;
      }
      return out;
    }
    p += 8 + size + (size & 1);
  }
  return {};
}

template <typename Pred> bool wait_for(Pred pred, int timeout_s) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
  while (!pred()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

void print_tokens(const char *label, const std::vector<int> &t) {
  std::printf("%s", label);
  for (int v : t) std::printf(" %d", v);
  std::printf("\n");
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

// Window timing and padding, without an engine: the first window goes out
// at 8 s with the 2 s before it silent, then one every second.
int check_windows() {
  int failures = 0;
  LiveStyleSource source("timing");
  std::vector<float> frame(LiveStyleSource::kFrameSamples, 0.5f);
  int first = -1, second = -1;
  for (int i = 1; i <= 300 && second < 0; ++i) {
    if (source.push_frame(frame.data())) {
      if (first < 0) {
        first = i;
        std::vector<float> window;
        source.take_window(window);
        const size_t pad = (LiveStyleSource::kWindowFrames - LiveStyleSource::kMinFrames) *
                           LiveStyleSource::kFrameSamples / LiveStyleSource::kDecim;
        bool padded = std::all_of(window.begin(), window.begin() + pad, [](float v) { return v == 0.0f; });
        bool filled = std::all_of(window.begin() + pad, window.end(), [](float v) { return v != 0.0f; });
        if (!padded || !filled) {
          std::fprintf(stderr, "FAIL: first window should be %zu zeros then audio\n", pad);
          ++failures;
        }
      } else {
        second = i;
      }
    }
  }
  std::printf("windows queued at frames %d and %d\n", first, second);
  if (first != LiveStyleSource::kMinFrames || second != first + LiveStyleSource::kHopFrames) {
    std::fprintf(stderr, "FAIL: expected windows at frames %d and %d\n", LiveStyleSource::kMinFrames,
                 LiveStyleSource::kMinFrames + LiveStyleSource::kHopFrames);
    ++failures;
  }
  return failures;
}

// Moving average, without an engine: newest weighted 1.0, the 30th-newest
// 0.1, anything older dropped; then L2-normalized.
int check_moving_average() {
  int failures = 0;
  const float d = LiveStyleSource::decay();
  if (!near(std::pow(d, (float)(LiveStyleSource::kHistorySize - 1)), LiveStyleSource::kOldestWeight)) {
    std::fprintf(stderr, "FAIL: decay^29 should be 0.1 (decay %f)\n", d);
    ++failures;
  }
  const int dim = magentart::core::kMusicCoCaEmbeddingDim;
  auto basis = [&](int k, float scale) {
    std::vector<float> e(dim, 0.0f);
    e[k] = scale;
    return e;
  };
  LiveStyleSource source("average");
  std::vector<float> out;
  // Two orthogonal embeddings (unnormalized on purpose): b newest, a older.
  source.set_embedding(basis(0, 3.0f).data());
  source.set_embedding(basis(1, 0.5f).data());
  source.get_embedding(out);
  float n = std::sqrt(1.0f + d * d);
  if (!near(out[1], 1.0f / n) || !near(out[0], d / n)) {
    std::fprintf(stderr, "FAIL: two-entry average got [%f, %f], want [%f, %f]\n", out[0], out[1],
                 d / n, 1.0f / n);
    ++failures;
  }
  // Fill past the cap: entries 0..31 at basis k, so 2 and up remain.
  LiveStyleSource full("full");
  const int total = (int)LiveStyleSource::kHistorySize + 2;
  for (int k = 0; k < total; ++k) full.set_embedding(basis(k, 1.0f).data());
  full.get_embedding(out);
  float newest = out[total - 1], oldest_kept = out[2];
  if (out[0] != 0.0f || out[1] != 0.0f || !near(oldest_kept / newest, LiveStyleSource::kOldestWeight)) {
    std::fprintf(stderr, "FAIL: capped average: dropped [%f, %f], oldest/newest %f\n", out[0], out[1],
                 oldest_kept / newest);
    ++failures;
  }
  float sum_sq = 0.0f;
  for (float v : out) sum_sq += v * v;
  if (!near(sum_sq, 1.0f)) {
    std::fprintf(stderr, "FAIL: average not unit length (%f)\n", sum_sq);
    ++failures;
  }
  std::printf("moving average: decay %.4f, oldest/newest %.3f\n", d, oldest_kept / newest);
  return failures;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <resources_dir> <audio.wav> [prompt tokens...]\n", argv[0]);
    return 2;
  }
  std::vector<int> prompt;
  for (int i = 3; i < argc; ++i) prompt.push_back(std::stoi(argv[i]));
  prompt.resize(magentart::core::kMusicCoCaRVQLevels, -1);

  int failures = check_windows() + check_moving_average();

  magentart::core::MLXEngine engine;
  if (!engine.init_assets(argv[1], "musiccoca")) {
    std::fprintf(stderr, "FAIL: init_assets\n");
    return 1;
  }
  std::vector<float> audio = read_wav_mono16(argv[2]);
  if (audio.empty()) {
    std::fprintf(stderr, "FAIL: couldn't read %s\n", argv[2]);
    return 1;
  }

  LiveStyleSource source("input");
  StyleMixer mixer;
  mixer.start(&engine, {&source});

  // Feed frames until a window is queued.
  std::vector<float> frame(LiveStyleSource::kFrameSamples);
  size_t pos = 0;
  int frames = 0;
  bool queued = false;
  while (!queued && frames < 1000) {
    for (float &v : frame) {
      v = audio[pos];
      pos = (pos + 1) % audio.size();
    }
    queued = source.push_frame(frame.data());
    ++frames;
  }
  if (!queued) {
    std::fprintf(stderr, "FAIL: no window queued after %d frames\n", frames);
    return 1;
  }
  std::printf("window queued after %d frames\n", frames);
  auto t0 = std::chrono::steady_clock::now();
  mixer.wake();
  if (!wait_for([&] { return source.embedding_version() > 0; }, 120)) {
    std::fprintf(stderr, "FAIL: no embedding within 120 s\n");
    return 1;
  }
  std::printf("encode took %.0f ms\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

  std::vector<float> live;
  source.get_embedding(live);
  std::vector<int> live_tokens;
  engine.quantize_musiccoca_embedding(live.data(), live_tokens);
  print_tokens("prompt:          ", prompt);
  print_tokens("quantize(live):  ", live_tokens);

  for (float w : {0.25f, 0.5f, 0.75f, 1.0f}) {
    uint64_t gen = mixer.generation();
    mixer.set_inputs(prompt, {w});
    if (!wait_for([&] { return mixer.generation() != gen; }, 10)) {
      std::fprintf(stderr, "FAIL: no blend for weight %.2f\n", w);
      ++failures;
      continue;
    }
    std::vector<int> tokens;
    if (!mixer.get_result(prompt, tokens)) {
      std::fprintf(stderr, "FAIL: get_result for weight %.2f\n", w);
      ++failures;
      continue;
    }
    char label[32];
    std::snprintf(label, sizeof(label), "blend w=%.2f:    ", w);
    print_tokens(label, tokens);
    if (w == 1.0f && tokens != live_tokens) {
      std::fprintf(stderr, "FAIL: weight 1 should be the live input alone\n");
      ++failures;
    }
  }

  // A knob turn while the next window is encoding must not wait for it.
  bool queued_again = false;
  for (int i = 0; i < 1000 && !queued_again; ++i) {
    for (float &v : frame) {
      v = audio[pos];
      pos = (pos + 1) % audio.size();
    }
    queued_again = source.push_frame(frame.data());
  }
  mixer.wake();
  std::this_thread::sleep_for(std::chrono::milliseconds(200)); // Encode under way.
  uint64_t gen = mixer.generation();
  auto t1 = std::chrono::steady_clock::now();
  mixer.set_inputs(prompt, {0.6f});
  if (!wait_for([&] { return mixer.generation() != gen; }, 10)) {
    std::fprintf(stderr, "FAIL: no blend during an encode\n");
    ++failures;
  } else {
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("blend during encode landed in %.1f ms\n", ms);
    if (ms > 1000.0) {
      std::fprintf(stderr, "FAIL: blend waited behind the encode\n");
      ++failures;
    }
  }
  std::printf("stopping (waits out the in-flight encode)...\n");
  mixer.stop();
  if (failures) return 1;
  std::printf("OK\n");
  return 0;
}

