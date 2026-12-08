// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// benchmark_mlxfn.cpp — Standalone latency benchmark for the exported MLX
// model.
//
// Loads <model>.mlxfn and <model>_state.safetensors, then runs warmup + timed
// inference steps to measure per-step latency.
//
// Build:
//   cmake core/src/benchmark -B benchmark_build
//   cmake --build benchmark_build --target benchmark_mlxfn_a2a -j10
//
// Run:
//   ./benchmark_build/benchmark_mlxfn_a2a [model_dir] [num_steps]
//   [encoder_model_path] [num_cfgs] [--batch1|--batch2]

#include <mlx/mlx.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace mx = mlx::core;

// ─── Configuration matching run_model.py export ─────────────────────────────

// Default conditioning width (12 musiccoca + 8 audio); overridden by the
// export's `signature_cond_size` metadata (e.g. 21 with a role token).
static constexpr int kDefaultCondTokenSize = 20;
static constexpr int kNumReservedTokens =
    7; // system.NUM_RESERVED_TOKENS(6) + 1 for dropout

// Default parameter values (matching run_model.py)
static constexpr float kDefaultTemperature = 1.3f;
static constexpr int kDefaultTopK = 40;
// Eval CFG defaults (musiccoca 2.0, audio 0.1).
static constexpr float kDefaultCfgMusicCoCa = 2.0f;
static constexpr float kDefaultCfgAudio = 0.1f;
// Scales beyond musiccoca/audio (relation or role), when the export has them.
static constexpr float kDefaultCfgExtra = 2.0f;
static constexpr float kDefaultDropoutAlpha = 0.912f;

// Audio
static constexpr int kSampleRate = 48000;
static constexpr int kFrameSamples = 1920; // 48000 Hz / 25 Hz
static constexpr int kNumChannels = 2;

// Warmup & benchmark
static constexpr int kWarmupSteps = 5;
static constexpr int kDefaultNumSteps = 100;

// ─── Helpers ────────────────────────────────────────────────────────────────

// Type alias for mlxfn
typedef std::function<std::vector<mx::array>(const std::vector<mx::array> &)>
    MLXFN;

/// Build the conditioning input array.
/// cond_tokens = concat([musiccoca, audio]) + NUM_RESERVED_TOKENS
static mx::array make_cond_input(int cond_size, bool logit_guidance = false) {

  int musiccoca[] = {679, 132, 480, 389, 160, 1010,
                     254, 533, 156, 85,  874, 981}; // disco funk

  int silent_tokens[] = {681, 886, 404, 457,
                         991, 119, 1023, 35};

  std::vector<int> cond(cond_size, -1 + kNumReservedTokens);
  for (int i = 0; i < 12; ++i)
    cond[i] = musiccoca[i] + kNumReservedTokens;
  for (int i = 0; i < 8; ++i)
    cond[12 + i] = silent_tokens[i] + kNumReservedTokens;

  if (!logit_guidance) {
    return mx::array(cond.data(), {1, 1, cond_size}, mx::int32);
  }
  std::vector<int> guided_cond;
  guided_cond.reserve(2 * cond_size);
  guided_cond.insert(guided_cond.end(), cond.begin(), cond.end());
  // Condition #2 (live input reference): masked role (-1 + reserved).
  std::vector<int> cond2 = cond;
  if (cond_size > 20) {
    cond2[20] = -1 + kNumReservedTokens;
  }
  guided_cond.insert(guided_cond.end(), cond2.begin(), cond2.end());
  return mx::array(guided_cond.data(), {2, 1, cond_size}, mx::int32);
}

/// Build negative conditioning arrays.
/// Returns {neg_musiccoca, neg_audio}
static std::vector<mx::array> make_neg_inputs(int num_cfgs, int cond_size) {
  std::vector<mx::array> result;
  if (num_cfgs <= 0) {
    return result;
  }


  int musiccoca[] = {679, 132, 480, 389, 160, 1010,
                     254, 533, 156, 85,  874, 981}; // disco funk

  int audio[8];
  for (int i = 0; i < 8; ++i)
    audio[i] = -1;

  // Initialize all negative arrays to -1 + reserved
  std::vector<int> neg_musiccoca(cond_size, -1 + kNumReservedTokens);
  std::vector<int> neg_audio(cond_size, -1 + kNumReservedTokens);

  // neg_musiccoca keeps audio, neg_audio keeps musiccoca
  for (int i = 0; i < 12; ++i)
    neg_audio[i] = musiccoca[i] + kNumReservedTokens;
  for (int i = 0; i < 8; ++i)
    neg_musiccoca[12 + i] = audio[i] + kNumReservedTokens;

  // Order matches export.py: musiccoca first, then notes/audio
  result.push_back(
      mx::array(neg_musiccoca.data(), {1, 1, cond_size}, mx::int32));

  if (num_cfgs >= 2) {
    result.push_back(mx::array(neg_audio.data(), {1, 1, cond_size}, mx::int32));
  }

  return result;
}

/// Load ordered state arrays from safetensors: state_0, state_1, ...
/// Also returns metadata map.
static std::pair<std::vector<mx::array>, std::unordered_map<std::string, std::string>>
load_state(const std::string &path) {
  auto [arrays, metadata] = mx::load_safetensors(path);
  std::vector<mx::array> state;
  for (int i = 0;; ++i) {
    auto it = arrays.find("state_" + std::to_string(i));
    if (it == arrays.end())
      break;
    state.push_back(it->second);
  }
  mx::eval(state);
  return {state, metadata};
}

/// Write interleaved stereo float32 WAV file (IEEE float format, tag 3).
/// This matches scipy.io.wavfile.write with float32 data exactly.
static bool write_wav_file(const std::string &path,
                           const std::vector<float> &interleaved,
                           int sample_rate, int num_channels) {
  uint32_t num_frames =
      static_cast<uint32_t>(interleaved.size()) / num_channels;
  uint16_t bits_per_sample = 32;
  uint16_t block_align = num_channels * (bits_per_sample / 8); // 2 * 4 = 8
  uint32_t byte_rate = sample_rate * block_align;
  uint32_t data_size = num_frames * block_align;
  uint32_t chunk_size = 36 + data_size;

  std::ofstream f(path, std::ios::binary);
  if (!f)
    return false;

  // RIFF header
  f.write("RIFF", 4);
  f.write(reinterpret_cast<const char *>(&chunk_size), 4);
  f.write("WAVE", 4);

  // fmt sub-chunk
  f.write("fmt ", 4);
  uint32_t subchunk1_size = 16;
  f.write(reinterpret_cast<const char *>(&subchunk1_size), 4);
  uint16_t audio_format = 3; // IEEE float (matches scipy float32 output)
  uint16_t nc = static_cast<uint16_t>(num_channels);
  uint32_t sr = static_cast<uint32_t>(sample_rate);
  f.write(reinterpret_cast<const char *>(&audio_format), 2);
  f.write(reinterpret_cast<const char *>(&nc), 2);
  f.write(reinterpret_cast<const char *>(&sr), 4);
  f.write(reinterpret_cast<const char *>(&byte_rate), 4);
  f.write(reinterpret_cast<const char *>(&block_align), 2);
  f.write(reinterpret_cast<const char *>(&bits_per_sample), 2);

  // data sub-chunk — write raw float32 samples (no clipping/conversion)
  f.write("data", 4);
  f.write(reinterpret_cast<const char *>(&data_size), 4);
  f.write(reinterpret_cast<const char *>(interleaved.data()),
          interleaved.size() * sizeof(float));

  return f.good();
}

/// Runs one encoder step. For a streaming (`_step`) encoder, `encoder_state`
/// holds its state and is replaced by the new state, as in hello_a2a.
/// With `lazy`, the tokens stay on the GPU and `cond` is built lazily, so the
/// encoder and the main step run without a host sync in between.
void run_audio_encoder(const std::optional<MLXFN>& encoder_fn, mx::array &cond,
                       int cond_size, std::vector<mx::array> &encoder_state,
                       bool lazy, bool logit_guidance = false) {
  if (!encoder_fn.has_value()) return;
  std::vector<mx::array> inputs = {
      mx::zeros({1, kFrameSamples, 2}, mx::float32)};
  inputs.insert(inputs.end(), encoder_state.begin(), encoder_state.end());
  auto outputs = (*encoder_fn)(inputs);
  auto audio_tokens = outputs[0];
  if (outputs.size() > 1)
    encoder_state.assign(outputs.begin() + 1, outputs.end());
  const int batch_size = logit_guidance ? 2 : 1;
  if (lazy) {
    auto tokens8 = mx::astype(
        mx::slice(mx::reshape(audio_tokens, {-1}), {0}, {8}), mx::int32);
    tokens8 = mx::reshape(tokens8 + kNumReservedTokens, {1, 1, 8});
    if (logit_guidance) {
      tokens8 = mx::concatenate({tokens8, tokens8}, 0);
    }
    cond = mx::concatenate({mx::slice(cond, {0, 0, 0}, {batch_size, 1, 12}), tokens8,
                            mx::slice(cond, {0, 0, 20}, {batch_size, 1, cond_size})},
                           2);
    return;
  }
  mx::eval(audio_tokens);

  const int32_t* token_ptr = audio_tokens.data<int32_t>();

  // Update cond with the 8 audio tokens (offset 12) for every batch row.
  std::vector<int32_t> cond_data(cond.data<int32_t>(),
                                 cond.data<int32_t>() + batch_size * cond_size);
  for (int b = 0; b < batch_size; ++b) {
    for (int i = 0; i < 8; ++i) {
      cond_data[b * cond_size + 12 + i] = token_ptr[i] + kNumReservedTokens;
    }
  }
  cond = mx::array(cond_data.data(), {batch_size, 1, cond_size}, mx::int32);
}

/// Pack function arguments and run one step. Returns (audio, new_state).
/// When output_tokens is true, the mlxfn returns (audio, tokens, *state)
/// instead of (audio, *state), so we skip the tokens output at index 1.
static std::pair<mx::array, std::vector<mx::array>> run_step(
    const std::function<std::vector<mx::array>(const std::vector<mx::array> &)>
        &fn,
    const mx::array &cond, float temperature, int top_k,
    bool has_dad_alpha, float dropout_alpha,
    float cfg_musiccoca, float cfg_audio, int num_float_scales,
    const std::vector<mx::array> &neg_arrays,
    const std::vector<mx::array> &state, int dynamic_rvq_depth,
    bool output_tokens, bool logit_guidance = false) {
  std::vector<mx::array> args;
  args.push_back(cond);
  args.push_back(mx::array({temperature}));
  args.push_back(mx::array({top_k}, mx::int32));
  if (has_dad_alpha) {
    args.push_back(mx::array({dropout_alpha}));
  }
  const float scales[] = {cfg_musiccoca, cfg_audio, kDefaultCfgExtra};
  for (int i = 0; i < num_float_scales; ++i) {
    float s1 = i < 3 ? scales[i] : kDefaultCfgExtra;
    if (logit_guidance) {
      args.push_back(mx::array({s1, s1}, mx::float32));
    } else {
      args.push_back(mx::array({s1}));
    }
  }
  args.insert(args.end(), neg_arrays.begin(), neg_arrays.end());
  if (logit_guidance) {
    args.push_back(mx::array({0.0f}, mx::float32));  // coarse_style
    args.push_back(mx::array({0.0f}, mx::float32));  // fine_style
    args.push_back(mx::array({3.0f}, mx::float32));  // coarse_fine_cutoff
  }
  args.push_back(mx::full({1, dynamic_rvq_depth}, -1,
                          mx::int32)); // forced_tokens (-1 = use sampled)
  args.insert(args.end(), state.begin(), state.end());

  auto outputs = fn(args);
  auto audio = outputs[0];
  // When output_tokens is true, outputs[1] is the tokens array; state starts
  // at index 2.  Otherwise state starts at index 1.
  int state_offset = output_tokens ? 2 : 1;
  std::vector<mx::array> new_state(outputs.begin() + state_offset, outputs.end());
  return {audio, new_state};
}

// ─── Main ───────────────────────────────────────────────────────────────────

int main(int argc, char *argv[]) {
  // Parse arguments: benchmark_mlxfn [model_dir] [num_steps] [encoder_model_path] [num_cfgs]
  std::string model_dir = "resources";
  int num_steps = kDefaultNumSteps;
  std::string encoder_model_path = "";
  int num_cfgs = 2;

  // Scan for positional args and flags.
  // Unified batch=1+2 exports default to batch=1; pass --batch2 to benchmark
  // batch=2 logit-guidance mode (--batch1 is accepted as an explicit alias).
  bool force_batch1 = false;
  bool force_batch2 = false;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--batch1") {
      force_batch1 = true;
    } else if (arg == "--batch2") {
      force_batch2 = true;
    } else {
      positional.push_back(std::move(arg));
    }
  }
  if (force_batch1 && force_batch2) {
    fprintf(stderr, "Error: --batch1 and --batch2 are mutually exclusive.\n");
    return 1;
  }

  if (positional.size() >= 1)
    model_dir = positional[0];
  if (positional.size() >= 2)
    num_steps = std::atoi(positional[1].c_str());
  if (positional.size() >= 3)
    encoder_model_path = positional[2];
  if (positional.size() >= 4)
    num_cfgs = std::atoi(positional[3].c_str());

  // Strip trailing slashes
  while (!model_dir.empty() && model_dir.back() == '/')
    model_dir.pop_back();
  while (!encoder_model_path.empty() && encoder_model_path.back() == '/')
    encoder_model_path.pop_back();

  // Derive model name from directory basename
  std::string basename = model_dir;
  auto slash_pos = basename.rfind('/');
  if (slash_pos != std::string::npos)
    basename = basename.substr(slash_pos + 1);

  std::string mlxfn_path = model_dir + "/" + basename + ".mlxfn";
  std::string state_path = model_dir + "/" + basename + "_state.safetensors";

  printf("═══════════════════════════════════════════════════════════════\n");
  printf("  MagentaRT MLX C++ Latency Benchmark\n");
  printf("═══════════════════════════════════════════════════════════════\n");
  printf("  Model:               %s\n", mlxfn_path.c_str());
  printf("  State:               %s\n", state_path.c_str());
  if (!encoder_model_path.empty()) {
    printf("  Audio encoder model: %s\n", encoder_model_path.c_str());
  }
  printf("  Num steps:           %d\n", num_steps);
  printf("───────────────────────────────────────────────────────────────\n\n");

  // ── Load model ──────────────────────────────────────────────────────
  printf("[1/4] Loading exported function(s)...\n");
  auto imported_fn = mx::import_function(mlxfn_path);
  printf("       ✓ Loaded .mlxfn\n");
  std::optional<MLXFN> imported_encoder_fn;
  std::vector<mx::array> initial_encoder_state;
  if (!encoder_model_path.empty()) {
    imported_encoder_fn = mx::import_function(encoder_model_path);
    printf("       ✓ Loaded audio encoder .mlxfn\n");
    std::string encoder_state_path = encoder_model_path;
    auto ext_pos = encoder_state_path.rfind(".mlxfn");
    if (ext_pos != std::string::npos)
      encoder_state_path.replace(ext_pos, 6, "_state.safetensors");
    if (std::ifstream(encoder_state_path).good()) {
      initial_encoder_state = load_state(encoder_state_path).first;
      printf("       ✓ Loaded %zu audio encoder state arrays\n",
             initial_encoder_state.size());
    }
  }

  // Optionally compile for performance (mirrors mlx_engine.cpp)
  auto compiled_fn =
      mx::compile([&imported_fn](const std::vector<mx::array> &inputs) {
        return imported_fn(inputs);
      });
  std::optional<MLXFN> compiled_encoder_fn;
  if (imported_encoder_fn.has_value()) {
    compiled_encoder_fn = mx::compile(
        [&imported_encoder_fn](const std::vector<mx::array> &inputs) {
          return (*imported_encoder_fn)(inputs);
        });
  }
  printf("       ✓ Compiled function(s)\n");

  // ── Load state ──────────────────────────────────────────────────────
  printf("[2/4] Loading initial state...\n");
  auto [initial_state, state_metadata] = load_state(state_path);
  printf("       ✓ Loaded %zu state arrays\n", initial_state.size());

  // Read export signature from safetensors metadata
  bool has_dad_alpha = false;
  {
    auto it = state_metadata.find("signature_has_dad_alpha");
    if (it != state_metadata.end() && it->second == "true") {
      has_dad_alpha = true;
    }
  }
  {
    auto it = state_metadata.find("signature_num_negative_inputs");
    if (it != state_metadata.end()) {
      num_cfgs = std::atoi(it->second.c_str());
    }
  }
  bool output_tokens = false;
  {
    auto it = state_metadata.find("output_tokens");
    if (it != state_metadata.end() && it->second == "true") {
      output_tokens = true;
    }
  }
  int cond_size = kDefaultCondTokenSize;
  {
    auto it = state_metadata.find("signature_cond_size");
    if (it != state_metadata.end()) {
      cond_size = std::atoi(it->second.c_str());
    }
  }
  int num_float_scales = 2;
  {
    auto it = state_metadata.find("signature_num_float_scales");
    if (it != state_metadata.end()) {
      num_float_scales = std::atoi(it->second.c_str());
    }
  }
  bool logit_guidance = false;
  {
    auto it = state_metadata.find("signature_logit_guidance");
    if (it != state_metadata.end() && it->second == "true") {
      logit_guidance = true;
    }
  }
  bool supports_batch1 = !logit_guidance;
  std::vector<int> guidance_batch_indices;
  if (logit_guidance) {
    auto b1_it = state_metadata.find("signature_supports_batch1");
    auto idx_it = state_metadata.find("signature_logit_guidance_batch_state_indices");
    if (b1_it != state_metadata.end() && b1_it->second == "true" &&
        idx_it != state_metadata.end() && !idx_it->second.empty()) {
      std::stringstream ss(idx_it->second);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) guidance_batch_indices.push_back(std::atoi(tok.c_str()));
      }
      supports_batch1 = !guidance_batch_indices.empty();
    }
  }
  if (force_batch2 && !logit_guidance) {
    fprintf(stderr, "Error: --batch2 requested, but model was not exported with logit guidance.\n");
    return 1;
  }
  if (force_batch1 && !supports_batch1) {
    fprintf(stderr, "Error: --batch1 requested, but model only exports a batch=2 signature.\n");
    return 1;
  }
  if (supports_batch1 && !force_batch2) {
    // Default to batch=1 even on unified batch=1+2 exports unless --batch2 is passed.
    logit_guidance = false;
  } else if (logit_guidance && !guidance_batch_indices.empty()) {
    // Unified model stores batch=1 initial state; expand Depthformer state to batch=2.
    for (int idx : guidance_batch_indices) {
      if (idx >= 0 && idx < (int)initial_state.size()) {
        initial_state[idx] = mx::concatenate({initial_state[idx], initial_state[idx]}, 0);
      }
    }
    mx::eval(initial_state);
  }
  printf("       ✓ has_dad_alpha: %s, num_cfgs: %d, output_tokens: %s, logit_guidance: %s (unified=%s)\n",
         has_dad_alpha ? "true" : "false", num_cfgs,
         output_tokens ? "true" : "false",
         logit_guidance ? "true" : "false",
         (!guidance_batch_indices.empty()) ? "true" : "false");
  printf("       ✓ cond_size: %d, num_float_scales: %d\n", cond_size,
         num_float_scales);

  // todo: Find faster way of inferring RVQ depth.
  int dynamic_rvq_depth = 16; // Default
  for (const auto &arr : initial_state) {
    const auto &shape = arr.shape();
    if (shape.size() == 4 && shape[2] == 1) {
      dynamic_rvq_depth = shape[3];
    } else if (shape.size() == 3 && shape[1] == 1) {
      dynamic_rvq_depth = shape[2];
    }
  }
  printf("       ✓ Deduced dynamic RVQ depth: %d\n\n", dynamic_rvq_depth);

  // ── Build conditioning input ────────────────────────────────────────
  auto cond = make_cond_input(cond_size, logit_guidance);
  auto neg_arrays = make_neg_inputs(num_cfgs, cond_size);

  // ── Diagnostic: run one step from initial state and print output ────
  {
    printf("[diag] Running diagnostic step from initial state...\n");
    auto [diag_audio, diag_state] =
        run_step(compiled_fn, cond, kDefaultTemperature, kDefaultTopK,
                 has_dad_alpha, kDefaultDropoutAlpha,
                 kDefaultCfgMusicCoCa, kDefaultCfgAudio, num_float_scales,
                 neg_arrays, initial_state, dynamic_rvq_depth,
                 output_tokens, logit_guidance);
    mx::eval(diag_audio);

    // Print shape and dtype
    auto shape = diag_audio.shape();
    printf("       Audio shape: [");
    for (size_t d = 0; d < shape.size(); ++d)
      printf("%d%s", shape[d], d + 1 < shape.size() ? ", " : "");
    printf("]\n");
    printf("       Audio dtype: %s\n",
           diag_audio.dtype() == mx::float32    ? "float32"
           : diag_audio.dtype() == mx::float16  ? "float16"
           : diag_audio.dtype() == mx::bfloat16 ? "bfloat16"
           : diag_audio.dtype() == mx::int16    ? "int16"
                                                : "other");

    // Convert to float32 for inspection
    auto diag_f32 = mx::astype(diag_audio, mx::float32);
    mx::eval(diag_f32);
    const float *ptr = diag_f32.data<float>();
    int total = diag_f32.size();

    // Compute min/max/mean
    float vmin = ptr[0], vmax = ptr[0];
    double vsum = 0;
    for (int i = 0; i < total; ++i) {
      if (ptr[i] < vmin)
        vmin = ptr[i];
      if (ptr[i] > vmax)
        vmax = ptr[i];
      vsum += ptr[i];
    }
    printf("       Audio min:   %.8f\n", vmin);
    printf("       Audio max:   %.8f\n", vmax);
    printf("       Audio mean:  %.8f\n", vsum / total);

    printf("\n");
  }

  // ── Warmup ──────────────────────────────────────────────────────────
  // MRT_BENCH_LAZY_ENCODER=1: no host sync between encoder and main step.
  // MRT_BENCH_SINGLE_EVAL=1: one eval per step (audio + state), as hello_a2a.
  auto env_flag = [](const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && std::string(v) == "1";
  };
  const bool lazy_encoder = env_flag("MRT_BENCH_LAZY_ENCODER");
  const bool single_eval = env_flag("MRT_BENCH_SINGLE_EVAL");
  printf("       lazy_encoder: %s, single_eval: %s\n",
         lazy_encoder ? "true" : "false", single_eval ? "true" : "false");
  auto eval_step = [&](const mx::array &audio,
                       const std::vector<mx::array> &new_state,
                       const std::vector<mx::array> &enc_state) {
    if (single_eval) {
      std::vector<mx::array> to_eval = {audio};
      to_eval.insert(to_eval.end(), enc_state.begin(), enc_state.end());
      to_eval.insert(to_eval.end(), new_state.begin(), new_state.end());
      mx::eval(to_eval);
    } else {
      mx::eval(audio);
      mx::eval(new_state);
    }
  };
  printf("[3/4] Warming up (%d steps)...\n", kWarmupSteps);
  auto state = initial_state;
  auto encoder_state = initial_encoder_state;
  for (int i = 0; i < kWarmupSteps; ++i) {
    run_audio_encoder(compiled_encoder_fn, cond, cond_size, encoder_state,
                      lazy_encoder, logit_guidance);
    auto [audio, new_state] =
        run_step(compiled_fn, cond, kDefaultTemperature, kDefaultTopK,
                 has_dad_alpha, kDefaultDropoutAlpha,
                 kDefaultCfgMusicCoCa, kDefaultCfgAudio, num_float_scales,
                 neg_arrays, state, dynamic_rvq_depth,
                 output_tokens, logit_guidance);
    eval_step(audio, new_state, encoder_state);
    state = std::move(new_state);
    printf("       warmup step %d/%d done\n", i + 1, kWarmupSteps);
  }
  printf("       ✓ Warmed up\n\n");

  // ── Benchmark: per-step latency ─────────────────────────────────────
  printf("[4/4] Running benchmark (%d steps)...\n", num_steps);
  state = initial_state; // reset to initial state
  encoder_state = initial_encoder_state;

  std::vector<double> step_times_ms;
  step_times_ms.reserve(num_steps);
  // Time to the end of the encoder call; with the default (synced) encoder
  // this is encoder compute + token readback.
  std::vector<double> encoder_times_ms;
  encoder_times_ms.reserve(num_steps);

  std::vector<mx::array> audio_frames; // collect for WAV export
  audio_frames.reserve(num_steps);

  using clock = std::chrono::steady_clock;
  auto total_start = clock::now();

  for (int i = 0; i < num_steps; ++i) {
    auto step_start = clock::now();

    run_audio_encoder(compiled_encoder_fn, cond, cond_size, encoder_state,
                      lazy_encoder, logit_guidance);
    auto encoder_end = clock::now();
    auto [audio, new_state] =
        run_step(compiled_fn, cond, kDefaultTemperature, kDefaultTopK,
                 has_dad_alpha, kDefaultDropoutAlpha,
                 kDefaultCfgMusicCoCa, kDefaultCfgAudio, num_float_scales,
                 neg_arrays, state, dynamic_rvq_depth,
                 output_tokens, logit_guidance);
    eval_step(audio, new_state, encoder_state);

    auto step_end = clock::now();
    double ms = std::chrono::duration<double, std::milli>(step_end - step_start)
                    .count();
    double enc_ms =
        std::chrono::duration<double, std::milli>(encoder_end - step_start)
            .count();
    step_times_ms.push_back(ms);
    encoder_times_ms.push_back(enc_ms);
    audio_frames.push_back(audio);
    state = std::move(new_state);

    printf("       step %d: %.2f ms (encoder %.2f ms)\n", i, ms, enc_ms);
  }

  auto total_end = clock::now();
  double total_elapsed_s =
      std::chrono::duration<double>(total_end - total_start).count();
  double avg_ms = (total_elapsed_s / num_steps) * 1000.0;
  double steps_per_sec = num_steps / total_elapsed_s;

  // Compute percentiles (sort a copy to preserve original order for CSV)
  auto sorted_times = step_times_ms;
  std::sort(sorted_times.begin(), sorted_times.end());
  double min_ms = sorted_times.front();
  double max_ms = sorted_times.back();
  double median_ms = sorted_times[num_steps / 2];
  double p95_ms = sorted_times[static_cast<int>(num_steps * 0.95)];
  double p99_ms = sorted_times[static_cast<int>(num_steps * 0.99)];

  // ── Results ─────────────────────────────────────────────────────────
  printf("\n");
  printf("═══════════════════════════════════════════════════════════════\n");
  printf("  Results\n");
  printf("═══════════════════════════════════════════════════════════════\n");
  printf("  Total:       %d steps in %.1fs\n", num_steps, total_elapsed_s);
  printf("  Throughput:  %.1f steps/s\n", steps_per_sec);
  printf("  Avg:         %.1f ms/step\n", avg_ms);
  printf("  Median:      %.1f ms/step\n", median_ms);
  printf("  Min:         %.1f ms/step\n", min_ms);
  printf("  Max:         %.1f ms/step\n", max_ms);
  printf("  P95:         %.1f ms/step\n", p95_ms);
  printf("  P99:         %.1f ms/step\n", p99_ms);
  if (compiled_encoder_fn.has_value()) {
    auto sorted_enc = encoder_times_ms;
    std::sort(sorted_enc.begin(), sorted_enc.end());
    double enc_avg = std::accumulate(sorted_enc.begin(), sorted_enc.end(), 0.0) /
                     num_steps;
    printf("  Encoder avg: %.2f ms/step (median %.2f)\n", enc_avg,
           sorted_enc[num_steps / 2]);
  }
  printf("───────────────────────────────────────────────────────────────\n");
  printf("  Target:      25 steps/s, 40 ms/step for real-time\n");
  printf("  Status:      %s\n",
         avg_ms <= 40.0 ? "✅ WITHIN BUDGET" : "❌ EXCEEDS BUDGET");
  printf("═══════════════════════════════════════════════════════════════\n");

  // ── Save audio to WAV ───────────────────────────────────────────────
  // Each audio frame is [1, 2, 1920] (batch, channels, samples).
  // Concatenate along time → non-interleaved [L0..LN, R0..RN] → interleave
  // for WAV.
  size_t total_samples = static_cast<size_t>(num_steps) * kFrameSamples;
  std::vector<float> interleaved(total_samples * kNumChannels);

  for (int i = 0; i < num_steps; ++i) {
    bool is_int16 = (audio_frames[i].dtype() == mx::int16);
    auto frame = mx::astype(audio_frames[i], mx::float32);
    mx::eval(frame);
    const float *ptr = frame.data<float>();
    // frame layout: [1, 2, 1920] → ptr[0..1919] = L, ptr[1920..3839] = R
    size_t base = static_cast<size_t>(i) * kFrameSamples;
    float scale = is_int16 ? (1.0f / 32768.0f) : 1.0f;
    for (int s = 0; s < kFrameSamples; ++s) {
      interleaved[(base + s) * 2 + 0] = ptr[s] * scale;                 // L
      interleaved[(base + s) * 2 + 1] = ptr[kFrameSamples + s] * scale; // R
    }
  }

  // Print last 10 L and R channel samples
  printf("\n  Last 10 samples of generated audio:\n");
  printf("       L channel:\n");
  for (size_t i = total_samples - 10; i < total_samples; ++i)
    printf("         L[%5zu] = %.8f\n", i, interleaved[i * 2 + 0]);
  printf("       R channel:\n");
  for (size_t i = total_samples - 10; i < total_samples; ++i)
    printf("         R[%5zu] = %.8f\n", i, interleaved[i * 2 + 1]);

  std::string wav_path = "outputs/output_audio_cpp_" + basename + ".wav";
  if (write_wav_file(wav_path, interleaved, kSampleRate, kNumChannels)) {
    double duration_s = static_cast<double>(total_samples) / kSampleRate;
    printf("\n  Saved %.1fs of audio to %s\n", duration_s, wav_path.c_str());
  } else {
    printf("\n  ⚠ Failed to save WAV file\n");
  }

  // ── Save per-step latency CSV ───────────────────────────────────────
  std::string csv_path = "outputs/latency_log_" + basename + ".csv";
  std::ofstream csv(csv_path);
  if (csv.is_open()) {
    csv << "step,step_ms\n";
    for (int i = 0; i < num_steps; ++i)
      csv << i << "," << step_times_ms[i] << "\n";
    csv.close();
    printf("\n  Saved per-step latency log to %s\n", csv_path.c_str());
  }

  return 0;
}
