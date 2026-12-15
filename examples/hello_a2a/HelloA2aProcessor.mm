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

#include "HelloA2aProcessor.h"
#include "magenta_paths.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <tuple>

namespace mx = mlx::core;

namespace hello_a2a {

struct SimpleWavData {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> samples;
};

static SimpleWavData read_wav_file(const std::string& path, int target_sample_rate = 48000) {
    SimpleWavData result;
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return result;

    char chunk_id[5] = {0};
    uint32_t chunk_size = 0;
    char format[5] = {0};

    file.read(chunk_id, 4);
    file.read(reinterpret_cast<char*>(&chunk_size), 4);
    file.read(format, 4);

    if (std::string(chunk_id, 4) != "RIFF" || std::string(format, 4) != "WAVE") {
        return result;
    }

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<int16_t> raw_pcm16;

    while (file.read(chunk_id, 4)) {
        file.read(reinterpret_cast<char*>(&chunk_size), 4);
        std::string subchunk(chunk_id, 4);

        if (subchunk == "fmt ") {
            file.read(reinterpret_cast<char*>(&audio_format), 2);
            file.read(reinterpret_cast<char*>(&num_channels), 2);
            file.read(reinterpret_cast<char*>(&sample_rate), 4);
            uint32_t byte_rate = 0;
            uint16_t block_align = 0;
            file.read(reinterpret_cast<char*>(&byte_rate), 4);
            file.read(reinterpret_cast<char*>(&block_align), 2);
            file.read(reinterpret_cast<char*>(&bits_per_sample), 2);
            if (chunk_size > 16) {
                file.seekg(chunk_size - 16, std::ios::cur);
            }
        } else if (subchunk == "data") {
            if (bits_per_sample == 16) {
                size_t num_samples = chunk_size / 2;
                raw_pcm16.resize(num_samples);
                file.read(reinterpret_cast<char*>(raw_pcm16.data()), chunk_size);
            } else {
                file.seekg(chunk_size, std::ios::cur);
            }
            break;
        } else {
            file.seekg(chunk_size, std::ios::cur);
        }
    }

    if (raw_pcm16.empty() || num_channels == 0 || sample_rate == 0) {
        return result;
    }

    result.sample_rate = target_sample_rate;
    result.channels = 1;

    size_t num_frames = raw_pcm16.size() / num_channels;
    std::vector<float> mono_src(num_frames);
    for (size_t i = 0; i < num_frames; ++i) {
        float sum = 0.0f;
        for (int ch = 0; ch < num_channels; ++ch) {
            sum += static_cast<float>(raw_pcm16[i * num_channels + ch]) / 32768.0f;
        }
        mono_src[i] = sum / num_channels;
    }

    if (sample_rate == target_sample_rate) {
        result.samples = std::move(mono_src);
    } else {
        double ratio = static_cast<double>(sample_rate) / static_cast<double>(target_sample_rate);
        size_t target_len = static_cast<size_t>(num_frames / ratio);
        result.samples.resize(target_len);
        for (size_t i = 0; i < target_len; ++i) {
            double src_idx = i * ratio;
            size_t idx0 = static_cast<size_t>(src_idx);
            size_t idx1 = std::min(idx0 + 1, num_frames - 1);
            double frac = src_idx - idx0;
            result.samples[i] = static_cast<float>((1.0 - frac) * mono_src[idx0] + frac * mono_src[idx1]);
        }
    }
    return result;
}



// ─── Configuration matching A2A model specifications ────────────────────────
static constexpr int kCondTokenSize = 20; // 12 (musiccoca) + 8 (audio)
static constexpr int kDecoderReservedTokens = 6; // Base reserved tokens in decoder (SOS, etc.)
static constexpr int kNumReservedTokens = kDecoderReservedTokens + 1; // +1 for Dropout token in conditioning
static constexpr int kCodebookSize = 1024;
static constexpr int kFrameSamples = 1920;

// A capture append must never straddle two blocks.
static_assert(HelloA2aProcessor::kExportBlockSamples % kFrameSamples == 0,
              "export block size must be a multiple of the frame size");

// Content lead of the generated audio over the input consumed in the same
// step: trained anticipation (io_offset_frames = 8) minus one frame of
// encoder lookahead and one of decoder lookahead. The export delay must use
// this exact value; the live offset knob instead compensates the physical
// mic → model → speaker path and is unrelated to file alignment.
// TODO: derive from model metadata rather than assuming the latcomp model.
static constexpr int kContentLeadFrames = HelloA2aProcessor::kContentLeadFrames;
static constexpr int kTokenContentLeadFrames = HelloA2aProcessor::kTokenContentLeadFrames;

static_assert(LiveStyleSource::kFrameSamples == kFrameSamples,
              "live style sources are fed one model frame at a time");

// Audio RVQ depth
static constexpr int kAudioRvqDepth = 12;

// Style tokens (sliced to first 12 levels)
static const std::vector<int> kPresetDiscoFunk = {418, 817, 72, 872, 84, 815};

// Silent audio conditioning
static const std::vector<int> kSilentTokens = {
    681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6
};

// ─── Helpers for MLX Model Running ──────────────────────────────────────────

static mx::array make_cond_input(const std::vector<int>& style_tokens, const std::vector<int>& audio_tokens, int num_musiccoca, int cond_token_size, int role_val = -1) {
    std::vector<int> cond(cond_token_size, -1 + kNumReservedTokens);
    // MusicCoCa tokens
    for (size_t i = 0; i < style_tokens.size() && i < (size_t)num_musiccoca; ++i) {
        cond[i] = (style_tokens[i] < 0) ? (kNumReservedTokens - 1) : (style_tokens[i] + kNumReservedTokens);
    }
    // 8 Audio tokens
    for (int i = 0; i < 8 && i < (int)audio_tokens.size(); ++i) {
        cond[num_musiccoca + i] = audio_tokens[i] + kNumReservedTokens;
    }

    if (role_val != -1 && cond_token_size > num_musiccoca + 8) {
        cond[num_musiccoca + 8] = role_val + kNumReservedTokens;
    }

    return mx::array(cond.data(), {1, 1, cond_token_size}, mx::int32);
}

static mx::array make_guided_cond_input(const std::vector<int>& style_tokens_1,
                                        const std::vector<int>& style_tokens_2,
                                        const std::vector<int>& audio_tokens,
                                        int num_musiccoca,
                                        int cond_token_size,
                                        int role_val = -1,
                                        bool mirror_obeys_role = false) {
    const int mask_val = kNumReservedTokens - 1;
    std::vector<int> cond(2 * cond_token_size, mask_val);

    // Condition #1 (Prompt): active prompt/mirror style, input audio, active role.
    for (size_t i = 0; i < style_tokens_1.size() && i < (size_t)num_musiccoca; ++i) {
        cond[i] = (style_tokens_1[i] < 0) ? mask_val : (style_tokens_1[i] + kNumReservedTokens);
    }
    for (int i = 0; i < 8 && i < (int)audio_tokens.size(); ++i) {
        cond[num_musiccoca + i] = audio_tokens[i] + kNumReservedTokens;
    }
    if (role_val != -1 && cond_token_size > num_musiccoca + 8) {
        cond[num_musiccoca + 8] = role_val + kNumReservedTokens;
    }

    // Condition #2 (Live Input Reference): pure live input style (masked for
    // the first 8 s), same input audio tokens, masked role (or active role
    // when mirror_obeys_role is enabled).
    const int off = cond_token_size;
    for (size_t i = 0; i < style_tokens_2.size() && i < (size_t)num_musiccoca; ++i) {
        cond[off + i] = (style_tokens_2[i] < 0) ? mask_val : (style_tokens_2[i] + kNumReservedTokens);
    }
    for (int i = 0; i < 8 && i < (int)audio_tokens.size(); ++i) {
        cond[off + num_musiccoca + i] = audio_tokens[i] + kNumReservedTokens;
    }
    if (mirror_obeys_role && role_val != -1 && cond_token_size > num_musiccoca + 8) {
        cond[off + num_musiccoca + 8] = role_val + kNumReservedTokens;
    }

    return mx::array(cond.data(), {2, 1, cond_token_size}, mx::int32);
}

static std::vector<mx::array> make_neg_inputs(const std::vector<int>& style_tokens, const std::vector<int>& audio_tokens, int num_negs, int num_musiccoca, int cond_token_size, int role_val = -1) {
    std::vector<mx::array> result;
    if (num_negs <= 0) return result;

    int mask_val = kNumReservedTokens - 1;

    // neg_mulan
    if (num_negs >= 1) {
        std::vector<int> neg_mulan(cond_token_size, mask_val);
        for (int i = 0; i < 8; ++i) {
            neg_mulan[num_musiccoca + i] = audio_tokens[i] + kNumReservedTokens;
        }
        if (role_val != -1 && cond_token_size > num_musiccoca + 8) {
            neg_mulan[num_musiccoca + 8] = role_val + kNumReservedTokens;
        }
        result.push_back(mx::array(neg_mulan.data(), {1, 1, cond_token_size}, mx::int32));
    }

    // neg_audio
    if (num_negs >= 2) {
        std::vector<int> neg_audio(cond_token_size, mask_val);
        for (size_t i = 0; i < style_tokens.size() && i < num_musiccoca; ++i) {
            neg_audio[i] = (style_tokens[i] < 0) ? mask_val : (style_tokens[i] + kNumReservedTokens);
        }
        if (role_val != -1 && cond_token_size > num_musiccoca + 8) {
            neg_audio[num_musiccoca + 8] = role_val + kNumReservedTokens;
        }
        result.push_back(mx::array(neg_audio.data(), {1, 1, cond_token_size}, mx::int32));
    }

    // neg_role
    if (num_negs >= 3) {
        std::vector<int> neg_role(cond_token_size, mask_val);
        for (size_t i = 0; i < style_tokens.size() && i < num_musiccoca; ++i) {
            neg_role[i] = (style_tokens[i] < 0) ? mask_val : (style_tokens[i] + kNumReservedTokens);
        }
        for (int i = 0; i < 8; ++i) {
            neg_role[num_musiccoca + i] = audio_tokens[i] + kNumReservedTokens;
        }
        result.push_back(mx::array(neg_role.data(), {1, 1, cond_token_size}, mx::int32));
    }

    return result;
}

static std::vector<mx::array> load_state_arrays(const std::string &path, std::unordered_map<std::string, std::string>* out_metadata = nullptr) {
    auto [arrays, metadata] = mx::load_safetensors(path);
    if (out_metadata) {
        *out_metadata = metadata;
    }
    std::vector<mx::array> state;
    for (int i = 0;; ++i) {
        auto it = arrays.find("state_" + std::to_string(i));
        if (it == arrays.end()) {
            break;
        }
        state.push_back(it->second);
    }
    mx::eval(state);
    return state;
}

static std::vector<int> parse_int_csv(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
            out.push_back(std::stoi(token));
        }
    }
    return out;
}

// Expands batch=1 Depthformer state tensors to batch=2 by duplicating along
// axis 0 (leaving non-batched / SpectroStream decoder tensors unchanged).
static std::vector<mx::array> expand_state_to_b2(
    const std::vector<mx::array>& state_b1,
    const std::vector<int>& batch_indices) {
    std::vector<mx::array> out = state_b1;
    for (int idx : batch_indices) {
        if (idx >= 0 && idx < (int)out.size()) {
            out[idx] = mx::concatenate({out[idx], out[idx]}, 0);
        }
    }
    return out;
}

// Contracts batch=2 Depthformer state tensors back to batch=1 by slicing
// Condition #1 (index 0) along axis 0.
static std::vector<mx::array> contract_state_to_b1(
    const std::vector<mx::array>& state_b2,
    const std::vector<int>& batch_indices) {
    std::vector<mx::array> out = state_b2;
    for (int idx : batch_indices) {
        if (idx >= 0 && idx < (int)out.size()) {
            const auto& arr = out[idx];
            mx::Shape start(arr.ndim(), 0);
            mx::Shape stop = arr.shape();
            stop[0] = 1;
            out[idx] = mx::slice(arr, start, stop);
        }
    }
    return out;
}

static std::tuple<mx::array, mx::array, std::vector<mx::array>> run_step(
    const std::function<std::vector<mx::array>(const std::vector<mx::array> &)> &fn,
    const mx::array &cond, float temperature, int top_k,
    bool sig_has_dad_alpha, float dad_alpha,
    int sig_num_float_scales, float cfg_musiccoca, float cfg_audio, float cfg_role,
    const std::vector<mx::array> &neg_arrays,
    bool use_logit_guidance, float coarse_style, float fine_style, float coarse_fine_cutoff,
    bool force_silence,
    const std::vector<mx::array> &state) {
    
    std::vector<mx::array> args;
    args.push_back(cond);
    args.push_back(mx::array({temperature}, mx::float32));
    args.push_back(mx::array({top_k}, mx::int32));

    if (sig_has_dad_alpha) {
        args.push_back(mx::array({dad_alpha}, mx::float32));
    }

    // Push scales based on signature (both conditioning slots share the active
    // CFG values, defaulting to Style=1.4, Input=0.6, Role=3.6).
    // init() rejects sig_num_float_scales outside [0, 3].
    if (use_logit_guidance) {
        if (sig_num_float_scales >= 1) {
            args.push_back(mx::array({cfg_musiccoca, cfg_musiccoca}, mx::float32));
        }
        if (sig_num_float_scales >= 2) {
            args.push_back(mx::array({cfg_audio, cfg_audio}, mx::float32));
        }
        if (sig_num_float_scales >= 3) {
            args.push_back(mx::array({cfg_role, cfg_role}, mx::float32));
        }
    } else {
        if (sig_num_float_scales >= 1) {
            args.push_back(mx::array({cfg_musiccoca}, mx::float32));
        }
        if (sig_num_float_scales >= 2) {
            args.push_back(mx::array({cfg_audio}, mx::float32));
        }
        if (sig_num_float_scales >= 3) {
            args.push_back(mx::array({cfg_role}, mx::float32));
        }
    }

    if (neg_arrays.size() > 0) {
        args.insert(args.end(), neg_arrays.begin(), neg_arrays.end());
    }

    if (use_logit_guidance) {
        args.push_back(mx::array({coarse_style}, mx::float32));
        args.push_back(mx::array({fine_style}, mx::float32));
        args.push_back(mx::array({coarse_fine_cutoff}, mx::float32));
    }

    // forced_tokens has shape [1, kAudioRvqDepth]; -1 means "use the sampled
    // output" for that codebook (export.py, MLX 0.32 / *_mlx321 exports).
    if (force_silence) {
        std::vector<int> unique_silent_tokens(kAudioRvqDepth);
        for (int i = 0; i < kAudioRvqDepth; ++i) {
            unique_silent_tokens[i] = kDecoderReservedTokens + (i * kCodebookSize) + kSilentTokens[i];
        }
        args.push_back(mx::array(unique_silent_tokens.data(), {1, kAudioRvqDepth}, mx::int32)); // forced_tokens
    } else {
        args.push_back(mx::full({1, kAudioRvqDepth}, -1, mx::int32)); // forced_tokens
    }

    args.insert(args.end(), state.begin(), state.end());

    auto outputs = fn(args);
    
    mx::array audio = outputs[0];
    mx::array tokens = mx::zeros({0}, mx::int32);
    std::vector<mx::array> new_state;

    // Detect signature: new model returns (audio, tokens, state...)
    if (outputs.size() == state.size() + 2) {
        tokens = outputs[1];
        new_state.assign(outputs.begin() + 2, outputs.end());
    } else {
        // Old model returns (audio, state...)
        tokens = mx::zeros({0}, mx::int32); // Empty placeholder
        new_state.assign(outputs.begin() + 1, outputs.end());
    }
    
    return {audio, tokens, new_state};
}

// ─── HelloA2aProcessor Implementation ───────────────────────────────────────

HelloA2aProcessor::HelloA2aProcessor() = default;

HelloA2aProcessor::~HelloA2aProcessor() {
    stop();
    close_input_file();
}

void HelloA2aProcessor::close_input_file() {
    file_output_.store(false);
    if (input_file_) {
        ExtAudioFileDispose(input_file_);
        input_file_ = nullptr;
    }
}

std::string HelloA2aProcessor::init(const Config& config) {
    input_file_failed_ = false;
    // Load and warm up the model on the processor's streams; restore the
    // caller thread's defaults on return.
    struct OnProcessorStreams {
        mx::Stream prev_gpu = mx::default_stream(mx::Device::gpu);
        mx::Stream prev_cpu = mx::default_stream(mx::Device::cpu);
        OnProcessorStreams(mx::Stream gpu, mx::Stream cpu) {
            mx::set_default_stream(gpu);
            mx::set_default_stream(cpu);
        }
        ~OnProcessorStreams() {
            mx::set_default_stream(prev_gpu);
            mx::set_default_stream(prev_cpu);
        }
    } on_streams(gpu_stream_, cpu_stream_);

    config_ = config;
    cond_token_size_ = config_.role_conditioning ? 21 : 20;

    ring_L_.set_virtual_capacity(config_.virtual_capacity);
    ring_R_.set_virtual_capacity(config_.virtual_capacity);
    // The mic rings are a freshness buffer, not a latency source (stale
    // input is dropped by the gate in run_inference), so give them full
    // capacity: their size only sets how long a model stall can last before
    // the input callback starts losing samples. Must also stay above the
    // 3-frame resync threshold or a resync could never trigger.
    ring_mic_L_.set_virtual_capacity(magentart::core::RingBuffer::kCapacity);
    ring_mic_R_.set_virtual_capacity(magentart::core::RingBuffer::kCapacity);

    // Model path deduction
    std::string model_dir = config_.model_dir;
    while (!model_dir.empty() && model_dir.back() == '/') {
        model_dir.pop_back();
    }

    std::string mlxfn_path = magentart::paths::find_mlxfn_in_dir(model_dir);
    if (mlxfn_path.empty()) {
        std::string err = "No .mlxfn file found in model directory: " + model_dir;
        std::cerr << err << std::endl;
        return err;
    }

    std::string state_path = mlxfn_path;
    auto dot_pos = state_path.rfind(".mlxfn");
    if (dot_pos != std::string::npos) {
        state_path.replace(dot_pos, 6, "_state.safetensors");
    } else {
        state_path += "_state.safetensors";
    }

    std::cout << "[hello_a2a] Loading exported MLX function: " << mlxfn_path << std::endl;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> uncompiled_fn;
    try {
        auto imported_fn = mx::import_function(mlxfn_path);
        uncompiled_fn = [imported_fn](const std::vector<mx::array> &inputs) {
            return imported_fn(inputs);
        };
    } catch (const std::exception& e) {
        std::string err = "Failed to load MLX function: " + std::string(e.what());
        std::cerr << err << std::endl;
        return err;
    }

    std::cout << "[hello_a2a] Loading model state: " << state_path << std::endl;
    std::unordered_map<std::string, std::string> metadata;
    std::vector<mx::array> loaded_state;
    try {
        loaded_state = load_state_arrays(state_path, &metadata);
    } catch (const std::exception& e) {
        std::string err = "Failed to load model state: " + std::string(e.what());
        std::cerr << err << std::endl;
        return err;
    }
    std::cout << "[hello_a2a] Loaded " << loaded_state.size() << " state arrays." << std::endl;

    // Parse Signature Metadata with fallbacks for legacy models
    logit_guidance_batch_state_indices_.clear();
    try {
        if (metadata.find("signature_num_float_scales") != metadata.end()) {
            signature_num_float_scales_ = std::stoi(metadata["signature_num_float_scales"]);
        } else {
            signature_num_float_scales_ = (config_.has_cfg || config_.distilled) ? 2 : 0;
        }

        if (metadata.find("signature_num_negative_inputs") != metadata.end()) {
            signature_num_negative_inputs_ = std::stoi(metadata["signature_num_negative_inputs"]);
        } else {
            signature_num_negative_inputs_ = (config_.has_cfg && !config_.distilled) ? 2 : 0;
        }

        if (metadata.find("signature_has_dad_alpha") != metadata.end()) {
            signature_has_dad_alpha_ = (metadata["signature_has_dad_alpha"] == "true");
        } else {
            signature_has_dad_alpha_ = config_.dad_alpha;
        }

        signature_logit_guidance_ =
            (metadata.find("signature_logit_guidance") != metadata.end() &&
             metadata["signature_logit_guidance"] == "true");

        if (signature_logit_guidance_) {
            bool has_b1_flag =
                (metadata.find("signature_supports_batch1") != metadata.end() &&
                 metadata["signature_supports_batch1"] == "true");
            auto idx_it = metadata.find("signature_logit_guidance_batch_state_indices");
            if (has_b1_flag && idx_it != metadata.end() && !idx_it->second.empty()) {
                logit_guidance_batch_state_indices_ = parse_int_csv(idx_it->second);
                signature_supports_batch1_ = !logit_guidance_batch_state_indices_.empty();
            } else {
                // Standalone batch=2 logit-guidance export (no batch=1 overload).
                signature_supports_batch1_ = false;
            }
        } else {
            signature_supports_batch1_ = true;
        }

        // Non-CFG conditioning width (e.g. 21 for mrt3_base's role slot).
        if (metadata.find("signature_cond_size") != metadata.end()) {
            cond_token_size_ = std::stoi(metadata["signature_cond_size"]);
        }
        // A slot after MuLan + audio is the role input: enable its UI and
        // feed target_role_ into it.
        config_.role_conditioning = cond_token_size_ > kCondTokenSize;

        std::cout << "[hello_a2a] Signature - Scales: " << signature_num_float_scales_
                  << ", Negatives: " << signature_num_negative_inputs_
                  << ", DAD Alpha: " << (signature_has_dad_alpha_ ? "Yes" : "No")
                  << ", Logit Guidance: " << (signature_logit_guidance_ ? "Yes" : "No")
                  << ", Unified batch=1+2: " << (can_switch_batch_mode() ? "Yes" : "No")
                  << ", Cond size: " << cond_token_size_ << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "[hello_a2a] Warning: Failed to parse metadata signature: " << e.what() << std::endl;
        // Fallback to legacy config assumptions
        signature_num_float_scales_ = (config_.has_cfg || config_.distilled) ? 2 : 0;
        signature_num_negative_inputs_ = (config_.has_cfg && !config_.distilled) ? 2 : 0;
        signature_has_dad_alpha_ = config_.dad_alpha;
        signature_logit_guidance_ = false;
        signature_supports_batch1_ = true;
        logit_guidance_batch_state_indices_.clear();
    }

    if (signature_num_float_scales_ < 0 || signature_num_float_scales_ > 3) {
        std::string err = "Unsupported model signature: signature_num_float_scales="
                        + std::to_string(signature_num_float_scales_)
                        + " (hello_a2a supports at most 3: musiccoca, audio, role)";
        std::cerr << "[hello_a2a] " << err << std::endl;
        return err;
    }

    if (can_switch_batch_mode()) {
        initial_state_b1_ = std::move(loaded_state);
        initial_state_b2_ = expand_state_to_b2(initial_state_b1_, logit_guidance_batch_state_indices_);
        mx::eval(initial_state_b2_);
    } else if (signature_logit_guidance_) {
        initial_state_b1_.clear();
        initial_state_b2_ = std::move(loaded_state);
    } else {
        initial_state_b1_ = std::move(loaded_state);
        initial_state_b2_.clear();
    }
    active_logit_guidance_mode_ = can_switch_batch_mode()
        ? logit_guidance_enabled_.load()
        : signature_logit_guidance_;

    std::cout << "[hello_a2a] Loading audio encoder: " << config_.audio_encoder_path << std::endl;
    try {
        auto imported_audio_encoder = mx::import_function(config_.audio_encoder_path);
        compiled_audio_encoder_ = mx::compile([imported_audio_encoder](const std::vector<mx::array> &inputs) {
            return imported_audio_encoder(inputs);
        });
    } catch (const std::exception& e) {
        std::string err = "Failed to load audio encoder: " + std::string(e.what());
        std::cerr << err << std::endl;
        return err;
    }

    std::string audio_encoder_state_path = config_.audio_encoder_path;
    dot_pos = audio_encoder_state_path.rfind(".mlxfn");
    if (dot_pos != std::string::npos) {
        audio_encoder_state_path.replace(dot_pos, 6, "_state.safetensors");
    } else {
        audio_encoder_state_path += "_state.safetensors";
    }

    if (FILE* f = std::fopen(audio_encoder_state_path.c_str(), "r")) {
        std::fclose(f);
        std::cout << "[hello_a2a] Loading audio encoder state: " << audio_encoder_state_path << std::endl;
        try {
            initial_audio_encoder_state_ = load_state_arrays(audio_encoder_state_path);
        } catch (const std::exception& e) {
            std::string err = "Failed to load audio encoder state: " + std::string(e.what());
            std::cerr << err << std::endl;
            return err;
        }
        std::cout << "[hello_a2a] Loaded " << initial_audio_encoder_state_.size() << " audio encoder state arrays." << std::endl;
    } else {
        std::cout << "[hello_a2a] No audio encoder state found at " << audio_encoder_state_path << ", assuming non-streaming (layer) mode." << std::endl;
    }

    // Initialize MusicCoCa engine for dynamic prompt generation. The live
    // style mixer uses the old engine until it's stopped; this can wait out
    // an in-flight encode, which is fine here: init() runs off the main thread.
    style_mixer_.stop();
    musiccoca_engine_ = std::make_unique<magentart::core::MLXEngine>();
    musiccoca_engine_->set_use_musiccoca_mapper(false); // Default to false for HelloA2A
    musiccoca_engine_->set_prompt_completion_callback([this](int status) {
        if (prompt_completion_cb_) {
            prompt_completion_cb_(status);
        }
    });

    const std::string& resources_dir = config_.resources_dir;
    std::cout << "[hello_a2a] Initializing MusicCoCa engine from: " << resources_dir << std::endl;
    if (!musiccoca_engine_->init_assets(resources_dir.c_str(), "musiccoca")) {
        std::cerr << "[hello_a2a] WARNING: Failed to initialize MusicCoCa engine." << std::endl;
    } else if (!musiccoca_engine_->has_musiccoca_codebooks()) {
        std::cerr << "[hello_a2a] WARNING: MusicCoCa codebooks unavailable; Live Input "
                     "Style can follow the input alone but can't blend it with a prompt."
                  << std::endl;
    }

    // Prepare conditioning
    int role_val = -1;
    if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
        role_val = target_role_.load();
    }
    style_tokens_ = std::vector<int>(num_musiccoca_, -1);
    live_input_style_tokens_ = std::vector<int>(num_musiccoca_, -1);
    last_audio_tokens_.assign(kSilentTokens.begin(), kSilentTokens.begin() + 8);
    rebuild_cond(last_audio_tokens_, role_val);

    {
        std::lock_guard<std::mutex> lock(mulan_tokens_mutex_);
        current_mulan_tokens_ = style_tokens_;
        current_preset_tokens_ = style_tokens_;
        current_mulan_model_tokens_.assign(num_musiccoca_, kNumReservedTokens - 1);
    }

    last_applied_style_resolution_ = -1;
    update_musiccoca_tokens();
    neg_arrays_ = make_neg_inputs(style_tokens_, kSilentTokens, signature_num_negative_inputs_, num_musiccoca_, cond_token_size_, role_val);

    // ─── Kernel warmup ───────────────────────────────────────────────────
    // The first executions of the compiled functions trace the graph and
    // compile Metal kernels, a one-time cost of hundreds of ms. The LM
    // absorbs this during ring priming (it steps unconditioned before the
    // engine starts), but the audio encoder's first run happens at the first
    // live mic frame — a stall right at the sync point that drains the
    // playout ring by a launch-dependent amount, settling each session at a
    // different level and therefore a different best offset. Run both
    // functions here on throwaway inputs of the exact live shapes so every
    // step after launch runs at steady-state speed. Arrays are immutable and
    // the warmup works on copies, so the session's initial state is
    // untouched.
    std::cout << "[hello_a2a] Warming up kernels..." << std::endl;
    try {
        auto warm_start = std::chrono::steady_clock::now();
        std::vector<mx::array> warm_encoder_state = initial_audio_encoder_state_;
        std::vector<float> silence(kFrameSamples * 2, 0.0f);
        mx::array mx_in = mx::array(silence.data(), {1, kFrameSamples, 2}, mx::float32);
        std::vector<mx::array> encoder_inputs;
        encoder_inputs.push_back(mx_in);
        encoder_inputs.insert(encoder_inputs.end(), warm_encoder_state.begin(), warm_encoder_state.end());

        // 1. Warm up Audio Encoder
        auto encoder_outputs = compiled_audio_encoder_(encoder_inputs);
        mx::eval(encoder_outputs);
        if (encoder_outputs.size() > 1) {
            warm_encoder_state.assign(encoder_outputs.begin() + 1, encoder_outputs.end());
        }

        // 2. Materialize shared lazy Load weight arrays ONCE uncompiled before
        //    wrapping in mx::compile. Without this, mx::compile's compile_dfs
        //    clones unevaluated Load primitives per compiled signature (and per
        //    thread-local CompileCache), duplicating the ~2.56 GB weights in RAM.
        {
            const bool pre_guided = !signature_supports_batch1_;
            const auto& pre_state = pre_guided ? initial_state_b2_ : initial_state_b1_;
            mx::array pre_cond = pre_guided
                ? make_guided_cond_input(style_tokens_, live_input_style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, role_val, mirror_obeys_role_.load())
                : make_cond_input(style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, role_val);
            auto [pre_audio, pre_tokens, pre_new_state] = run_step(
                uncompiled_fn,
                pre_cond, temperature_.load(), top_k_.load(),
                signature_has_dad_alpha_, dad_alpha_.load(),
                signature_num_float_scales_, cfg_musiccoca_.load(), cfg_audio_.load(), cfg_role_.load(),
                neg_arrays_,
                pre_guided, coarse_style_.load(), fine_style_.load(), coarse_fine_cutoff_.load(),
                false, pre_state);
            mx::eval(pre_audio);
            mx::eval(pre_tokens);
            mx::eval(pre_new_state);
        }

        compiled_fn_ = mx::compile(uncompiled_fn);

        auto warm_signature = [&](bool guided, const std::vector<mx::array>& base_state) {
            mx::array warm_cond = guided
                ? make_guided_cond_input(style_tokens_, live_input_style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, role_val, mirror_obeys_role_.load())
                : make_cond_input(style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, role_val);
            auto [audio_normal, tokens_normal, new_state_normal] = run_step(
                compiled_fn_,
                warm_cond, temperature_.load(), top_k_.load(),
                signature_has_dad_alpha_, dad_alpha_.load(),
                signature_num_float_scales_, cfg_musiccoca_.load(), cfg_audio_.load(), cfg_role_.load(),
                neg_arrays_,
                guided, coarse_style_.load(), fine_style_.load(), coarse_fine_cutoff_.load(),
                false, base_state);

            auto [audio_forced, tokens_forced, new_state_forced] = run_step(
                compiled_fn_,
                warm_cond, temperature_.load(), top_k_.load(),
                signature_has_dad_alpha_, dad_alpha_.load(),
                signature_num_float_scales_, cfg_musiccoca_.load(), cfg_audio_.load(), cfg_role_.load(),
                neg_arrays_,
                guided, coarse_style_.load(), fine_style_.load(), coarse_fine_cutoff_.load(),
                true, base_state);

            if (tokens_normal.size() > 0) {
                supports_token_output_ = true;
            }

            mx::eval(audio_normal);
            mx::eval(tokens_normal);
            mx::eval(new_state_normal);
            mx::eval(audio_forced);
            mx::eval(tokens_forced);
            mx::eval(new_state_forced);

            auto audio_f32_normal = mx::astype(audio_normal, mx::float32);
            auto audio_f32_forced = mx::astype(audio_forced, mx::float32);
            mx::eval(audio_f32_normal);
            mx::eval(audio_f32_forced);
        };

        // 3. Warm up compiled signature(s)
        if (signature_supports_batch1_) {
            warm_signature(false, initial_state_b1_);
        }
        if (signature_logit_guidance_) {
            warm_signature(true, initial_state_b2_);
        }
        if (supports_token_output_) {
            std::cout << "[hello_a2a] Model supports token output." << std::endl;
        }
        float warm_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - warm_start).count();
        std::cout << "[hello_a2a] Kernel warmup done in " << warm_ms << " ms." << std::endl;
    } catch (const std::exception& e) {
        std::string err = "MLX Exception during warmup (likely shape mismatch or unsupported options): " + std::string(e.what());
        std::cerr << err << std::endl;
        return err;
    }

    // Open input file if specified
    close_input_file();
    if (!config_.input_file_path.empty()) {
        NSURL *fileURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:config_.input_file_path.c_str()]];
        OSStatus status = ExtAudioFileOpenURL((__bridge CFURLRef)fileURL, &input_file_);
        if (status != noErr) {
            input_file_ = nullptr;
        } else {
            AudioStreamBasicDescription client = {};
            client.mSampleRate = 48000.0;
            client.mFormatID = kAudioFormatLinearPCM;
            client.mFormatFlags = static_cast<AudioFormatFlags>(kAudioFormatFlagsNativeFloatPacked) | kAudioFormatFlagIsNonInterleaved;
            client.mBitsPerChannel = 32;
            client.mChannelsPerFrame = 2;
            client.mFramesPerPacket = 1;
            client.mBytesPerFrame = sizeof(float);
            client.mBytesPerPacket = sizeof(float);
            status = ExtAudioFileSetProperty(input_file_, kExtAudioFileProperty_ClientDataFormat, sizeof(client), &client);
        }
        if (status != noErr) {
            close_input_file();
            input_file_failed_ = true;
            std::string err = "Failed to open input file (OSStatus " + std::to_string(status) + "): " + config_.input_file_path;
            std::cerr << err << std::endl;
            return err;
        }
        file_output_.store(true);
    }

    return ""; // Success
}

void HelloA2aProcessor::start() {
    if (running_.load()) return;
    if (thread_.joinable()) {
        thread_.join(); // Join old thread if it finished on its own (e.g. EOF)
    }
    running_.store(true);
    // A no-op if the mixer is already running on this engine: it outlives
    // stop() so Reset never waits on an in-flight encode (seconds).
    if (musiccoca_engine_) {
        style_mixer_.start(musiccoca_engine_.get(), {&live_input_style_source_});
    }
    thread_ = std::thread([this]() {
        run_inference();
    });
}

void HelloA2aProcessor::start_and_prime(int timeout_ms) {
    // Priming only makes sense on a stopped processor: start() below no-ops if
    // the loop is already running, so on a live-but-paused instance this would
    // just unpause it, let it play out loud for up to timeout_ms, and pause it
    // again. Both callers stop() first; refuse rather than make noise.
    if (running_.load()) {
        std::cerr << "[hello_a2a] WARNING: start_and_prime() called on a running "
                     "processor; ignoring. Call stop() first." << std::endl;
        return;
    }

    // The inference loop no-ops while paused, so priming would spin forever if
    // a caller (e.g. resetModel restoring a paused transport) had already set
    // the flag. Drive it unpaused here and hand back a paused processor below.
    paused_.store(false);
    priming_.store(true);
    start();

    std::cout << "[hello_a2a] Priming ring buffers..." << std::endl;
    // kFrameSamples = 1920
    auto prime_start = std::chrono::steady_clock::now();
    while (ring_L_.available() + 1920 <= (size_t)config_.virtual_capacity) {
        if (!running_.load()) break;
        if (std::chrono::steady_clock::now() - prime_start >
            std::chrono::milliseconds(timeout_ms)) {
            std::cerr << "[hello_a2a] WARNING: Ring priming timed out after "
                      << timeout_ms << " ms (level=" << ring_L_.available()
                      << "/" << config_.virtual_capacity
                      << " samples). Latency calibration may read a short "
                      << "output queue." << std::endl;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Force pause after priming so it starts paused
    paused_.store(true);
    priming_.store(false);
}

void HelloA2aProcessor::stop() {
    running_.store(false);
    if (thread_.joinable()) {
        thread_.join();
    }

    // Clean up capture to prevent memory growth if started/stopped multiple times
    {
        std::lock_guard<std::mutex> lock(export_mutex_);
        export_blocks_in_L_.clear();
        export_blocks_in_R_.clear();
        export_blocks_out_L_.clear();
        export_blocks_out_R_.clear();
        export_count_ = 0;
        all_encoded_tokens_.clear();
    }
}

void HelloA2aProcessor::append_export(const float* in_L, const float* in_R, const float* out_L, const float* out_R) {
    std::lock_guard<std::mutex> lock(export_mutex_);
    size_t offset = export_count_ % kExportBlockSamples;
    if (offset == 0) {
        auto recycle = [](std::deque<std::unique_ptr<std::vector<float>>>& dq, size_t cap, size_t block_size) {
            if (dq.size() < cap) {
                dq.push_back(std::make_unique<std::vector<float>>(block_size));
            } else {
                auto block = std::move(dq.front());
                dq.pop_front();
                dq.push_back(std::move(block));
            }
        };
        bool at_cap = export_blocks_in_L_.size() >= kMaxExportBlocks;
        recycle(export_blocks_in_L_, kMaxExportBlocks, kExportBlockSamples);
        recycle(export_blocks_in_R_, kMaxExportBlocks, kExportBlockSamples);
        recycle(export_blocks_out_L_, kMaxExportBlocks, kExportBlockSamples);
        recycle(export_blocks_out_R_, kMaxExportBlocks, kExportBlockSamples);
        if (at_cap) {
            size_t tokens_to_drop = (kExportBlockSamples / kFrameSamples) * 8;
            if (all_encoded_tokens_.size() >= tokens_to_drop) {
                all_encoded_tokens_.erase(all_encoded_tokens_.begin(), all_encoded_tokens_.begin() + tokens_to_drop);
            }
        }
    }
    std::memcpy(export_blocks_in_L_.back()->data() + offset, in_L, kFrameSamples * sizeof(float));
    std::memcpy(export_blocks_in_R_.back()->data() + offset, in_R, kFrameSamples * sizeof(float));
    std::memcpy(export_blocks_out_L_.back()->data() + offset, out_L, kFrameSamples * sizeof(float));
    std::memcpy(export_blocks_out_R_.back()->data() + offset, out_R, kFrameSamples * sizeof(float));
    export_count_ += kFrameSamples;
}

size_t HelloA2aProcessor::export_snapshot(std::vector<const float*>& blocks_in_L,
                                          std::vector<const float*>& blocks_in_R,
                                          std::vector<const float*>& blocks_out_L,
                                          std::vector<const float*>& blocks_out_R) const {
    std::lock_guard<std::mutex> lock(export_mutex_);
    if (export_blocks_in_L_.empty()) {
        return 0;
    }

    auto snapshot = [](const std::deque<std::unique_ptr<std::vector<float>>>& src,
                       std::vector<const float*>& dst) {
        dst.clear();
        dst.reserve(src.size());
        for (const auto& b : src) dst.push_back(b->data());
    };
    snapshot(export_blocks_in_L_, blocks_in_L);
    snapshot(export_blocks_in_R_, blocks_in_R);
    snapshot(export_blocks_out_L_, blocks_out_L);
    snapshot(export_blocks_out_R_, blocks_out_R);
    return export_samples_locked();
}

size_t HelloA2aProcessor::export_samples_locked() const {
    if (export_blocks_in_L_.empty()) return 0;
    size_t offset = export_count_ % kExportBlockSamples;
    return (export_blocks_in_L_.size() - 1) * kExportBlockSamples + (offset == 0 ? kExportBlockSamples : offset);
}

size_t HelloA2aProcessor::export_seconds() const {
    std::lock_guard<std::mutex> lock(export_mutex_);
    return export_samples_locked() / 48000;
}

bool HelloA2aProcessor::has_export() const {
    std::lock_guard<std::mutex> lock(export_mutex_);
    return export_samples_locked() > 0;
}

std::vector<int32_t> HelloA2aProcessor::encoded_tokens_snapshot() const {
    std::lock_guard<std::mutex> lock(export_mutex_);
    return all_encoded_tokens_;
}



void HelloA2aProcessor::set_text_prompt(const std::string& text) {
    if (text.empty()) {
        if (musiccoca_engine_) {
            musiccoca_engine_->set_audio_prompt_samples(0, "", nullptr, 0);
            musiccoca_engine_->set_musiccoca_tokens_masked();
        }
        set_style_tokens(std::vector<int>(num_musiccoca_, -1));
        return;
    }
    if (musiccoca_engine_) {
        musiccoca_engine_->set_audio_prompt_samples(0, "", nullptr, 0);
        musiccoca_engine_->set_text_prompt(text);
    }
}

void HelloA2aProcessor::set_audio_prompt(const std::string& filename, const float* samples, size_t count) {
    if (musiccoca_engine_) {
        musiccoca_engine_->set_audio_prompt_samples(0, filename, samples, count);
    }
}

void HelloA2aProcessor::set_use_musiccoca_mapper(bool val) {
    if (musiccoca_engine_) {
        musiccoca_engine_->set_use_musiccoca_mapper(val);
    }
}

bool HelloA2aProcessor::get_use_musiccoca_mapper() const {
    return musiccoca_engine_ ? musiccoca_engine_->get_use_musiccoca_mapper() : true;
}

int HelloA2aProcessor::get_text_encoder_status() const {
    return musiccoca_engine_ ? musiccoca_engine_->get_text_encoder_status() : 0;
}

void HelloA2aProcessor::set_prompt_completion_callback(std::function<void(int)> cb) {
    prompt_completion_cb_ = std::move(cb);
    if (musiccoca_engine_) {
        musiccoca_engine_->set_prompt_completion_callback([this](int status) {
            if (prompt_completion_cb_) {
                prompt_completion_cb_(status);
            }
        });
    }
}

void HelloA2aProcessor::set_style_tokens(const std::vector<int>& tokens) {
    if (musiccoca_engine_) {
        // Otherwise update_musiccoca_tokens() switches back to the last text
        // prompt's tokens on the next frame.
        musiccoca_engine_->set_musiccoca_tokens_masked();
    }
    std::lock_guard<std::mutex> lock(pending_style_tokens_mutex_);
    pending_style_tokens_ = tokens;
    has_pending_style_tokens_.store(true);
}

void HelloA2aProcessor::set_style_variant(int val) {
    style_variant_.store(std::clamp(val, 0, 1023));
    if (!running_.load()) {
        update_musiccoca_tokens();
    }
}

void HelloA2aProcessor::set_style_sub_variant(int val) {
    style_sub_variant_.store(std::clamp(val, 0, 1023));
    if (!running_.load()) {
        update_musiccoca_tokens();
    }
}

void HelloA2aProcessor::set_style_sub_sub_variant(int val) {
    style_sub_sub_variant_.store(std::clamp(val, 0, 1023));
    if (!running_.load()) {
        update_musiccoca_tokens();
    }
}

void HelloA2aProcessor::set_style_resolution(int val) {
    style_resolution_.store(std::clamp(val, 0, 12));
    if (!running_.load()) {
        update_musiccoca_tokens();
    }
}

void HelloA2aProcessor::rebuild_cond(const std::vector<int>& audio_tokens, int role_val) {
    last_audio_tokens_.assign(
        audio_tokens.begin(),
        audio_tokens.begin() + std::min<size_t>(8, audio_tokens.size()));
    if (active_logit_guidance_mode_) {
        cond_ = std::make_unique<mx::array>(make_guided_cond_input(
            style_tokens_, live_input_style_tokens_, last_audio_tokens_,
            num_musiccoca_, cond_token_size_, role_val,
            mirror_obeys_role_.load()));
    } else {
        cond_ = std::make_unique<mx::array>(make_cond_input(
            style_tokens_, last_audio_tokens_,
            num_musiccoca_, cond_token_size_, role_val));
    }
}

void HelloA2aProcessor::update_musiccoca_tokens() {
    bool base_changed = false;
    if (has_pending_style_tokens_.load()) {
        std::lock_guard<std::mutex> lock(pending_style_tokens_mutex_);
        if (has_pending_style_tokens_.load()) {
            base_style_tokens_ = pending_style_tokens_;
            has_pending_style_tokens_.store(false);
            base_changed = true;
        }
    } else if (musiccoca_engine_) {
        int status = musiccoca_engine_->get_text_encoder_status();
        if (status == 2) { // Success
            auto eng_tokens = musiccoca_engine_->get_musiccoca_tokens();
            if (!eng_tokens.empty() && eng_tokens != base_style_tokens_) {
                if (eng_tokens[0] >= 0 || base_style_tokens_.empty()) {
                    base_style_tokens_ = eng_tokens;
                    base_changed = true;
                }
            }
        }
    }

    int current_variant = std::clamp(style_variant_.load(), 0, 1023);
    int current_sub_variant = std::clamp(style_sub_variant_.load(), 0, 1023);
    int current_sub_sub_variant = std::clamp(style_sub_sub_variant_.load(), 0, 1023);
    int current_resolution = std::clamp(style_resolution_.load(), 0, 12);
    float live_weight = std::clamp(live_input_style_.load(), 0.0f, 1.0f);
    uint64_t mix_generation = style_mixer_.generation();

    if (!base_changed &&
        current_variant == last_applied_variant_ &&
        current_sub_variant == last_applied_sub_variant_ &&
        current_sub_sub_variant == last_applied_sub_sub_variant_ &&
        current_resolution == last_applied_style_resolution_ &&
        live_weight == last_applied_live_weight_ &&
        ((!signature_logit_guidance_ && live_weight == 0.0f) ||
         mix_generation == last_applied_mix_generation_)) {
        return;
    }

    // A resolution value of N means that the first N MusicCoCa tokens are unmasked,
    // and the remaining (12 - N) tokens are masked.
    // Suppose the MusicCoCa tokens are T0, T1, T2, ..., T11.
    // The Variant value should be added to T1 and all following positions.
    // The Sub-variant value should be added to T2 and all following positions.
    // The Sub-sub-variant value should be added to T3 and all following positions.
    // These contributions stack:
    // T0: base T0
    // T1: T1 + Variant
    // T2: T2 + Variant + SubVariant
    // T3..T11: Ti + Variant + SubVariant + SubSubVariant
    // All modulo 1024.
    // With no prompt yet (base empty) every token stays masked; live style
    // can still fill them in below.
    std::vector<int> tweaked(num_musiccoca_, -1);
    // What a preset stores: every token, with the variant and sub-variant
    // offsets but not the sub-sub-variant's. The sub-sub-variant
    // auto-increments in the background, shifting T3..T11 every few seconds;
    // it's drift, not part of the prompt.
    std::vector<int> preset_tokens(num_musiccoca_, -1);
    for (int i = 0; i < num_musiccoca_; ++i) {
        if (i < (int)base_style_tokens_.size() && base_style_tokens_[i] >= 0) {
            int offset = 0;
            if (i >= 1) offset += current_variant;
            if (i >= 2) offset += current_sub_variant;
            preset_tokens[i] = ((base_style_tokens_[i] + offset) % 1024 + 1024) % 1024;
            if (i >= 3) offset += current_sub_sub_variant;
            tweaked[i] = ((base_style_tokens_[i] + offset) % 1024 + 1024) % 1024;
        }
    }

    if (live_weight != last_requested_live_weight_ ||
        (live_weight > 0.0f && tweaked != last_requested_prompt_)) {
        style_mixer_.set_inputs(tweaked, {live_weight});
        last_requested_prompt_ = tweaked;
        last_requested_live_weight_ = live_weight;
    }

    std::vector<int> mixed = tweaked;
    if (live_weight > 0.0f) {
        std::vector<int> blended;
        if (style_mixer_.get_result(tweaked, blended) && (int)blended.size() == num_musiccoca_) {
            mixed = std::move(blended);
        }
    }

    // Resolution masks the blend rather than the prompt, so it keeps meaning
    // "how much style detail reaches the model".
    std::vector<int> tokens_to_use(num_musiccoca_, -1);
    for (int i = 0; i < current_resolution && i < num_musiccoca_; ++i) {
        tokens_to_use[i] = mixed[i];
    }

    // Update Condition #2's pure live input style tokens (masked for the first
    // 8 s until the first live input embedding has been encoded and quantized),
    // masked to the same style resolution as Condition #1.
    bool live_input_tokens_changed = false;
    if (signature_logit_guidance_) {
        std::vector<int> pure_live(num_musiccoca_, -1);
        std::vector<int> fetched;
        if (style_mixer_.get_live_input_tokens(fetched) && (int)fetched.size() == num_musiccoca_) {
            for (int i = 0; i < current_resolution && i < num_musiccoca_; ++i) {
                pure_live[i] = fetched[i];
            }
        }
        if (pure_live != live_input_style_tokens_) {
            live_input_style_tokens_ = std::move(pure_live);
            live_input_tokens_changed = true;
        }
    }

    if (tokens_to_use != style_tokens_ || live_input_tokens_changed) {
        if (tokens_to_use != style_tokens_) {
            style_tokens_ = tokens_to_use;
            std::cout << "[hello_a2a] Applied new MusicCoCa tokens (res=" << current_resolution
                      << ", variant=" << current_variant
                      << ", sub_variant=" << current_sub_variant
                      << ", sub_sub_variant=" << current_sub_sub_variant
                      << ", live_input_style=" << live_weight << "): ";
            for (int t : style_tokens_) {
                std::cout << t << " ";
            }
            std::cout << std::endl;
        }

        int role_val = -1;
        if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
            role_val = target_role_.load();
        }
        if (cond_) {
            rebuild_cond(last_audio_tokens_, role_val);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mulan_tokens_mutex_);
        current_mulan_tokens_ = style_tokens_;
        current_preset_tokens_ = preset_tokens;
        current_mulan_model_tokens_.resize(num_musiccoca_);
        for (size_t i = 0; i < (size_t)num_musiccoca_; ++i) {
            current_mulan_model_tokens_[i] = (style_tokens_[i] < 0) ? (kNumReservedTokens - 1) : (style_tokens_[i] + kNumReservedTokens);
        }
    }

    last_applied_variant_ = current_variant;
    last_applied_sub_variant_ = current_sub_variant;
    last_applied_sub_sub_variant_ = current_sub_sub_variant;
    last_applied_style_resolution_ = current_resolution;
    last_applied_live_weight_ = live_weight;
    last_applied_mix_generation_ = mix_generation;
}

void HelloA2aProcessor::get_current_mulan_tokens(std::vector<int>& tokens, std::vector<int>& model_tokens) const {
    std::lock_guard<std::mutex> lock(mulan_tokens_mutex_);
    tokens = current_mulan_tokens_;
    model_tokens = current_mulan_model_tokens_;
}

std::vector<int> HelloA2aProcessor::get_preset_tokens() const {
    std::lock_guard<std::mutex> lock(mulan_tokens_mutex_);
    return current_preset_tokens_;
}

void HelloA2aProcessor::run_inference() {
    mx::set_default_stream(gpu_stream_);
    mx::set_default_stream(cpu_stream_);
    if (input_file_) {
        ExtAudioFileSeek(input_file_, 0);
    }

    bool state_is_guided = can_switch_batch_mode()
        ? logit_guidance_enabled_.load()
        : signature_logit_guidance_;
    active_logit_guidance_mode_ = state_is_guided;
    std::vector<mx::array> state = state_is_guided ? initial_state_b2_ : initial_state_b1_;

    // Pre-populate this inference thread's thread-local CompileCache for the
    // alternate signature (unified batch=1+2 models) so toggling Classic Mirror
    // <-> Coarse/Fine Style live mid-stream has zero graph-tracing stall.
    if (can_switch_batch_mode()) {
        int warm_role_val = -1;
        if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
            warm_role_val = target_role_.load();
        }
        const bool alt_guided = !state_is_guided;
        const auto& alt_state = alt_guided ? initial_state_b2_ : initial_state_b1_;
        mx::array alt_cond = alt_guided
            ? make_guided_cond_input(style_tokens_, live_input_style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, warm_role_val, mirror_obeys_role_.load())
            : make_cond_input(style_tokens_, last_audio_tokens_, num_musiccoca_, cond_token_size_, warm_role_val);
        auto [alt_audio, alt_tokens, alt_new_state] = run_step(
            compiled_fn_,
            alt_cond, temperature_.load(), top_k_.load(),
            signature_has_dad_alpha_, dad_alpha_.load(),
            signature_num_float_scales_, cfg_musiccoca_.load(), cfg_audio_.load(), cfg_role_.load(),
            neg_arrays_,
            alt_guided, coarse_style_.load(), fine_style_.load(), coarse_fine_cutoff_.load(),
            false, alt_state);
        mx::eval(alt_audio);
        mx::eval(alt_tokens);
        mx::eval(alt_new_state);
    }

    std::vector<mx::array> audio_encoder_state = initial_audio_encoder_state_;
    size_t delay_buf_size = 524288; // Power of 2 (~10.92 s at 48 kHz)
    std::vector<float> delay_buf_L(delay_buf_size, 0.0f);
    std::vector<float> delay_buf_R(delay_buf_size, 0.0f);

    size_t delay_write_pos = 0;
    manual_delay_module_.reset();
    bool was_manual_delay_local = manual_delay_mode_.load();
    int last_manual_delay_frames_local = manual_delay_frames_.load();

    size_t token_delay_buf_size = 64; // Power of 2
    std::vector<std::vector<int32_t>> token_delay_buf(token_delay_buf_size, std::vector<int32_t>(kSilentTokens.begin(), kSilentTokens.end()));
    size_t token_delay_write_pos = 0;
    
    std::vector<float> file_mono_mix(kFrameSamples, 0.0f);
    std::vector<float> file_L(kFrameSamples, 0.0f);
    std::vector<float> file_R(kFrameSamples, 0.0f);
    std::vector<uint8_t> file_abl_storage(offsetof(AudioBufferList, mBuffers) + 2 * sizeof(AudioBuffer));
    AudioBufferList *file_abl = reinterpret_cast<AudioBufferList*>(file_abl_storage.data());
    // Fills file_L/file_R with one frame, wrapping to the start at end of
    // file. Returns the frames read (fewer than kFrameSamples only for an
    // empty file), or -1 on error.
    auto read_file_frame = [&]() -> int {
        UInt32 filled = 0;
        bool wrapped = false;
        while (filled < kFrameSamples) {
            UInt32 remaining = kFrameSamples - filled;
            file_abl->mNumberBuffers = 2;
            file_abl->mBuffers[0] = {1, static_cast<UInt32>(remaining * sizeof(float)), file_L.data() + filled};
            file_abl->mBuffers[1] = {1, static_cast<UInt32>(remaining * sizeof(float)), file_R.data() + filled};
            UInt32 frames = remaining;
            OSStatus status = ExtAudioFileRead(input_file_, &frames, file_abl);
            if (status != noErr) {
                std::cerr << "Error reading file (OSStatus " << status << ")" << std::endl;
                return -1;
            }
            if (frames == 0) {
                if (wrapped) break;
                ExtAudioFileSeek(input_file_, 0);
                wrapped = true;
                continue;
            }
            wrapped = false;
            filled += frames;
        }
        return static_cast<int>(filled);
    };
    
    int file_frame_count = 0;

    // False until the first mic frame is consumed. Before that, the loop
    // keeps generating with the silent preset so the playout ring can prime
    // (the engine — and therefore the mic — only starts once it has).
    bool mic_synced = false;
    bool was_paused_local = true;
    // Throttle for the pipeline-invariant self check further down the loop.
    int frames_since_invariant_check = 0;
    const bool log_step_stats = std::getenv("MRT_LOG_STEP_STATS") != nullptr;
    std::vector<float> step_frame_ms;
    std::vector<float> step_busy_ms;

    while (running_.load()) {
        if (paused_.load()) {
            update_musiccoca_tokens();
            was_paused_local = true;
            // Keep model running to avoid being downgraded by macOS
            auto dummy = mx::array({0.0f}) + mx::array({0.0f});
            mx::eval(dummy);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        bool current_manual_delay = manual_delay_mode_.load();
        int current_manual_delay_frames = manual_delay_frames_.load();

        if (was_paused_local) {
            was_paused_local = false;
            if (is_delay_model()) {
                delay_model_mute_countdown_frames_.store(100); // 100 frames = 4.0s mute on stream start
            }
            if (current_manual_delay) {
                manual_delay_module_.reset();
                std::fill(delay_buf_L.begin(), delay_buf_L.end(), 0.0f);
                std::fill(delay_buf_R.begin(), delay_buf_R.end(), 0.0f);
            }
        }

        if (current_manual_delay != was_manual_delay_local ||
            (current_manual_delay && current_manual_delay_frames != last_manual_delay_frames_local)) {
            manual_delay_module_.reset();
            std::fill(delay_buf_L.begin(), delay_buf_L.end(), 0.0f);
            std::fill(delay_buf_R.begin(), delay_buf_R.end(), 0.0f);
            was_manual_delay_local = current_manual_delay;
            last_manual_delay_frames_local = current_manual_delay_frames;
        }

        @autoreleasepool {
        auto iter_start = std::chrono::steady_clock::now();
        float wait_ms = 0.0f;

        update_musiccoca_tokens();

        // Prevent ring buffer overflow (back-pressure)
        {
            auto w0 = std::chrono::steady_clock::now();
            while (ring_L_.free_space() < kFrameSamples && running_.load()) {
                // Stopping pauses audio output, so the ring stops draining and
                // the thread waits here instead of reaching the paused branch.
                if (paused_.load()) update_musiccoca_tokens();
                auto dummy = mx::array({0.0f}) + mx::array({0.0f});
                mx::eval(dummy);
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            wait_ms += std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - w0).count();
        }
        if (!running_.load()) {
            break;
        }
        // Decided here, not at append time: priming ends as soon as this
        // step's output reaches the ring, before the step records.
        const bool record_export = config_.record_export && !priming_.load();

        // Process audio input (File or Microphone)
        bool encoded_audio = false;
        float raw_in_peak_L = 0.0f;
        float raw_in_peak_R = 0.0f;
        float model_in_peak_L = 0.0f;
        float model_in_peak_R = 0.0f;

        std::vector<float> mic_interleaved(kFrameSamples * 2);
        std::vector<float> mic_L(kFrameSamples, 0.0f);
        std::vector<float> mic_R(kFrameSamples, 0.0f);
        bool has_input = false;

        if (input_file_) {
            int frames_read = read_file_frame();
            if (frames_read < 0) {
                running_.store(false);
                break;
            }
            if (frames_read < kFrameSamples) {
                std::cout << "[hello_a2a] Audio file is empty." << std::endl;
                running_.store(false);
                break;
            }

            mic_L = file_L;
            mic_R = file_R;
            has_input = true;
            file_frame_count++;
        } else {
            // The stereo mic rings are written L-then-R by the input
            // callback; gate on the lesser of the two so a mid-write check
            // can't split a frame across channels.
            auto mic_avail = [&]() {
                return std::min(ring_mic_L_.available(), ring_mic_R_.available());
            };
            // Trim stale queued input, keeping one frame to read now plus
            // enough backlog to refill the playout ring to its primed level.
            // The kept frames drain into the ring through the normal
            // catch-up, so after recovery the queues — and therefore the
            // tuned offset — return to their pre-episode state. Dropping
            // everything would leave the playout ring wherever the episode
            // drained it, settling on a different sync point than tuned.
            // Returns the number of samples dropped (0 = everything queued
            // was recovery fuel; nothing was lost).
            auto trim_backlog = [&](size_t avail) -> size_t {
                size_t pin = ring_L_.get_virtual_capacity() - kFrameSamples;
                size_t out_level = ring_L_.available();
                size_t refill = (pin > out_level) ? (pin - out_level) : 0;
                size_t keep = kFrameSamples + refill;
                if (avail <= keep) {
                    return 0;
                }
                std::vector<float> scratch(avail - keep);
                ring_mic_L_.read(scratch.data(), scratch.size());
                ring_mic_R_.read(scratch.data(), scratch.size());
                return scratch.size();
            };

            if (!mic_synced) {
                // Startup: no input yet (engine may not even be running).
                // Keep stepping unconditioned so the playout ring primes. At
                // the first real frame, trim the startup backlog — keeping
                // whatever fuel is needed to top the playout ring back up if
                // warmup drained it — so the session settles at the primed
                // level with fresh input.
                size_t avail = mic_avail();
                if (avail >= (size_t)kFrameSamples) {
                    trim_backlog(avail);
                    mic_synced = true;
                }
            } else {
                // Never step the model on a stale conditioning token: wait
                // for the next frame. The playout ring holds far more than
                // the ≤40 ms a healthy wait can take. Bounded so a vanished
                // input device degrades to unconditioned generation instead
                // of hanging the stream.
                auto wait_start = std::chrono::steady_clock::now();
                bool timed_out = false;
                while (running_.load() && mic_avail() < (size_t)kFrameSamples) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    if (std::chrono::steady_clock::now() - wait_start >
                        std::chrono::milliseconds(60)) {
                        timed_out = true;
                        break;
                    }
                }
                if (!running_.load()) {
                    break;
                }
                wait_ms += std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - wait_start).count();
                if (timed_out) {
                    metrics_.stale_steps.fetch_add(1);
                    metrics_.mic_backlog_ms = 0.0f;
                    mic_synced = false; // re-enter via the startup path (drop-to-freshest)
                } else {
                    // Overflow protection: sustained overload or clock drift
                    // queued up multiple extra frames. Trim to the recovery
                    // budget — the model hears a small splice, and because
                    // the trim keeps the playout-refill fuel, the queues
                    // return to their tuned state once the loop catches up.
                    // Backlog that is pure recovery fuel is never dropped
                    // (the trim no-ops). Threshold is 3 frames because
                    // sub-frame backlog after an exec hiccup self-heals: the
                    // loop runs at exec speed (< 40 ms) while backlog
                    // exists, consuming it at (40 − exec) ms per step.
                    size_t avail = mic_avail();
                    if (avail >= 3 * (size_t)kFrameSamples) {
                        if (trim_backlog(avail) > 0) {
                            metrics_.resync_events.fetch_add(1);
                        }
                    }
                }
            }

            if (mic_synced) {
                // Staleness of the frame about to be encoded. With the gate
                // above this should now sit near zero every session.
                size_t avail = mic_avail();
                metrics_.mic_backlog_ms = (avail > (size_t)kFrameSamples)
                    ? (avail - kFrameSamples) / 48.0f : 0.0f;

                ring_mic_L_.read(mic_L.data(), kFrameSamples);
                ring_mic_R_.read(mic_R.data(), kFrameSamples);
                has_input = true;
            }
        }

        if (has_input) {
            // Shared by file and mic input. The file monitor mix comes after
            // gain so it plays what the model hears.
            float gain = std::pow(10.0f, input_gain_db_.load() / 20.0f);
            for (int s = 0; s < kFrameSamples; ++s) {
                mic_L[s] = std::clamp(mic_L[s] * gain, -1.0f, 1.0f);
                mic_R[s] = std::clamp(mic_R[s] * gain, -1.0f, 1.0f);
                raw_in_peak_L = std::max(raw_in_peak_L, std::abs(mic_L[s]));
                raw_in_peak_R = std::max(raw_in_peak_R, std::abs(mic_R[s]));
                if (input_file_) file_mono_mix[s] = (mic_L[s] + mic_R[s]) * 0.5f;
            }

            bool token_loopback_capable = config_.loopback_tokens && supports_token_output_;
            
            if (loopback_.load() && !token_loopback_capable) {
                // Feed the model its own output instead of the mic. The
                // frame generated kContentLeadFrames steps ago carries
                // the content the encoder expects at this step (same
                // alignment as the export path). The mic was still read
                // and drained above, so pacing, queues, and the tuned
                // offset are identical in both modes: the switch swaps
                // what the encoder hears, nothing else.
                size_t loop_pos =
                    (delay_write_pos - (size_t)kContentLeadFrames * kFrameSamples + delay_buf_size) &
                    (delay_buf_size - 1);
                float model_gain = loopback_model_gain_.load();
                float input_gain = loopback_input_gain_.load();
                for (int s = 0; s < kFrameSamples; ++s) {
                    size_t pos = (loop_pos + s) & (delay_buf_size - 1);
                    float loop_L = delay_buf_L[pos];
                    float loop_R = delay_buf_R[pos];

                    float in_L = model_gain * loop_L + input_gain * mic_L[s];
                    float in_R = model_gain * loop_R + input_gain * mic_R[s];

                    mic_interleaved[2 * s] = in_L;
                    mic_interleaved[2 * s + 1] = in_R;

                    float val_L = std::abs(in_L);
                    float val_R = std::abs(in_R);
                    if (val_L > model_in_peak_L) model_in_peak_L = val_L;
                    if (val_R > model_in_peak_R) model_in_peak_R = val_R;
                }
            } else {
                for (int s = 0; s < kFrameSamples; ++s) {
                    mic_interleaved[2 * s] = mic_L[s];
                    mic_interleaved[2 * s + 1] = mic_R[s];
                }
                model_in_peak_L = raw_in_peak_L;
                model_in_peak_R = raw_in_peak_R;
            }
        }

        // Thinking time starts here: waits above are queue time, not exec.
        auto t0 = std::chrono::steady_clock::now();

        bool current_force_silence = force_silence_.load();
        std::vector<float> step_out_L(kFrameSamples, 0.0f);
        std::vector<float> step_out_R(kFrameSamples, 0.0f);

        if (current_manual_delay) {
            // Keep Metal GPU warm so switching back to the neural model never hits a cold-start stall.
            auto dummy = mx::array({0.0f}) + mx::array({0.0f});
            mx::eval(dummy);

            manual_delay_module_.process_frame(
                has_input ? mic_L.data() : nullptr,
                has_input ? mic_R.data() : nullptr,
                step_out_L.data(),
                step_out_R.data(),
                current_manual_delay_frames,
                kContentLeadFrames,
                has_input,
                current_force_silence
            );
        } else {
            // Seamless live switching between batch=1 and batch=2 on unified
            // models: expand/contract the Depthformer state tensors in place
            // before rebuilding conditioning and stepping.
            const bool want_guided = can_switch_batch_mode()
                ? logit_guidance_enabled_.load()
                : signature_logit_guidance_;
            if (want_guided != state_is_guided) {
                auto sw_start = std::chrono::steady_clock::now();
                state = want_guided
                    ? expand_state_to_b2(state, logit_guidance_batch_state_indices_)
                    : contract_state_to_b1(state, logit_guidance_batch_state_indices_);
                mx::eval(state);
                state_is_guided = want_guided;
                active_logit_guidance_mode_ = state_is_guided;
                float sw_ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - sw_start).count();
                std::cout << "[hello_a2a] Switched live to "
                          << (state_is_guided ? "batch=2 (CFG-style logit guidance)" : "batch=1 (standard)")
                          << " in " << sw_ms << " ms." << std::endl;
            }

            mx::array deferred_audio_tokens = mx::zeros({0}, mx::int32);
            bool use_token_loopback = loopback_.load() && config_.loopback_tokens && supports_token_output_;

            // Gate token loopback on input availability (mic/file) to maintain real-time pacing
            if (use_token_loopback && (has_input || input_file_)) {
                // Read tokens from delay buffer
                size_t token_pos = (token_delay_write_pos - (size_t)kTokenContentLeadFrames + token_delay_buf_size) & (token_delay_buf_size - 1);
                const auto& delayed_tokens = token_delay_buf[token_pos];

                int role_val = -1;
                if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
                    role_val = target_role_.load();
                }
                std::vector<int> current_audio_tokens(delayed_tokens.begin(), delayed_tokens.begin() + 8);
                rebuild_cond(current_audio_tokens, role_val);

                if (signature_num_negative_inputs_ > 0) {
                    neg_arrays_ = make_neg_inputs(style_tokens_, current_audio_tokens, signature_num_negative_inputs_, num_musiccoca_, cond_token_size_, role_val);
                }
                encoded_audio = true;
                
                // Collect tokens for export log
                if (config_.record_export) {
                    std::lock_guard<std::mutex> lock(export_mutex_);
                    all_encoded_tokens_.insert(all_encoded_tokens_.end(), delayed_tokens.begin(), delayed_tokens.begin() + 8);
                }
            } else if (has_input) {
                mx::array mx_mic = mx::array(mic_interleaved.data(), {1, kFrameSamples, 2}, mx::float32);
                
                std::vector<mx::array> encoder_inputs;
                encoder_inputs.push_back(mx_mic);
                encoder_inputs.insert(encoder_inputs.end(), audio_encoder_state.begin(), audio_encoder_state.end());
                
                auto encoder_outputs = compiled_audio_encoder_(encoder_inputs);
                auto audio_tokens = encoder_outputs[0];
                
                // Flatten and slice to first 8 tokens to match conditioning size
                mx::array audio_tokens_8 = mx::slice(mx::reshape(audio_tokens, {-1}), {0}, {8});
                audio_tokens_8 = mx::astype(audio_tokens_8, mx::int32);
                deferred_audio_tokens = audio_tokens_8; // Keep reference for later logging
                
                if (encoder_outputs.size() > 1) {
                    audio_encoder_state.assign(encoder_outputs.begin() + 1, encoder_outputs.end());
                    // Deferred eval to end of loop
                }
                
                mx::eval(audio_tokens_8);
                const int32_t* token_ptr = audio_tokens_8.data<int32_t>();
                std::vector<int> current_audio_tokens(token_ptr, token_ptr + 8);

                int role_val = -1;
                if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
                    role_val = target_role_.load();
                }

                rebuild_cond(current_audio_tokens, role_val);

                if (signature_num_negative_inputs_ > 0) {
                    neg_arrays_ = make_neg_inputs(style_tokens_, current_audio_tokens, signature_num_negative_inputs_, num_musiccoca_, cond_token_size_, role_val);
                }
                encoded_audio = true;
            } else {
                int role_val = -1;
                if (config_.role_conditioning && (cond_token_size_ > num_musiccoca_ + 8)) {
                    role_val = target_role_.load();
                }
                rebuild_cond(kSilentTokens, role_val);
                if (signature_num_negative_inputs_ > 0) {
                    neg_arrays_ = make_neg_inputs(style_tokens_, kSilentTokens, signature_num_negative_inputs_, num_musiccoca_, cond_token_size_, role_val);
                }
            }

            auto [audio, tokens, new_state] = run_step(
                compiled_fn_,
                *cond_, temperature_.load(), top_k_.load(),
                signature_has_dad_alpha_, dad_alpha_.load(),
                signature_num_float_scales_, cfg_musiccoca_.load(), cfg_audio_.load(), cfg_role_.load(),
                neg_arrays_,
                state_is_guided, coarse_style_.load(), fine_style_.load(), coarse_fine_cutoff_.load(),
                current_force_silence,
                state
            );
            
            // Combined evaluation and deferred logging
            bool is_int16 = (audio.dtype() == mx::int16);
            auto audio_f32 = mx::astype(audio, mx::float32);
            
            std::vector<mx::array> to_eval = {audio_f32, tokens};
            if (!use_token_loopback && has_input) {
                to_eval.push_back(deferred_audio_tokens);
                to_eval.insert(to_eval.end(), audio_encoder_state.begin(), audio_encoder_state.end());
            }
            to_eval.insert(to_eval.end(), new_state.begin(), new_state.end());
            mx::eval(to_eval);

            // Deferred logging of audio tokens
            if (config_.record_export && !use_token_loopback && has_input) {
                const int32_t* token_ptr = deferred_audio_tokens.data<int32_t>();
                std::lock_guard<std::mutex> lock(export_mutex_);
                all_encoded_tokens_.insert(all_encoded_tokens_.end(), token_ptr, token_ptr + 8);
            }

            const float* ptr = audio_f32.data<float>();
            float scale = is_int16 ? (1.0f / 32768.0f) : 1.0f;
            for (int s = 0; s < kFrameSamples; ++s) {
                step_out_L[s] = ptr[s] * scale;
                step_out_R[s] = ptr[kFrameSamples + s] * scale;
            }

            // Store tokens in delay buffer
            if (supports_token_output_) {
                const int32_t* token_ptr = tokens.data<int32_t>();
                std::vector<int32_t> current_tokens(8, 0);
                if (tokens.size() >= 8) {
                    for (int i = 0; i < 8; ++i) {
                        current_tokens[i] = token_ptr[i];
                    }
                }
                token_delay_buf[token_delay_write_pos] = current_tokens;
                token_delay_write_pos = (token_delay_write_pos + 1) & (token_delay_buf_size - 1);
            }

            state = std::move(new_state);
        }

        auto t1 = std::chrono::steady_clock::now();
        float frame_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        metrics_.frame_ms = frame_ms;

        int delay_samples = (int)(io_offset_frames_.load() * kFrameSamples);
        size_t delay_read_pos = (delay_write_pos - delay_samples + delay_buf_size) & (delay_buf_size - 1);

        for (int s = 0; s < kFrameSamples; ++s) {
            size_t pos = (delay_write_pos + s) & (delay_buf_size - 1);
            delay_buf_L[pos] = step_out_L[s];
            delay_buf_R[pos] = step_out_R[s];
        }

        std::vector<float> delayed_L(kFrameSamples);
        std::vector<float> delayed_R(kFrameSamples);

        for (int s = 0; s < kFrameSamples; ++s) {
            size_t pos = (delay_read_pos + s) & (delay_buf_size - 1);
            delayed_L[s] = delay_buf_L[pos];
            delayed_R[s] = delay_buf_R[pos];
        }

        // Content-aligned output (kContentLeadFrames back), matching the
        // input consumed this step for both UI waveform visualization and
        // audio export. Unlike delayed_L/R (which uses io_offset_frames_ to
        // pre-compensate downstream playout ring + hardware I/O latency),
        // this stays sample-aligned with mic_L/R in step time.
        size_t export_read_pos =
            (delay_write_pos - (size_t)kContentLeadFrames * kFrameSamples + delay_buf_size) &
            (delay_buf_size - 1);
        std::vector<float> out_L(kFrameSamples);
        std::vector<float> out_R(kFrameSamples);
        for (int s = 0; s < kFrameSamples; ++s) {
            size_t pos = (export_read_pos + s) & (delay_buf_size - 1);
            out_L[s] = delay_buf_L[pos];
            out_R[s] = delay_buf_R[pos];
        }

        float wave_in[2 * kWaveformBins] = {};
        float wave_out[2 * kWaveformBins] = {};
        constexpr int kBinSamples = kFrameSamples / kWaveformBins;
        for (int b = 0; b < kWaveformBins; ++b) {
            for (int s = b * kBinSamples; s < (b + 1) * kBinSamples; ++s) {
                wave_in[b] = std::max(wave_in[b], std::abs(mic_interleaved[2 * s]));
                wave_in[kWaveformBins + b] = std::max(wave_in[kWaveformBins + b], std::abs(mic_interleaved[2 * s + 1]));
                wave_out[b] = std::max(wave_out[b], std::abs(out_L[s]));
                wave_out[kWaveformBins + b] = std::max(wave_out[kWaveformBins + b], std::abs(out_R[s]));
            }
        }

        float out_peak_L = 0.0f;
        float out_peak_R = 0.0f;
        for (int s = 0; s < kFrameSamples; ++s) {
            out_peak_L = std::max(out_peak_L, std::abs(out_L[s]));
            out_peak_R = std::max(out_peak_R, std::abs(out_R[s]));
        }

        // Output gain is applied later, at the speakers (HelloA2aAudioIO).
        // Scaled here so the output meter and waveform show it.
        float output_gain = std::pow(10.0f, output_gain_db_.load() / 20.0f);
        out_peak_L = std::min(out_peak_L * output_gain, 1.0f);
        out_peak_R = std::min(out_peak_R * output_gain, 1.0f);
        for (float& v : wave_out) v = std::min(v * output_gain, 1.0f);

        // Live output queue: what this chunk will wait behind before playing.
        metrics_.out_queue_ms = ring_L_.available() / 48.0f;

        // Self check on the invariant the calibrated offset is derived from.
        //
        // These three metrics decompose, without overlap, the delay from the
        // end of an input frame to the moment that frame's response starts
        // playing: mic_backlog is how much newer audio piled up behind the
        // frame just read, frame_ms is the model step, out_queue is how much
        // audio is queued ahead of what the step produced. Calibration adds a
        // constant (virtual_capacity - kFrameSamples) for that same span
        // instead of measuring it, because trim_backlog sets
        // mic_backlog + out_level to exactly that and the loop conserves the
        // sum: every millisecond the model runs ahead of real time moves a
        // millisecond of budget from the mic side to the playout side, and
        // back-pressure stops the transfer at the top. The sum can only leave
        // that value if a ring saturates — above all the playout ring hitting
        // empty, after which the tuned offset describes a pipeline that no
        // longer exists and the timing is wrong by the difference.
        //
        // Log-only and throttled; this runs on the inference thread.
        constexpr int kInvariantCheckPeriodFrames = 250;  // ~10 s at 40 ms/frame
        constexpr double kInvariantToleranceMs = 5.0;     // well under an eighth of a frame
        if (++frames_since_invariant_check >= kInvariantCheckPeriodFrames) {
            frames_since_invariant_check = 0;
            const double pin_ms =
                (double)(ring_L_.get_virtual_capacity() - kFrameSamples) / 48.0;
            const double backlog = metrics_.mic_backlog_ms.load();
            const double step = metrics_.frame_ms.load();
            const double outq = metrics_.out_queue_ms.load();
            const double measured = backlog + step + outq;
            if (std::abs(measured - pin_ms) > kInvariantToleranceMs) {
                std::cerr << "[hello_a2a] WARNING: pipeline buffering is " << measured
                          << " ms but the calibrated offset assumes " << pin_ms
                          << " ms (mic_backlog=" << backlog << ", step=" << step
                          << ", out_queue=" << outq
                          << "). Timing will be off by the difference." << std::endl;
            }
        }

        // Delay model initial 4.0s priming mute: zero out audio output so unprimed delay line is silent
        if (is_delay_model()) {
            int mute_frames = delay_model_mute_countdown_frames_.load();
            if (mute_frames > 0) {
                delay_model_mute_countdown_frames_.store(mute_frames - 1);
                std::fill(delayed_L.begin(), delayed_L.end(), 0.0f);
                std::fill(delayed_R.begin(), delayed_R.end(), 0.0f);
                out_peak_L = 0.0f;
                out_peak_R = 0.0f;
                std::fill(std::begin(wave_out), std::end(wave_out), 0.0f);
            }
        }

        if (input_file_) {
            ring_L_.write(file_mono_mix.data(), kFrameSamples);
            
            // Write mono mix of model output to R in file mode
            std::vector<float> mono_out(kFrameSamples);
            for (int s = 0; s < kFrameSamples; ++s) {
                mono_out[s] = (delayed_L[s] + delayed_R[s]) * 0.5f;
            }
            ring_R_.write(mono_out.data(), kFrameSamples);
        } else {
            ring_L_.write(delayed_L.data(), kFrameSamples);
            ring_R_.write(delayed_R.data(), kFrameSamples);
        }

        if (ui_update_cb_) {
            ui_update_cb_(raw_in_peak_L, raw_in_peak_R, model_in_peak_L, model_in_peak_R, out_peak_L, out_peak_R, frame_ms, wave_in, wave_out);
        }

        // Always collect audio for potential export
        {
            std::vector<float> in_mono(kFrameSamples, 0.0f);
            std::vector<float> in_export_L(kFrameSamples, 0.0f);
            std::vector<float> in_export_R(kFrameSamples, 0.0f);
            if (has_input) {
                if (loopback_.load() && !input_file_) {
                    for (int s = 0; s < kFrameSamples; ++s) {
                        in_mono[s] = (mic_L[s] + mic_R[s]) * 0.5f;
                        in_export_L[s] = mic_L[s];
                        in_export_R[s] = mic_R[s];
                    }
                } else {
                    for (int s = 0; s < kFrameSamples; ++s) {
                        in_mono[s] = (mic_interleaved[2 * s] + mic_interleaved[2 * s + 1]) * 0.5f;
                        in_export_L[s] = mic_interleaved[2 * s];
                        in_export_R[s] = mic_interleaved[2 * s + 1];
                    }
                }
            }

            // Record the input (as exported: the mic itself in loopback mode)
            // for Live Input Style. Frames without input (startup priming,
            // stale steps) are skipped, not recorded as zeros: a window is
            // the last 10 s of what was actually played. Always recorded,
            // whatever the knob says, so raising it takes effect at once.
            if (has_input && live_input_style_source_.push_frame(in_mono.data())) {
                style_mixer_.wake();
            }
            metrics_.live_style_age_frames.store(live_input_style_source_.age_frames());

            if (record_export) {
                append_export(in_export_L.data(), in_export_R.data(), out_L.data(), out_R.data());
            }
        }

        delay_write_pos = (delay_write_pos + kFrameSamples) & (delay_buf_size - 1);

        // Everything this iteration cost except queue waits. Above 40 ms the
        // loop is losing ground to the mic no matter what the queues do.
        metrics_.busy_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - iter_start).count() - wait_ms;

        // Optional step-time summary (MRT_LOG_STEP_STATS=1), every 250 steps.
        if (log_step_stats) {
            step_frame_ms.push_back(frame_ms);
            step_busy_ms.push_back(metrics_.busy_ms.load());
            if (step_frame_ms.size() >= 250) {
                auto summarize = [](std::vector<float> v) {
                    std::sort(v.begin(), v.end());
                    double sum = 0;
                    for (float x : v) sum += x;
                    char buf[128];
                    std::snprintf(buf, sizeof(buf), "avg %.1f p50 %.1f p95 %.1f max %.1f",
                                  sum / v.size(), v[v.size() / 2],
                                  v[(size_t)(v.size() * 0.95)], v.back());
                    return std::string(buf);
                };
                std::cout << "[hello_a2a] step stats (" << step_frame_ms.size()
                          << " steps) frame_ms: " << summarize(step_frame_ms)
                          << " | busy_ms: " << summarize(step_busy_ms) << std::endl;
                step_frame_ms.clear();
                step_busy_ms.clear();
            }
        }
        } // @autoreleasepool
    }
}

} // namespace hello_a2a
