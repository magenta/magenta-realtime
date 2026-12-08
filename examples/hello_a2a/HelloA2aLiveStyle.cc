#include "HelloA2aLiveStyle.h"

#include <magentart/mlx_engine.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <utility>

namespace hello_a2a {

namespace {

constexpr int kEmbeddingDim = magentart::core::kMusicCoCaEmbeddingDim;

float l2_norm(const float* v) {
    double sum_sq = 0.0;
    for (int i = 0; i < kEmbeddingDim; ++i) sum_sq += (double)v[i] * v[i];
    return (float)std::sqrt(sum_sq);
}

} // namespace

// ─── LiveStyleSource ────────────────────────────────────────────────────────

float LiveStyleSource::decay() {
    static const float kDecay =
        std::pow(kOldestWeight, 1.0f / (float)(kHistorySize - 1));
    return kDecay;
}

LiveStyleSource::LiveStyleSource(std::string name)
    : name_(std::move(name)),
      ring_(kWindowSamples, 0.0f),
      capture_(kEncoderSamples, 0.0f),
      pending_(kEncoderSamples, 0.0f) {}

bool LiveStyleSource::push_frame(const float* mono) {
    std::copy_n(mono, kFrameSamples, ring_.begin() + ring_pos_);
    ring_pos_ = (ring_pos_ + kFrameSamples) % kWindowSamples;
    if (frames_recorded_ < (size_t)kWindowFrames) frames_recorded_++;
    int age = age_frames_.load(std::memory_order_relaxed);
    if (age >= 0) age_frames_.store(age + 1, std::memory_order_relaxed);

    // Checked every frame, so the first window goes out as soon as there's
    // enough audio rather than at the next hop boundary.
    if (frames_recorded_ < (size_t)kMinFrames) {
        if (!gate_logged_) {
            std::cout << "[hello_a2a] Live style (" << name_ << "): waiting for "
                      << kMinFrames * kFrameSamples / kSourceRate
                      << " s of audio before the first embedding." << std::endl;
            gate_logged_ = true;
        }
        return false;
    }
    if (frames_until_capture_ > 0) {
        frames_until_capture_--;
        return false;
    }
    // The capture frame counts as the first frame of the wait.
    frames_until_capture_ = kHopFrames - 1;

    float rms = 0.0f, peak = 0.0f;
    capture(rms, peak);
    if (rms < kMinRms) {
        if (!gate_logged_) {
            std::cout << "[hello_a2a] Live style (" << name_ << "): window below RMS floor, "
                      << "keeping the style so far." << std::endl;
            gate_logged_ = true;
        }
        // Start over after silence: the next window waits for kMinFrames of
        // new audio, with the silence before it padded out rather than sent.
        frames_recorded_ = 0;
        frames_until_capture_ = 0;
        return false;
    }
    float gain = std::min(kPeakTarget / peak, kMaxGain);
    if (gain != 1.0f) {
        for (float& v : capture_) v *= gain;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::swap(capture_, pending_);
        has_pending_ = true;
    }
    age_frames_.store(0, std::memory_order_relaxed);
    gate_logged_ = false;
    return true;
}

void LiveStyleSource::capture(float& rms, float& peak) {
    // Only the newest frames_recorded_ frames are real audio for this window;
    // the rest of the 10 s (at the start, oldest first) is silence.
    const size_t recorded_samples = frames_recorded_ * kFrameSamples;
    const size_t pad = (kWindowSamples - recorded_samples) / kDecim;
    std::fill_n(capture_.begin(), pad, 0.0f);

    // Decimate 48 k → 16 k with a 3-sample box average — near-free
    // anti-aliasing (plain sample-picking folds cymbal-range energy into the
    // band and corrupts the embedding). The ring's write position is the
    // oldest sample, so the recorded part starts `recorded_samples` before
    // it. Both are multiples of the frame size and therefore of kDecim, so a
    // decimation group never straddles the wrap.
    size_t read_idx = (ring_pos_ + kWindowSamples - recorded_samples) % kWindowSamples;
    peak = 0.0f;
    double sum_sq = 0.0;
    for (size_t i = pad; i < kEncoderSamples; ++i) {
        float acc = 0.0f;
        for (int d = 0; d < kDecim; ++d) acc += ring_[read_idx + d];
        read_idx += kDecim;
        if (read_idx == kWindowSamples) read_idx = 0;
        float v = acc / (float)kDecim;
        capture_[i] = v;
        peak = std::max(peak, std::abs(v));
        sum_sq += (double)v * v;
    }
    const size_t n = kEncoderSamples - pad;
    rms = n > 0 ? (float)std::sqrt(sum_sq / (double)n) : 0.0f;
}

bool LiveStyleSource::take_window(std::vector<float>& window) {
    window.resize(kEncoderSamples);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_pending_) return false;
    // `window` was sized above, so pending_ keeps its size for the next swap.
    std::swap(window, pending_);
    has_pending_ = false;
    return true;
}

void LiveStyleSource::set_embedding(const float* embedding) {
    float norm = l2_norm(embedding);
    if (!(norm > 0.0f)) return;
    std::vector<float> normalized(embedding, embedding + kEmbeddingDim);
    for (float& v : normalized) v /= norm;

    std::lock_guard<std::mutex> lock(mutex_);
    history_.push_front(std::move(normalized));
    if (history_.size() > kHistorySize) history_.pop_back();

    // Exponential moving average, newest weighted 1.0, then L2-normalized
    // (so the weights' sum doesn't matter).
    std::vector<float> average(kEmbeddingDim, 0.0f);
    float weight = 1.0f;
    for (const auto& h : history_) {
        for (int i = 0; i < kEmbeddingDim; ++i) average[i] += weight * h[i];
        weight *= decay();
    }
    float average_norm = l2_norm(average.data());
    if (!(average_norm > 0.0f)) return;  // Cancelled out; keep the last style.
    for (float& v : average) v /= average_norm;
    embedding_ = std::move(average);
    version_.fetch_add(1, std::memory_order_release);
}

bool LiveStyleSource::get_embedding(std::vector<float>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (embedding_.empty()) return false;
    out = embedding_;
    return true;
}

// ─── Blend ──────────────────────────────────────────────────────────────────

bool blend_style_tokens(magentart::core::MLXEngine& engine,
                        const std::vector<int>& prompt_tokens,
                        const std::vector<WeightedEmbedding>& live,
                        std::vector<int>& out_tokens) {
    float live_weight = 0.0f;
    for (const auto& l : live) {
        if (l.embedding && l.weight > 0.0f) live_weight += l.weight;
    }
    if (live_weight <= 0.0f) {
        out_tokens = prompt_tokens;
        return true;
    }

    std::vector<float> mix(kEmbeddingDim, 0.0f);
    const float prompt_weight = std::max(0.0f, 1.0f - live_weight);
    const bool has_prompt = std::any_of(prompt_tokens.begin(), prompt_tokens.end(),
                                        [](int t) { return t >= 0; });
    if (has_prompt && prompt_weight > 0.0f) {
        std::vector<float> prompt(kEmbeddingDim);
        if (!engine.dequantize_musiccoca_tokens(prompt_tokens.data(), prompt_tokens.size(),
                                                prompt.data())) {
            return false;
        }
        float norm = l2_norm(prompt.data());
        if (norm > 0.0f) {
            for (int i = 0; i < kEmbeddingDim; ++i) mix[i] += prompt_weight * prompt[i] / norm;
        }
    }
    for (const auto& l : live) {
        if (!l.embedding || l.weight <= 0.0f) continue;
        for (int i = 0; i < kEmbeddingDim; ++i) mix[i] += l.weight * l.embedding[i];
    }

    float norm = l2_norm(mix.data());
    if (norm < 1e-6f) {
        // Opposing embeddings cancelled out; there's no direction to quantize.
        out_tokens = prompt_tokens;
        return true;
    }
    for (float& v : mix) v /= norm;
    return engine.quantize_musiccoca_embedding(mix.data(), out_tokens);
}

// ─── StyleMixer ─────────────────────────────────────────────────────────────

StyleMixer::~StyleMixer() { stop(); }

void StyleMixer::start(magentart::core::MLXEngine* engine, std::vector<LiveStyleSource*> sources) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (running_ && engine_ == engine && sources_ == sources) return;
    }
    stop();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        engine_ = engine;
        sources_ = std::move(sources);
        running_ = true;
        // Pick up windows queued while stopped, and blend the stored inputs
        // with this engine.
        windows_queued_ = true;
        blend_needed_ = true;
    }
    blended_versions_.assign(sources_.size(), 0);
    live_input_tokens_version_ = 0;
    encode_thread_ = std::thread([this]() { run_encode(); });
    blend_thread_ = std::thread([this]() { run_blend(); });
}

void StyleMixer::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
    }
    encode_cv_.notify_one();
    blend_cv_.notify_one();
    if (encode_thread_.joinable()) encode_thread_.join();
    if (blend_thread_.joinable()) blend_thread_.join();
}

void StyleMixer::wake() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        windows_queued_ = true;
    }
    encode_cv_.notify_one();
}

void StyleMixer::set_inputs(const std::vector<int>& prompt_tokens, const std::vector<float>& weights) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (prompt_tokens == prompt_tokens_ && weights == weights_) return;
        prompt_tokens_ = prompt_tokens;
        weights_ = weights;
        blend_needed_ = true;
    }
    blend_cv_.notify_one();
}

bool StyleMixer::get_result(const std::vector<int>& prompt_tokens, std::vector<int>& tokens) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (result_tokens_.empty() || result_prompt_ != prompt_tokens) return false;
    tokens = result_tokens_;
    return true;
}

bool StyleMixer::get_live_input_tokens(std::vector<int>& tokens) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (live_input_tokens_.empty()) return false;
    tokens = live_input_tokens_;
    return true;
}

void StyleMixer::run_encode() {
    std::vector<float> window;
    std::vector<float> embedding(kEmbeddingDim);
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            encode_cv_.wait(lock, [this]() { return !running_ || windows_queued_; });
            if (!running_) return;
            windows_queued_ = false;
        }
        if (!engine_) continue;
        bool encoded = false;
        for (LiveStyleSource* source : sources_) {
            if (!source->take_window(window)) continue;
            auto t0 = std::chrono::steady_clock::now();
            if (engine_->encode_audio_embedding(window.data(), window.size(), embedding.data())) {
                source->set_embedding(embedding.data());
                encoded = true;
                float ms = std::chrono::duration<float, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                std::cout << "[hello_a2a] Live style (" << source->name()
                          << "): new embedding (encode took " << (int)ms << " ms)." << std::endl;
            } else {
                std::cerr << "[hello_a2a] Live style (" << source->name()
                          << "): MusicCoCa failed to encode the window." << std::endl;
            }
        }
        if (encoded) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                blend_needed_ = true;
            }
            blend_cv_.notify_one();
        }
    }
}

void StyleMixer::run_blend() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            blend_cv_.wait(lock, [this]() { return !running_ || blend_needed_; });
            if (!running_) return;
            blend_needed_ = false;
        }
        reblend();
    }
}

void StyleMixer::reblend() {
    if (!engine_) return;

    // Keep pure quantized live-input tokens up to date whenever sources_[0]
    // produces a new embedding (once per 1 s), regardless of Mirror weight,
    // so batch=2 CFG-style logit guidance Condition #2 always has live input
    // style tokens ready.
    if (!sources_.empty()) {
        uint64_t live_ver = sources_[0]->embedding_version();
        if (live_ver > 0 && live_ver != live_input_tokens_version_) {
            std::vector<float> live_emb;
            std::vector<int> live_toks;
            if (sources_[0]->get_embedding(live_emb) &&
                engine_->quantize_musiccoca_embedding(live_emb.data(), live_toks)) {
                live_input_tokens_version_ = live_ver;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    live_input_tokens_ = std::move(live_toks);
                }
                generation_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    std::vector<int> prompt;
    std::vector<float> weights;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        prompt = prompt_tokens_;
        weights = weights_;
    }

    // Only weighted sources that have an embedding take part. With none, the
    // Processor uses the prompt as-is and never asks for a result.
    const size_t n = sources_.size();
    std::vector<std::vector<float>> embeddings(n);
    std::vector<uint64_t> versions(n, 0);
    std::vector<WeightedEmbedding> live;
    bool embeddings_changed = false;
    for (size_t i = 0; i < n; ++i) {
        float w = i < weights.size() ? weights[i] : 0.0f;
        versions[i] = sources_[i]->embedding_version();
        if (w <= 0.0f || !sources_[i]->get_embedding(embeddings[i])) continue;
        live.push_back({embeddings[i].data(), w});
        if (versions[i] != blended_versions_[i]) embeddings_changed = true;
    }
    if (live.empty()) return;

    // Skip the quantizer when nothing it depends on changed (e.g. a new
    // window landed for a source at weight 0).
    bool have_result;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        have_result = !result_tokens_.empty() && result_prompt_ == prompt &&
                      result_weights_ == weights;
    }
    if (have_result && !embeddings_changed) return;

    std::vector<int> tokens;
    if (!blend_style_tokens(*engine_, prompt, live, tokens)) {
        if (!blend_error_logged_) {
            std::cerr << "[hello_a2a] Live style: blend failed (MusicCoCa codebooks or "
                      << "quantizer unavailable); using the prompt as-is." << std::endl;
            blend_error_logged_ = true;
        }
        return;
    }
    blend_error_logged_ = false;
    blended_versions_ = versions;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        result_prompt_ = prompt;
        result_weights_ = weights;
        result_tokens_ = tokens;
    }
    generation_.fetch_add(1, std::memory_order_release);
}

} // namespace hello_a2a
