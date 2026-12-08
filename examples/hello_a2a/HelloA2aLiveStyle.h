#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace magentart::core { class MLXEngine; }

namespace hello_a2a {

/// A live audio stream whose MusicCoCa style is tracked as it plays.
///
/// The inference thread pushes the stream one model frame at a time. Once
/// `kMinFrames` (8 s) are recorded, and every `kHopFrames` (1 s) after that,
/// the last 10 s are captured as a window for `StyleMixer`'s worker to
/// encode; until 10 s exist, the window is padded with silence on the left.
/// The source keeps the last `kHistorySize` embeddings and reports their
/// exponential moving average as its style. Nothing here knows where the
/// audio comes from: the model's input is one source, and the model's output
/// could be another.
///
/// Threading: `push_frame` and `age_frames` belong to the inference thread
/// (realtime-safe, no allocation). `take_window` and `set_embedding` belong to
/// the mixer's worker. `get_embedding` is safe from any thread.
class LiveStyleSource {
public:
    static constexpr int kFrameSamples = 1920;
    // MusicCoCa's audio tower takes 10 s at 16 kHz (the same shape the file
    // prompt path feeds it).
    static constexpr int kSourceRate = 48000;
    static constexpr int kEncoderRate = 16000;
    static constexpr int kDecim = kSourceRate / kEncoderRate;           // 3
    static constexpr size_t kWindowSamples = 10 * kSourceRate;          // 480000
    static constexpr size_t kEncoderSamples = 10 * kEncoderRate;        // 160000
    static constexpr int kWindowFrames = kWindowSamples / kFrameSamples; // 250
    // The first window goes out once 8 s of audio exist, left-padded with
    // 2 s of silence, rather than waiting for a full 10 s.
    static constexpr int kMinFrames = 200;
    // Then a new window every 1 s (encoding takes ~0.2 s with XNNPACK).
    static constexpr int kHopFrames = 25;
    // Embeddings averaged into the reported style: the last 30 (~30 s of
    // windows), weighted 1.0 for the newest down to kOldestWeight for the
    // oldest, decaying by a constant factor in between.
    static constexpr size_t kHistorySize = 30;
    static constexpr float kOldestWeight = 0.1f;
    // Skip windows that are essentially silent, keeping the style built so
    // far: conditioning on silence is what walks the model down into silence.
    // ≈ −46 dBFS; tune by ear if it gates quiet-but-intentional playing.
    static constexpr float kMinRms = 0.005f;
    // MusicCoCa embeddings are not level-invariant and the tower was trained
    // on mastered audio, so bring each window up to full scale — but cap the
    // gain (+24 dB) so a near-floor window can't be blown up into pure noise.
    static constexpr float kPeakTarget = 0.95f;
    static constexpr float kMaxGain = 16.0f;

    /// Per-step decay of the moving average: kOldestWeight^(1/(kHistorySize−1)),
    /// ≈ 0.924, so embedding i steps back (0 = newest) is weighted decay^i.
    static float decay();

    explicit LiveStyleSource(std::string name);

    const std::string& name() const { return name_; }

    // ── Inference thread ────────────────────────────────────────────────
    /// Records one frame of 48 kHz mono audio. Frames with no real audio
    /// (startup priming, stale steps) should be skipped rather than pushed
    /// as zeros, so a window is always the last 10 s actually heard. Returns
    /// true when a window was just queued; the caller should then wake the
    /// mixer.
    bool push_frame(const float* mono);
    /// Frames pushed since the newest window was captured; −1 if there is
    /// none yet.
    int age_frames() const { return age_frames_.load(std::memory_order_relaxed); }

    // ── Mixer worker ────────────────────────────────────────────────────
    /// Swaps the queued 16 kHz window into `window` (sized `kEncoderSamples`
    /// on return). Returns false if none is queued.
    bool take_window(std::vector<float>& window);
    /// Adds an embedding to the history (normalized here), recomputes the
    /// moving average and bumps the version.
    void set_embedding(const float* embedding);

    // ── Any thread ──────────────────────────────────────────────────────
    /// Copies the style: the L2-normalized exponential moving average of the
    /// recent embeddings. Returns false if there is none yet.
    bool get_embedding(std::vector<float>& out) const;
    /// Bumped by every `set_embedding`; 0 means no embedding yet.
    uint64_t embedding_version() const { return version_.load(std::memory_order_acquire); }

private:
    /// Decimates the newest `frames_recorded_` frames of the ring into
    /// `capture_`, zero-padding the older part. Returns the RMS and peak of
    /// the recorded (unpadded) part.
    void capture(float& rms, float& peak);

    const std::string name_;

    // Inference thread only.
    std::vector<float> ring_;
    size_t ring_pos_ = 0;
    // Frames of real audio recorded since the last silent window, capped at
    // kWindowFrames. Only these go into a window; anything older in the ring
    // is replaced by silence. Before kMinFrames there is too little to say
    // much about the style, and MusicCoCa reads padding as "quiet/ambient".
    size_t frames_recorded_ = 0;
    int frames_until_capture_ = 0;  // 0: capture on the next eligible frame
    bool gate_logged_ = false;
    std::vector<float> capture_;
    std::atomic<int> age_frames_{-1};

    // Shared with the worker.
    mutable std::mutex mutex_;
    std::vector<float> pending_;
    bool has_pending_ = false;
    std::deque<std::vector<float>> history_;  // Normalized, newest first.
    std::vector<float> embedding_;            // Normalized moving average.
    std::atomic<uint64_t> version_{0};
};

/// Blends prompt tokens with live style embeddings and requantizes:
///
///   tokens = quantize(normalize(w_p · normalize(dequantize(prompt))
///                               + Σ w_i · live_i))
///
/// with w_p = max(0, 1 − Σ w_i). Every live_i must already be L2-normalized.
/// Sources with weight ≤ 0 are skipped; with none left the prompt passes
/// through unchanged, avoiding a lossy dequantize/requantize round trip. A
/// prompt with no tokens (all < 0) counts as a zero vector, so the result
/// then follows the live sources alone, whatever their weights. Calls into
/// MusicCoCa's TFLite quantizer: not for the realtime thread.
struct WeightedEmbedding {
    const float* embedding;
    float weight;
};
bool blend_style_tokens(magentart::core::MLXEngine& engine,
                        const std::vector<int>& prompt_tokens,
                        const std::vector<WeightedEmbedding>& live,
                        std::vector<int>& out_tokens);

/// Owns the worker threads behind live style. All MusicCoCa work happens
/// here, off the inference thread:
///   - the encode thread turns each source's queued windows into embeddings
///     (~0.2 s per window with XNNPACK);
///   - the blend thread re-blends the prompt with them whenever the prompt, a
///     weight, or a weighted source's embedding changes (milliseconds).
/// They're separate so a knob turn or prompt change never waits behind an
/// encode.
///
/// Embeddings are kept current even at weight 0, so raising a weight takes
/// effect immediately rather than after the next window.
class StyleMixer {
public:
    StyleMixer() = default;
    ~StyleMixer();
    StyleMixer(const StyleMixer&) = delete;
    StyleMixer& operator=(const StyleMixer&) = delete;

    /// Starts the workers. `engine` and `sources` must outlive `stop()`. A
    /// no-op if already running with the same engine and sources.
    void start(magentart::core::MLXEngine* engine, std::vector<LiveStyleSource*> sources);
    /// Joins the workers. Waits out an in-flight encode, so keep it off
    /// the main thread.
    void stop();

    /// Wakes the encode thread to check the sources for queued windows.
    void wake();
    /// Sets the prompt and one weight per source (in `start` order). Cheap;
    /// any thread. The blend for these inputs lands asynchronously.
    void set_inputs(const std::vector<int>& prompt_tokens, const std::vector<float>& weights);
    /// Bumped whenever a new blend or quantized live-input style lands.
    uint64_t generation() const { return generation_.load(std::memory_order_acquire); }
    /// Copies the latest blend if it was computed from `prompt_tokens`
    /// (possibly with older weights or embeddings). Returns false otherwise.
    bool get_result(const std::vector<int>& prompt_tokens, std::vector<int>& tokens) const;
    /// Copies the latest pure live-input style tokens (quantized from
    /// `sources_[0]` regardless of Mirror weight, for batch=2 CFG-style
    /// logit guidance Condition #2).
    /// Returns false before the first live input embedding arrives (~8 s).
    bool get_live_input_tokens(std::vector<int>& tokens) const;

private:
    void run_encode();
    void run_blend();
    void reblend();

    magentart::core::MLXEngine* engine_ = nullptr;
    std::vector<LiveStyleSource*> sources_;
    std::thread encode_thread_;
    std::thread blend_thread_;

    mutable std::mutex mutex_;
    std::condition_variable encode_cv_;
    std::condition_variable blend_cv_;
    bool running_ = false;
    bool windows_queued_ = false;
    bool blend_needed_ = false;
    std::vector<int> prompt_tokens_;
    std::vector<float> weights_;
    std::vector<int> result_prompt_;
    std::vector<float> result_weights_;
    std::vector<int> result_tokens_;
    std::vector<int> live_input_tokens_;
    std::atomic<uint64_t> generation_{0};

    // Blend thread only: the embedding versions the last blend/quantize used.
    std::vector<uint64_t> blended_versions_;
    uint64_t live_input_tokens_version_ = 0;
    bool blend_error_logged_ = false;
};

} // namespace hello_a2a
