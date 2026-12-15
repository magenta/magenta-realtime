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

#pragma once

#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <deque>
#include <string>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <functional>
#include <magentart/ring_buffer.h>
#include <magentart/mlx_engine.h>
#include <mlx/mlx.h>
#include "calibration_engine.h"
#include "HelloA2aLiveStyle.h"

namespace hello_a2a {

// Non-neural frame-by-frame delay module that replaces the neural
// [Encoder -> Transformer -> Decoder] step in run_inference() for manual
// ear-alignment calibration and timing verification.
//
// Because the downstream pipeline (from the start of the newest input frame
// through io_offset_frames_, the playout ring, and hardware I/O) already
// contributes kContentLeadFrames (6 frames = 240 ms) of physical delay when
// io_offset_frames_ is calibrated, this module delays the input by
// (target_frames - kContentLeadFrames) frames so that the total end-to-end
// physical delay from microphone to headphones is exactly target_frames
// (e.g. 25 frames = 1.0 s, 50 frames = 2.0 s, 100 frames = 4.0 s).
class ManualDelayModule {
public:
    static constexpr size_t kMaxDelayFrames = 256; // 10.24 s at 40 ms/frame (power of 2)
    static constexpr size_t kFrameSamples = 1920;

    ManualDelayModule()
        : buf_L_(kMaxDelayFrames * kFrameSamples, 0.0f),
          buf_R_(kMaxDelayFrames * kFrameSamples, 0.0f) {}

    void reset() {
        std::fill(buf_L_.begin(), buf_L_.end(), 0.0f);
        std::fill(buf_R_.begin(), buf_R_.end(), 0.0f);
        write_frame_ = 0;
        frames_written_ = 0;
    }

    void process_frame(const float* in_L,
                       const float* in_R,
                       float* out_L,
                       float* out_R,
                       int target_frames,
                       int content_lead_frames,
                       bool has_input,
                       bool force_silence) {
        int module_delay_frames = std::max(0, target_frames - content_lead_frames);
        if (module_delay_frames >= (int)kMaxDelayFrames) {
            module_delay_frames = (int)kMaxDelayFrames - 1;
        }
        if (module_delay_frames != last_module_delay_frames_) {
            reset();
            last_module_delay_frames_ = module_delay_frames;
        }

        if (!has_input) {
            std::fill_n(out_L, kFrameSamples, 0.0f);
            std::fill_n(out_R, kFrameSamples, 0.0f);
            return;
        }

        float peak_L = 0.0f;
        float peak_R = 0.0f;
        for (size_t s = 0; s < kFrameSamples; ++s) {
            peak_L = std::max(peak_L, std::abs(in_L[s]));
            peak_R = std::max(peak_R, std::abs(in_R[s]));
        }
        const float* src_L = in_L;
        const float* src_R = in_R;
        if (peak_L < 0.005f && peak_R >= 0.005f) {
            src_L = in_R;
        } else if (peak_R < 0.005f && peak_L >= 0.005f) {
            src_R = in_L;
        }

        size_t write_offset = write_frame_ * kFrameSamples;
        std::memcpy(buf_L_.data() + write_offset, src_L, kFrameSamples * sizeof(float));
        std::memcpy(buf_R_.data() + write_offset, src_R, kFrameSamples * sizeof(float));

        size_t read_frame = (write_frame_ + kMaxDelayFrames - (size_t)module_delay_frames) & (kMaxDelayFrames - 1);
        size_t read_offset = read_frame * kFrameSamples;

        if (force_silence || frames_written_ < (size_t)module_delay_frames) {
            std::fill_n(out_L, kFrameSamples, 0.0f);
            std::fill_n(out_R, kFrameSamples, 0.0f);
        } else {
            std::memcpy(out_L, buf_L_.data() + read_offset, kFrameSamples * sizeof(float));
            std::memcpy(out_R, buf_R_.data() + read_offset, kFrameSamples * sizeof(float));
        }

        write_frame_ = (write_frame_ + 1) & (kMaxDelayFrames - 1);
        frames_written_++;
    }

private:
    std::vector<float> buf_L_;
    std::vector<float> buf_R_;
    size_t write_frame_ = 0;
    size_t frames_written_ = 0;
    int last_module_delay_frames_ = -1;
};

/// Temporary code, pending consolidation into `core/`: the A2A
/// inference step belongs next to `MLXEngine`, and the realtime plumbing
/// (threads, rings, priming, capture) duplicates `RealtimeRunner`. Not a
/// pattern to copy; new apps build on `RealtimeRunner`.
class HelloA2aProcessor {
public:
    HelloA2aProcessor();
    ~HelloA2aProcessor();

    struct Config {
        std::string model_dir;
        std::string audio_encoder_path;
        // Holds musiccoca/.
        std::string resources_dir;
        bool has_cfg = true;
        // Playout-ring level, in samples: primed to here at startup and held
        // for the session. Larger = more underrun cushion, more latency.
        int virtual_capacity = 6144;
        std::string input_file_path;
        float loopback_gain = 1.25f;
        bool loopback_tokens = false;
        bool distilled = false;
        bool dad_alpha = false;
        bool role_conditioning = false;
        // Record audio and tokens for Save Audio export (up to 30 min in RAM).
        // Disabled by the AUv3 plugin, where the DAW records the track itself.
        bool record_export = true;
    };

    // Returns empty string on success, or an error message on failure.
    std::string init(const Config& config);
    // The last init() failure was opening the input file; the model loaded.
    bool input_file_failed() const { return input_file_failed_; }
    void start();
    // Starts the inference thread and blocks until the playout ring is filled
    // to `virtual_capacity` (the cushion the tuned I/O offset is calibrated
    // against). Clears `paused_` for the duration — priming cannot progress
    // while the loop is paused — and leaves the processor paused on return, so
    // callers that want playback must restore their transport state afterwards.
    // Bails out after `timeout_ms` rather than hanging if the ring never fills.
    void start_and_prime(int timeout_ms = 3000);
    void stop();

    const Config& config() const { return config_; }

    // ── Anticipation budget ───────────────────────────────────────────────
    //
    // The model is trained to run ahead of its input: the newest token it
    // emits describes audio kTokenContentLeadFrames further along than the
    // newest token it was given. That head start is the entire budget every
    // latency in the system is paid out of, and the "Offset" knob spends
    // whatever is left over.
    //
    //   |<--------------- 8 frames (320 ms) of anticipation --------------->|
    //   | collect | encoder | decoder | in | unreported | model | out | OFF |
    //   |<---- fixed: 3 frames ------>|<------- live budget: 5 frames ----->|
    //
    // Three of the eight frames are structural and can never be reclaimed:
    // one to collect a frame of mic audio before anything can look at it,
    // one of encoder lookahead, one of decoder lookahead.
    static constexpr int kTokenContentLeadFrames = 8;

    // Lead of the generated audio over the mic audio that conditioned it,
    // measured from the START of the newest input frame. Encoder and decoder
    // lookahead are already spent; the collection frame is not. This is the
    // alignment the loopback path reads its own output back at.
    static constexpr int kContentLeadFrames = kTokenContentLeadFrames - 2;  // 6

    // The same lead measured from the END of the newest input frame, i.e.
    // from the moment the live pipeline can first touch that audio. This is
    // the budget the round trip actually competes for, and the number the
    // calibrated offset is subtracted from:
    //
    //   offset_frames = kLiveBudgetFrames - (hardware_rtl + ring_buffering) / 40
    //
    // Everything on the right is live pipeline: input hardware and the mic
    // ring, the driver transport the OS does not report, the model step, and
    // the playout ring plus output hardware. Whatever is left is how far the
    // output may be nudged early before it stops being an anticipation and
    // starts being a prediction the model never made.
    //
    // Only the calibration consumes this; the UI applies the offset it is
    // handed rather than deriving one of its own.
    static constexpr int kLiveBudgetFrames = kContentLeadFrames - 1;  // 5

    static constexpr int kFrameSamples = 1920;

    static constexpr int token_content_lead_frames() { return kTokenContentLeadFrames; }
    static constexpr int content_lead_frames() { return kContentLeadFrames; }
    static constexpr int live_budget_frames() { return kLiveBudgetFrames; }

    // Parameters (Thread-safe)
    std::atomic<float>& temperature() { return temperature_; }
    std::atomic<int>& top_k() { return top_k_; }
    std::atomic<float>& cfg_musiccoca() { return cfg_musiccoca_; }
    std::atomic<float>& cfg_audio() { return cfg_audio_; }
    std::atomic<float>& cfg_role() { return cfg_role_; }
    std::atomic<float>& io_offset_frames() { return io_offset_frames_; }
    std::atomic<float>& dad_alpha() { return dad_alpha_; }
    // When set, the encoder is fed the model's own output (content-aligned,
    // kContentLeadFrames back) instead of the mic. Mic-input mode only.
    std::atomic<bool>& loopback() { return loopback_; }

    std::atomic<bool>& paused() { return paused_; }
    std::atomic<float>& volume() { return volume_; }
    // Gain on the mic before the model hears it. Mic-input mode only.
    std::atomic<float>& input_gain_db() { return input_gain_db_; }
    // Gain on the output, on top of volume(). Model output only: with
    // file_output() it skips the left channel.
    std::atomic<float>& output_gain_db() { return output_gain_db_; }
    // Reading from an input file: the output's left channel is the file and
    // its right the model, in mono.
    const std::atomic<bool>& file_output() const { return file_output_; }
    std::atomic<float>& loopback_model_gain() { return loopback_model_gain_; }
    std::atomic<float>& loopback_input_gain() { return loopback_input_gain_; }
    // Weight of the live input's MusicCoCa style against the prompt's, 0–1.
    // 0 sends the prompt tokens untouched; above 0 the two are blended in
    // embedding space and requantized (see StyleMixer). The input's style is
    // tracked at every weight, so moving off 0 takes effect immediately.
    std::atomic<float>& live_input_style() { return live_input_style_; }
    // Batch=2 CFG-style logit guidance Coarse Style / Fine Style / Cutoff controls.
    // Condition #1 uses the active prompt style & role; Condition #2 tracks
    // the live input's MusicCoCa style (masked for the first 8 s) with masked
    // role (or the active role when mirror_obeys_role is enabled). Both batch
    // slots commit to a single output token history at every step. Coarse Style
    // in [-1, 1] steers coarse RVQ codebooks [0..cutoff); Fine Style in [-1, 1]
    // steers fine RVQ codebooks [cutoff..12).
    std::atomic<float>& coarse_style() { return coarse_style_; }
    std::atomic<float>& fine_style() { return fine_style_; }
    std::atomic<float>& coarse_fine_cutoff() { return coarse_fine_cutoff_; }
    // Runtime selector for unified models that export both batch=1 and batch=2
    // signatures in one .mlxfn. True = batch=2 logit guidance; False = batch=1.
    std::atomic<bool>& logit_guidance_enabled() { return logit_guidance_enabled_; }
    // When true in batch=2 logit guidance, trajectory #2 uses the active role
    // selection instead of a masked role.
    std::atomic<bool>& mirror_obeys_role() { return mirror_obeys_role_; }
    std::atomic<bool>& force_silence() { return force_silence_; }
    std::atomic<int>& input_channel_mode() { return input_channel_mode_; }
    std::atomic<int>& target_role() { return target_role_; }
    std::atomic<bool>& manual_delay_mode() { return manual_delay_mode_; }
    std::atomic<int>& manual_delay_frames() { return manual_delay_frames_; }
    std::atomic<int>& style_variant() { return style_variant_; }
    std::atomic<int>& style_sub_variant() { return style_sub_variant_; }
    std::atomic<int>& style_sub_sub_variant() { return style_sub_sub_variant_; }
    std::atomic<int>& style_resolution() { return style_resolution_; }
    void set_style_variant(int val);
    void set_style_sub_variant(int val);
    void set_style_sub_sub_variant(int val);
    void set_style_resolution(int val);
    int get_style_variant() const { return style_variant_.load(); }
    int get_style_sub_variant() const { return style_sub_variant_.load(); }
    int get_style_sub_sub_variant() const { return style_sub_sub_variant_.load(); }
    int get_style_resolution() const { return style_resolution_.load(); }
    const std::vector<int>& base_style_tokens() const { return base_style_tokens_; }
    const std::vector<int>& style_tokens() const { return style_tokens_; }
    void get_current_mulan_tokens(std::vector<int>& tokens, std::vector<int>& model_tokens) const;
    /// What a saved preset stores: all MusicCoCa tokens with the variant and
    /// sub-variant offsets applied but not the auto-incrementing
    /// sub-sub-variant's, before resolution masks any. -1 where there's no
    /// prompt.
    std::vector<int> get_preset_tokens() const;


    calibration::CalibrationEngine& calibration_engine() { return calibration_engine_; }

    // Ring Buffers (Thread-safe SPSC)
    magentart::core::RingBuffer& ring_L() { return ring_L_; }
    magentart::core::RingBuffer& ring_R() { return ring_R_; }
    magentart::core::RingBuffer& ring_mic_L() { return ring_mic_L_; }
    magentart::core::RingBuffer& ring_mic_R() { return ring_mic_R_; }

    // Status
    bool is_running() const { return running_.load(); }
    // True if the export takes CFG float scales: either negative-input CFG or
    // CFG-scale tokens binned inside the export.
    bool has_cfg() const { return signature_num_float_scales_ > 0; }
    bool has_dad_alpha() const { return signature_has_dad_alpha_; }
    bool has_logit_guidance() const { return signature_logit_guidance_; }
    bool supports_batch1() const { return signature_supports_batch1_; }
    bool can_switch_batch_mode() const {
        return signature_logit_guidance_ && signature_supports_batch1_ && !logit_guidance_batch_state_indices_.empty();
    }
    bool has_file_input() const { return !config_.input_file_path.empty(); }
    bool supports_token_output() const { return supports_token_output_.load(); }
    bool is_token_loopback_active() const { return config_.loopback_tokens && supports_token_output_.load(); }
    bool is_delay_model() const {
        return config_.model_dir.find("calibrate") != std::string::npos ||
               config_.model_dir.find("delay") != std::string::npos;
    }
    std::atomic<int>& delay_model_mute_countdown_frames() { return delay_model_mute_countdown_frames_; }

    // ─── Session capture (Save Audio / Save Tokens) ─────────────────────
    // Audio is captured into fixed-size blocks so appends never reallocate
    // or copy: a vector-doubling realloc is a multi-ms stall on the
    // inference thread, which runs with ~0.5 ms of headroom per frame.
    // Blocks are immutable once written, so a session of any length is
    // retained in full and can be saved while running.
    static constexpr size_t kExportBlockSamples = 48000 * 15; // 15 s; multiple of the frame size
    static constexpr size_t kMaxExportDurationMinutes = 30;
    static constexpr size_t kMaxExportBlocks = (kMaxExportDurationMinutes * 60) / 15; // 120 blocks = 30 min

    // Snapshot for saving, safe while the session runs. Fills the lists
    // with one pointer per block (valid until stop()) and returns the total
    // captured samples per channel. Only the block lists and count are read
    // under the lock; audio below the returned count is immutable and can
    // be read lock-free afterwards.
    size_t export_snapshot(std::vector<const float*>& blocks_in_L,
                           std::vector<const float*>& blocks_in_R,
                           std::vector<const float*>& blocks_out_L,
                           std::vector<const float*>& blocks_out_R) const;

    // Copy of the encoded-token log, taken under the capture lock.
    std::vector<int32_t> encoded_tokens_snapshot() const;

    // Whole seconds a save would write now.
    size_t export_seconds() const;
    // Whether a save would write anything.
    bool has_export() const;

    // Latency Info (for UI). Written by the inference thread and read by the
    // main thread, so each field is an independent atomic.
    struct Metrics {
        std::atomic<float> frame_ms{0.0f};
        // Mic audio queued beyond the frame about to be encoded: the input
        // staleness "S". Anything nonzero here is latency the hardware
        // numbers don't account for.
        std::atomic<float> mic_backlog_ms{0.0f};
        // Samples the next generated chunk will wait behind in the output
        // ring, measured just before the write — i.e. after model exec, so
        // total latency = exec + this. Under back-pressure pacing the two sum
        // to the static (capacity − frame) backlog.
        std::atomic<float> out_queue_ms{0.0f};
        // Times the overflow protection trimmed queued mic audio (sustained
        // overload or clock drift). Each trim is a splice in what the model
        // hears, but the trim retains enough backlog to refill the playout
        // ring, so the tuned offset survives the episode. Should stay at
        // zero in healthy sessions.
        std::atomic<int> resync_events{0};
        // Times the model stepped without fresh input because none arrived
        // within the wait budget (e.g. the input device vanished).
        // Diagnostic only: any latency effect shows up in the queue readings.
        std::atomic<int> stale_steps{0};
        // Full per-iteration cost excluding queue waits: model exec plus all
        // otherwise-untimed work (conditioning update, ring I/O, float
        // conversion, delay line, export capture, UI dispatch). This — not
        // frame_ms — is what must stay below 40 ms: above it the loop cannot
        // keep up with the mic and backlog creeps without bound.
        std::atomic<float> busy_ms{0.0f};
        // Frames of input since the newest live style window was captured
        // and sent to MusicCoCa (−1 = none yet). Resets every second while
        // there's audio; the live style averages the last 30 windows.
        std::atomic<int> live_style_age_frames{-1};
        // Deliberately absent: any "content shift" correction for skipped or
        // repeated input. Verified by experiment: sync follows the live
        // queue readings only; splices/stutters do not shift alignment.
    };
    const Metrics& metrics() const { return metrics_; }

    // Delegate/Callback for UI updates. `wave_in` / `wave_out` hold
    // kWaveformBins peaks per channel (L bins, then R bins) of the model
    // input and the content-aligned output, so the two line up exactly.
    static constexpr int kWaveformBins = 8;
    using UIUpdateCallback = std::function<void(float rawInPeakL, float rawInPeakR, float modelInPeakL, float modelInPeakR, float outPeakL, float outPeakR, float frameMs, const float* wave_in, const float* wave_out)>;
    void set_ui_update_callback(UIUpdateCallback cb) { ui_update_cb_ = cb; }
    void set_text_prompt(const std::string& text);
    void set_audio_prompt(const std::string& filename, const float* samples, size_t count);
    void set_style_tokens(const std::vector<int>& tokens);
    void set_use_musiccoca_mapper(bool val);
    bool get_use_musiccoca_mapper() const;
    int get_text_encoder_status() const;
    void set_prompt_completion_callback(std::function<void(int)> cb);

private:
    void run_inference();
    void update_musiccoca_tokens();
    void rebuild_cond(const std::vector<int>& audio_tokens, int role_val);
    void close_input_file();

    Config config_;
    std::atomic<bool> running_{false};
    std::thread thread_;

    // Parameters
    std::atomic<float> temperature_{1.0f};
    std::atomic<int> top_k_{30};
    std::atomic<float> cfg_musiccoca_{1.4f};
    std::atomic<float> cfg_audio_{0.6f};
    // Third float scale: role CFG for mrt3_base (-1 is a real scale
    // there, i.e. guidance away from the role, so it can't mean "off").
    std::atomic<float> cfg_role_{3.6f};
    std::atomic<float> io_offset_frames_{1.5f};
    std::atomic<float> dad_alpha_{1.0f};
    std::atomic<bool> loopback_{false};
    std::atomic<bool> paused_{false};
    // While start_and_prime fills the playout ring. Those steps aren't
    // recorded for saving.
    std::atomic<bool> priming_{false};
    std::atomic<float> volume_{1.0f};
    std::atomic<float> input_gain_db_{0.0f};
    std::atomic<float> output_gain_db_{0.0f};
    std::atomic<float> loopback_model_gain_{1.0f};
    std::atomic<float> loopback_input_gain_{1.0f};
    std::atomic<float> live_input_style_{0.1f};
    std::atomic<float> coarse_style_{-0.7f};
    std::atomic<float> fine_style_{-0.7f};
    std::atomic<float> coarse_fine_cutoff_{3.0f};
    std::atomic<bool> logit_guidance_enabled_{true};
    std::atomic<bool> mirror_obeys_role_{false};
    std::atomic<bool> force_silence_{true};
    std::atomic<int> input_channel_mode_{0}; // 0: 1+2, 1: Ch1, 2: Ch2
    // Token for the conditioning slot after the 8 audio tokens: the target role
    // for mrt3_base. -1: Masked, 0: bass, 1: drums, 2: other,
    // 3: bass+drums, 4: bass+other, 5: drums+other, 6: bass+drums+other.
    std::atomic<int> target_role_{6};
    std::atomic<int> delay_model_mute_countdown_frames_{0};
    std::atomic<bool> manual_delay_mode_{false};
    std::atomic<int> manual_delay_frames_{100}; // Default 100 frames = 4.0 s (25 = 1.0 s, 50 = 2.0 s, 100 = 4.0 s)
    ManualDelayModule manual_delay_module_;


    // Calibration Engine
    calibration::CalibrationEngine calibration_engine_;

    // Ring Buffers
    magentart::core::RingBuffer ring_L_;
    magentart::core::RingBuffer ring_R_;
    magentart::core::RingBuffer ring_mic_L_;
    magentart::core::RingBuffer ring_mic_R_;

    // MLX Components
    // Serves both normal and forced-silence steps: forced_tokens has the same
    // shape either way, and a second compiled function stalled the first time
    // forced silence was toggled.
    std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array> &)> compiled_fn_;
    std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array> &)> compiled_audio_encoder_;
    std::vector<mlx::core::array> initial_state_b1_;
    std::vector<mlx::core::array> initial_state_b2_;
    std::vector<int> logit_guidance_batch_state_indices_;
    // MLX >= 0.32 ties default streams to the thread that created them, but
    // the model is loaded in init() and run on thread_. Both use these streams
    // (init() and run_inference() never overlap).
    mlx::core::Stream gpu_stream_ = mlx::core::new_thread_unsafe_stream(mlx::core::Device::gpu);
    mlx::core::Stream cpu_stream_ = mlx::core::new_thread_unsafe_stream(mlx::core::Device::cpu);
    std::vector<mlx::core::array> initial_audio_encoder_state_;
    std::unique_ptr<magentart::core::MLXEngine> musiccoca_engine_;
    std::unique_ptr<mlx::core::array> cond_;
    std::atomic<int> style_variant_{0};
    std::atomic<int> style_sub_variant_{0};
    std::atomic<int> style_sub_sub_variant_{0};
    std::atomic<int> style_resolution_{4};
    int last_applied_variant_ = 0;
    int last_applied_sub_variant_ = 0;
    int last_applied_sub_sub_variant_ = 0;
    int last_applied_style_resolution_ = 4;
    std::vector<int> base_style_tokens_;
    std::vector<int> style_tokens_;
    std::vector<int> live_input_style_tokens_;
    std::vector<int> last_audio_tokens_;
    mutable std::mutex mulan_tokens_mutex_;
    std::vector<int> current_mulan_tokens_{std::vector<int>(12, -1)};
    std::vector<int> current_preset_tokens_{std::vector<int>(12, -1)};
    std::vector<int> current_mulan_model_tokens_{std::vector<int>(12, 6)};
    std::mutex pending_style_tokens_mutex_;
    std::vector<int> pending_style_tokens_;
    std::atomic<bool> has_pending_style_tokens_{false};
    std::vector<mlx::core::array> neg_arrays_;

    // Model Info
    int num_musiccoca_ = 12;
    int cond_token_size_ = 20;
    int dynamic_rvq_depth_ = 16;
    std::atomic<bool> supports_token_output_{false};

    // Signature Info
    int signature_num_float_scales_ = 0;
    int signature_num_negative_inputs_ = 0;
    bool signature_has_dad_alpha_ = false;
    bool signature_logit_guidance_ = false;
    bool signature_supports_batch1_ = true;
    bool active_logit_guidance_mode_ = false;

    // File Input. Reads are converted to 48 kHz non-interleaved stereo float.
    ExtAudioFileRef input_file_ = nullptr;
    std::atomic<bool> file_output_{false};
    bool input_file_failed_ = false;

    // Session capture. The mutex guards the block lists, count, and token
    // log; every hold is a few microseconds.
    void append_export(const float* in_L, const float* in_R, const float* out_L, const float* out_R);
    mutable std::mutex export_mutex_;
    std::deque<std::unique_ptr<std::vector<float>>> export_blocks_in_L_;
    std::deque<std::unique_ptr<std::vector<float>>> export_blocks_in_R_;
    std::deque<std::unique_ptr<std::vector<float>>> export_blocks_out_L_;
    std::deque<std::unique_ptr<std::vector<float>>> export_blocks_out_R_;
    size_t export_count_ = 0;
    // Captured samples per channel. Call with export_mutex_ held.
    size_t export_samples_locked() const;
    std::vector<int32_t> all_encoded_tokens_;

    // Metrics
    Metrics metrics_;
    UIUpdateCallback ui_update_cb_;
    std::function<void(int)> prompt_completion_cb_;

    // Live style. The input source tracks the model's input at 1 Hz;
    // embeddings persist across stop()/start() (Reset, model changes).
    LiveStyleSource live_input_style_source_{"input"};
    StyleMixer style_mixer_;
    // update_musiccoca_tokens() bookkeeping: the inputs last handed to the
    // mixer and the mixer result last applied.
    std::vector<int> last_requested_prompt_;
    float last_requested_live_weight_ = 0.0f;
    float last_applied_live_weight_ = 0.0f;
    uint64_t last_applied_mix_generation_ = 0;
};

} // namespace hello_a2a
