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

#include "calibration_engine.h"
#include <chrono>
#include <iostream>
#include <cmath>
#include <algorithm>

namespace hello_a2a {
namespace calibration {
namespace {

// The audio callbacks stamp clock_gettime_nsec_np(CLOCK_UPTIME_RAW), so this is
// a plain divide. Deliberately not mach_absolute_time(): converting those ticks
// needs a timebase, and caching it in a function-local static would put the
// mach trap plus a __cxa_guard acquire on whichever audio thread happened to
// call first — with two real-time threads contending for the same guard.
double ns_to_ms(uint64_t ns) {
    return static_cast<double>(ns) / 1.0e6;
}

}  // namespace

CalibrationEngine::CalibrationEngine() = default;

CalibrationEngine::~CalibrationEngine() {
    cancel();
}

bool CalibrationEngine::start(CalibrationMode mode,
                              double content_lead_frames,
                              float min_sharpness,
                              double pipeline_ms,
                              double max_skew_ms) {
    if (is_active()) {
        return false;
    }

    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }

    const double kSampleRate = 48000.0;

    // Pre-allocate and generate test signals synchronously BEFORE activating state
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (mode == CalibrationMode::SineSweep) {
            SweepConfig cfg;
            cfg.sample_rate = kSampleRate;
            cfg.start_freq = 100.0;
            cfg.end_freq = 12000.0;
            cfg.duration_sec = 1.0;
            cfg.amplitude = 0.6f;
            test_signal_ = SweepGenerator::generate_log_sweep(cfg);
        } else {
            test_signal_ = SweepGenerator::generate_click_train(kSampleRate, 120.0, 1.0, 0.6f);
        }

        matched_filter_.set_reference_sweep(test_signal_);

        silence_samples_target_ = static_cast<size_t>(0.25 * kSampleRate); // 0.25s silence
        recorded_silence_.assign(silence_samples_target_, 0.0f);

        sweep_samples_target_ = test_signal_.size() + static_cast<size_t>(0.60 * kSampleRate); // Sweep + 0.60s tail (allows high-latency / Bluetooth devices)
        recorded_sweep_.assign(sweep_samples_target_, 0.0f);

        play_head_.store(0);
        record_head_.store(0);
    }

    cancel_requested_.store(false);
    state_.store(EngineState::PreSilence);

    worker_thread_ = std::thread(&CalibrationEngine::run_worker, this, mode,
                                 content_lead_frames, min_sharpness, pipeline_ms,
                                 max_skew_ms);
    return true;
}

void CalibrationEngine::cancel() {
    cancel_requested_.store(true);
    state_.store(EngineState::Idle);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

bool CalibrationEngine::render_playback(float* out_L, float* out_R, size_t frame_count,
                                        uint64_t callback_now) {
    if (!out_L) return false;

    // Silence this callback's buffer and claim it. Used for every phase of a
    // run that is not actively emitting sweep samples.
    auto emit_silence = [&]() {
        for (size_t i = 0; i < frame_count; ++i) {
            out_L[i] = 0.0f;
            if (out_R && out_R != out_L) {
                out_R[i] = 0.0f;
            }
        }
        return true;
    };

    EngineState s = state_.load();
    if (s != EngineState::PlayingSweep) {
        // Hold the output silent for the rest of the run rather than letting
        // the playout ring drain through. PreSilence alone is 250 ms against a
        // 128 ms cushion, so falling through would empty the ring the derived
        // `pipeline_ms` describes and leave the model one frame behind on the
        // next unpause — and whatever was still queued would play into the
        // baseline noise measurement.
        if (s == EngineState::Idle || s == EngineState::Completed ||
            s == EngineState::Failed) {
            return false;
        }
        return emit_silence();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (test_signal_.empty()) return emit_silence();

    size_t head = play_head_.load();
    size_t total = test_signal_.size();

    if (head >= total) {
        // Sweep drained; the worker has not flipped to PostSilence yet.
        return emit_silence();
    }

    // Sweep sample 0 always lands at out_L[0] of this callback, so this
    // callback's own execution time is when the app released it downstream.
    if (head == 0 && callback_now != 0 && !play_start_valid_.load()) {
        play_start_ms_.store(ns_to_ms(callback_now));
        play_start_valid_.store(true);
    }

    size_t to_write = std::min(frame_count, total - head);
    for (size_t i = 0; i < to_write; ++i) {
        float sample = test_signal_[head + i];
        out_L[i] = sample;
        if (out_R && out_R != out_L) {
            out_R[i] = sample;
        }
    }

    // Zero out remaining frames in block if sweep ended
    for (size_t i = to_write; i < frame_count; ++i) {
        out_L[i] = 0.0f;
        if (out_R && out_R != out_L) {
            out_R[i] = 0.0f;
        }
    }

    play_head_.fetch_add(to_write);
    return true;
}

void CalibrationEngine::capture_input(const float* in_L, const float* in_R, size_t frame_count,
                                      uint64_t callback_now, size_t frame_offset) {
    if (!in_L || frame_count == 0) return;
    // Cheap pre-filter so an idle engine never touches the mutex.
    EngineState s = state_.load();
    if (s != EngineState::PreSilence && s != EngineState::PlayingSweep && s != EngineState::PostSilence) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    // Re-read under the lock. The worker resets record_head_ and flips to
    // PlayingSweep as one critical section, and this callback may have blocked
    // on the mutex across it. Acting on the pre-lock value would append silence
    // samples to the freshly zeroed head, so the `head == 0` stamp below would
    // never fire and the start-skew correction would be silently skipped —
    // reinstating the one-I/O-buffer jump it exists to remove.
    s = state_.load();
    size_t head = record_head_.load();

    if (s == EngineState::PreSilence) {
        if (head >= silence_samples_target_ || recorded_silence_.empty()) return;
        size_t available = silence_samples_target_ - head;
        size_t to_copy = std::min(frame_count, available);
        if (head + to_copy > recorded_silence_.size()) {
            to_copy = recorded_silence_.size() > head ? recorded_silence_.size() - head : 0;
        }
        for (size_t i = 0; i < to_copy; ++i) {
            float mono = (in_L[i] + (in_R ? in_R[i] : in_L[i])) * 0.5f;
            recorded_silence_[head + i] = mono;
        }
        record_head_.fetch_add(to_copy);
    } else if (s == EngineState::PlayingSweep || s == EngineState::PostSilence) {
        if (head >= sweep_samples_target_ || recorded_sweep_.empty()) return;
        size_t available = sweep_samples_target_ - head;
        size_t to_copy = std::min(frame_count, available);
        if (head + to_copy > recorded_sweep_.size()) {
            to_copy = recorded_sweep_.size() > head ? recorded_sweep_.size() - head : 0;
        }
        // recorded_sweep_[0] is the reference point the cross correlation
        // measures from. The state can flip part-way through an input callback,
        // so shift by the samples already consumed.
        if (head == 0 && to_copy > 0 && callback_now != 0 && !record_start_valid_.load()) {
            record_start_ms_.store(ns_to_ms(callback_now) +
                                   static_cast<double>(frame_offset) / 48.0);
            record_start_valid_.store(true);
        }
        for (size_t i = 0; i < to_copy; ++i) {
            float mono = (in_L[i] + (in_R ? in_R[i] : in_L[i])) * 0.5f;
            recorded_sweep_[head + i] = mono;
        }
        record_head_.fetch_add(to_copy);
    }
}

void CalibrationEngine::run_worker(CalibrationMode mode,
                                   double content_lead_frames,
                                   float min_sharpness,
                                   double pipeline_ms,
                                   double max_skew_ms) {
    const double kSampleRate = 48000.0;
    std::cout << "[CalibrationEngine] Starting auto-calibration routine (min_sharpness="
              << min_sharpness << ")..." << std::endl;

    if (progress_cb_) progress_cb_(0.05f, "Measuring baseline silence...");

    // 1. Pre-silence capture
    state_.store(EngineState::PreSilence);
    auto pre_silence_start = std::chrono::steady_clock::now();

    while (!cancel_requested_.load() && record_head_.load() < silence_samples_target_) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - pre_silence_start).count();
        if (elapsed > 3000) {
            std::cerr << "[CalibrationEngine] ERROR: Timeout waiting for microphone input (received " << record_head_.load() << " of " << silence_samples_target_ << " samples after 3s)." << std::endl;
            state_.store(EngineState::Failed);
            CalibrationResult res;
            res.success = false;
            res.error_message = (record_head_.load() == 0)
                ? "No audio input detected from microphone. Please ensure microphone permissions and input device are active."
                : "Audio input stopped. Check your mic connection and try again.";
            {
                std::lock_guard<std::mutex> lock(mutex_);
                last_result_ = res;
            }
            if (progress_cb_) progress_cb_(1.0f, "Calibration Failed: " + res.error_message);
            if (completion_cb_) completion_cb_(res);
            return;
        }
    }

    if (cancel_requested_.load()) {
        state_.store(EngineState::Idle);
        return;
    }

    // 2. Sweep playback & response capture
    {
        std::lock_guard<std::mutex> lock(mutex_);
        record_head_.store(0);
        play_head_.store(0);
        play_start_valid_.store(false);
        record_start_valid_.store(false);
        play_start_ms_.store(0.0);
        record_start_ms_.store(0.0);
        // Inside the lock: an input callback that observes the flip must also
        // observe the zeroed heads, and vice versa. capture_input re-reads the
        // state after taking this mutex for the same reason.
        state_.store(EngineState::PlayingSweep);
    }
    if (progress_cb_) progress_cb_(0.30f, "Playing test signal & capturing response...");
    auto sweep_start = std::chrono::steady_clock::now();

    while (!cancel_requested_.load()) {
        size_t r = record_head_.load();
        size_t p = play_head_.load();
        size_t total_p = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            total_p = test_signal_.size();
        }

        float prog = 0.30f + 0.45f * (static_cast<float>(r) / static_cast<float>(std::max(size_t(1), sweep_samples_target_)));
        if (progress_cb_) progress_cb_(prog, "Capturing acoustic response...");

        if (p >= total_p) {
            state_.store(EngineState::PostSilence);
        }
        if (r >= sweep_samples_target_) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - sweep_start).count();
        if (elapsed > 5000) {
            std::cerr << "[CalibrationEngine] WARNING: Sweep recording loop reached 5s timeout, proceeding to analysis." << std::endl;
            break;
        }
    }

    if (cancel_requested_.load()) {
        state_.store(EngineState::Idle);
        return;
    }

    // 3. Analyzing
    state_.store(EngineState::Analyzing);
    if (progress_cb_) progress_cb_(0.85f, "Computing FFT matched filter & deconvolution...");

    CalibrationResult result;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        result = matched_filter_.process(recorded_sweep_, recorded_silence_, kSampleRate, min_sharpness);
    }

    // Remove the callback start skew. The cross correlation reports the
    // distance from recorded_sweep_[0] to the arrival of the sweep, but
    // recording and playback did not start at the same instant: each audio
    // thread picked up the PlayingSweep flip on its own next tick, so they can
    // be up to one I/O buffer apart. Writing the chain out:
    //
    //   peak = (now_out - now_in) + [lead_out + L_out + lag_in + L_in] + air
    //
    // where now_* are the callback execution times and the bracket is exactly
    // the round trip we want: driver transport (buffer + safety offset) plus
    // analog latency, both directions. Subtracting the first term is what stops
    // the result from jumping by a whole I/O buffer between runs.
    const bool skew_valid = play_start_valid_.load() && record_start_valid_.load();
    const double skew_ms = skew_valid ? play_start_ms_.load() - record_start_ms_.load() : 0.0;
    // A skew larger than a few I/O buffers is not callback phase but something
    // else (device switch, engine stall). Report it rather than apply it.
    const bool skew_applied = skew_valid && std::abs(skew_ms) <= max_skew_ms;

    if (result.success) {
        if (skew_applied) {
            result.hardware_rtl_ms -= skew_ms;
            // A correction that overshoots past zero means the measurement was
            // not a round trip at all (crosstalk, a stale peak). Clamp rather
            // than hand back a negative latency, which would propose an offset
            // beyond the anticipation budget.
            if (result.hardware_rtl_ms < 0.0) {
                std::cerr << "[CalibrationEngine] WARNING: start skew correction drove RTL "
                             "negative (skew=" << skew_ms << " ms); clamping to 0."
                          << std::endl;
                result.hardware_rtl_ms = 0.0;
            }
            result.hardware_rtl_samples = result.hardware_rtl_ms * kSampleRate / 1000.0;
            result.hardware_rtl_frames = result.hardware_rtl_samples / 1920.0;
        } else {
            std::cerr << "[CalibrationEngine] WARNING: start skew not corrected ("
                      << (skew_valid ? "implausible value" : "no callback timestamps")
                      << ", skew=" << skew_ms << " ms, limit=" << max_skew_ms
                      << " ms); RTL may be off by up to one I/O buffer." << std::endl;
        }
    }

    if (result.success) {
        // `pipeline_ms` is the buffering between the mic read and the speaker,
        // measured from the END of the newest input frame so that it lines up
        // with `content_lead_frames` (kLiveBudgetFrames) and does not re-count
        // the frame spent collecting that input. See CalibrationEngine::start
        // for why it is derived from the ring geometry instead of sampled.
        double total_ms = result.hardware_rtl_ms + pipeline_ms;
        double total_frames = total_ms / 40.0;
        double suggested_offset = content_lead_frames - total_frames;

        // Round to 2 decimal places (0.01 precision)
        result.suggested_offset_frames = std::round(suggested_offset * 100.0) / 100.0;

        std::cout << "[CalibrationEngine] SUCCESS: RTL=" << result.hardware_rtl_ms << " ms ("
                  << result.hardware_rtl_frames << " frames), PeakRatio=" << result.quality.peak_ratio
                  << ", EnergyRatio=" << result.quality.energy_ratio
                  << ", Sharpness=" << result.quality.peak_sharpness
                  << ", Buffering=" << pipeline_ms << " ms"
                  << " -> Golden Offset=" << result.suggested_offset_frames << " frames" << std::endl;

        state_.store(EngineState::Completed);
        if (progress_cb_) {
            progress_cb_(1.0f, "Calibration Complete");
        }
    } else {
        std::cerr << "[CalibrationEngine] FAILED: " << result.error_message << std::endl;
        state_.store(EngineState::Failed);
        if (progress_cb_) {
            progress_cb_(1.0f, "Calibration Failed: " + result.error_message);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_result_ = result;
    }

    if (completion_cb_) {
        completion_cb_(result);
    }
}

} // namespace calibration
} // namespace hello_a2a
