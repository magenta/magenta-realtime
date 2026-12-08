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

#include <vector>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <functional>
#include <memory>
#include "sweep_generator.h"
#include "matched_filter.h"

namespace hello_a2a {
namespace calibration {

enum class CalibrationMode {
    SineSweep,  // Method 1: Logarithmic Sine Sweep + FFT Matched Filtering
    ClickPulse  // Method 2: Click Pulse Train
};

enum class EngineState {
    Idle,
    PreSilence,    // Recording pre-sweep background noise
    PlayingSweep,  // Playing test signal and recording microphone
    PostSilence,   // Capturing tail/reverberation
    Analyzing,     // Running FFT matched filter / deconvolution
    Completed,
    Failed
};

class CalibrationEngine {
public:
    CalibrationEngine();
    ~CalibrationEngine();

    using ProgressCallback = std::function<void(float progress, const std::string& status)>;
    using CompletionCallback = std::function<void(const CalibrationResult& result)>;

    void set_progress_callback(ProgressCallback cb) { progress_cb_ = cb; }
    void set_completion_callback(CompletionCallback cb) { completion_cb_ = cb; }

    // Start calibration routine (runs asynchronously in background worker)
    //
    // `pipeline_ms` is the buffering between the mic read and the speaker,
    // derived rather than measured: the back-pressure gate releases a step only
    // once the playout ring has drained to `virtual_capacity - kFrameSamples`,
    // so the frame that step produces always waits behind exactly that much
    // audio. Model exec is spent out of that cushion rather than added to it,
    // which makes the term constant regardless of how fast the model runs and
    // independent of the current ring levels — no warmup, and a reset cannot
    // skew it. The inference loop cross-checks the invariant against its own
    // live metrics; see HelloA2aProcessor::run_inference.
    //
    // `max_skew_ms` bounds the callback start skew that will be trusted. Skew
    // is a phase difference between two I/O callbacks, so it scales with the
    // buffer size; anything larger is a device switch or an engine stall and
    // gets reported instead of applied.
    bool start(CalibrationMode mode,
               double content_lead_frames,
               float min_sharpness,
               double pipeline_ms,
               double max_skew_ms);

    void cancel();

    bool is_active() const {
        EngineState s = state_.load();
        return s != EngineState::Idle && s != EngineState::Completed && s != EngineState::Failed;
    }

    EngineState state() const { return state_.load(); }
    CalibrationResult last_result() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_result_;
    }

    // Audio I/O hooks called from the audio render/sink threads
    //
    // The output and input callbacks live on two independent threads that each
    // notice the PlayingSweep flip on their own next tick, so playback and
    // recording start up to one I/O buffer apart. That skew lands directly in
    // the cross correlation, which is why an uncorrected measurement jumps by
    // exactly bufferSize / 48 kHz between runs. Stamping both start instants
    // lets the worker subtract it out.
    //
    // `callback_now` is clock_gettime_nsec_np(CLOCK_UPTIME_RAW) sampled at the
    // top of the callback — the same monotonic base as mach_absolute_time() but
    // already in nanoseconds, so no timebase lookup runs on the audio thread.
    // It has to be the callback's own execution time rather than the CoreAudio
    // buffer timestamp: those reference opposite ends of the transport on the
    // two sides (output timestamps sit one buffer plus safety offset in the
    // future, input timestamps the same distance in the past), so differencing
    // them would also cancel the driver transport delay, which is a real part
    // of the round trip.
    //
    // `frame_offset` is how many 48 kHz samples of this callback's buffer were
    // already consumed before this call, so a capture that begins part-way
    // through a buffer still resolves to the right instant.
    //
    // `render_playback` returns true whenever it has taken ownership of the
    // output buffer. That includes the silent phases of a run: letting the
    // normal playout path through would drain the cushion the derived
    // `pipeline_ms` describes, and leak model audio into the noise floor
    // measurement.
    bool render_playback(float* out_L, float* out_R, size_t frame_count,
                         uint64_t callback_now);
    void capture_input(const float* in_L, const float* in_R, size_t frame_count,
                       uint64_t callback_now, size_t frame_offset);

private:
    void run_worker(CalibrationMode mode, double content_lead_frames,
                    float min_sharpness, double pipeline_ms, double max_skew_ms);

    std::atomic<EngineState> state_{EngineState::Idle};
    std::atomic<bool> cancel_requested_{false};
    std::thread worker_thread_;

    mutable std::mutex mutex_;
    std::vector<float> test_signal_;
    std::atomic<size_t> play_head_{0};

    std::vector<float> recorded_silence_;
    std::vector<float> recorded_sweep_;
    std::atomic<size_t> record_head_{0};
    size_t silence_samples_target_ = 0;
    size_t sweep_samples_target_ = 0;

    // Host clock (ms) of the first sweep sample handed to the device and of the
    // first sample written into recorded_sweep_, taken at callback execution
    // time. Their difference is the callback start skew the worker removes from
    // the measured round trip.
    std::atomic<double> play_start_ms_{0.0};
    std::atomic<double> record_start_ms_{0.0};
    std::atomic<bool> play_start_valid_{false};
    std::atomic<bool> record_start_valid_{false};

    MatchedFilter matched_filter_;
    CalibrationResult last_result_;

    ProgressCallback progress_cb_;
    CompletionCallback completion_cb_;
};

} // namespace calibration
} // namespace hello_a2a
