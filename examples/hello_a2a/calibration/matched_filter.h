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
#include <cstddef>
#include <Accelerate/Accelerate.h>

namespace hello_a2a {
namespace calibration {

struct CalibrationQuality {
    float peak_ratio = 0.0f;       // Peak to correlation noise RMS (> 15.0)
    float energy_ratio = 0.0f;     // Active sweep RMS to silence RMS (> 10.0)
    float peak_sharpness = 0.0f;   // Peak to neighbor samples mean (> 5.0)
    bool is_valid = false;
    std::string failure_reason;
};

struct CalibrationResult {
    bool success = false;
    double sample_rate = 48000.0;
    double hardware_rtl_ms = 0.0;     // Measured physical hardware round-trip latency
    double hardware_rtl_samples = 0.0;
    double hardware_rtl_frames = 0.0; // in 40ms frames (samples / 1920)
    double suggested_offset_frames = 0.0;
    CalibrationQuality quality;
    std::string error_message;
};

class MatchedFilter {
public:
    explicit MatchedFilter(size_t fft_order = 17); // 2^17 = 131,072
    ~MatchedFilter();

    MatchedFilter(const MatchedFilter&) = delete;
    MatchedFilter& operator=(const MatchedFilter&) = delete;
    MatchedFilter(MatchedFilter&& other) noexcept;
    MatchedFilter& operator=(MatchedFilter&& other) noexcept;

    // Sets reference sweep signal (computes its forward FFT once)
    void set_reference_sweep(const std::vector<float>& reference);

    // Processes recorded microphone signal and returns sub-sample latency and quality metrics
    CalibrationResult process(const std::vector<float>& recorded_signal,
                              const std::vector<float>& baseline_silence,
                              double sample_rate = 48000.0,
                              float min_sharpness = 2.0f);

    // Real-time time-domain analysis for Phase Cancellation / Null Test
    struct NullAnalysis {
        float null_dbfs = -120.0f;
        float lag_samples = 0.0f;
        float lag_ms = 0.0f;
        float correlation = 0.0f;
    };

    static NullAnalysis analyze_null(const float* dry, const float* wet, size_t count, int max_lag = 480, double sample_rate = 48000.0);

private:
    size_t fft_order_;
    size_t fft_size_;
    size_t half_fft_size_;
    FFTSetup fft_setup_ = nullptr;

    std::vector<float> ref_real_;
    std::vector<float> ref_imag_;
    std::vector<float> ref_mag_sq_;
    float max_ref_power_ = 0.0f;
    bool has_reference_ = false;
};

} // namespace calibration
} // namespace hello_a2a
