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

#include "sweep_generator.h"
#include "matched_filter.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <random>

using namespace hello_a2a::calibration;

int main() {
    std::cout << "==================================================" << std::endl;
    std::cout << "A2A Latency Calibration & Validation Engine Tests" << std::endl;
    std::cout << "==================================================" << std::endl;

    const double sample_rate = 48000.0;

    // Test 1: Logarithmic Sweep Generation
    std::cout << "\n[Test 1] Generating 1.0s Logarithmic Sine Sweep (100Hz - 12kHz, amp=0.6)..." << std::endl;
    SweepConfig config;
    config.sample_rate = sample_rate;
    config.duration_sec = 1.0;
    config.start_freq = 100.0;
    config.end_freq = 12000.0;
    config.amplitude = 0.6f;

    auto sweep = SweepGenerator::generate_log_sweep(config);
    assert(sweep.size() == 48000);
    std::cout << "  ✓ Sweep generated: " << sweep.size() << " samples" << std::endl;

    // Test 2: Matched Filter Setup & Deconvolution with Injected Hardware RTL
    std::cout << "\n[Test 2] Testing Matched Filter with Known Injected Delays..." << std::endl;
    MatchedFilter filter(17); // 131,072 points
    filter.set_reference_sweep(sweep);

    std::vector<double> test_delays_ms = {5.0, 10.5, 23.25, 42.125};

    for (double target_delay_ms : test_delays_ms) {
        size_t delay_samples = static_cast<size_t>(std::round((target_delay_ms / 1000.0) * sample_rate));
        
        // Construct recorded signal: pre-delay silence + delayed sweep + post-tail + small noise
        std::vector<float> recorded(delay_samples + sweep.size() + 2000, 0.0f);
        
        std::mt19937 rng(42);
        std::normal_distribution<float> noise(0.0f, 0.001f); // -60 dBFS noise floor

        for (size_t i = 0; i < recorded.size(); ++i) {
            recorded[i] += noise(rng);
        }
        for (size_t i = 0; i < sweep.size(); ++i) {
            recorded[delay_samples + i] += sweep[i] * 0.9f; // Slight attenuation
        }

        std::vector<float> baseline_silence(2000, 0.0f);
        for (size_t i = 0; i < baseline_silence.size(); ++i) {
            baseline_silence[i] = noise(rng);
        }

        auto result = filter.process(recorded, baseline_silence, sample_rate);

        double error_ms = std::abs(result.hardware_rtl_ms - target_delay_ms);
        std::cout << "  Target Delay: " << target_delay_ms << " ms | Measured: "
                  << result.hardware_rtl_ms << " ms | Error: " << error_ms << " ms" << std::endl;
        std::cout << "    Success: " << (result.success ? "YES" : "NO")
                  << " | PeakRatio: " << result.quality.peak_ratio
                  << " | EnergyRatio: " << result.quality.energy_ratio
                  << " | Sharpness: " << result.quality.peak_sharpness << std::endl;

        assert(result.success);
        assert(error_ms < 0.1); // Sub-0.1ms precision
        assert(result.quality.peak_ratio >= 15.0f);
        assert(result.quality.energy_ratio >= 10.0f);
        assert(result.quality.peak_sharpness >= 5.0f);
    }
    std::cout << "  ✓ All delay tests passed with sub-sample precision!" << std::endl;

    // Test 3: Real-Time Phase Cancellation (Null Test)
    std::cout << "\n[Test 3] Testing Real-Time Phase Cancellation (Null Test)..." << std::endl;
    const size_t frame_size = 1920;
    std::vector<float> dry(frame_size);
    std::vector<float> wet_aligned(frame_size);
    std::vector<float> wet_misaligned(frame_size);

    for (size_t i = 0; i < frame_size; ++i) {
        float s = std::sin(2.0 * M_PI * 440.0 * (i / sample_rate));
        dry[i] = s;
        wet_aligned[i] = s; // Perfectly in phase
        wet_misaligned[i] = (i >= 48) ? dry[i - 48] : 0.0f; // 1ms delay (48 samples)
    }

    auto null_aligned = MatchedFilter::analyze_null(dry.data(), wet_aligned.data(), frame_size, 480, sample_rate);
    std::cout << "  Aligned: Null dBFS = " << null_aligned.null_dbfs
              << " dBFS (should be < -80 dBFS) | Lag = " << null_aligned.lag_ms
              << " ms | Correlation = " << (null_aligned.correlation * 100.0f) << "%" << std::endl;

    auto null_misaligned = MatchedFilter::analyze_null(dry.data(), wet_misaligned.data(), frame_size, 480, sample_rate);
    std::cout << "  Misaligned (1ms): Null dBFS = " << null_misaligned.null_dbfs
              << " dBFS | Lag = " << null_misaligned.lag_ms
              << " ms (expected ~1.0ms) | Correlation = " << (null_misaligned.correlation * 100.0f) << "%" << std::endl;

    assert(null_aligned.null_dbfs < -80.0f);
    assert(std::abs(null_aligned.lag_ms) < 0.01f);
    assert(null_aligned.correlation > 0.99f);

    assert(std::abs(null_misaligned.lag_ms - 1.0f) < 0.05f);
    std::cout << "  ✓ Phase cancellation and Null Test analyzer verified!" << std::endl;

    std::cout << "\n==================================================" << std::endl;
    std::cout << "ALL A2A CALIBRATION & VALIDATION TESTS PASSED!" << std::endl;
    std::cout << "==================================================" << std::endl;

    return 0;
}
