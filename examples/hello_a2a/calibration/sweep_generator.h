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
#include <cstddef>

namespace hello_a2a {
namespace calibration {

struct SweepConfig {
    double sample_rate = 48000.0;
    double start_freq = 100.0;   // 100Hz to avoid low-frequency distortion / fan noise
    double end_freq = 12000.0;   // 12kHz to avoid high-frequency absorption / roll-off
    double duration_sec = 1.0;
    double fade_in_sec = 0.005;  // 5ms fade-in
    double fade_out_sec = 0.005; // 5ms fade-out
    float amplitude = 0.6f;      // -4.4 dBFS safe default
};

class SweepGenerator {
public:
    using Config = SweepConfig;

    // Generates a logarithmic sine sweep test signal
    static std::vector<float> generate_log_sweep(const SweepConfig& config);
    static std::vector<float> generate_log_sweep();

    // Generates a pulse click train (Method 2: Click pulse test)
    static std::vector<float> generate_click_train(double sample_rate = 48000.0,
                                                   double bpm = 120.0,
                                                   double duration_sec = 2.0,
                                                   float amplitude = 0.6f);
};

} // namespace calibration
} // namespace hello_a2a
