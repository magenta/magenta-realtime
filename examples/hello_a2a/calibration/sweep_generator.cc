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
#include <cmath>
#include <algorithm>

namespace hello_a2a {
namespace calibration {

std::vector<float> SweepGenerator::generate_log_sweep() {
    return generate_log_sweep(SweepConfig());
}

std::vector<float> SweepGenerator::generate_log_sweep(const SweepConfig& config) {
    size_t num_samples = static_cast<size_t>(std::round(config.sample_rate * config.duration_sec));
    std::vector<float> sweep(num_samples, 0.0f);

    double w1 = 2.0 * M_PI * config.start_freq;
    double w2 = 2.0 * M_PI * config.end_freq;
    double T = config.duration_sec;
    double L = std::log(w2 / w1);
    if (L <= 0.0) return sweep;

    double K = (w1 * T) / L;

    for (size_t n = 0; n < num_samples; ++n) {
        double t = (static_cast<double>(n) / config.sample_rate);
        double phase = K * (std::exp((t / T) * L) - 1.0);
        sweep[n] = static_cast<float>(config.amplitude * std::sin(phase));
    }

    // Apply raised-cosine fade-in
    size_t fade_in_samples = static_cast<size_t>(std::round(config.fade_in_sec * config.sample_rate));
    fade_in_samples = std::min(fade_in_samples, num_samples / 2);
    for (size_t i = 0; i < fade_in_samples; ++i) {
        double window = 0.5 * (1.0 - std::cos(M_PI * static_cast<double>(i) / fade_in_samples));
        sweep[i] *= static_cast<float>(window);
    }

    // Apply raised-cosine fade-out
    size_t fade_out_samples = static_cast<size_t>(std::round(config.fade_out_sec * config.sample_rate));
    fade_out_samples = std::min(fade_out_samples, num_samples / 2);
    for (size_t i = 0; i < fade_out_samples; ++i) {
        double window = 0.5 * (1.0 - std::cos(M_PI * static_cast<double>(i) / fade_out_samples));
        sweep[num_samples - 1 - i] *= static_cast<float>(window);
    }

    return sweep;
}

std::vector<float> SweepGenerator::generate_click_train(double sample_rate,
                                                       double bpm,
                                                       double duration_sec,
                                                       float amplitude) {
    size_t total_samples = static_cast<size_t>(std::round(sample_rate * duration_sec));
    std::vector<float> signal(total_samples, 0.0f);

    double beat_interval_sec = 60.0 / bpm;
    size_t period_samples = static_cast<size_t>(std::round(sample_rate * beat_interval_sec));
    if (period_samples == 0) return signal;

    // A crisp 2.5ms Gaussian-windowed click pulse (~120 samples at 48kHz)
    size_t click_len = static_cast<size_t>(std::round(0.0025 * sample_rate));
    std::vector<float> click(click_len, 0.0f);
    double sigma = static_cast<double>(click_len) / 6.0;
    double center = static_cast<double>(click_len) / 2.0;

    for (size_t i = 0; i < click_len; ++i) {
        double x = (static_cast<double>(i) - center) / sigma;
        // Bipolar impulse for strong transient
        double env = std::exp(-0.5 * x * x);
        double osc = std::sin(2.0 * M_PI * 1500.0 * (static_cast<double>(i) / sample_rate));
        click[i] = static_cast<float>(amplitude * env * osc);
    }

    for (size_t pos = 0; pos + click_len <= total_samples; pos += period_samples) {
        for (size_t i = 0; i < click_len; ++i) {
            signal[pos + i] += click[i];
        }
    }

    return signal;
}

} // namespace calibration
} // namespace hello_a2a
