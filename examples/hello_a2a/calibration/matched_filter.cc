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

#include "matched_filter.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>

namespace hello_a2a {
namespace calibration {

MatchedFilter::MatchedFilter(size_t fft_order)
    : fft_order_(fft_order),
      fft_size_(1ULL << fft_order),
      half_fft_size_(fft_size_ / 2) {
    fft_setup_ = vDSP_create_fftsetup(fft_order_, kFFTRadix2);
    ref_real_.resize(half_fft_size_, 0.0f);
    ref_imag_.resize(half_fft_size_, 0.0f);
    ref_mag_sq_.resize(half_fft_size_, 0.0f);
}

MatchedFilter::~MatchedFilter() {
    if (fft_setup_) {
        vDSP_destroy_fftsetup(fft_setup_);
        fft_setup_ = nullptr;
    }
}

MatchedFilter::MatchedFilter(MatchedFilter&& other) noexcept
    : fft_order_(other.fft_order_),
      fft_size_(other.fft_size_),
      half_fft_size_(other.half_fft_size_),
      fft_setup_(other.fft_setup_),
      ref_real_(std::move(other.ref_real_)),
      ref_imag_(std::move(other.ref_imag_)),
      ref_mag_sq_(std::move(other.ref_mag_sq_)),
      max_ref_power_(other.max_ref_power_),
      has_reference_(other.has_reference_) {
    other.fft_setup_ = nullptr;
}

MatchedFilter& MatchedFilter::operator=(MatchedFilter&& other) noexcept {
    if (this != &other) {
        if (fft_setup_) {
            vDSP_destroy_fftsetup(fft_setup_);
        }
        fft_order_ = other.fft_order_;
        fft_size_ = other.fft_size_;
        half_fft_size_ = other.half_fft_size_;
        fft_setup_ = other.fft_setup_;
        other.fft_setup_ = nullptr;
        ref_real_ = std::move(other.ref_real_);
        ref_imag_ = std::move(other.ref_imag_);
        ref_mag_sq_ = std::move(other.ref_mag_sq_);
        max_ref_power_ = other.max_ref_power_;
        has_reference_ = other.has_reference_;
    }
    return *this;
}

void MatchedFilter::set_reference_sweep(const std::vector<float>& reference) {
    if (!fft_setup_) return;

    std::vector<float> padded_ref(fft_size_, 0.0f);
    size_t copy_len = std::min(reference.size(), fft_size_);
    std::memcpy(padded_ref.data(), reference.data(), copy_len * sizeof(float));

    DSPSplitComplex split;
    split.realp = ref_real_.data();
    split.imagp = ref_imag_.data();

    // Pack real signal into split complex
    vDSP_ctoz(reinterpret_cast<const DSPComplex*>(padded_ref.data()), 2, &split, 1, half_fft_size_);

    // Forward FFT
    vDSP_fft_zrip(fft_setup_, &split, 1, fft_order_, FFT_FORWARD);

    // Compute magnitude squared
    max_ref_power_ = 0.0f;
    // DC and Nyquist are at realp[0] and imagp[0]
    float dc_pwr = ref_real_[0] * ref_real_[0];
    float nyq_pwr = ref_imag_[0] * ref_imag_[0];
    ref_mag_sq_[0] = dc_pwr;
    max_ref_power_ = std::max({max_ref_power_, dc_pwr, nyq_pwr});

    for (size_t i = 1; i < half_fft_size_; ++i) {
        float pwr = ref_real_[i] * ref_real_[i] + ref_imag_[i] * ref_imag_[i];
        ref_mag_sq_[i] = pwr;
        if (pwr > max_ref_power_) {
            max_ref_power_ = pwr;
        }
    }

    has_reference_ = true;
}

CalibrationResult MatchedFilter::process(const std::vector<float>& recorded_signal,
                                        const std::vector<float>& baseline_silence,
                                        double sample_rate,
                                        float min_sharpness) {
    CalibrationResult res;
    res.sample_rate = sample_rate;

    if (!has_reference_ || !fft_setup_) {
        res.success = false;
        res.error_message = "No reference sweep set";
        return res;
    }

    if (recorded_signal.empty()) {
        res.success = false;
        res.error_message = "Recorded signal is empty";
        return res;
    }

    // 1. Calculate baseline silence RMS
    double silence_sumsq = 0.0;
    for (float v : baseline_silence) {
        silence_sumsq += static_cast<double>(v) * v;
    }
    float silence_rms = baseline_silence.empty() ? 0.0001f :
        static_cast<float>(std::sqrt(silence_sumsq / baseline_silence.size()));

    // 2. Calculate recorded signal RMS
    double recorded_sumsq = 0.0;
    for (float v : recorded_signal) {
        recorded_sumsq += static_cast<double>(v) * v;
    }
    float recorded_rms = static_cast<float>(std::sqrt(recorded_sumsq / recorded_signal.size()));

    // 3. Prepare FFT of recorded signal
    std::vector<float> padded_rec(fft_size_, 0.0f);
    size_t copy_len = std::min(recorded_signal.size(), fft_size_);
    std::memcpy(padded_rec.data(), recorded_signal.data(), copy_len * sizeof(float));

    std::vector<float> rec_real(half_fft_size_, 0.0f);
    std::vector<float> rec_imag(half_fft_size_, 0.0f);
    DSPSplitComplex split_rec;
    split_rec.realp = rec_real.data();
    split_rec.imagp = rec_imag.data();

    vDSP_ctoz(reinterpret_cast<const DSPComplex*>(padded_rec.data()), 2, &split_rec, 1, half_fft_size_);
    vDSP_fft_zrip(fft_setup_, &split_rec, 1, fft_order_, FFT_FORWARD);

    // 4. Frequency domain matched filter / regularized deconvolution:
    // H(f) = (R(f) * S*(f)) / (|S(f)|^2 + epsilon)
    std::vector<float> out_real(half_fft_size_, 0.0f);
    std::vector<float> out_imag(half_fft_size_, 0.0f);
    DSPSplitComplex split_out;
    split_out.realp = out_real.data();
    split_out.imagp = out_imag.data();

    float eps = 1e-4f * std::max(max_ref_power_, 1e-6f);

    // DC and Nyquist
    float s_dc = ref_real_[0];
    float r_dc = rec_real[0];
    float s_nyq = ref_imag_[0];
    float r_nyq = rec_imag[0];

    out_real[0] = (r_dc * s_dc) / (s_dc * s_dc + eps);
    out_imag[0] = (r_nyq * s_nyq) / (s_nyq * s_nyq + eps);

    // AC Bins
    for (size_t i = 1; i < half_fft_size_; ++i) {
        float rr = rec_real[i];
        float ri = rec_imag[i];
        float sr = ref_real_[i];
        float si = ref_imag_[i];

        // Complex product R * conj(S) = (rr + i*ri) * (sr - i*si)
        // = (rr*sr + ri*si) + i*(ri*sr - rr*si)
        float num_r = rr * sr + ri * si;
        float num_i = ri * sr - rr * si;
        float den = ref_mag_sq_[i] + eps;

        out_real[i] = num_r / den;
        out_imag[i] = num_i / den;
    }

    // 5. Inverse FFT
    vDSP_fft_zrip(fft_setup_, &split_out, 1, fft_order_, FFT_INVERSE);

    std::vector<float> time_domain(fft_size_, 0.0f);
    vDSP_ztoc(&split_out, 1, reinterpret_cast<DSPComplex*>(time_domain.data()), 2, half_fft_size_);

    // Normalize scale factor
    float scale = 1.0f / (2.0f * static_cast<float>(fft_size_));
    vDSP_vsmul(time_domain.data(), 1, &scale, time_domain.data(), 1, fft_size_);

    // 6. Compute magnitude envelope
    std::vector<float> envelope(fft_size_, 0.0f);
    vDSP_vabs(time_domain.data(), 1, envelope.data(), 1, fft_size_);

    // 7. Find peak
    float max_val = 0.0f;
    size_t peak_idx = 0;
    // Look within valid search range (e.g. 0 to 48000 samples = up to 1.0s latency)
    size_t search_len = std::min(fft_size_, static_cast<size_t>(sample_rate * 1.5));
    for (size_t i = 0; i < search_len; ++i) {
        if (envelope[i] > max_val) {
            max_val = envelope[i];
            peak_idx = i;
        }
    }

    // Sub-sample parabolic interpolation around peak
    double peak_subsample = static_cast<double>(peak_idx);
    if (peak_idx > 0 && peak_idx + 1 < fft_size_) {
        double y0 = envelope[peak_idx - 1];
        double y1 = envelope[peak_idx];
        double y2 = envelope[peak_idx + 1];
        double denom = 2.0 * (y0 - 2.0 * y1 + y2);
        if (std::abs(denom) > 1e-9) {
            double delta = (y0 - y2) / denom;
            delta = std::clamp(delta, -0.5, 0.5);
            peak_subsample += delta;
        }
    }

    // 8. Calculate Validation Quality Metrics
    // 8a. Energy ratio: sweep RMS to silence RMS
    res.quality.energy_ratio = recorded_rms / std::max(silence_rms, 1e-6f);

    // 8b. Peak ratio: peak height to RMS of correlation background noise
    double corr_noise_sumsq = 0.0;
    size_t corr_noise_count = 0;
    int guard_band = 100;
    for (size_t i = 0; i < search_len; ++i) {
        if (std::abs(static_cast<int>(i) - static_cast<int>(peak_idx)) > guard_band) {
            corr_noise_sumsq += static_cast<double>(envelope[i]) * envelope[i];
            corr_noise_count++;
        }
    }
    float corr_noise_rms = corr_noise_count > 0 ?
        static_cast<float>(std::sqrt(corr_noise_sumsq / corr_noise_count)) : 1e-6f;
    res.quality.peak_ratio = max_val / std::max(corr_noise_rms, 1e-6f);

    // 8c. Peak sharpness: peak height to mean of 10 neighboring samples (+/- 5 samples)
    double neighbor_sum = 0.0;
    int neighbor_count = 0;
    for (int d = -5; d <= 5; ++d) {
        if (d == 0) continue;
        int idx = static_cast<int>(peak_idx) + d;
        if (idx >= 0 && idx < static_cast<int>(fft_size_)) {
            neighbor_sum += envelope[idx];
            neighbor_count++;
        }
    }
    float neighbor_mean = neighbor_count > 0 ?
        static_cast<float>(neighbor_sum / neighbor_count) : 1e-6f;
    res.quality.peak_sharpness = max_val / std::max(neighbor_mean, 1e-6f);

    // Validate thresholds
    const float kMinPeakRatio = 15.0f;
    const float kMinEnergyRatio = 10.0f;
    const float kMinPeakSharpness = min_sharpness;

    bool pass_peak_ratio = res.quality.peak_ratio >= kMinPeakRatio;
    bool pass_energy_ratio = res.quality.energy_ratio >= kMinEnergyRatio;
    bool pass_sharpness = res.quality.peak_sharpness >= kMinPeakSharpness;

    res.quality.is_valid = pass_peak_ratio && pass_energy_ratio && pass_sharpness;

    auto fmt = [](const char* tmpl, float a, float b) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), tmpl, a, b);
        return std::string(buf);
    };

    if (!pass_energy_ratio) {
        res.quality.failure_reason = fmt(
            "Microphone input too quiet. Turn up volume or move headphones closer (Energy ratio %.1f < %.1f)",
            res.quality.energy_ratio, kMinEnergyRatio);
    } else if (!pass_peak_ratio) {
        res.quality.failure_reason = fmt(
            "High background noise or weak response. Try a quieter room or move headphones closer (Peak/Noise ratio %.1f < %.1f)",
            res.quality.peak_ratio, kMinPeakRatio);
    } else if (!pass_sharpness) {
        res.quality.failure_reason = fmt(
            "Impulse response peak not sharp enough. Hold wired headphones still near the mic (Sharpness %.1f < %.1f)",
            res.quality.peak_sharpness, kMinPeakSharpness);
    }

    res.success = res.quality.is_valid;
    res.hardware_rtl_samples = peak_subsample;
    res.hardware_rtl_ms = (peak_subsample / sample_rate) * 1000.0;
    res.hardware_rtl_frames = peak_subsample / 1920.0; // in 40ms frames

    if (!res.success) {
        res.error_message = res.quality.failure_reason;
    }

    return res;
}

MatchedFilter::NullAnalysis MatchedFilter::analyze_null(const float* dry,
                                                       const float* wet,
                                                       size_t count,
                                                       int max_lag,
                                                       double sample_rate) {
    NullAnalysis res;
    if (!dry || !wet || count == 0) return res;

    // 1. MSE and Null dBFS
    double diff_sumsq = 0.0;
    double dry_sumsq = 0.0;
    double wet_sumsq = 0.0;

    for (size_t i = 0; i < count; ++i) {
        float d = dry[i];
        float w = wet[i];
        float diff = d - w;
        diff_sumsq += static_cast<double>(diff) * diff;
        dry_sumsq += static_cast<double>(d) * d;
        wet_sumsq += static_cast<double>(w) * w;
    }

    double mse = diff_sumsq / count;
    res.null_dbfs = static_cast<float>(10.0 * std::log10(std::max(mse, 1e-12)));

    // 2. Cross-correlation within [-max_lag, max_lag]
    max_lag = std::min(max_lag, static_cast<int>(count) / 4);
    if (max_lag <= 0 || dry_sumsq < 1e-12 || wet_sumsq < 1e-12) {
        return res;
    }

    double max_corr = -1e18;
    int best_lag = 0;

    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        double r = 0.0;
        size_t start_dry = (lag >= 0) ? 0 : -lag;
        size_t start_wet = (lag >= 0) ? lag : 0;
        size_t n_terms = count - std::abs(lag);

        for (size_t i = 0; i < n_terms; ++i) {
            r += static_cast<double>(dry[start_dry + i]) * wet[start_wet + i];
        }

        if (r > max_corr) {
            max_corr = r;
            best_lag = lag;
        }
    }

    double norm_factor = std::sqrt(dry_sumsq * wet_sumsq);
    res.correlation = static_cast<float>(norm_factor > 1e-12 ? (max_corr / norm_factor) : 0.0);
    res.lag_samples = static_cast<float>(best_lag);
    res.lag_ms = static_cast<float>((best_lag / sample_rate) * 1000.0);

    return res;
}

} // namespace calibration
} // namespace hello_a2a
