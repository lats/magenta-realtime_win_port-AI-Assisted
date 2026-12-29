// SPDX-License-Identifier: Apache-2.0
#include "RateConverter.h"
#include "InferenceBackend.h"
#include <speex_resampler.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mrtwin {
namespace {
struct Deleter { void operator()(SpeexResamplerState* s) const noexcept { speex_resampler_destroy(s); } };
using State = std::unique_ptr<SpeexResamplerState, Deleter>;

State makeFilter(unsigned from, unsigned to) {
    if (from == to) return {}; // exact 48 kHz path, no filter latency
    int error = RESAMPLER_ERR_SUCCESS;
    State s(speex_resampler_init(2, from, to, 7, &error));
    if (!s || error != RESAMPLER_ERR_SUCCESS)
        throw std::runtime_error("Could not create SpeexDSP sample-rate converter.");
    return s;
}
void check(int error) {
    if (error != RESAMPLER_ERR_SUCCESS)
        throw std::runtime_error(std::string("SpeexDSP: ") + speex_resampler_strerror(error));
}
void convert(SpeexResamplerState* s, const float* src, unsigned inputFrames,
             float* dst, unsigned outputFrames) {
    if (!s) {
        if (inputFrames != outputFrames) throw std::logic_error("Invalid bypass rate.");
        std::copy_n(src, 2 * inputFrames, dst);
        return;
    }
    auto consumed = inputFrames, produced = outputFrames;
    check(speex_resampler_process_interleaved_float(s, src, &consumed, dst, &produced));
    if (consumed != inputFrames || produced != outputFrames)
        throw std::runtime_error("Sample-rate converter violated the 40 ms frame contract.");
}
}

struct RateConverter::Impl {
    explicit Impl(unsigned hostRate) : rate(hostRate), input(makeFilter(rate, sampleRate)),
                                     output(makeFilter(sampleRate, rate)) {}
    unsigned rate;
    State input, output;
};

bool RateConverter::supports(double rate) noexcept {
    // Exact integer number of samples per 40 ms across supported standard rates.
    if (!std::isfinite(rate) || rate < 16000.0 || rate > 192000.0) return false;
    const auto rounded = static_cast<unsigned>(std::round(rate));
    return std::abs(rate - rounded) < 0.001 && rounded % 25 == 0;
}
RateConverter::RateConverter(unsigned hostRate) {
    if (!supports(hostRate)) throw std::invalid_argument("Unsupported host sample rate.");
    impl_ = std::make_unique<Impl>(hostRate);
}
RateConverter::~RateConverter() = default;
unsigned RateConverter::hostFrames() const noexcept { return impl_->rate / 25; }
unsigned RateConverter::filterLatencySamples() const noexcept {
    if (!impl_->input) return 0;
    // Both latencies expressed in host samples, rounded by SpeexDSP.
    return static_cast<unsigned>(speex_resampler_get_input_latency(impl_->input.get())
                               + speex_resampler_get_output_latency(impl_->output.get()));
}
void RateConverter::reset() {
    // Do not skip initial zeros: this preserves the exact input/output sample
    // count and accounts for the filters' group delay in the host latency.
    // Recreate both stereo filters between sessions. The pinned library's
    // reset_mem did not fully clear both channel histories in our test.
    // This allocation is on the inference thread, never the host callback.
    impl_->input = makeFilter(impl_->rate, sampleRate);
    impl_->output = makeFilter(sampleRate, impl_->rate);
}
void RateConverter::toModel(const float* host, float* model) {
    convert(impl_->input.get(), host, hostFrames(), model, frameSamples);
}
void RateConverter::fromModel(const float* model, float* host) {
    convert(impl_->output.get(), model, frameSamples, host, hostFrames());
}
}
