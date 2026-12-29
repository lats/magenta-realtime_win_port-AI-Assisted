// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>

namespace mrtwin {
// Fixed-duration stereo conversion around the model's 48 kHz / 25 Hz contract.
// The two persistent SpeexDSP filters are used ONLY by the inference thread;
// prepare, latency queries, and destruction happen while it is stopped.
class RateConverter {
public:
    explicit RateConverter(unsigned hostRate);
    ~RateConverter();
    RateConverter(const RateConverter&) = delete;
    RateConverter& operator=(const RateConverter&) = delete;
    static bool supports(double hostRate) noexcept;
    unsigned hostFrames() const noexcept;
    unsigned filterLatencySamples() const noexcept;
    void reset();
    void toModel(const float* host, float* model);
    void fromModel(const float* model, float* host);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
