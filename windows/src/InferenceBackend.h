// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <stop_token>
#include <string>

namespace mrtwin {
inline constexpr int sampleRate = 48000;
inline constexpr int frameSamples = 1920;
inline constexpr int frameValues = frameSamples * 2;
using AudioFrame = std::array<float, frameValues>;
using Notes = std::array<int, 128>;

struct Controls {
    std::string prompt;
    float temperature = 1.0f;
    int topK = 40;
    bool midi = false;
};

struct FrameRequest {
    AudioFrame audio{};
    Notes notes{};
    Controls controls;
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    // All calls occur on the inference thread, never the host callback.
    virtual void connect(std::stop_token stop) = 0;
    virtual void process(const FrameRequest&, AudioFrame&, std::stop_token stop) = 0;
    virtual std::string description() const = 0;
    virtual void disconnect() noexcept = 0;
};
}
